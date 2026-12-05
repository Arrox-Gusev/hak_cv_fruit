import argparse
import io
import json
import logging
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageOps

from fruitbasket.domain import CORE, ROOT, model_classes, normalized_jpeg, read_json
from fruitbasket.predict import Detector
from fruitbasket.yolo import file_sha256, local_weights, load_model, model_settings
from tools.dataset import (audit, image_files, image_metadata, label_for, load_yaml, paint, read_dataset,
                           sanitized_yaml, series_rows, targets)
from tools.metrics import average_precision, choose_threshold, errors_for, iou, measure

AP_CONF = 0.001
GRID = [.10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .70]


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def baseline(path):
    config = read_json(path)
    if not 0 < config["conf"] <= 1 or not 0 < config["nms_iou"] <= 1 or config["match_iou"] != .5:
        raise ValueError("Проверьте conf, nms_iou и match_iou=0.50 в конфигурации.")
    return config


def require_classes(classes):
    if {item["key"] for item in classes} != set(CORE):
        raise ValueError("Базовый прогон требует ровно apple, banana, pear и orange.")


def open_image(path):
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
    jpeg, _ = normalized_jpeg(oriented)
    with Image.open(io.BytesIO(jpeg)) as frame:
        return frame.convert("RGB"), oriented.size


def train(args):
    weights = local_weights(args.weights)
    config = baseline(args.config)
    dataset = read_dataset(args.data, args.root, requested=("train", "val"))
    require_classes(dataset.classes)
    checked = audit(dataset, series=series_rows(args.series), sample=0)
    fatal = {"missing_label", "invalid_label", "duplicate_path", "series_overlap", "untrusted_label", "shared_label"}
    if fatal.intersection(checked["issue_counts"]):
        raise ValueError(f"Исправьте ошибки разметки до обучения: {checked['issue_counts']}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best.pt").exists():
        raise ValueError(f"Для нового запуска укажите пустой каталог: {output}")
    epochs = 1 if args.smoke else config["epochs"]
    dump(output / "run.json", {"phase": "smoke" if args.smoke else "train", "weights": str(weights),
                              "weights_sha256": file_sha256(weights), "config": config,
                              "effective_epochs": epochs, "device": args.device, "audit": checked})
    model = load_model(weights)
    if model.task != "detect":
        raise ValueError("Стартовые веса должны относиться к задаче detect.")
    logger = logging.getLogger("ultralytics")
    handler = logging.FileHandler(output / "train.log", encoding="utf-8")
    logger.addHandler(handler)
    try:
        with TemporaryDirectory(prefix="fruit-train-") as scratch:
            data = Path(scratch, "data.yaml")
            sanitized_yaml(dataset, data)
            result = model.train(data=str(data), epochs=epochs, patience=config["patience"],
                                 imgsz=config["imgsz"], seed=config["seed"], batch=config["batch"],
                                 workers=config["workers"], device=args.device, deterministic=True,
                                 amp=False, cache=False, plots=False, save=True, save_period=-1,
                                 project=scratch, name="run", exist_ok=False)
            run_dir = Path(model.trainer.save_dir)
            best = run_dir / "weights/best.pt"
            for name in ("args.yaml", "results.csv"):
                if (run_dir / name).is_file():
                    shutil.copy2(run_dir / name, output / name)
            dump(output / "train-summary.json", {"metrics": result.results_dict, "best_sha256": file_sha256(best)})
            pending_checkpoint = output / "best.pt.tmp"
            shutil.copy2(best, pending_checkpoint)
            pending_checkpoint.replace(output / "best.pt")
    finally:
        logger.removeHandler(handler)
        handler.close()


def annotations(image, classes, shape, root, metadata):
    details = image_metadata(image, root, metadata)
    label = label_for(image)
    if not label.is_file() or details.get("label_status", "").casefold() in {
            "partial", "missing", "unverified", "groupof"}:
        return None
    width, height = shape
    return [{**item, "xyxy": [value * (width if index % 2 == 0 else height)
                              for index, value in enumerate(item["xyxy"])]}
            for item in targets(label, classes)]


def slices(frames, root, metadata, keys, conf, match):
    groups = {}
    for frame in frames:
        path, truth, _ = frame
        tags = {item.strip() for item in image_metadata(path, root, metadata).get("tags", "").split("|") if item.strip()}
        if sum(item["key"] == "banana" for item in truth) > 1:
            tags.add("multiple_bananas")
        if any(iou(a["xyxy"], b["xyxy"]) > .1 for idx, a in enumerate(truth) for b in truth[idx + 1:]):
            tags.add("overlapping_boxes")
        if not truth:
            tags.add("empty_annotation")
        for tag in tags:
            groups.setdefault(tag, []).append(frame)
    return {tag: measure(group, keys, conf, match) for tag, group in sorted(groups.items())}


def examples(frames, output, confidence, match, keys):
    ranked = []
    for path, truth, prediction in frames:
        truth = [item for item in truth if item["key"] in keys]
        prediction = [item for item in prediction if item["key"] in keys and item["confidence"] >= confidence]
        _, fp, fn = errors_for(truth, prediction, match)
        rank = sum(fp.values()) + sum(fn.values())
        if rank:
            ranked.append((rank, path, truth, prediction, dict(fp), dict(fn)))
    directory = output / "difficult"
    summary = []
    for index, (_, path, truth, prediction, fp, fn) in enumerate(
            sorted(ranked, key=lambda row: (-row[0], row[1]))[:8], 1):
        image, _ = open_image(path)
        paint(image, truth)
        paint(image, prediction, color="#ff805a")
        image.thumbnail((760, 760))
        directory.mkdir(exist_ok=True)
        name = f"{index:02d}.jpg"
        image.save(directory / name, quality=82)
        summary.append({"image": str(path), "visual": name, "fp": fp, "fn": fn})
    if summary:
        dump(directory / "index.json", summary)


def working_latency(detector, frames, confidence):
    sample = random.Random(42).sample(frames, min(24, len(frames)))
    timings = []
    for path, _, _ in sample:
        image, _ = open_image(path)
        started = perf_counter()
        detector.predict(image, conf=confidence)
        timings.append((perf_counter() - started) * 1000)
    timings.sort()
    return {"frames": len(timings), "p50": timings[(len(timings) - 1) // 2],
            "p95": timings[min(len(timings) - 1, int(.95 * len(timings)))]}


def evaluate(args):
    weights = local_weights(args.weights)
    config = baseline(args.config)
    keys = list(CORE) if args.split == "val" else ["apple", "orange"]
    split = "val" if args.split == "val" else "test"
    dataset = read_dataset(args.data, args.root, requested=() if args.images else (split,))
    require_classes(dataset.classes)
    if args.split == "kitchen" and not args.frozen:
        raise ValueError("Kitchen требует --frozen из оценки validation.")
    if args.frozen:
        config = verify_freeze(args.frozen, weights, config)
    images = args.images.resolve() if args.images else None
    paths = image_files(images) if images else dataset.splits.get(split)
    if not paths:
        raise ValueError(f"Нет кадров для {args.split}. Укажите каталог через --images или проверьте YAML.")
    detector = Detector(weights, config, CORE, args.device)
    require_classes(detector.classes)
    metadata = series_rows(args.series)
    root = images or dataset.root
    label_classes = model_classes(load_yaml(args.label_yaml)["names"]) if args.label_yaml else dataset.classes
    if not set(keys) <= {item["key"] for item in label_classes}:
        raise ValueError("В YAML разметки отсутствуют классы, необходимые для оценки.")
    frames, excluded, unreadable = [], [], []
    elapsed = 0.0
    for path in paths:
        try:
            image, _ = open_image(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            unreadable.append(path.relative_to(root).as_posix())
            continue
        truth = annotations(path, label_classes, image.size, root, metadata)
        if truth is None:
            excluded.append(path.relative_to(root).as_posix())
            continue
        started = perf_counter()
        predictions = detector.predict(image, conf=AP_CONF)
        elapsed += perf_counter() - started
        frames.append((path, truth, predictions))
    if not frames:
        raise ValueError("Ни одного кадра с подтверждённой разметкой.")
    if args.select_threshold:
        if args.split != "val" or args.frozen:
            raise ValueError("Порог подбирается только на validation до фиксации.")
        selected, sweep = choose_threshold(frames, keys, GRID, config["match_iou"])
        config["conf"] = selected["conf"]
    else:
        selected = measure(frames, keys, config["conf"], config["match_iou"])
        sweep = []
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = {"checkpoint": weights.name, "sha256": detector.identifier["sha256"], "config": config}
    if args.split == "val":
        dump(output / "frozen.json", frozen)
        dump(output / "inference-config.json", config)
    report = {"dataset": args.split, "frames_seen": len(paths), "excluded_unverified": len(excluded),
              "excluded_examples": excluded[:40], "frozen": frozen,
              "excluded_unreadable": len(unreadable), "unreadable_examples": unreadable[:40],
              "operating_point": selected, "confidence_sweep": sweep,
              "ap": average_precision(frames, keys, AP_CONF),
              "model_latency_ms_per_frame_at_ap_conf": elapsed * 1000 / len(frames),
              "working_point_latency_ms": working_latency(detector, frames, config["conf"]),
              "slices": slices(frames, root, metadata, keys, config["conf"], config["match_iou"]),
              "unscored_classes": sorted(set(CORE) - set(keys))}
    dump(output / "metrics.json", report)
    examples(frames, output, config["conf"], config["match_iou"], keys)
    print(json.dumps({key: report[key] for key in ("dataset", "frames_seen", "operating_point", "ap")},
                     ensure_ascii=False, indent=2))


def verify_freeze(path, weights, proposed=None):
    record = read_json(path)
    if record["sha256"] != file_sha256(weights):
        raise ValueError("SHA-256 чекпойнта не совпадает с зафиксированным.")
    if proposed and any(record["config"][key] != proposed[key] for key in ("imgsz", "nms_iou", "max_det", "match_iou")):
        raise ValueError("imgsz, nms_iou, max_det и match_iou должны совпадать с зафиксированными параметрами.")
    return record["config"]


def predict_batch(args):
    weights = local_weights(args.weights)
    if args.official and not args.frozen:
        raise ValueError("Официальный прогон требует заранее зафиксированный --frozen.")
    config, warning = model_settings(weights, baseline(args.config), args.frozen, strict=bool(args.frozen))
    if warning:
        logging.warning("%s", warning)
    detector = Detector(weights, config, CORE, args.device, task=("detect", "segment"), allowed=CORE)
    require_classes(detector.classes)
    paths = image_files(args.images)
    if not paths:
        raise ValueError(f"Нет изображений в {args.images}.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        json_array = args.output.suffix.lower() == ".json"
        if json_array:
            output.write("[\n")
        for index, path in enumerate(paths):
            name = path.relative_to(args.images).as_posix()
            try:
                image, original_size = open_image(path)
            except (OSError, ValueError, Image.DecompressionBombError):
                row = {"image": name, "status": "unreadable", "predictions": [], "counts": None}
            else:
                predictions = detector.predict(image)
                counts = Counter(item["key"] for item in predictions)
                width, height = original_size
                scale = (width / image.width, height / image.height)
                for box in predictions:
                    box["xyxy"] = [value * scale[index % 2] for index, value in enumerate(box["xyxy"])]
                    if box["polygon"]:
                        box["polygon"] = [[x * scale[0], y * scale[1]] for x, y in box["polygon"]]
                row = {"image": name, "status": "ok",
                       "width": width, "height": height, "frame_width": image.width, "frame_height": image.height,
                       "predictions": predictions, "counts": {key: counts[key] for key in CORE}}
            if json_array and index:
                output.write(",\n")
            output.write(json.dumps(row, ensure_ascii=False) + ("" if json_array else "\n"))
        if json_array:
            output.write("\n]\n")
    dump(args.output.with_suffix(".manifest.json"), {"frames": len(paths), "model": detector.identifier,
                                                       "config": config, "metrics": "not_evaluated"})


def run_audit(args):
    dataset = read_dataset(args.data, args.root)
    result = audit(dataset, full=args.full, segment=args.segment, series=series_rows(args.series))
    if args.output:
        dump(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "previews"}, indent=2, ensure_ascii=False))


def parser():
    cli = argparse.ArgumentParser(description="Локальные команды. Все веса и изображения должны существовать.")
    commands = cli.add_subparsers(dest="command", required=True)
    for name, handler in (("audit", run_audit), ("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.set_defaults(handler=handler)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--root", type=Path)
        command.add_argument("--series", type=Path)
        command.add_argument("--output", type=Path, required=name != "audit")
        if name != "audit":
            command.add_argument("--weights", type=Path, required=True)
            command.add_argument("--config", type=Path, default=ROOT / "config/baseline.json")
            command.add_argument("--device", default="cpu")
        if name == "audit":
            command.add_argument("--segment", action="store_true")
            command.add_argument("--full", action="store_true")
        if name == "train":
            command.add_argument("--smoke", action="store_true")
        if name == "evaluate":
            command.add_argument("--split", choices=("val", "kitchen"), default="val")
            command.add_argument("--frozen", type=Path)
            command.add_argument("--images", type=Path)
            command.add_argument("--label-yaml", type=Path)
            command.add_argument("--select-threshold", action="store_true")
    prediction = commands.add_parser("predict")
    prediction.set_defaults(handler=predict_batch)
    for name in ("weights", "images", "output"):
        prediction.add_argument("--" + name, type=Path, required=True)
    prediction.add_argument("--config", type=Path, default=ROOT / "config/baseline.json")
    prediction.add_argument("--frozen", type=Path)
    prediction.add_argument("--official", action="store_true")
    prediction.add_argument("--device", default="cpu")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        args.handler(args)
    except (ValueError, FileNotFoundError) as error:
        cli.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
