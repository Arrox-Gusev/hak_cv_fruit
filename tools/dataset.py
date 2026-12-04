import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from fruitbasket.domain import model_classes

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def image_files(root):
    return sorted(path for path in Path(root).rglob("*") if path.is_file()
                  and path.suffix.lower() in IMAGE_EXTENSIONS)


def dataset_yaml(root, variant):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Вход отсутствует: {root}. Подключите gusevatr/fruit-4-class-dataset через Add Input.")
    candidates = []
    for path in sorted([*root.rglob("*.yaml"), *root.rglob("*.yml")]):
        if variant not in path.relative_to(root).parts[:-1] and root.name != variant and path.stem != variant:
            continue
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(content, dict) and {"train", "val", "names"} <= content.keys():
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Для {variant} найдено YAML: {len(candidates)}. Укажите DATA_YAML / --data вручную. "
                         f"Кандидаты: {[str(path) for path in candidates]}")
    return candidates[0]


def locate(raw, roots, boundary):
    if not isinstance(raw, str) or "://" in raw:
        raise ValueError(f"Ожидался локальный путь, получено {raw!r}")
    normalized = raw.replace("\\", "/")
    path = Path(normalized)
    clean = normalized
    while clean.startswith("../"):
        clean = clean[3:]
    for candidate in [*(root / path for root in roots), *(root / clean for root in roots)]:
        candidate = candidate.resolve()
        if candidate.is_relative_to(boundary) and candidate.exists():
            return candidate
    raise ValueError(f"Не найден локальный путь {raw!r} под {boundary}.")


def label_for(image):
    parts = list(image.parts)
    try:
        offset = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as error:
        raise ValueError(f"В пути изображения отсутствует каталог images: {image}") from error
    parts[offset] = "labels"
    return Path(*parts).with_suffix(".txt")


@dataclass
class Dataset:
    config: Path
    root: Path
    classes: list
    splits: dict
    locations: dict


def load_yaml(config):
    config = Path(config).resolve()
    if not config.is_file() or config.suffix not in {".yaml", ".yml"}:
        raise ValueError(f"Нужен локальный YAML датасета: {config}")
    data = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"Укажите names в {config}.")
    return data


def read_dataset(config, root=None, requested=("train", "val", "test")):
    config = Path(config).resolve()
    root = Path(root).resolve() if root else config.parent
    data = load_yaml(config)
    if not {"train", "val"} <= data.keys():
        raise ValueError(f"В {config} требуются train, val и names.")
    classes = model_classes(data["names"])
    roots = [config.parent, root]
    if data.get("path"):
        try:
            roots.insert(0, locate(data["path"], roots, root))
        except ValueError:
            # Exports sometimes retain the original machine's dataset root.
            pass
    splits, locations = {}, {}
    for split in requested:
        if not data.get(split):
            continue
        raw = data[split]
        entries = raw if isinstance(raw, list) else [raw]
        sources = [locate(entry, roots, root) for entry in entries]
        paths = []
        for source in sources:
            if source.is_dir():
                paths.extend(image_files(source))
            elif source.suffix == ".txt":
                paths.extend(locate(line.strip(), [source.parent, *roots], root)
                             for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip())
            else:
                raise ValueError(f"Ожидался каталог изображений или TXT со списком: {source}")
        if not paths or any(path.suffix.lower() not in IMAGE_EXTENSIONS for path in paths):
            raise ValueError(f"Нет корректного списка изображений для {split}.")
        locations[split] = sources
        splits[split] = paths
    return Dataset(config, root, classes, splits, locations)


def targets(path, classes, segment=False):
    annotations = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        index, *rest = line.split()
        index = int(index)
        coords = [float(value) for value in rest]
        if not 0 <= index < len(classes) or not all(0 <= value <= 1 for value in coords):
            raise ValueError("Класс или координаты вне диапазона.")
        if segment:
            if len(coords) < 6 or len(coords) % 2:
                raise ValueError("Маска требует минимум три пары координат.")
            polygon = list(zip(coords[::2], coords[1::2]))
            xs, ys = coords[::2], coords[1::2]
            bounds = [min(xs), min(ys), max(xs), max(ys)]
        else:
            if len(coords) != 4:
                raise ValueError("Рамка требует четыре координаты.")
            x, y, width, height = coords
            bounds = [x - width / 2, y - height / 2, x + width / 2, y + height / 2]
            if min(bounds) < -0.001 or max(bounds) > 1.001:
                raise ValueError("Рамка выходит за границы изображения.")
            polygon = None
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("Рамка или маска имеет нулевую ширину или высоту.")
        annotations.append({**classes[index], "xyxy": bounds, "polygon": polygon})
    return annotations


def series_rows(path):
    if not path:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"image", "series"} <= set(rows.fieldnames or []):
            raise ValueError("В таблице серий укажите image,series и при наличии label_status,source,tags.")
        result = {}
        for row in rows:
            image = row["image"].replace("\\", "/")
            if image in result:
                raise ValueError(f"Повтор пути в таблице серий: {image}")
            result[image] = row
        return result


def image_metadata(image, root, series):
    path = image.relative_to(root).as_posix()
    return series.get(path, {})


def image_signature(path):
    with Image.open(path) as body:
        canonical = ImageOps.exif_transpose(body).convert("RGB")
    shape = str(canonical.size).encode()
    checksum = hashlib.sha256(shape + canonical.tobytes()).hexdigest()
    pixels = canonical.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    visual = 0
    for y in range(8):
        for x in range(8):
            offset = y * 9 + x
            visual = (visual << 1) | (pixels[offset] > pixels[offset + 1])
    return checksum, visual


def audit(dataset, full=False, segment=False, series=None, sample=6):
    series = series or {}
    report = {"dataset_yaml": str(dataset.config), "full": full, "series_metadata": bool(series),
              "splits": {}, "issue_counts": {}, "issue_examples": [], "previews": []}
    issues = Counter()
    seen_paths, seen_hashes, seen_series = {}, {}, {}
    visual_buckets = defaultdict(dict)
    seen_labels = {}

    def issue(kind, image, detail=""):
        issues[kind] += 1
        if len(report["issue_examples"]) < 60:
            report["issue_examples"].append({"type": kind, "image": str(image), "detail": str(detail)})

    for split, paths in dataset.splits.items():
        instances, frames = Counter(), Counter()
        by_class = defaultdict(set)
        unknown_series, empty = 0, 0
        previews = random.Random(42).sample(paths, min(sample, len(paths))) if not full else []
        for image in paths:
            if image in seen_paths:
                issue("duplicate_path", image, seen_paths[image])
            seen_paths[image] = split
            label = label_for(image)
            if label in seen_labels and seen_labels[label] != image:
                issue("shared_label", image, seen_labels[label])
            seen_labels[label] = image
            details = image_metadata(image, dataset.root, series)
            series_id = details.get("series", "").strip()
            if series_id:
                series_id = details.get("source", "") + ":" + series_id
                if series_id in seen_series and seen_series[series_id] != split:
                    issue("series_overlap", image, series_id)
                seen_series[series_id] = split
            else:
                unknown_series += 1
            if full:
                try:
                    checksum, visual = image_signature(image)
                    split_hashes = seen_hashes.setdefault(checksum, {})
                    previous = next((path for other, path in split_hashes.items() if other != split), None)
                    if previous:
                        issue("duplicate_pixels", image, previous)
                    split_hashes.setdefault(split, str(image))
                    # Four shared chunks make distance <= 3 discoverable without cross-comparing all images.
                    chunks = [(slot, (visual >> (slot * 16)) & 0xffff) for slot in range(4)]
                    if previous is None and visual.bit_count() not in (0, 64):
                        near = next((path for chunk in chunks
                                     for (other, other_hash), path in visual_buckets[chunk].items()
                                     if other != split and (visual ^ other_hash).bit_count() <= 3), None)
                        if near:
                            issue("possible_near_duplicate", image, near)
                    for chunk in chunks:
                        visual_buckets[chunk].setdefault((split, visual), str(image))
                except (OSError, Image.DecompressionBombError) as error:
                    issue("invalid_image", image, error)

            if details.get("label_status", "").casefold() in {"partial", "missing", "unverified", "groupof"}:
                issue("untrusted_label", image, details["label_status"])
                continue
            if not label.is_file():
                issue("missing_label", image)
                continue
            try:
                annotations = targets(label, dataset.classes, segment)
            except (OSError, ValueError) as error:
                issue("invalid_label", image, error)
                continue
            if not annotations:
                empty += 1
            keys = {item["key"] for item in annotations}
            instances.update(item["key"] for item in annotations)
            frames.update(keys)
            for key in keys:
                if series_id:
                    by_class[key].add(series_id)
            if image in previews:
                report["previews"].append({"split": split, "image": str(image), "annotations": annotations})
        keys = [item["key"] for item in dataset.classes]
        used_labels = {label_for(image) for image in paths}
        label_roots = {label_for(source / "placeholder.jpg").parent for source in dataset.locations[split] if source.is_dir()}
        for directory in label_roots:
            for orphan in sorted(set(directory.rglob("*.txt")) - used_labels):
                issue("orphan_label", orphan)
        report["splits"][split] = {"images": len(paths), "verified_empty_txt": empty,
                                   "images_without_series": unknown_series,
                                   "by_class": {key: {"images": frames[key], "instances": instances[key],
                                                     "known_series": len(by_class[key])} for key in keys}}
    report["issue_counts"] = dict(issues)
    return report


def paint(image, annotations, *, normalized=False, color="#a8ee57"):
    draw = ImageDraw.Draw(image)
    scale_x, scale_y = image.size if normalized else (1, 1)
    for item in annotations:
        x1, y1, x2, y2 = item["xyxy"]
        box = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
        if item.get("polygon"):
            draw.polygon([(x * scale_x, y * scale_y) for x, y in item["polygon"]], outline=color, width=2)
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0] + 3, box[1] + 3), item["key"], fill=color, stroke_fill="black", stroke_width=2)
    return image


def sanitized_yaml(dataset, destination):
    data = {split: [str(path) for path in sources] for split, sources in dataset.locations.items()}
    for split, paths in dataset.splits.items():
        # Rebuild lists with absolute paths whenever input uses TXT, keeping images in place.
        if any(source.is_file() for source in dataset.locations[split]):
            listing = destination.with_name(f"{split}.txt")
            listing.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
            data[split] = [str(listing)]
    data["names"] = [item["name"] for item in dataset.classes]
    destination.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
