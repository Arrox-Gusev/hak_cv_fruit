import argparse
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "fruit_yolo_kaggle.ipynb"
BUNDLE = ("fruitbasket/__init__.py", "fruitbasket/domain.py", "fruitbasket/yolo.py", "fruitbasket/predict.py",
          "tools/__init__.py", "tools/dataset.py", "tools/metrics.py", "tools/ml.py", "config/baseline.json")


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    bundle = {name: (ROOT / name).read_text(encoding="utf-8") for name in BUNDLE}
    bootstrap = (
        "import sys\nfrom pathlib import Path\nfrom tempfile import mkdtemp\n\n"
        "PROJECT = Path(mkdtemp(prefix='fruit-project-'))\n"
        "SOURCES = {\n" + "".join(f"    {name!r}: {body!r},\n" for name, body in bundle.items())
        + "}\nfor filename, contents in SOURCES.items():\n"
        "    destination = PROJECT / filename\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "    destination.write_text(contents, encoding='utf-8')\nsys.path.insert(0, str(PROJECT))\n"
    )
    return {"nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": [
                cell("markdown", """
                # Фруктовая корзина · Kaggle

                В **Add Input** подключите Dataset **gusevatr/fruit-4-class-dataset**. Для обучения отдельно
                подключите локальный файл **yolo11n.pt** как Kaggle Model или Dataset Input и укажите его путь.
                Базовый профиль читает **detect**. Имена классов берутся из YAML по фактическим индексам.
                При первом открытии выполняются только проверка структуры, покрытие TXT и просмотр примеров.

                Для этапов с моделью необходим **ultralytics==8.3.228**. Если пакет отсутствует,
                подготовьте окружение самостоятельно или подключите локальный wheelhouse и явно установите пакеты
                из него с `python -m pip install --no-index --find-links /kaggle/input/... ultralytics==8.3.228`.
                Ноутбук самостоятельно пакеты, картинки и веса не загружает.
                """),
                cell("code", """
                from pathlib import Path

                INPUT = Path('/kaggle/input')
                WORK = Path('/kaggle/working')
                DATASET_ROOT = None             # Path из INPUT, если обнаружение неоднозначно
                DATA_YAML = None                # Path до фактического detect YAML, если нужно
                START_WEIGHTS = None            # Path('/kaggle/input/.../yolo11n.pt')
                SERIES_CSV = None               # Path до проверенной таблицы image,series,source,label_status,tags
                EVAL_WEIGHTS = None             # по умолчанию WORK/baseline/best.pt
                KITCHEN_IMAGES = None           # Path до Kitchen/images, если YAML test отсутствует
                KITCHEN_LABEL_YAML = None       # отдельный YAML с names, если индексы Kitchen отличаются
                FROZEN = None                   # по умолчанию WORK/validation/frozen.json
                ORGANIZER_IMAGES = None         # отдельный Input без использования эталона
                DEVICE = '0'
                RUN_FULL_AUDIT = False
                RUN_SEGMENT_PREVIEW = False     # segment или segment_extended
                SEGMENT_VARIANT = 'segment'
                SEGMENT_YAML = None
                RUN_SMOKE = False
                RUN_TRAIN = False
                RUN_VAL = False
                RUN_KITCHEN = False
                RUN_ORGANIZER = False
                EXPERIMENT = None               # 'resolution', 'nms' или 'larger'
                EXPERIMENT_WEIGHTS = None       # обученный best.pt для повторной оценки; для 'larger' стартовый yolo11s.pt
                """),
                cell("markdown", """
                ### Код проекта

                Снимок модулей из репозитория встраивается генератором. Распаковка пишет только код во временную папку.
                """),
                cell("code", bootstrap),
                cell("markdown", """
                ### Предпросмотр

                Сводка покрытия читает разметку каждого сплита. Для визуальной сверки открываются только несколько
                изображений. Отдельно проверьте предупреждения об отсутствующей и неполной разметке.
                """),
                cell("code", """
                import json
                from IPython.display import display
                from PIL import Image, ImageOps
                from tools.dataset import audit, dataset_yaml, paint, read_dataset, series_rows

                def input_path(value):
                    path = Path(value).resolve()
                    if not path.is_relative_to(INPUT.resolve()) or not path.exists():
                        raise ValueError(f'Подключите вход через Add Input и укажите существующий путь: {path}')
                    return path

                def find_dataset():
                    candidates = sorted(path for path in INPUT.rglob('fruit-4-class-dataset') if path.is_dir())
                    if len(candidates) != 1:
                        raise ValueError('Подключите gusevatr/fruit-4-class-dataset и при необходимости задайте DATASET_ROOT.')
                    return candidates[0]

                ROOT_INPUT = input_path(DATASET_ROOT) if DATASET_ROOT else find_dataset()
                YAML = input_path(DATA_YAML) if DATA_YAML else dataset_yaml(ROOT_INPUT, 'detect')
                DATASET = read_dataset(YAML, ROOT_INPUT)
                print('Вход:', ROOT_INPUT, '\\nМетаданные:', list(ROOT_INPUT.rglob('metadata'))[:8])
                if not START_WEIGHTS or not Path(START_WEIGHTS).is_file():
                    print('Для обучения подключите yolo11n.pt через Add Input и задайте START_WEIGHTS.')
                coverage = audit(DATASET, series=series_rows(SERIES_CSV), sample=2)
                print(json.dumps({k: v for k, v in coverage.items() if k != 'previews'}, ensure_ascii=False, indent=2))
                for example in coverage['previews']:
                    with Image.open(example['image']) as original:
                        image = ImageOps.exif_transpose(original).convert('RGB')
                    image.thumbnail((560, 560))
                    print(example['split'], Path(example['image']).name)
                    display(paint(image, example['annotations'], normalized=True))
                """),
                cell("markdown", """
                ### Маски и геометрическая аугментация

                Дополнительный предпросмотр включает синхронное отражение кадра и полигонов.
                Проверьте границы и разделение соседних экземпляров. Настройки обучения детектора от этого не меняются.
                """),
                cell("code", """
                if RUN_SEGMENT_PREVIEW:
                    segment_path = input_path(SEGMENT_YAML) if SEGMENT_YAML else dataset_yaml(ROOT_INPUT, SEGMENT_VARIANT)
                    segment_data = read_dataset(segment_path, ROOT_INPUT)
                    result = audit(segment_data, segment=True, series=series_rows(SERIES_CSV), sample=2)
                    for example in result['previews']:
                        if not example['annotations']:
                            continue
                        with Image.open(example['image']) as original:
                            image = ImageOps.exif_transpose(original).convert('RGB')
                        image.thumbnail((480, 480))
                        mirrored = []
                        for item in example['annotations']:
                            x1, y1, x2, y2 = item['xyxy']
                            mirrored.append({**item, 'xyxy': [1 - x2, y1, 1 - x1, y2],
                                             'polygon': [(1 - x, y) for x, y in item['polygon']]})
                        print(example['split'], Path(example['image']).name)
                        display(paint(image.copy(), example['annotations'], normalized=True))
                        display(paint(ImageOps.mirror(image), mirrored, normalized=True))
                """),
                cell("markdown", """
                ### Сначала аудит, затем smoke и одна базовая модель

                Посмотрите `metadata/` фактического выпуска. Если метаданные серий требуют преобразования,
                подготовьте CSV с путём изображения относительно входа и идентификатором серии.
                `RUN_FULL_AUDIT` включает чтение изображений и проверку дубликатов.
                Для этапов с GPU включите GPU в настройках Kaggle. Smoke использует один epoch и отдельную папку.
                """),
                cell("code", """
                import subprocess
                import sys
                from fruitbasket.yolo import local_weights

                def run(*args):
                    subprocess.run([sys.executable, '-m', 'tools.ml', *map(str, args)],
                                   cwd=PROJECT, check=True)

                common = ['--data', YAML, '--root', ROOT_INPUT]
                if SERIES_CSV:
                    common += ['--series', input_path(SERIES_CSV)]

                def starter(path):
                    if not path:
                        raise ValueError('Подключите стартовый .pt через Add Input и задайте путь в конфигурации.')
                    return local_weights(input_path(path))

                if RUN_FULL_AUDIT:
                    run('audit', *common, '--full', '--output', WORK / 'audit.json')
                if RUN_SMOKE:
                    run('train', *common, '--weights', starter(START_WEIGHTS), '--smoke',
                        '--device', DEVICE, '--output', WORK / 'smoke')
                if RUN_TRAIN:
                    run('train', *common, '--weights', starter(START_WEIGHTS),
                        '--device', DEVICE, '--output', WORK / 'baseline')
                """),
                cell("markdown", """
                ### Оценка и фиксация конфигурации

                Validation выбирает порог уверенности по доле кадров с точным счётом, MAE и Macro F1.
                Kitchen оценивается отдельно, по яблокам и апельсинам с доступной разметкой.
                Организаторский набор обрабатывается только после фиксации хеша и настроек и только через predict.
                """),
                cell("code", """
                checkpoint = EVAL_WEIGHTS or WORK / 'baseline/best.pt'
                frozen = FROZEN or WORK / 'validation/frozen.json'
                if RUN_VAL:
                    run('evaluate', *common, '--weights', checkpoint, '--device', DEVICE,
                        '--select-threshold', '--output', WORK / 'validation')
                if RUN_KITCHEN:
                    images = ['--images', input_path(KITCHEN_IMAGES)] if KITCHEN_IMAGES else []
                    if KITCHEN_LABEL_YAML:
                        images += ['--label-yaml', input_path(KITCHEN_LABEL_YAML)]
                    run('evaluate', *common, *images, '--weights', checkpoint, '--device', DEVICE,
                        '--split', 'kitchen', '--frozen', frozen, '--output', WORK / 'kitchen')
                if RUN_ORGANIZER:
                    if not ORGANIZER_IMAGES:
                        raise ValueError('Подключите организаторский набор и задайте ORGANIZER_IMAGES.')
                    run('predict', '--official', '--weights', checkpoint, '--device', DEVICE, '--frozen', frozen,
                        '--images', input_path(ORGANIZER_IMAGES), '--output', WORK / 'organizer/predictions.jsonl')
                """),
                cell("markdown", """
                ### Эксперименты после оценки базовой модели

                Выберите один эксперимент вручную. `resolution` тестирует 800 px, `nms` тестирует IoU NMS 0,75
                для YOLO11n. `larger` обучает YOLO11s из отдельного Input и оценивает его.
                Сравните точный счёт, MAE, ошибки по срезам и задержку на тех же кадрах и устройстве.
                Для переноса используйте `best.pt` и соответствующую `inference-config.json` из одного прогона.
                """),
                cell("code", """
                if EXPERIMENT:
                    if EXPERIMENT not in {'resolution', 'nms', 'larger'}:
                        raise ValueError('Выберите resolution, nms или larger.')
                    reference = json.loads(Path(frozen).read_text(encoding='utf-8'))['config']
                    output = WORK / 'experiments' / EXPERIMENT
                    if EXPERIMENT == 'resolution':
                        reference['imgsz'] = 800
                    elif EXPERIMENT == 'nms':
                        reference['nms_iou'] = 0.75
                    else:
                        reference['model_family'] = 'YOLO11s'
                    config_path = PROJECT / 'experiment.json'
                    config_path.write_text(json.dumps(reference), encoding='utf-8')
                    experiment_checkpoint = EXPERIMENT_WEIGHTS or checkpoint
                    if EXPERIMENT == 'larger':
                        run('train', *common, '--weights', starter(EXPERIMENT_WEIGHTS),
                            '--config', config_path, '--device', DEVICE, '--output', output / 'train')
                        experiment_checkpoint = output / 'train/best.pt'
                    run('evaluate', *common, '--config', config_path, '--weights', experiment_checkpoint,
                        '--device', DEVICE, '--select-threshold', '--output', output / 'validation')
                """),
            ]}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = json.dumps(notebook(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != result:
            cli.exit(1, "Обновите ноутбук: python -m tools.make_notebook\n")
    else:
        OUTPUT.write_text(result, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
