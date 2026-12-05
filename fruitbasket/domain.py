import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 32_000_000
MAX_FRAME_SIDE = 1920
CORE = {"apple": (1, "Яблоки"), "banana": (2, "Бананы"),
        "pear": (3, "Груши"), "orange": (4, "Апельсины")}
ALIASES = {"apples": "apple", "bananas": "banana", "pears": "pear", "oranges": "orange"}
FRUIT_CAPTIONS = {
    "cherry": "Вишня", "coconut": "Кокос", "grape": "Виноград", "green orange": "Зелёный апельсин",
    "kiwi": "Киви", "mango": "Манго", "melon": "Дыня", "peach": "Персик", "pineapple": "Ананас",
    "pomegranate": "Гранат", "strawberry": "Клубника", "watermelon": "Арбуз", "lemon": "Лимон",
    "avocado": "Авокадо", "grapefruit": "Грейпфрут", "lychee": "Личи", "papaya": "Папайя",
    "dragon fruit": "Питахайя", "date": "Финики", "fig": "Инжир", "guava": "Гуава",
    "persimmon": "Хурма", "carambola": "Карамбола",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def model_classes(names, admitted=()):
    if isinstance(names, dict):
        indexed = {int(index): name for index, name in names.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Индексы модели должны идти от 0 без пропусков.")
        names = [indexed[index] for index in range(len(indexed))]
    classes = []
    seen = set()
    for index, name in enumerate(names):
        key = re.sub(r"[\s_-]+", " ", str(name).strip().casefold())
        key = ALIASES.get(key, key)
        if not key or key in seen:
            raise ValueError(f"Пустое или повторяющееся имя класса: {name!r}")
        seen.add(key)
        class_id, caption = CORE.get(key, (None, FRUIT_CAPTIONS.get(key, str(name))))
        classes.append({"index": index, "id": class_id, "key": key, "name": str(name),
                        "caption": caption, "status": "admitted" if key in admitted else "experimental"})
    return classes


def summarize(boxes, classes):
    counts = {item["key"]: 0 for item in classes}
    for box in boxes:
        counts[box["key"]] += 1
    return counts


def normalized_jpeg(oriented):
    if oriented.width * oriented.height > MAX_IMAGE_PIXELS:
        raise ValueError("Изображение должно содержать не более 32 мегапикселей.")
    image = oriented.convert("RGB")
    image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=92)
    return output.getvalue(), image.size


def normalize_photo(data):
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError("Выберите JPEG или PNG размером до 12 МБ.")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Изображение должно содержать не более 32 мегапикселей.")
            return normalized_jpeg(ImageOps.exif_transpose(source))
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("Не удалось прочитать изображение JPEG или PNG.") from error
