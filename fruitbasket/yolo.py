import os
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from .domain import read_json

ULTRALYTICS_VERSION = "8.3.228"
_config_dir = None


def local_weights(value):
    path = Path(value).expanduser().resolve()
    if path.suffix != ".pt" or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Файл весов .pt отсутствует или пуст: {path}. Укажите локальный файл --weights "
                         "или путь к Kaggle Input.")
    return path


@lru_cache(maxsize=1)
def yolo_runtime():
    global _config_dir
    try:
        version = metadata.version("ultralytics")
    except metadata.PackageNotFoundError as error:
        raise ValueError("Установите зависимости инференса из requirements-inference.txt.") from error
    if version != ULTRALYTICS_VERSION:
        raise ValueError(f"Требуется ultralytics=={ULTRALYTICS_VERSION}, установлено {version}.")
    _config_dir = TemporaryDirectory(prefix="fruit-yolo-settings-")
    os.environ.update(YOLO_CONFIG_DIR=_config_dir.name, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled",
                      COMET_MODE="DISABLED", CLEARML_OFFLINE_MODE="1")
    from ultralytics import YOLO, settings
    from ultralytics import utils
    from ultralytics.data import utils as data_utils
    from ultralytics.nn import tasks
    from ultralytics.utils import checks, downloads

    def disabled(*args, **kwargs):
        raise RuntimeError("Автоматические загрузки Ultralytics отключены. Укажите локальный файл.")

    def existing_weights(file, *args, **kwargs):
        return str(local_weights(file))

    # In this release safe_download may make an initial request in offline mode.
    downloads.safe_download = data_utils.safe_download = disabled
    downloads.download = data_utils.download = disabled
    downloads.get_github_assets = disabled
    downloads.attempt_download_asset = tasks.attempt_download_asset = existing_weights
    data_utils.check_font = checks.check_font = lambda *args, **kwargs: None
    utils.ONLINE = checks.ONLINE = checks.AUTOINSTALL = False
    settings.update({key: False for key in
                     ("sync", "hub", "wandb", "clearml", "comet", "dvc", "mlflow", "neptune", "raytune")
                     if key in settings})
    return YOLO


def load_model(weights):
    path = local_weights(weights)
    return yolo_runtime()(str(path))


def file_sha256(path):
    import hashlib

    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_settings(weights, defaults, frozen_path=None, *, strict=False):
    path = Path(frozen_path) if frozen_path else weights.with_name("frozen.json")
    if not (strict or frozen_path or path.is_file()):
        return defaults, None
    try:
        frozen = read_json(path)
        if frozen["sha256"] != file_sha256(weights):
            raise ValueError("SHA-256 весов и frozen.json различается.")
        cfg = frozen["config"]
        for key in ("conf", "nms_iou"):
            if not 0 < cfg[key] <= 1:
                raise ValueError(f"Некорректный параметр {key}.")
        for key in ("imgsz", "max_det"):
            if type(cfg[key]) is not int or cfg[key] <= 0:
                raise ValueError(f"Некорректный параметр {key}.")
        return {**defaults, **cfg}, None
    except (OSError, ValueError, KeyError, TypeError) as error:
        message = f"{path.name}: {error}"
        if strict:
            raise ValueError(message) from error
        return defaults, f"{message} Используются настройки по умолчанию."
