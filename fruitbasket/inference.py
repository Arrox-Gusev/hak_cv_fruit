import os
from contextlib import asynccontextmanager
from pathlib import Path
from pickle import UnpicklingError
from uuid import UUID

from fastapi import Body, FastAPI, HTTPException
from PIL import UnidentifiedImageError

from .domain import CORE, MAX_IMAGE_BYTES, ROOT, model_classes, read_json
from .predict import Detector, FixtureDetector, predict_frame
from .yolo import file_sha256, local_weights

MODEL_LOAD_ERRORS = (ValueError, RuntimeError, OSError, ImportError, KeyError,
                     UnpicklingError, EOFError, AttributeError, TypeError)


def load_profiles():
    if os.getenv("INFERENCE_TEST_MODE") == "1":
        return {"core": (FixtureDetector(), None)}, True, None
    params = read_json(os.getenv("INFERENCE_CONFIG", ROOT / "config/baseline.json"))
    admission = read_json(os.getenv("ADMISSION_CONFIG", ROOT / "config/admission.json"))
    device = os.getenv("INFERENCE_DEVICE", "cpu")
    paths = {
        "core": (os.getenv("CORE_WEIGHTS", "weights/best.pt"), os.getenv("CORE_SEG_WEIGHTS")),
        "extended": (os.getenv("EXTENDED_WEIGHTS"), os.getenv("EXTENDED_SEG_WEIGHTS")),
    }
    profiles = {}
    errors = {}
    frozen_path = os.getenv("INFERENCE_FROZEN")
    for profile, (detector_path, segmenter_path) in paths.items():
        if not detector_path:
            continue
        try:
            weights = local_weights(detector_path)
            profile_params = params
            if profile == "core" and frozen_path:
                frozen = read_json(frozen_path)
                if frozen["sha256"] != file_sha256(weights):
                    raise ValueError("SHA-256 основного детектора не совпадает с INFERENCE_FROZEN.")
                profile_params = frozen["config"]
            detector = Detector(weights, profile_params, admission.get(profile, []), device)
            if profile == "core" and ({item["key"] for item in detector.classes} != set(CORE)):
                raise ValueError("В основном детекторе должны быть ровно apple, banana, pear и orange.")
        except MODEL_LOAD_ERRORS as error:
            errors[profile] = str(error)
            continue
        segmenter = None
        if segmenter_path:
            try:
                segmenter = Detector(local_weights(segmenter_path), profile_params,
                                     admission.get(profile, []), device, task="segment")
            except MODEL_LOAD_ERRORS as error:
                errors[f"{profile}_segment"] = str(error)
        profiles[profile] = (detector, segmenter)
    extended_yaml = os.getenv("EXTENDED_DATASET_YAML")
    declared = []
    if extended_yaml:
        import yaml
        try:
            names = yaml.safe_load(Path(extended_yaml).read_text(encoding="utf-8"))["names"]
            declared = model_classes(names, admission.get("extended", []))
            if "extended" in profiles and [item["key"] for item in declared] != [
                    item["key"] for item in profiles["extended"][0].classes]:
                errors["extended"] = "Порядок классов в YAML и весах расширенного детектора различается."
                del profiles["extended"]
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            errors["extended_yaml"] = str(error)
    return profiles, False, {"errors": errors, "extended_registry": declared}


@asynccontextmanager
async def lifespan(application):
    application.state.profiles, application.state.test_mode, application.state.report = load_profiles()
    yield


api = FastAPI(title="Fruit Basket Inference", lifespan=lifespan)


@api.get("/live")
def live():
    return {"alive": True}


@api.get("/models")
def models():
    return {"test_mode": api.state.test_mode, "profiles": {
        name: {"classes": detector.classes, "model": detector.identifier, "has_masks": segmenter is not None}
        for name, (detector, segmenter) in api.state.profiles.items()},
        **(api.state.report or {"errors": {}, "extended_registry": []})}


@api.get("/ready")
def ready():
    if "core" not in api.state.profiles:
        raise HTTPException(503, detail=models())
    return models()


@api.post("/v1/predict")
def predict(frame_id: UUID, profile: str = "core", image: bytes = Body(media_type="image/jpeg")):
    pair = api.state.profiles.get(profile)
    if pair is None:
        raise HTTPException(503, detail=f"Модель {profile} недоступна. Проверьте локальные веса.")
    if not 0 < len(image) <= MAX_IMAGE_BYTES:
        raise HTTPException(400, detail="Некорректный размер кадра.")
    try:
        return predict_frame(image, str(frame_id), *pair)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(400, detail="Инференс получил некорректный JPEG.") from error
