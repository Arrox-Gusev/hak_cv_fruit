import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from pickle import UnpicklingError
from uuid import UUID

from fastapi import Body, FastAPI, HTTPException
from PIL import UnidentifiedImageError

from .domain import CORE, FRUIT_CAPTIONS, MAX_IMAGE_BYTES, ROOT, model_classes, read_json
from .predict import CombinedDetector, Detector, FixtureDetector, PromptSegmenter, predict_frame
from .yolo import file_sha256, local_weights, model_settings

MODEL_LOAD_ERRORS = (ValueError, RuntimeError, OSError, ImportError, KeyError,
                     UnpicklingError, EOFError, AttributeError, TypeError)
logger = logging.getLogger("uvicorn.error")


def load_profiles():
    if os.getenv("INFERENCE_TEST_MODE") == "1":
        return {"core": (FixtureDetector(), None)}, True, None
    params = read_json(os.getenv("INFERENCE_CONFIG", ROOT / "config/baseline.json"))
    admission = read_json(os.getenv("ADMISSION_CONFIG", ROOT / "config/admission.json"))
    device = os.getenv("INFERENCE_DEVICE", "cpu")
    serving = read_json(ROOT / "config/serving.json")
    strict = os.getenv("INFERENCE_STRICT") == "1"
    paths = {
        "core": (os.getenv("CORE_WEIGHTS", "weights/best.pt"), os.getenv("CORE_SEG_WEIGHTS")),
        "extended": (os.getenv("EXTENDED_WEIGHTS", "weights/extended.pt"), os.getenv("EXTENDED_SEG_WEIGHTS")),
    }
    profiles = {}
    errors = {}
    warnings = {}
    prompt_segmenter = None
    prompt_path = os.getenv("PROMPT_SEG_WEIGHTS", "weights/mobile_sam.pt")
    if prompt_path:
        try:
            prompt_segmenter = PromptSegmenter(prompt_path, device)
        except MODEL_LOAD_ERRORS as error:
            errors["prompt_segment"] = str(error)
    for profile, (detector_path, segmenter_path) in paths.items():
        if not detector_path:
            errors[profile] = "Веса режима не подключены."
            continue
        try:
            weights = local_weights(detector_path)
            profile_params = params
            allowed = CORE if profile == "core" else None
            tuning = serving.get(file_sha256(weights), {})
            if profile == "extended" and tuning.get("fruit_only"):
                allowed = set(FRUIT_CAPTIONS) if "core" in profiles else {*CORE, *FRUIT_CAPTIONS}
            if profile == "core":
                profile_params, warning = model_settings(
                    weights, params, os.getenv("INFERENCE_FROZEN"), strict=strict,
                )
                if warning:
                    warnings[profile] = warning
                    logger.warning("%s", warning)
            detector = Detector(weights, profile_params, admission.get(profile, []), device,
                                task=("detect", "segment"), allowed=allowed)
            if not strict:
                detector.identifier["settings"].update(
                    {key: tuning[key] for key in ("photo_conf", "camera_conf") if key in tuning}
                )
            if profile == "core" and ({item["key"] for item in detector.classes} != set(CORE)):
                missing = sorted(set(CORE) - {item["key"] for item in detector.classes})
                raise ValueError("В основной модели отсутствуют классы: " + ", ".join(missing) + ".")
        except MODEL_LOAD_ERRORS as error:
            errors[profile] = str(error)
            logger.warning("%s: %s", profile, error)
            continue
        segmenter = prompt_segmenter if detector.identifier["task"] == "detect" else None
        if segmenter_path:
            try:
                mask_classes = {*CORE, *allowed} if profile == "extended" and allowed is not None else allowed
                segmenter = Detector(local_weights(segmenter_path), profile_params,
                                     admission.get(profile, []), device, task="segment", allowed=mask_classes)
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
                item["key"] for item in model_classes(profiles["extended"][0].model.names)
            ]:
                errors["extended"] = "Порядок классов в YAML и весах расширенного детектора различается."
                del profiles["extended"]
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            errors["extended_yaml"] = str(error)
    if "core" in profiles and "extended" in profiles:
        additional, segmenter = profiles["extended"]
        if serving.get(additional.identifier["sha256"], {}).get("fruit_only"):
            profiles["extended"] = (CombinedDetector(profiles["core"][0], additional), segmenter)
    return profiles, False, {"errors": errors, "warnings": warnings, "extended_registry": declared}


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
        name: {"classes": detector.classes, "model": detector.identifier,
               "has_masks": segmenter is not None or detector.identifier["task"] == "segment"}
        for name, (detector, segmenter) in api.state.profiles.items()},
        **(api.state.report or {"errors": {}, "extended_registry": []})}


@api.get("/ready")
def ready():
    if "core" not in api.state.profiles:
        raise HTTPException(503, detail=models())
    return models()


@api.post("/v1/predict")
def predict(frame_id: UUID, profile: str = "core", live: bool = False, masks: bool = True,
            image: bytes = Body(media_type="image/jpeg")):
    pair = api.state.profiles.get(profile)
    if pair is None:
        errors = (api.state.report or {}).get("errors", {})
        raise HTTPException(503, detail=errors.get(profile, f"Модель {profile} недоступна. Проверьте локальные веса."))
    if not 0 < len(image) <= MAX_IMAGE_BYTES:
        raise HTTPException(400, detail="Некорректный размер кадра.")
    try:
        confidence = pair[0].identifier.get("settings", {}).get("camera_conf" if live else "photo_conf")
        return predict_frame(image, str(frame_id), *pair, masks=masks, confidence=confidence)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(400, detail="Инференс получил некорректный JPEG.") from error
