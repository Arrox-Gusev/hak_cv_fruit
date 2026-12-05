import io
import logging
from collections import deque
from threading import Lock

from PIL import Image

from .domain import digest, model_classes
from .yolo import ULTRALYTICS_VERSION, file_sha256, load_model, local_weights, yolo_runtime

logger = logging.getLogger(__name__)


class Detector:
    def __init__(self, weights, config, admitted=(), device="cpu", task="detect", allowed=None):
        weights = local_weights(weights)
        self.model = load_model(weights)
        tasks = (task,) if isinstance(task, str) else task
        if self.model.task not in tasks:
            raise ValueError(f"{weights.name}: ожидалась модель {task}, получена {self.model.task}.")
        classes = model_classes(self.model.names, admitted)
        self.classes = [item for item in classes if allowed is None or item["key"] in allowed]
        self.by_index = {item["index"]: item for item in self.classes}
        self.class_indices = list(self.by_index) if allowed is not None else None
        self.identifier = {"file": weights.name, "sha256": file_sha256(weights), "task": self.model.task,
                           "checkpoint_version": (self.model.ckpt or {}).get("version"),
                           "ultralytics": ULTRALYTICS_VERSION, "device": device,
                           "settings": {key: config[key] for key in ("imgsz", "conf", "nms_iou", "max_det")}}
        self.config = config
        self.device = device
        self.lock = Lock()

    def predict(self, image, conf=None):
        with self.lock:
            result = self.model.predict(source=image, imgsz=self.config["imgsz"],
                                        conf=self.config["conf"] if conf is None else conf,
                                        iou=self.config["nms_iou"], max_det=self.config["max_det"],
                                        classes=self.class_indices, device=self.device, verbose=False, save=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            indices = result.boxes.cls.int().cpu().tolist()
            shapes = result.masks.xy if result.masks is not None else [None] * len(boxes)
            return [{**self.by_index[index], "confidence": score, "xyxy": coords,
                     "polygon": shape.tolist() if shape is not None and len(shape) >= 3 else None}
                    for coords, score, index, shape in zip(boxes, scores, indices, shapes, strict=True)
                    if index in self.by_index]


class FixtureDetector:
    """Opt-in detector for light tests. JPEGs with red, green and blue corners vary apple count."""
    classes = model_classes(["pear", "orange", "apple", "banana"],
                            ["apple", "banana", "pear", "orange"])
    identifier = {"file": "fixture", "sha256": None, "task": "detect"}

    def predict(self, image, conf=None):
        red, green, blue = image.getpixel((0, 0))
        apples = 1 if red > max(green, blue) else 3 if blue > green else 2
        width, height = image.size
        return [{**self.classes[index], "confidence": .95, "polygon": None,
                 "xyxy": [width * (0.06 + column * .23), height * .2,
                          width * (.22 + column * .23), height * .75]}
                for column, index in enumerate([2] * apples + [3])]


def box_iou(left, right):
    ax1, ay1, ax2, ay2 = left
    bx1, by1, bx2, by2 = right
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
    return overlap / union if union > 0 else 0.0


class CombinedDetector:
    """Use the calibrated basket detector for its four classes in both modes."""

    def __init__(self, core, extra):
        self.core = core
        self.extra = extra
        self.classes = core.classes + extra.classes
        extra_settings = extra.identifier["settings"]
        self.extra_conf = extra_settings.get("photo_conf", extra_settings["conf"])
        self.identifier = {**extra.identifier, "settings": core.identifier["settings"],
                           "base_model": core.identifier,
                           "additional_settings": {**extra_settings, "conf": self.extra_conf}}

    def predict(self, image, conf=None):
        core_boxes = self.core.predict(image, conf=conf)
        extra_boxes = self.extra.predict(image, conf=self.extra_conf)
        return core_boxes + [
            item for item in extra_boxes
            if all(box_iou(item["xyxy"], core["xyxy"]) < .6 for core in core_boxes)
        ]


class PromptSegmenter:
    """Run instance segmentation using one box prompt per detected fruit."""

    def __init__(self, weights, device):
        path = local_weights(weights)
        yolo_runtime()
        from ultralytics import SAM

        self.model = SAM(str(path))
        self.device = device
        self.lock = Lock()
        self.identifier = {"file": path.name, "sha256": file_sha256(path), "task": "segment",
                           "ultralytics": ULTRALYTICS_VERSION, "device": device}

    def contours(self, image, boxes):
        if not boxes:
            return []
        with self.lock:
            result = self.model.predict(source=image, bboxes=[item["xyxy"] for item in boxes],
                                        conf=0, device=self.device, verbose=False, save=False)[0]
            if result.masks is None:
                return []
            indices = result.boxes.cls.int().tolist()
            return [{**boxes[index], "polygon": shape.tolist()}
                    for index, shape in zip(indices, result.masks.xy, strict=True)
                    if len(shape) >= 3]


def match_contours(boxes, masks):
    candidates = [[] for _ in boxes]
    for box_index, box in enumerate(boxes):
        for mask_index, mask in enumerate(masks):
            if mask["key"] != box["key"] or not mask["polygon"]:
                continue
            overlap = box_iou(box["xyxy"], mask["xyxy"])
            if overlap >= .5:
                candidates[box_index].append((overlap, mask_index))
        candidates[box_index].sort(reverse=True)

    owners, assignments = {}, {}
    for start in range(len(boxes)):
        # Follow existing assignments to find a free mask if the best match is taken.
        queue, reached_by, free_mask = deque([start]), {}, None
        while queue and free_mask is None:
            box_index = queue.popleft()
            for _, mask_index in candidates[box_index]:
                if mask_index in reached_by:
                    continue
                reached_by[mask_index] = box_index
                if mask_index not in owners:
                    free_mask = mask_index
                    break
                queue.append(owners[mask_index])
        while free_mask is not None:
            box_index = reached_by[free_mask]
            owners[free_mask] = box_index
            previous_mask = assignments.get(box_index)
            assignments[box_index] = free_mask
            free_mask = previous_mask
    return [mask for index, mask in enumerate(masks) if index in owners]


def predict_frame(image_bytes, frame_id, detector, segmenter=None, *, masks=True, confidence=None):
    with Image.open(io.BytesIO(image_bytes), formats=("JPEG",)) as source:
        image = source.convert("RGB")
    boxes = detector.predict(image, conf=confidence)
    contours = [item for item in boxes if masks and item["polygon"]]
    mask_model = detector if masks and detector.identifier["task"] == "segment" else None
    mask_error = None
    if masks and segmenter:
        try:
            contours = (segmenter.contours(image, boxes) if isinstance(segmenter, PromptSegmenter)
                        else match_contours(boxes, segmenter.predict(image)))
            mask_model = segmenter
        except (RuntimeError, ValueError, OSError) as error:
            logger.warning("Ошибка сегментации: %s", error)
            mask_error = "Контуры отдельной модели недоступны для этого кадра."
    model = detector.identifier
    if confidence is not None and "settings" in model:
        model = {**model, "settings": {**model["settings"], "conf": confidence}}
    return {"frame_id": frame_id, "sha256": digest(image_bytes), "width": image.width,
            "height": image.height, "classes": detector.classes, "model": model,
            "detections": boxes, "contours": contours,
            "mask_model": mask_model.identifier if mask_model else None, "mask_error": mask_error}
