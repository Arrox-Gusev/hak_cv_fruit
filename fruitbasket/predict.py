import io
from threading import Lock

from PIL import Image

from .domain import digest, model_classes
from .yolo import ULTRALYTICS_VERSION, file_sha256, load_model, local_weights


class Detector:
    def __init__(self, weights, config, admitted=(), device="cpu", task="detect"):
        weights = local_weights(weights)
        self.model = load_model(weights)
        if self.model.task != task:
            raise ValueError(f"{weights.name}: ожидалась модель {task}, получена {self.model.task}.")
        self.classes = model_classes(self.model.names, admitted)
        self.identifier = {"file": weights.name, "sha256": file_sha256(weights), "task": task,
                           "ultralytics": ULTRALYTICS_VERSION,
                           "settings": {key: config[key] for key in ("imgsz", "conf", "nms_iou", "max_det")}}
        self.config = config
        self.device = device
        self.lock = Lock()

    def predict(self, image, conf=None):
        with self.lock:
            result = self.model.predict(source=image, imgsz=self.config["imgsz"],
                                        conf=self.config["conf"] if conf is None else conf,
                                        iou=self.config["nms_iou"], max_det=self.config["max_det"],
                                        device=self.device, verbose=False, save=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            indices = result.boxes.cls.int().cpu().tolist()
            shapes = result.masks.xy if result.masks is not None else [None] * len(boxes)
            return [{**self.classes[index], "confidence": score, "xyxy": coords,
                     "polygon": shape.tolist() if shape is not None and len(shape) >= 3 else None}
                    for coords, score, index, shape in zip(boxes, scores, indices, shapes, strict=True)]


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


def predict_frame(image_bytes, frame_id, detector, segmenter=None):
    with Image.open(io.BytesIO(image_bytes), formats=("JPEG",)) as source:
        image = source.convert("RGB")
    boxes = detector.predict(image)
    contours = segmenter.predict(image) if segmenter else []
    return {"frame_id": frame_id, "sha256": digest(image_bytes), "width": image.width,
            "height": image.height, "classes": detector.classes, "model": detector.identifier,
            "detections": boxes, "contours": [item for item in contours if item["polygon"]],
            "mask_model": segmenter.identifier if segmenter else None}
