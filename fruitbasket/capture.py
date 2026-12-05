from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from threading import RLock
from time import monotonic
from uuid import uuid4

from .basket import BasketCheck, difference
from .domain import CORE, digest, normalize_photo, summarize
from .predict import match_contours


class CaptureError(ValueError):
    pass


@dataclass
class Frame:
    id: str
    image: bytes
    captured_at: datetime
    source: str
    profile: str
    result: dict
    counts: dict
    target: dict | None

    def record(self, key, source=None):
        data = self.result
        return {"id": self.id, "captured_at": self.captured_at, "image": self.image,
                "frame_sha256": data["sha256"], "width": data["width"], "height": data["height"],
                "source": source or self.source, "profile": self.profile,
                "model": {**data["model"], "mask_model": data["mask_model"]},
                "detections": data["detections"], "contours": data["contours"], "counts": self.counts,
                "target": self.target, "idempotency_key": key}

    def preview(self):
        return {**self.result, "captured_at": self.captured_at, "counts": self.counts,
                "source": self.source, "target": self.target, "profile": self.profile}


@dataclass
class Attempt:
    profile: str
    check: BasketCheck
    touched: float
    busy: bool = False
    candidate: Frame | None = None


class Captures:
    def __init__(self, predict, clock=monotonic):
        self.predict = predict
        self.clock = clock
        self.lock = RLock()
        self.frames = OrderedDict()
        self.attempts = OrderedDict()

    def start(self, profile, target, frames, seconds):
        if set(target) != set(CORE) or any(type(value) is not int or not 0 <= value <= 999
                                          for value in target.values()):
            raise CaptureError("Укажите от 0 до 999 плодов каждого из четырёх видов.")
        if not 2 <= frames <= 20 or not 0.3 <= seconds <= 10:
            raise CaptureError("Укажите от 2 до 20 кадров и от 0,3 до 10 секунд.")
        key = str(uuid4())
        with self.lock:
            now = self.clock()
            self.attempts = OrderedDict((key, attempt) for key, attempt in self.attempts.items()
                                        if now - attempt.touched < 1200)
            self.attempts[key] = Attempt(profile, BasketCheck(target.copy(), frames, seconds), now)
            if len(self.attempts) > 16:
                self.attempts.popitem(last=False)
        return key

    def stop(self, key):
        with self.lock:
            self.attempts.pop(key, None)

    def process(self, data, profile, attempt_key=None, sequence=0, *, masks=True):
        image, size = normalize_photo(data)
        frame_id = str(uuid4())
        captured_at = datetime.now(timezone.utc)
        attempt = None
        if attempt_key:
            with self.lock:
                attempt = self.attempts.get(attempt_key)
                if (attempt is None or attempt.profile != profile or attempt.busy
                        or sequence <= attempt.check.sequence):
                    raise CaptureError("Проверка уже завершилась или кадр устарел.")
                attempt.busy = True
                attempt.touched = self.clock()
                self.attempts.move_to_end(attempt_key)
        try:
            result = self.predict(image, frame_id, profile, live=attempt is not None, masks=masks)
            if (result["frame_id"] != frame_id or result["sha256"] != digest(image)
                    or size != (result["width"], result["height"])):
                raise CaptureError("Результат инференса относится к другому кадру.")
            counts = summarize(result["detections"], result["classes"])
            target = attempt.check.target if attempt else None
            frame = Frame(frame_id, image, captured_at, "camera" if attempt else "photo",
                          profile, result, counts, target)
            with self.lock:
                if attempt_key and self.attempts.get(attempt_key) is not attempt:
                    raise CaptureError("Камера или корзина изменились во время обработки кадра.")
                self.frames[frame_id] = frame
                if len(self.frames) > 32:
                    self.frames.popitem(last=False)
                preview = frame.preview()
                if attempt:
                    approved = attempt.check.observe(sequence, self.clock(), counts, frame_id)
                    if approved == frame_id:
                        attempt.candidate = frame
                    preview.update(delta=difference(target, counts), stable_frames=attempt.check.frames,
                                   candidate_id=approved, snapshot_id=attempt.check.snapshot_id)
                return preview
        finally:
            if attempt:
                with self.lock:
                    attempt.busy = False

    def frame(self, frame_id):
        with self.lock:
            frame = self.frames.get(frame_id)
            if frame is None:
                raise CaptureError("Обработанный кадр истёк. Сделайте новый кадр или повторите загрузку.")
            return frame

    def add_contours(self, frame_id):
        frame = self.frame(frame_id)
        if frame.result["mask_model"] is not None:
            return frame.preview()
        result = self.predict(frame.image, frame.id, frame.profile, live=frame.source == "camera", masks=True)
        if (result["frame_id"], result["sha256"], result["width"], result["height"], result["model"]) != (
            frame.id, frame.result["sha256"], frame.result["width"], frame.result["height"], frame.result["model"],
        ):
            raise CaptureError("Модель или кадр изменились. Сделайте снимок заново.")
        enriched = replace(frame, result={
            **frame.result, "mask_model": result["mask_model"], "mask_error": result.get("mask_error"),
            "contours": match_contours(frame.result["detections"], result["contours"]),
        })
        with self.lock:
            if frame_id in self.frames:
                self.frames[frame_id] = enriched
        return enriched.preview()

    def save_manual(self, frame_id, store):
        key = f"manual:{frame_id}"
        saved = store.by_key(key)
        if saved:
            return saved
        frame = self.frame(frame_id)
        record = frame.record(key)
        # The same processed frame can be saved as a manual or an automatic record.
        record["id"] = str(uuid4())
        return store.save(record)

    def save_auto(self, attempt_key, frame_id, store):
        key = f"auto:{attempt_key}"
        with self.lock:
            saved = store.by_key(key)
            if saved:
                if str(saved) != frame_id:
                    raise CaptureError("Для этой попытки уже сохранён другой кадр.")
                return saved
            attempt = self.attempts.get(attempt_key)
            if not attempt or not attempt.candidate or attempt.candidate.id != frame_id:
                raise CaptureError("Кадр не прошёл проверку корзины для этой попытки.")
            saved = store.save(attempt.candidate.record(key, "auto"))
            attempt.check.confirm(saved)
            return saved
