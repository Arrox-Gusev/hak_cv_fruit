import csv
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import Body, FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt
from sqlalchemy.exc import SQLAlchemyError

from .capture import CaptureError, Captures
from .db import default_store
from .domain import CORE, MAX_IMAGE_BYTES
from .nutrition import NUTRITION, calculate, nutrition_reference


class InferenceUnavailable(Exception):
    pass


class InferenceClient:
    def __init__(self, url, timeout):
        self.client = httpx.Client(base_url=url, timeout=httpx.Timeout(timeout, connect=min(timeout, 2)),
                                   trust_env=False)

    def request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
            if response.status_code == 503 and path == "/v1/predict":
                detail = response.json().get("detail")
                if isinstance(detail, str):
                    raise InferenceUnavailable(detail)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise InferenceUnavailable(
                "Сервис инференса недоступен. Проверьте готовность модели и локальные веса."
            ) from error

    def predict(self, image, frame_id, profile, *, live=False, masks=True):
        return self.request("POST", "/v1/predict",
                            params={"frame_id": frame_id, "profile": profile,
                                    "live": live, "masks": masks},
                            content=image, headers={"Content-Type": "image/jpeg"})


class AttemptInput(BaseModel):
    profile: str = "core"
    target: dict[str, StrictInt]
    frames: int = 3
    seconds: float = 1.0


class AutoSaveInput(BaseModel):
    frame_id: UUID


class NutritionInput(BaseModel):
    masses: dict[str, float] = Field(default_factory=dict)


def create_app(store_factory=default_store):
    @asynccontextmanager
    async def lifespan(application):
        inference = InferenceClient(os.getenv("INFERENCE_URL", "http://127.0.0.1:8001"),
                                    float(os.getenv("INFERENCE_TIMEOUT", "20")))
        application.state.inference = inference
        application.state.captures = Captures(inference.predict)
        try:
            yield
        finally:
            inference.client.close()

    application = FastAPI(title="Фруктовая корзина", lifespan=lifespan)

    @application.exception_handler(CaptureError)
    async def capture_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @application.exception_handler(InferenceUnavailable)
    async def inference_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @application.exception_handler(SQLAlchemyError)
    async def database_error(request, error):
        return JSONResponse({"detail": "PostgreSQL недоступен. Проверьте DATABASE_URL и миграции."}, status_code=503)

    def store():
        try:
            return store_factory()
        except (KeyError, ValueError) as error:
            raise HTTPException(503, "Укажите корректный DATABASE_URL для PostgreSQL.") from error

    def profile_name(profile):
        if profile not in ("core", "extended"):
            raise HTTPException(400, "Неизвестный профиль модели.")
        return profile

    @application.get("/ready")
    def readiness():
        try:
            store().ready()
        except (SQLAlchemyError, HTTPException):
            return JSONResponse({"postgres": False}, status_code=503)
        return {"postgres": True}

    @application.get("/health")
    def health():
        database = isinstance(readiness(), dict)
        try:
            application.state.inference.request("GET", "/ready", timeout=3)
            inference = True
        except InferenceUnavailable:
            inference = False
        return JSONResponse({"postgres": database, "inference": inference},
                            status_code=200 if database and inference else 503)

    @application.get("/api/config")
    def config():
        try:
            models = application.state.inference.request("GET", "/models", timeout=3)
        except InferenceUnavailable:
            models = {"test_mode": None, "profiles": {}, "errors": {"connection": "Инференс недоступен."}}
        return {"core": [{"key": key, "id": value[0], "caption": value[1]} for key, value in CORE.items()],
                "nutrition_keys": list(NUTRITION["foods"]), **models}

    @application.post("/api/attempts")
    def start_attempt(body: AttemptInput):
        key = application.state.captures.start(profile_name(body.profile), body.target, body.frames, body.seconds)
        return {"attempt_id": key}

    @application.delete("/api/attempts/{attempt_id}", status_code=204)
    def stop_attempt(attempt_id: UUID):
        application.state.captures.stop(str(attempt_id))

    @application.post("/api/frames")
    def process(profile: str = "core", attempt_id: UUID | None = None, sequence: int = 0,
                masks: bool = True, image: bytes = Body(media_type="application/octet-stream")):
        if not 0 < len(image) <= MAX_IMAGE_BYTES:
            raise HTTPException(400, "Выберите JPEG или PNG размером до 12 МБ.")
        try:
            return application.state.captures.process(image, profile_name(profile),
                                                      str(attempt_id) if attempt_id else None, sequence, masks=masks)
        except CaptureError:
            raise
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @application.get("/api/frames/{frame_id}/image")
    def frame_image(frame_id: UUID):
        image = application.state.captures.frame(str(frame_id)).image
        return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @application.post("/api/frames/{frame_id}/contours")
    def frame_contours(frame_id: UUID):
        return application.state.captures.add_contours(str(frame_id))

    @application.post("/api/frames/{frame_id}/save")
    def save_manual(frame_id: UUID):
        return {"id": application.state.captures.save_manual(str(frame_id), store())}

    @application.post("/api/attempts/{attempt_id}/save")
    def save_auto(attempt_id: UUID, body: AutoSaveInput):
        result = application.state.captures.save_auto(str(attempt_id), str(body.frame_id), store())
        return {"id": result}

    def serialize(row):
        record = dict(row)
        record["image_url"] = f"/api/history/{record['id']}/image"
        return record

    def lookup(snapshot_id):
        row = store().get(str(snapshot_id))
        if row is None:
            raise HTTPException(404, "Снимок не найден.")
        return serialize(row)

    @application.get("/api/history")
    def history():
        return [serialize(row) for row in store().history()]

    @application.delete("/api/history", status_code=204)
    def clear_history():
        store().clear_history()

    @application.get("/api/history/{snapshot_id}")
    def detail(snapshot_id: UUID):
        record = lookup(snapshot_id)
        return {**record, "nutrition_reference": nutrition_reference(record["counts"])}

    @application.get("/api/history/{snapshot_id}/image")
    def history_image(snapshot_id: UUID):
        data = store().image(str(snapshot_id))
        if data is None:
            raise HTTPException(404, "Снимок не найден.")
        return Response(bytes(data), media_type="image/jpeg")

    @application.post("/api/history/{snapshot_id}/nutrition")
    def nutrition(snapshot_id: UUID, body: NutritionInput):
        record = lookup(snapshot_id)
        try:
            card = calculate(body.masses, record["counts"])
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if not store().set_nutrition(str(snapshot_id), card):
            raise HTTPException(404, "Снимок не найден.")
        return card

    def export(data, filename):
        return JSONResponse(jsonable_encoder(data),
                            headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @application.get("/export/history.json")
    def export_history():
        return export({"schema_version": 1, "snapshots": [serialize(row) for row in store().history(full=True)]},
                      "fruit-history.json")

    @application.get("/export/{snapshot_id}.json")
    def export_snapshot(snapshot_id: UUID):
        return export({"schema_version": 1, "snapshot": lookup(snapshot_id)}, f"fruit-{snapshot_id}.json")

    @application.get("/export/history.csv")
    def export_history_csv():
        fields = ("id", "captured_at", "source", "profile", "counts", "target", "model",
                  "nutrition", "frame_sha256", "image_url")
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(fields)
        for row in store().history(full=True):
            record = serialize(row)
            writer.writerow([json.dumps(record[field], ensure_ascii=False)
                             if isinstance(record[field], dict) else record[field] for field in fields])
        return Response(buffer.getvalue().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="fruit-history.csv"'})

    application.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True), name="web")
    return application
