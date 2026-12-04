FROM python:3.12-slim-bookworm AS base
WORKDIR /project
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-*.txt ./

FROM base AS app
RUN pip install --no-cache-dir -r requirements-app.txt
COPY fruitbasket ./fruitbasket
COPY config ./config
COPY alembic.ini ./
COPY migrations ./migrations
CMD ["uvicorn", "fruitbasket.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS inference
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 \
    && pip install --no-cache-dir -r requirements-inference.txt
COPY fruitbasket ./fruitbasket
COPY config ./config
CMD ["uvicorn", "fruitbasket.inference:api", "--host", "0.0.0.0", "--port", "8001"]
