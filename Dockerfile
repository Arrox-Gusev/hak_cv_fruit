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
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 -o Dpkg::Options::=--force-unsafe-io install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 \
    && pip install --no-cache-dir -r requirements-inference.txt
COPY fruitbasket ./fruitbasket
COPY config ./config
COPY tools ./tools
CMD ["uvicorn", "fruitbasket.inference:api", "--host", "0.0.0.0", "--port", "8001"]
