# Multi-stage build for unslothbench.
# Builder installs pure-Python deps into a clean prefix; the final image copies
# the deps + the application source and runs uvicorn directly.
#
# Build:  docker build --network=host -t unslothbench .
# Run:    docker compose up -d
#
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install deps first (better layer caching — code changes don't bust deps).
COPY requirements.txt ./
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt

# ---- final image ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/dont_read_me_src \
    DATA_DIR=/app/data \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

# Copy installed deps from the builder stage.
COPY --from=builder /install /usr/local

# Copy application source (excludes data/, tests/, .git via .dockerignore).
COPY dont_read_me_src/ ./dont_read_me_src/
COPY README.md ./

RUN mkdir -p /app/data

EXPOSE 8000

# Healthcheck follows PORT so host-network deploys (PORT=48231) stay healthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request; p=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/catalog', timeout=4).read()" || exit 1

# Honor HOST/PORT env (compose sets PORT=${HOST_PORT:-48231} under host networking).
CMD ["sh", "-c", "exec uvicorn web.app:app --host ${HOST:-0.0.0.0} --port ${PORT:-8000}"]
