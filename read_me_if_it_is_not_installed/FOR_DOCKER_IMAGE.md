# Installing unslothbench when building / extending a Docker image

A ready-to-use [`Dockerfile`](../Dockerfile) and
[`docker-compose.yml`](../docker-compose.yml) live at the repo root. Two ways
to add unslothbench to your own setup are shown below.

## Option A — Use the repo's compose file directly

```sh
git clone https://github.com/RepnikovPavel/unslothbench.git
cd unslothbench
cp .env.example .env       # put HF_TOKEN=... in .env
docker compose up -d --build
docker compose logs -f
```

The image is a single-stage build on `python:3.12-slim`. The container runs
both uvicorn (web UI) and APScheduler (daily crawl) in one process.

## Option B — Multi-stage snippet for your own Dockerfile

If you want unslothbench as one layer in a larger image:

```dockerfile
FROM python:3.12-slim AS ub-builder
WORKDIR /build
COPY unslothbench/requirements.txt ./
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt

FROM python:3.12-slim
ENV PYTHONPATH=/app/dont_read_me_src \
    DATA_DIR=/app/data \
    PORT=8000
WORKDIR /app
COPY --from=ub-builder /install /usr/local
COPY unslothbench/dont_read_me_src/ ./dont_read_me_src/
RUN mkdir -p /app/data
EXPOSE 8000
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Then either point a volume at `/app/data` (for `catalog.db` persistence) or
mount your own.

## Option C — Compose snippet for an existing stack

```yaml
services:
  unslothbench:
    build: ./unslothbench
    restart: unless-stopped
    ports:
      - "48231:8000"
    volumes:
      - ./unslothbench/data:/app/data
    environment:
      HF_TOKEN: ${HF_TOKEN}
      CATALOG_REFRESH_CRON: "0 3 * * *"
      FETCH_SIZES: "0"
```

## Notes

- `PYTHONPATH=/app/dont_read_me_src` is required — import paths are
  `subsystems.catalog.*` and `web.*` (source layout, not installed package).
- Port 8000 is internal; map it to any host port (`HOST_PORT`, default 48231).
- `data/` must be a writable volume if you want the catalog DB to survive
  container recreation.
- For a stateless run (no persistence), mount `/tmp` to `/app/data`.
