"""FastAPI app for UnslothBench.

Single process serving:
  - /                  → redirect to /catalog
  - /catalog/*         → catalog subsystem (routes_catalog)
  - /benchmark         → benchmark stub (routes_benchmark)
  - /static/*          → CSS/JS assets

Lifespan handler starts/stops the APScheduler background scheduler so daily
catalog refreshes run inside the same process as the web UI.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from subsystems.catalog import db as catalog_db

log = logging.getLogger(__name__)

DATA_DIR = os.environ.get("DATA_DIR", "./data")
PORT = int(os.environ.get("PORT", "8000"))

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Module-level singletons imported by route modules.
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _register_template_filters() -> None:
    """Register Jinja2 filters used across templates (idempotent)."""
    import markdown as md_lib

    if "markdown" in templates.env.filters:
        return

    def _md(text: str | None) -> str:
        """Render markdown to HTML. Returns '' for None/empty."""
        if not text:
            return ""
        return md_lib.markdown(
            text,
            extensions=["fenced_code", "tables", "sane_lists", "nl2br"],
            output_format="html5",
        )

    templates.env.filters["markdown"] = _md


def _init_subsystems() -> None:
    """Ensure each subsystem's schema exists at startup."""
    os.makedirs(DATA_DIR, exist_ok=True)
    catalog_db.init_schema(DATA_DIR)
    log.info("catalog schema ready at %s", DATA_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DBs + start scheduler. Shutdown: stop scheduler."""
    # Normalize LOG_LEVEL: 'info' / 'INFO' / numeric all accepted.
    raw_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    try:
        level = int(raw_level) if raw_level.isdigit() else getattr(logging, raw_level)
    except (AttributeError, ValueError):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _init_subsystems()

    # Start scheduler unless explicitly disabled (e.g. for tests).
    if os.environ.get("DISABLE_SCHEDULER") != "1":
        from scheduler import start_scheduler

        start_scheduler()
        log.info("scheduler started")

    yield

    if os.environ.get("DISABLE_SCHEDULER") != "1":
        from scheduler import shutdown_scheduler

        shutdown_scheduler()
        log.info("scheduler stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="UnslothBench", lifespan=lifespan)
    _register_template_filters()

    # Routes
    from web.routes_catalog import router as catalog_router
    from web.routes_benchmark import router as benchmark_router

    app.include_router(catalog_router)
    app.include_router(benchmark_router)

    @app.get("/")
    def index_redirect():
        return RedirectResponse(url="/catalog")

    # Static files (mount last so it doesn't shadow routes)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app = create_app()


def main() -> None:
    """Console entry: `unslothbench-web` runs uvicorn against `app`."""
    import uvicorn

    uvicorn.run(
        "web.app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=PORT,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
