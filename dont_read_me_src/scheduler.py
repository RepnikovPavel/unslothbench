"""APScheduler registry: subsystem background jobs.

Currently registers only the catalog daily refresh. To add another subsystem's
job, drop a function into its package and register it here.

The scheduler is started by the FastAPI lifespan handler and shut down on app
close, so jobs live exactly as long as the web process.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

log = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None


def _catalog_refresh_job() -> None:
    """Run a full catalog crawl. Imports lazily to keep this module importable
    even if subsystems.catalog is not yet initialized."""
    from subsystems.catalog.crawl import run_full_crawl

    data_dir = os.environ.get("DATA_DIR", "./data")
    log.info("[scheduler] catalog refresh starting")
    summary = run_full_crawl(data_dir=data_dir)
    log.info("[scheduler] catalog refresh done: %s", summary)


def _parse_cron(expr: str) -> CronTrigger:
    """Parse a 5-field cron expression ('0 3 * * *') into a CronTrigger."""
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5-field cron, got {expr!r}")
    minute, hour, day, month, day_of_week = parts
    return CronTrigger(
        minute=minute, hour=hour, day=day, month=month, day_of_week=day_of_week
    )


def start_scheduler() -> BackgroundScheduler:
    """Create and start the background scheduler with all subsystem jobs.

    Idempotent — calling twice returns the existing scheduler.
    """
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    sched = BackgroundScheduler(timezone="UTC", daemon=True)

    # Catalog: full refresh daily, default 03:00 UTC.
    cron_expr = os.environ.get("CATALOG_REFRESH_CRON", "0 3 * * *")
    trigger = _parse_cron(cron_expr)
    sched.add_job(
        _catalog_refresh_job,
        trigger=trigger,
        id="catalog-refresh",
        name="catalog daily refresh",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
    )
    log.info("[scheduler] registered 'catalog-refresh' with cron=%r", cron_expr)

    sched.start()
    _scheduler = sched
    return sched


def shutdown_scheduler(wait: bool = False) -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=wait)
        _scheduler = None


def trigger_catalog_refresh_now() -> str:
    """Submit an immediate one-off crawl job (does not block the caller).

    Returns a run timestamp the caller can use for status display.
    """
    sched = start_scheduler()
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sched.add_job(
        _catalog_refresh_job,
        trigger="date",
        id=f"catalog-refresh-manual-{when}",
        name="catalog manual refresh",
    )
    return when
