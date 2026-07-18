"""Crawler: full Unsloth model fetch → classify → upsert → mark gone.

`run_full_crawl` is the single entry point used by:
  - the one-shot CLI (`unslothbench-crawl`)
  - the APScheduler daily job

Strategy (per the agreed plan): full re-fetch + upsert. We re-pull all unsloth
models every run — for ~1400 models this is seconds, and we capture deletes via
gone-marking. Traffic stays modest because huggingface_hub uses gzip.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

from subsystems.catalog import db, hf
from subsystems.catalog.classify import classify_model

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = os.environ.get("DATA_DIR", "./data")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_full_crawl(
    *,
    data_dir: str = DEFAULT_DATA_DIR,
    author: str = hf.DEFAULT_AUTHOR,
    fetch_sizes: bool | None = None,
) -> dict:
    """Fetch every model for `author`, classify, upsert; mark missing as gone.

    Returns a summary dict (also written into crawl_runs).
    """
    if fetch_sizes is None:
        fetch_sizes = os.environ.get("FETCH_SIZES", "0") == "1"

    db.init_schema(data_dir)
    started = _now_iso()
    run_id = db.start_crawl_run(data_dir, started)
    log.info("crawl run #%d started at %s (author=%s)", run_id, started, author)

    seen_ids: list[str] = []
    added = updated = 0
    status = "ok"
    err_msg: str | None = None

    try:
        # full=True so each item already has siblings/tags/cardData — avoids a
        # second per-model fetch. gguf block is NOT included by list_models
        # even with full=True; we rely on params_b-based size estimation, and
        # only call enrich_model() when FETCH_SIZES=1 (optional ~7K HEAD/reqs).
        for mi in hf.iter_all_models(author=author, full=True):
            raw = hf.model_info_to_raw(mi)
            cm = classify_model(raw)
            if fetch_sizes:
                _try_enrich_sizes(cm, raw)
            action = db.upsert_model(data_dir, cm, seen_at=_now_iso())
            seen_ids.append(cm.id)
            if action == "added":
                added += 1
            else:
                updated += 1
            if (added + updated) % 100 == 0:
                log.info("  progress: %d models (+%d new)", added + updated, added)

    except Exception as e:  # noqa: BLE001 — surface any failure into crawl_runs
        log.exception("crawl failed")
        status = "error"
        err_msg = f"{type(e).__name__}: {e}"

    gone = 0
    if status == "ok":
        gone = db.mark_missing_as_gone(data_dir, seen_ids=seen_ids, now=_now_iso())
        log.info("marked %d model(s) gone", gone)
    else:
        # On failure we don't mark anything gone — partial listing shouldn't
        # nuke the catalog. The next successful run will catch real deletes.
        pass

    finished = _now_iso()
    db.finish_crawl_run(
        data_dir,
        run_id,
        finished_at=finished,
        status=status,
        models_seen=len(seen_ids),
        models_added=added,
        models_updated=updated,
        models_gone=gone,
        error=err_msg,
    )
    summary = {
        "run_id": run_id,
        "started_at": started,
        "finished_at": finished,
        "status": status,
        "models_seen": len(seen_ids),
        "models_added": added,
        "models_updated": updated,
        "models_gone": gone,
        "error": err_msg,
    }
    log.info("crawl summary: %s", summary)
    return summary


def _try_enrich_sizes(cm, raw: dict) -> None:
    """Optionally refresh the gguf.total + per-file Content-Length.

    Off by default. When enabled, we fetch the single-model endpoint once to
    populate gguf.total, then HEAD each sibling .gguf URL for Content-Length.
    That replaces the theoretical `est_bytes` with the real value.
    """
    mi = hf.enrich_model(cm.id)
    if mi is None:
        return
    gguf = hf._gguf_block(mi)  # noqa: SLF001 — internal helper reuse
    if gguf.get("total"):
        cm.gguf_total_bytes = gguf["total"]


def main() -> None:
    """CLI entry: run one full crawl and exit. Useful for cron/manual runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    data_dir = os.environ.get("DATA_DIR", DEFAULT_DATA_DIR)
    t0 = time.monotonic()
    summary = run_full_crawl(data_dir=data_dir)
    print(f"\nDone in {time.monotonic() - t0:.1f}s: {summary}")


if __name__ == "__main__":
    main()
