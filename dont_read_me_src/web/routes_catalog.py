"""Catalog routes: /catalog page + HTMX-driven /catalog/api/table endpoint,
plus the per-model detail page.

The page renders the full UI once; subsequent filter changes POST/GET to
/catalog/api/table and replace only the <tbody> (HTMX `hx-target`).

The detail page at /catalog/model/<id> shows a generated human-readable
description plus the cached README from HuggingFace.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from subsystems.catalog import db, queries
from subsystems.catalog.classify import (
    CATEGORIES,
    ClassifiedModel,
    QuantVariant,
)
from subsystems.catalog.describe import describe_model
from scheduler import trigger_catalog_refresh_now

log = logging.getLogger(__name__)
router = APIRouter(prefix="/catalog")
DATA_DIR = os.environ.get("DATA_DIR", "./data")


def _row_to_classified(row: dict) -> ClassifiedModel:
    """Reconstruct a ClassifiedModel from a DB row for describe_model()."""
    return ClassifiedModel(
        id=row["id"],
        name=row["name"],
        repo_url=row["repo_url"],
        pipeline_tag=row["pipeline_tag"],
        family=row["family"],
        base_model=row["base_model"],
        params_b=row["params_b"],
        size_bucket=row["size_bucket"],
        arch=row["arch"],
        context_length=row["context_length"],
        license=row["license"],
        downloads=row["downloads"],
        likes=row["likes"],
        trending_score=row["trending_score"],
        gated=bool(row["gated"]),
        created_at=row["created_at"],
        last_modified=row["last_modified"],
        gguf_total_bytes=row["gguf_total_bytes"],
        categories=row.get("categories", []),
        quant_variants=[
            QuantVariant(
                quant=q["quant"],
                bits_per_param=q["bits_per_param"],
                est_bytes=q["est_bytes"],
                file_path=q.get("file_path"),
            )
            for q in row.get("quant_variants", [])
        ],
    )


@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
async def catalog_page(request: Request):
    """Render the full catalog page with sidebar filters and empty table shell.

    The actual table rows are loaded by a follow-up HTMX request from the
    client (see templates/catalog/index.html).
    """
    families = queries.distinct_families(DATA_DIR)
    quants = queries.distinct_quants(DATA_DIR)
    pipeline_tags = queries.distinct_pipeline_tags(DATA_DIR)
    stats = queries.catalog_stats(DATA_DIR)
    return _render(
        request,
        "catalog/index.html",
        {
            "request": request,
            "categories": CATEGORIES,
            "families": families,
            "quants": quants,
            "pipeline_tags": pipeline_tags,
            "stats": stats,
            "active_nav": "catalog",
        },
    )


@router.get("/api/table", response_class=HTMLResponse)
async def catalog_table(request: Request):
    """HTMX endpoint: returns just the <tbody> rows for current filters.

    Filter params are read from the query string (set by the form's hx-vals).
    """
    # Preserve multi-value keys (categories checkboxes); plain dict() last-wins.
    f = queries.Filters.from_query(queries.query_params_to_dict(request.query_params))
    rows = queries.filter_models(DATA_DIR, f)
    total = len(rows)
    return _render(
        request,
        "catalog/_rows.html",
        {
            "request": request,
            "rows": rows,
            "total": total,
            "size_quant": f.size_quant or "Q4_K_M",
        },
    )


@router.post("/refresh")
async def refresh_now():
    """Trigger a manual catalog refresh; returns immediately (job runs async)."""
    when = trigger_catalog_refresh_now()
    return {"queued_at": when, "status": "scheduled"}


@router.get("/model/{model_id:path}", response_class=HTMLResponse)
async def catalog_model_detail(request: Request, model_id: str):
    """Per-model detail page: generated description + cached HuggingFace README.

    `model_id` is the full 'unsloth/<name>' string (URL-encoded). The :path
    converter keeps slashes intact so 'unsloth/gemma-3-27b-it-GGUF' works.
    """
    model_id = unquote(model_id)
    # Defensive: some clients may request without the 'unsloth/' prefix.
    if "/" not in model_id:
        model_id = f"unsloth/{model_id}"

    row = queries.fetch_one_model(DATA_DIR, model_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"model {model_id!r} not in catalog")

    # Build the human-readable description.
    cm = _row_to_classified(row)
    description = describe_model(cm)

    # Lazily populate the README cache, then read it.
    readme = _ensure_readme(model_id)

    return _render(
        request,
        "catalog/detail.html",
        {
            "request": request,
            "model": row,
            "description": description,
            "readme": readme,
            "active_nav": "catalog",
        },
    )


def _ensure_readme(model_id: str) -> dict | None:
    """Return cached README for a model, fetching from HuggingFace on miss.

    Cache policy:
      - Hit with readme_md and no error  → return immediately (cached success).
      - Hit with fetch_error             → re-fetch (the error may be transient,
                                           e.g. a gated repo whose token was
                                           just added, or a fixed import bug).
      - Hit with readme_md=None (no README published) → return immediately
        (we cache the "no README" finding to avoid re-probing).
      - Miss                              → fetch and store.
    """
    cached = db.get_cached_readme(DATA_DIR, model_id)
    if cached is not None:
        # Successful cache or "no README published" — short-circuit.
        if cached.get("fetch_error") is None:
            return cached

    # Cache miss OR previous fetch_error → (re)fetch.
    # Import lazily so the web app doesn't pay the huggingface_hub import
    # cost when no detail page is ever opened.
    from subsystems.catalog import hf

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        md = hf.fetch_readme(model_id)
        db.put_cached_readme(
            DATA_DIR, model_id, readme_md=md, fetched_at=now, fetch_error=None
        )
        return {"model_id": model_id, "readme_md": md, "fetched_at": now, "fetch_error": None}
    except Exception as e:  # noqa: BLE001 — cache the failure, don't crash the page
        log.warning("README fetch failed for %s: %s", model_id, e)
        db.put_cached_readme(
            DATA_DIR, model_id, readme_md=None, fetched_at=now,
            fetch_error=f"{type(e).__name__}: {e}",
        )
        return {"model_id": model_id, "readme_md": None, "fetched_at": now,
                "fetch_error": f"{type(e).__name__}: {e}"}


def _render(request: Request, template: str, ctx: dict) -> HTMLResponse:
    """Render with the shared templates singleton, ensuring request is set."""
    from web.app import templates

    ctx.setdefault("request", request)
    return templates.TemplateResponse(template, ctx)
