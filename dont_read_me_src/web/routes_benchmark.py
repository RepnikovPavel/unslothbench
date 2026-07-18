"""Benchmark routes — stub for the future on-hardware benchmarking subsystem.

The /benchmark page renders a 'coming soon' placeholder so the navigation is
already wired up. When the subsystem is implemented, real routes (table view,
trigger run, etc.) will replace this file.
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(prefix="/benchmark")


@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
async def benchmark_page(request: Request):
    from web.app import templates

    return templates.TemplateResponse(
        "benchmark/index.html",
        {"request": request, "active_nav": "benchmark"},
    )
