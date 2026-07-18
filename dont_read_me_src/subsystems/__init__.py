"""UnslothBench subsystems registry.

Each subsystem is a self-contained package under `subsystems/<name>/` with:
  - its own SQLite DB at `data/<name>.db`
  - its own routes mounted under `/<name>` in the web app
  - (optionally) its own scheduled jobs registered in `scheduler.py`

Active subsystems:
  - `catalog`   : collect & classify all Unsloth models from HuggingFace
  - `benchmark` : future on-hardware benchmarking (stub)
"""
from __future__ import annotations

SUBSYSTEMS = ("catalog", "benchmark")
