"""Catalog subsystem: collect, classify, and serve Unsloth models.

Pipeline:
  hf.py        — fetch all `unsloth/*` models from HuggingFace Hub
  classify.py  — derive categories, family, params, quants from raw model data
  crawl.py     — orchestrate full fetch + upsert + gone-marking
  db.py        — schema, migrations, connection (catalog.db, WAL)
  queries.py   — parameterized read queries for the UI filters
"""
from __future__ import annotations

__all__ = ["db", "hf", "classify", "crawl", "queries"]
