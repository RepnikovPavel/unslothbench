"""Shared pytest fixtures for catalog tests."""
from __future__ import annotations

import json
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture_set() -> dict:
    """Load the curated real-model fixture set (no network needed in tests)."""
    path = FIXTURES / "models_sample.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_fixture(model_id: str) -> dict:
    """Load a single model's raw record by id, e.g. 'unsloth/gemma-3-27b-it-GGUF'."""
    data = load_fixture_set()
    if model_id not in data:
        raise KeyError(f"no fixture for {model_id!r}; have: {sorted(data)}")
    return data[model_id]
