"""Exercise the shipped FastAPI catalog entrypoints (real routes, not stubs)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

# Force test-safe env before the app (or its lifespan) imports scheduler/DB paths.
os.environ["DISABLE_SCHEDULER"] = "1"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("DISABLE_SCHEDULER", "1")

    # Import after env is set so create_app lifespan sees DISABLE_SCHEDULER.
    from fastapi.testclient import TestClient

    from web.app import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc


def test_catalog_page_returns_html_ui(client):
    resp = client.get("/catalog")
    assert resp.status_code == 200
    body = resp.text
    assert len(body) > 200
    low = body.lower()
    assert "catalog" in low
    assert "unsloth" in low or "model" in low
    assert "<!doctype html>" in low or "<html" in low


def test_catalog_api_table_returns_payload(client):
    resp = client.get("/catalog/api/table")
    assert resp.status_code == 200
    body = resp.text
    assert len(body.strip()) > 0
    # Empty DB still renders the table fragment (rows or empty-state cell).
    assert "<tr" in body.lower() or "model" in body.lower() or "empty" in body.lower()


def test_root_redirects_to_catalog(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code in (301, 302, 303, 307, 308)
    assert "/catalog" in resp.headers.get("location", "")
