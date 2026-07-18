"""DB-layer tests: schema, upsert, gone-marking, idempotency.

Uses an in-memory-ish temp dir per test (fresh catalog.db). No network.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from subsystems.catalog import db
from subsystems.catalog.classify import ClassifiedModel, QuantVariant


@pytest.fixture
def data_dir(tmp_path: Path) -> str:
    db.init_schema(str(tmp_path))
    yield str(tmp_path)
    db.close_threadlocal()


def _mk(
    mid="unsloth/test-7b",
    *,
    name="test-7b",
    family="test",
    base_model="org/test-7b",
    params_b=7.0,
    size_bucket="7B",
    categories=("text",),
    quants=(),
    pipeline_tag="text-generation",
) -> ClassifiedModel:
    return ClassifiedModel(
        id=mid, name=name, repo_url=f"https://huggingface.co/{mid}",
        pipeline_tag=pipeline_tag, family=family, base_model=base_model,
        params_b=params_b, size_bucket=size_bucket, arch=None, context_length=None,
        license="apache-2.0", downloads=10, likes=2, trending_score=0.5,
        gated=False, created_at="2026-01-01T00:00:00.000Z",
        last_modified="2026-01-02T00:00:00.000Z", gguf_total_bytes=None,
        categories=list(categories), quant_variants=list(quants),
    )


def test_schema_initializes(data_dir):
    conn = db.connect(data_dir)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    assert {"models", "quant_variants", "model_categories", "crawl_runs"} <= tables


def test_user_version_set(data_dir):
    conn = db.connect(data_dir)
    v = conn.execute("PRAGMA user_version").fetchone()[0]
    assert v == db.SCHEMA_VERSION


def test_init_schema_is_idempotent(data_dir):
    # re-running on an existing DB must not error
    db.init_schema(data_dir)
    db.init_schema(data_dir)
    assert db.count_models(data_dir) == 0


def test_upsert_model_added(data_dir):
    cm = _mk()
    action = db.upsert_model(data_dir, cm, seen_at="2026-07-18T00:00:00+00:00")
    assert action == "added"
    assert db.count_models(data_dir) == 1
    row = db.fetch_model(data_dir, cm.id)
    assert row["name"] == "test-7b"
    assert row["family"] == "test"
    assert row["first_seen_at"] == "2026-07-18T00:00:00+00:00"
    assert row["gone"] == 0


def test_upsert_model_updated_preserves_first_seen(data_dir):
    cm = _mk()
    db.upsert_model(data_dir, cm, seen_at="2026-07-01T00:00:00+00:00")
    # second run days later
    cm.likes = 100
    action = db.upsert_model(data_dir, cm, seen_at="2026-07-18T00:00:00+00:00")
    assert action == "updated"
    row = db.fetch_model(data_dir, cm.id)
    assert row["first_seen_at"] == "2026-07-01T00:00:00+00:00"
    assert row["last_seen_at"] == "2026-07-18T00:00:00+00:00"
    assert row["likes"] == 100


def test_upsert_replaces_quant_variants(data_dir):
    cm = _mk(quants=[QuantVariant("Q4_K_M", 4.5, 4_000_000_000, "x-Q4_K_M.gguf")])
    db.upsert_model(data_dir, cm, seen_at="t")
    assert len(db.fetch_model(data_dir, cm.id)["id"]) > 0  # row exists
    conn = db.connect(data_dir)
    n = conn.execute("SELECT COUNT(*) FROM quant_variants WHERE model_id=?", (cm.id,)).fetchone()[0]
    assert n == 1

    # update with different quants
    cm.quant_variants = [
        QuantVariant("BF16", 16.0, 14_000_000_000, "BF16/x.gguf"),
        QuantVariant("Q2_K", 2.5, 2_200_000_000, "x-Q2_K.gguf"),
    ]
    db.upsert_model(data_dir, cm, seen_at="t2")
    n = conn.execute("SELECT COUNT(*) FROM quant_variants WHERE model_id=?", (cm.id,)).fetchone()[0]
    assert n == 2, "old quant should be replaced, not appended"
    quants = {r[0] for r in conn.execute(
        "SELECT quant FROM quant_variants WHERE model_id=?", (cm.id,)
    )}
    assert quants == {"BF16", "Q2_K"}


def test_mark_missing_as_gone(data_dir):
    a = _mk("unsloth/a-7b", name="a-7b")
    b = _mk("unsloth/b-7b", name="b-7b")
    c = _mk("unsloth/c-7b", name="c-7b")
    for m in (a, b, c):
        db.upsert_model(data_dir, m, seen_at="t")
    # next run only saw a and c
    gone = db.mark_missing_as_gone(data_dir, seen_ids=["unsloth/a-7b", "unsloth/c-7b"], now="t2")
    assert gone == 1
    b_row = db.fetch_model(data_dir, "unsloth/b-7b")
    assert b_row["gone"] == 1
    assert db.count_models(data_dir) == 2  # gone excluded by default
    assert db.count_models(data_dir, include_gone=True) == 3


def test_crawl_run_lifecycle(data_dir):
    rid = db.start_crawl_run(data_dir, started_at="t1")
    assert rid > 0
    db.finish_crawl_run(
        data_dir, rid, finished_at="t2", status="ok",
        models_seen=5, models_added=3, models_updated=2, models_gone=0,
    )
    last = db.fetch_last_crawl(data_dir)
    assert last["status"] == "ok"
    assert last["models_seen"] == 5
    assert last["models_added"] == 3


def test_categories_stored(data_dir):
    cm = _mk(categories=["text", "coding"])
    db.upsert_model(data_dir, cm, seen_at="t")
    conn = db.connect(data_dir)
    cats = sorted(r[0] for r in conn.execute(
        "SELECT category FROM model_categories WHERE model_id=?", (cm.id,)
    ))
    assert cats == ["coding", "text"]


def test_upsert_clears_gone_flag(data_dir):
    cm = _mk()
    db.upsert_model(data_dir, cm, seen_at="t1")
    db.mark_missing_as_gone(data_dir, seen_ids=[], now="t2")
    assert db.fetch_model(data_dir, cm.id)["gone"] == 1
    # model reappears in next crawl
    db.upsert_model(data_dir, cm, seen_at="t3")
    assert db.fetch_model(data_dir, cm.id)["gone"] == 0
