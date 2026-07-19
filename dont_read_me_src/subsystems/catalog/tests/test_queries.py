"""Tests for queries.filter_models — filter composition and sorting.

Builds a small in-memory catalog with known values, then asserts each filter.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from subsystems.catalog import db, queries
from subsystems.catalog.classify import ClassifiedModel, QuantVariant


@pytest.fixture
def data_dir(tmp_path: Path) -> str:
    db.init_schema(str(tmp_path))
    seed(str(tmp_path))
    yield str(tmp_path)
    db.close_threadlocal()


def _mk(mid, name, *, family, params_b, size_bucket, categories, quants, tag, created, dl=0):
    return ClassifiedModel(
        id=mid, name=name, repo_url=f"https://huggingface.co/{mid}",
        pipeline_tag=tag, family=family, base_model=f"org/{family}",
        params_b=params_b, size_bucket=size_bucket, arch=None, context_length=None,
        license="apache-2.0", downloads=dl, likes=dl // 10, trending_score=dl / 100.0,
        gated=False, created_at=created, last_modified=created, gguf_total_bytes=None,
        categories=list(categories), quant_variants=list(quants),
    )


def seed(d: str) -> None:
    Q4 = lambda: QuantVariant("Q4_K_M", 4.5, None, None)  # noqa: E731
    BF = lambda: QuantVariant("BF16", 16.0, None, None)  # noqa: E731
    Q2 = lambda: QuantVariant("Q2_K", 2.5, None, None)  # noqa: E731
    # Compute est_bytes from params at insert time
    models = [
        _mk("unsloth/a", "A", family="gemma-3", params_b=27.0, size_bucket="27B",
            categories=["vlm"], quants=[BF(), Q4(), Q2()], tag="image-text-to-text",
            created="2026-06-01T00:00:00Z", dl=1000),
        _mk("unsloth/b", "B", family="qwen3-coder", params_b=30.0, size_bucket="30B",
            categories=["coding", "agentic"], quants=[BF(), Q4()], tag="text-generation",
            created="2026-05-01T00:00:00Z", dl=5000),
        _mk("unsloth/c", "C", family="whisper", params_b=1.5, size_bucket="1.5B",
            categories=["audio"], quants=[], tag="automatic-speech-recognition",
            created="2026-07-01T00:00:00Z", dl=200),
        _mk("unsloth/d", "D", family="nanonets-ocr", params_b=0.5, size_bucket="0.5B",
            categories=["ocr", "vlm"], quants=[Q4()], tag="image-text-to-text",
            created="2026-05-15T00:00:00Z", dl=50),
    ]
    # Fill est_bytes from params
    for cm in models:
        for q in cm.quant_variants:
            q.est_bytes = int(cm.params_b * 1e9 * q.bits_per_param / 8)
    for cm in models:
        db.upsert_model(d, cm, seen_at="2026-07-18T00:00:00+00:00")


def test_no_filter_returns_all(data_dir):
    # categories=[] explicitly: don't apply the default agentic filter.
    rows = queries.filter_models(data_dir, queries.Filters(limit=100, categories=[]))
    assert len(rows) == 4


def test_filter_by_category(data_dir):
    rows = queries.filter_models(data_dir, queries.Filters(categories=["vlm"]))
    names = sorted(r["name"] for r in rows)
    assert names == ["A", "D"]  # both have vlm


def test_filter_by_multiple_categories_or(data_dir):
    rows = queries.filter_models(data_dir, queries.Filters(categories=["audio", "ocr"]))
    names = sorted(r["name"] for r in rows)
    assert names == ["C", "D"]


def test_filter_by_family(data_dir):
    rows = queries.filter_models(data_dir, queries.Filters(families=["gemma-3"], categories=[]))
    assert [r["name"] for r in rows] == ["A"]


def test_filter_by_pipeline_tag(data_dir):
    rows = queries.filter_models(data_dir, queries.Filters(pipeline_tag="text-generation"))
    assert [r["name"] for r in rows] == ["B"]


def test_min_max_params(data_dir):
    rows = queries.filter_models(
        data_dir, queries.Filters(min_params_b=10, max_params_b=30, categories=[])
    )
    names = sorted(r["name"] for r in rows)
    assert names == ["A", "B"]


def test_max_age_days(data_dir):
    # cutoff = ~2026-07-18 minus 60 days. A(2026-06-01) in, D(2026-05-15) out.
    rows = queries.filter_models(data_dir, queries.Filters(max_age_days=60, categories=[]))
    names = sorted(r["name"] for r in rows)
    assert "A" in names
    assert "D" not in names


def test_default_filters_apply_90day_window_size_sort_and_agentic():
    """Out-of-the-box Filters must default to: categories=['agentic'],
    90-day freshness, size_with_quant sort (the agreed UI defaults)."""
    f = queries.Filters()
    assert f.categories == ["agentic"]
    assert f.max_age_days == 90
    assert f.sort == "size_with_quant"


def test_default_filters_from_query_string():
    """Empty query string should resolve to the documented UI defaults,
    including the default 'agentic' category selection."""
    f = queries.Filters.from_query({})
    assert f.categories == ["agentic"]
    assert f.max_age_days == 90
    assert f.sort == "size_with_quant"


def test_default_agentic_filter_actually_returns_only_agentic(data_dir):
    """The default Filters() must restrict results to agentic-tagged models."""
    rows = queries.filter_models(data_dir, queries.Filters())
    names = {r["name"] for r in rows}
    # Only B carries the 'agentic' category in the seed.
    assert names == {"B"}, f"expected only agentic model B, got {names}"


def test_explicitly_clearing_max_age(data_dir):
    """?max_age_days= in the query (empty) must clear the default 90d window."""
    f = queries.Filters.from_query({"max_age_days": ""})
    assert f.max_age_days is None
    rows = queries.filter_models(data_dir, f)
    # default categories=['agentic'] still applies → only B matches agentic
    # AND has any age. So we get the agentic subset regardless of date.
    assert len(rows) == 1
    assert rows[0]["name"] == "B"


def test_explicitly_clearing_both_age_and_categories(data_dir):
    """?max_age_days=&categories= (both empty) should return all 4 models."""
    f = queries.Filters.from_query({"max_age_days": "", "categories": ""})
    assert f.max_age_days is None
    assert f.categories == []
    rows = queries.filter_models(data_dir, f)
    assert len(rows) == 4


def test_max_age_days_falls_back_to_last_modified(data_dir, tmp_path):
    """When created_at is NULL (common — HF listing doesn't return createdAt),
    max_age_days should still work via last_modified."""
    # Insert a model with NULL created_at but recent last_modified
    from subsystems.catalog.classify import ClassifiedModel
    cm = ClassifiedModel(
        id="unsloth/fresh-no-created", name="FreshNoCreated",
        repo_url="https://huggingface.co/x", pipeline_tag="text-generation",
        family="x", base_model="org/x", params_b=7.0, size_bucket="7B",
        arch=None, context_length=None, license="apache-2.0",
        downloads=1, likes=0, trending_score=0.0, gated=False,
        created_at=None, last_modified="2026-07-15T00:00:00Z",
        gguf_total_bytes=None, categories=["text"], quant_variants=[],
    )
    db.upsert_model(data_dir, cm, seen_at="2026-07-18T00:00:00+00:00")
    rows = queries.filter_models(
        data_dir, queries.Filters(max_age_days=60, categories=[])
    )
    names = {r["name"] for r in rows}
    assert "FreshNoCreated" in names, "max_age_days should match via last_modified fallback"


def test_filter_by_quant(data_dir):
    rows = queries.filter_models(data_dir, queries.Filters(quant="BF16", categories=[]))
    names = sorted(r["name"] for r in rows)
    # A and B have BF16; C has no quants; D has only Q4_K_M
    assert names == ["A", "B"]


def test_sort_by_downloads_desc(data_dir):
    rows = queries.filter_models(
        data_dir, queries.Filters(sort="downloads", desc=True, categories=[])
    )
    # B(5000) > A(1000) > C(200) > D(50)
    assert [r["name"] for r in rows] == ["B", "A", "C", "D"]


def test_sort_by_size_no_quant(data_dir):
    rows = queries.filter_models(
        data_dir, queries.Filters(sort="size_no_quant", desc=True, categories=[])
    )
    # B(30) > A(27) > C(1.5) > D(0.5)
    assert [r["name"] for r in rows] == ["B", "A", "C", "D"]


def test_sort_by_size_with_quant(data_dir):
    # Q4_K_M sizes: A=15.2GB, B=16.9GB, C=no Q4_K_M (falls back to MIN of available = none), D=0.28GB
    # C has no quants → falls back to gguf_total_bytes (NULL) → ends up at the NULLS-last position
    rows = queries.filter_models(
        data_dir,
        queries.Filters(sort="size_with_quant", desc=True, size_quant="Q4_K_M", categories=[]),
    )
    names = [r["name"] for r in rows]
    assert names[0] == "B"  # biggest Q4
    assert names[1] == "A"
    assert names[-1] == "C" or names[-2] == "C"  # C is nullish → at the end


def test_pagination(data_dir):
    page1 = queries.filter_models(
        data_dir, queries.Filters(limit=2, offset=0, sort="downloads", desc=True, categories=[])
    )
    page2 = queries.filter_models(
        data_dir, queries.Filters(limit=2, offset=2, sort="downloads", desc=True, categories=[])
    )
    assert [r["name"] for r in page1] == ["B", "A"]
    assert [r["name"] for r in page2] == ["C", "D"]


def test_filters_from_query_dict(data_dir):
    f = queries.Filters.from_query({
        "categories": "vlm,audio",
        "min_params_b": "1.0",
        "max_age_days": "90",
        "sort": "downloads",
        "desc": "1",
    })
    assert f.categories == ["vlm", "audio"]
    assert f.min_params_b == 1.0
    assert f.max_age_days == 90
    assert f.sort == "downloads"
    assert f.desc is True


def test_from_query_multi_value_categories_list_preserved():
    """HTML multi-checkbox posts categories as a list — must not last-wins."""
    f = queries.Filters.from_query({
        "categories": ["", "agentic", "vlm", "coding"],  # sentinel + three boxes
    })
    assert f.categories == ["agentic", "vlm", "coding"]


def test_from_query_desc_on_html_checkbox_is_descending():
    """Checked HTML checkbox sends desc=on (not 1/true) — must sort desc."""
    f = queries.Filters.from_query({"desc": "on", "sort": "downloads"})
    assert f.desc is True


def test_from_query_desc_false_when_explicitly_off():
    f = queries.Filters.from_query({"desc": "0"})
    assert f.desc is False


def test_query_params_to_dict_keeps_multi_categories():
    """Simulate Starlette QueryParams multi-items for categories."""
    from starlette.datastructures import QueryParams

    qp = QueryParams("categories=&categories=agentic&categories=vlm&desc=on")
    collapsed = dict(qp)
    assert collapsed.get("categories") == "vlm"  # last-wins — the bug
    multi = queries.query_params_to_dict(qp)
    assert multi["categories"] == ["", "agentic", "vlm"]
    f = queries.Filters.from_query(multi)
    assert f.categories == ["agentic", "vlm"]
    assert f.desc is True


def test_default_and_cleared_filters_return_rows_on_seeded_db(data_dir):
    """Seeded catalog: default agentic filter and cleared filters both non-empty."""
    default_f = queries.Filters.from_query({})
    default_rows = queries.filter_models(data_dir, default_f)
    assert len(default_rows) >= 1
    assert all("agentic" in r["categories"] for r in default_rows)

    cleared = queries.Filters.from_query({"categories": "", "max_age_days": ""})
    all_rows = queries.filter_models(data_dir, cleared)
    assert len(all_rows) >= len(default_rows)
    assert len(all_rows) == 4


def test_distinct_families(data_dir):
    fams = queries.distinct_families(data_dir)
    names = {f["family"] for f in fams}
    assert {"gemma-3", "qwen3-coder", "whisper", "nanonets-ocr"} == names


def test_distinct_quants(data_dir):
    qs = queries.distinct_quants(data_dir)
    qnames = {q["quant"] for q in qs}
    assert {"BF16", "Q4_K_M", "Q2_K"} <= qnames


def test_catalog_stats(data_dir):
    s = queries.catalog_stats(data_dir)
    assert s["models"] == 4
    assert s["gone"] == 0
    assert s["quant_variants"] >= 5
    assert s["last_crawl"] is None  # no crawl run recorded by seed()
