"""Tests for describe.describe_model and queries.fetch_one_model.

The describe output is free-form text, so we assert on key substrings that
must appear for known families/categories. Tightening these strings also
protects the public-facing detail page from regressions in wording.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from subsystems.catalog import db, queries
from subsystems.catalog.classify import ClassifiedModel, QuantVariant
from subsystems.catalog.describe import describe_model


@pytest.fixture
def data_dir(tmp_path: Path) -> str:
    db.init_schema(str(tmp_path))
    seed(str(tmp_path))
    return str(tmp_path)


def _mk(mid, name, **kw):
    base = dict(
        id=mid, name=name, repo_url=f"https://huggingface.co/{mid}",
        pipeline_tag="text-generation", family="test", base_model=f"org/{name}",
        params_b=7.0, size_bucket="7B", arch=None, context_length=None,
        license="apache-2.0", downloads=1, likes=0, trending_score=0.0,
        gated=False, created_at="2026-06-01T00:00:00Z",
        last_modified="2026-06-01T00:00:00Z", gguf_total_bytes=None,
        categories=["text"], quant_variants=[],
    )
    base.update(kw)
    return ClassifiedModel(**base)


def seed(d: str) -> None:
    models = [
        _mk("unsloth/gemma-3-27b-it-GGUF", "gemma-3-27b-it-GGUF",
            family="gemma-3-27b-it", base_model="google/gemma-3-27b-it",
            params_b=27.0, size_bucket="27B", pipeline_tag="image-text-to-text",
            categories=["vlm"],
            quant_variants=[QuantVariant("Q4_K_M", 4.5, 15_200_000_000, "x.gguf"),
                            QuantVariant("BF16", 16.0, 54_000_000_000, "y.gguf")]),
        _mk("unsloth/whisper-large-v3", "whisper-large-v3",
            family="whisper-large-v3", base_model="openai/whisper-large-v3",
            params_b=1.5, size_bucket="1.5B",
            pipeline_tag="automatic-speech-recognition",
            categories=["audio"]),
        _mk("unsloth/Qwen3-Coder-30B", "Qwen3-Coder-30B",
            family="qwen3-coder-30b", params_b=30.0, size_bucket="30B",
            categories=["coding", "agentic"]),
        _mk("unsloth/tiny", "tiny", family="unknown-family-xyz",
            params_b=0.5, size_bucket="0.5B",
            quant_variants=[]),
    ]
    for cm in models:
        db.upsert_model(d, cm, seen_at="2026-07-18T00:00:00+00:00")


# ---------------------------------------------------------------------------
# describe_model
# ---------------------------------------------------------------------------


def test_describe_gemma_has_family_tagline(data_dir):
    cm = _mk("x/g", "g", family="gemma-3-27b-it",
             pipeline_tag="image-text-to-text", categories=["vlm"])
    desc = describe_model(cm)
    assert desc.family_tagline is not None
    assert "Google" in desc.family_tagline or "gemma" in desc.family_tagline.lower()


def test_describe_whisper_family_guide(data_dir):
    cm = _mk("x/w", "w", family="whisper-large-v3",
             pipeline_tag="automatic-speech-recognition", categories=["audio"])
    desc = describe_model(cm)
    assert "speech" in desc.family_tagline.lower()
    assert any("transcription" in b.lower() or "speech" in b.lower() for b in desc.best_for)


def test_describe_coder_carries_coding_blurb(data_dir):
    cm = _mk("x/c", "c", family="qwen3-coder-30b", categories=["coding", "agentic"])
    desc = describe_model(cm)
    assert "code" in " ".join(desc.best_for).lower()
    assert "agentic" in desc.category_blurbs


def test_describe_agentic_caveat_present(data_dir):
    cm = _mk("x/a", "a", family="kimi-k2", categories=["agentic"])
    desc = describe_model(cm)
    assert any("heuristic" in c.lower() for c in desc.caveats)


def test_describe_gated_caveat(data_dir):
    cm = _mk("x/gated", "gated", family="gemma-3", gated=True, categories=["vlm"])
    desc = describe_model(cm)
    assert any("gated" in c.lower() for c in desc.caveats)


def test_describe_no_quants_note(data_dir):
    cm = _mk("x/nq", "nq", family="test", quant_variants=[], categories=["text"])
    desc = describe_model(cm)
    assert "no quant" in desc.quant_note.lower() or "no quantized" in desc.quant_note.lower()


def test_describe_with_quants_lists_count_and_range(data_dir):
    cm = _mk("x/wq", "wq", family="gemma-3", params_b=27.0,
             quant_variants=[
                 QuantVariant("Q4_K_M", 4.5, 15_200_000_000, "a.gguf"),
                 QuantVariant("BF16", 16.0, 54_000_000_000, "b.gguf"),
             ])
    desc = describe_model(cm)
    assert "2 quant variants" in desc.quant_note.lower()
    assert "Q4_K_M" in desc.quant_note
    assert "BF16" in desc.quant_note


def test_describe_where_to_apply_uses_params_tier(data_dir):
    # 0.5B → CPU/laptop tier
    cm_small = _mk("x/s", "s", params_b=0.5, family="gemma-3")
    assert "CPU" in describe_model(cm_small).where_to_apply or "laptop" in describe_model(cm_small).where_to_apply

    # 70B → multi-GPU
    cm_big = _mk("x/big", "big", params_b=70.0, family="gemma-3")
    assert "Multi-GPU" in describe_model(cm_big).where_to_apply or "cluster" in describe_model(cm_big).where_to_apply


def test_describe_one_liner_includes_params_and_family(data_dir):
    cm = _mk("x/ol", "ol", family="gemma-3-27b-it", params_b=27.0,
             pipeline_tag="image-text-to-text", categories=["vlm"])
    ol = describe_model(cm).one_liner
    assert "27" in ol
    assert "gemma-3-27b-it" in ol


# ---------------------------------------------------------------------------
# fetch_one_model (read path for detail page)
# ---------------------------------------------------------------------------


def test_fetch_one_model_returns_categories_and_quants(data_dir):
    m = queries.fetch_one_model(data_dir, "unsloth/gemma-3-27b-it-GGUF")
    assert m is not None
    assert m["name"] == "gemma-3-27b-it-GGUF"
    assert m["categories"] == ["vlm"]
    assert len(m["quant_variants"]) == 2
    quants = {q["quant"] for q in m["quant_variants"]}
    assert quants == {"Q4_K_M", "BF16"}


def test_fetch_one_model_missing_returns_none(data_dir):
    assert queries.fetch_one_model(data_dir, "unsloth/nope-not-here") is None


def test_fetch_one_model_without_quants(data_dir):
    m = queries.fetch_one_model(data_dir, "unsloth/whisper-large-v3")
    assert m["quant_variants"] == []
    assert m["categories"] == ["audio"]


# ---------------------------------------------------------------------------
# README cache helpers
# ---------------------------------------------------------------------------


def test_readme_cache_roundtrip(data_dir):
    db.put_cached_readme(
        data_dir, "unsloth/x", readme_md="# hello", fetched_at="2026-07-18T00:00:00+00:00"
    )
    cached = db.get_cached_readme(data_dir, "unsloth/x")
    assert cached is not None
    assert cached["readme_md"] == "# hello"
    assert cached["fetch_error"] is None


def test_readme_cache_upsert_replaces(data_dir):
    db.put_cached_readme(data_dir, "unsloth/x", readme_md="v1", fetched_at="t1")
    db.put_cached_readme(data_dir, "unsloth/x", readme_md="v2", fetched_at="t2")
    cached = db.get_cached_readme(data_dir, "unsloth/x")
    assert cached["readme_md"] == "v2"
    assert cached["fetched_at"] == "t2"


def test_readme_cache_missing_returns_none(data_dir):
    assert db.get_cached_readme(data_dir, "unsloth/nope") is None
