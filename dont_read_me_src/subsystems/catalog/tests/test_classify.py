"""Tests for classify.classify_model — driven by real-model fixtures.

Each test pins one classification decision on a real HuggingFace record so the
rules can't drift silently. Add new fixtures in tests/fixtures/models_sample.json
and new cases here as coverage grows.
"""
from __future__ import annotations

import pytest

from subsystems.catalog.classify import (
    QUANT_BPP,
    classify_model,
    serialize_for_db,
)
from subsystems.catalog.tests.conftest import load_fixture


# ---------------------------------------------------------------------------
# Category expectations — (model_id, expected_categories_subset)
# Subset semantics: the model MUST carry these; others allowed.
# ---------------------------------------------------------------------------

CATEGORY_CASES = [
    # VLM (Llama-Vision is a VLM but not in our agentic-family list — only the
    # known strong-agent families get 'agentic')
    ("unsloth/gemma-3-27b-it-GGUF", {"vlm"}),
    ("unsloth/gemma-3-12b-it-GGUF", {"vlm"}),
    ("unsloth/Llama-3.2-11B-Vision-Instruct", {"vlm"}),
    # coding + agentic (Qwen3-Coder is in AGENTIC_FAMILIES)
    ("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", {"coding", "agentic"}),
    # OCR
    ("unsloth/Nanonets-OCR-s-GGUF", {"ocr"}),
    ("unsloth/DeepSeek-OCR", {"ocr"}),
    # audio (ASR + TTS)
    ("unsloth/whisper-large-v3", {"audio"}),
    ("unsloth/orpheus-3b-0.1-ft", {"audio"}),
    ("unsloth/Spark-TTS-0.5B", {"audio"}),
    # agentic
    ("unsloth/Kimi-K2-Instruct-GGUF", {"agentic"}),
    ("unsloth/gpt-oss-20b-GGUF", {"agentic"}),
    # text-only
    ("unsloth/mistral-7b-instruct-v0.3", {"text"}),
]


@pytest.mark.parametrize("model_id,expected_subset", CATEGORY_CASES)
def test_categories_on_real_models(model_id: str, expected_subset: set[str]):
    cm = classify_model(load_fixture(model_id))
    actual = set(cm.categories)
    missing = expected_subset - actual
    assert not missing, f"{model_id}: expected {expected_subset}, got {cm.categories}"


def test_qwen_coder_has_q_quants_and_bf16():
    cm = classify_model(load_fixture("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"))
    quants = {q.quant for q in cm.quant_variants}
    assert "BF16" in quants, f"missing BF16 in {quants}"
    assert "Q4_K_M" in quants, f"missing Q4_K_M in {quants}"
    assert "Q2_K" in quants, f"missing Q2_K in {quants}"


def test_quant_sizes_estimated_when_params_known():
    cm = classify_model(load_fixture("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"))
    assert cm.params_b == pytest.approx(30.0, abs=0.5)
    for q in cm.quant_variants:
        # est_bytes = params_b * 1e9 * bpp / 8
        expected = int(cm.params_b * 1e9 * q.bits_per_param / 8)
        assert q.est_bytes == expected, f"{q.quant}: {q.est_bytes} != {expected}"
        # BF16 ~ 60GB for 30B
    bf16 = next(q for q in cm.quant_variants if q.quant == "BF16")
    assert bf16.est_bytes is not None and bf16.est_bytes > 50 * 1e9


def test_bf16_larger_than_q4():
    cm = classify_model(load_fixture("unsloth/gemma-3-27b-it-GGUF"))
    by_size = {q.quant: q.est_bytes for q in cm.quant_variants}
    assert "BF16" in by_size, by_size.keys()
    # find any Q4 variant
    q4 = next((s for q, s in by_size.items() if q.startswith("Q4")), None)
    assert q4 is not None, f"no Q4 in {by_size.keys()}"
    assert by_size["BF16"] > q4


def test_params_and_size_bucket():
    cases = {
        "unsloth/gemma-3-27b-it-GGUF": (27.0, "27B"),
        "unsloth/gemma-3-12b-it-GGUF": (12.0, "12B"),
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF": (30.0, "30B"),
        "unsloth/Spark-TTS-0.5B": (0.5, "0.5B"),
    }
    for mid, (params, bucket) in cases.items():
        cm = classify_model(load_fixture(mid))
        assert cm.params_b == pytest.approx(params, abs=0.05), f"{mid}: {cm.params_b}"
        assert cm.size_bucket == bucket, f"{mid}: {cm.size_bucket}"


def test_family_derived_from_base_model():
    cm = classify_model(load_fixture("unsloth/gemma-3-27b-it-GGUF"))
    assert cm.base_model == "google/gemma-3-27b-it"
    assert cm.family == "gemma-3-27b-it", cm.family


def test_family_when_no_base_model():
    cm = classify_model(load_fixture("unsloth/mistral-7b-instruct-v0.3"))
    # falls back to a name-derived value; must not be None
    assert cm.family, f"empty family: {cm!r}"


def test_fields_populated():
    cm = classify_model(load_fixture("unsloth/Qwen3.6-27B-MTP-GGUF"))
    assert cm.repo_url == "https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF"
    assert cm.id == "unsloth/Qwen3.6-27B-MTP-GGUF"
    assert cm.name == "Qwen3.6-27B-MTP-GGUF"
    assert cm.pipeline_tag == "image-text-to-text"
    assert cm.gated is False
    assert isinstance(cm.downloads, int) and cm.downloads >= 0
    assert cm.license  # most unsloth models carry a license


def test_classify_is_pure():
    """classify_model must not mutate its input."""
    import copy

    raw = load_fixture("unsloth/gemma-3-27b-it-GGUF")
    snapshot = copy.deepcopy(raw)
    classify_model(raw)
    classify_model(raw)
    assert raw == snapshot, "classify_model mutated input"


def test_classify_rejects_missing_id():
    from subsystems.catalog.classify import classify_model

    with pytest.raises(ValueError):
        classify_model({"pipeline_tag": "text-generation"})


def test_serialize_for_db_is_jsonable():
    import json

    cm = classify_model(load_fixture("unsloth/gemma-3-27b-it-GGUF"))
    blob = serialize_for_db(cm)
    # must round-trip through json
    text = json.dumps(blob)
    assert json.loads(text)["id"] == cm.id


def test_quant_bpp_table_sane():
    """Sanity: BF16 = 16 bpp, lower quants strictly smaller."""
    assert QUANT_BPP["BF16"] == 16.0
    assert QUANT_BPP["Q4_K_M"] < QUANT_BPP["BF16"]
    assert QUANT_BPP["Q2_K"] < QUANT_BPP["Q4_K_M"]
    assert QUANT_BPP["Q8_0"] < QUANT_BPP["BF16"]


def test_zero_quant_variants_for_transformers_only_model():
    """whisper-large-v3 has no .gguf files → no quant variants."""
    cm = classify_model(load_fixture("unsloth/whisper-large-v3"))
    assert cm.quant_variants == [], f"unexpected quants: {cm.quant_variants}"
