"""Classify a raw HuggingFace model record into catalog fields.

Pure functions — no I/O, no DB. Easy to unit-test on fixture JSON.

Output is a `ClassifiedModel` dataclass consumed by `db.upsert`.

Rules (categories are NOT mutually exclusive — a model can carry several):
    text       ← pipeline_tag = text-generation
    vlm        ← pipeline_tag = image-text-to-text / image-text-to-image
    coding     ← name or base_model matches coder/code regex
    agentic    ← known agentic base_model family (heuristic, see AGENTIC_FAMILIES)
    ocr        ← name or base_model contains ocr / got-ocr / nanonets-ocr
    audio      ← TTS/ASR pipeline OR name matches whisper/tts/orpheus/bark/spark-tts
    image      ← text-to-image / image-to-image / image-to-video pipeline
    embedding  ← feature-extraction / sentence-similarity pipeline
    multimodal ← pipeline_tag = any-to-any OR tag 'omni'

Quant extraction:
    Sibling GGUF filenames carry the quant token, possibly under a subdir
    (e.g. "BF16/Qwen3-Coder-...-BF16-00001-of-00002.gguf", "...-Q4_K_M.gguf").
    We extract both the explicit subdir tag and the embedded token, deduped.

Size estimation:
    params_b parsed from name (regex `\\d+(\\.\\d+)?[BM]`).
    Per-quant bytes estimated as `params_b * 1e9 * bpp / 8` via QUANT_BPP table.
    These are theoretical estimates, not measured; FETCH_SIZES=1 in crawler
    overrides with real Content-Length from HEAD requests.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Bits-per-parameter for common quantization schemes. GGUF-centric; values are
# widely-used approximations (not exact). BF16 is the unquantized baseline.
QUANT_BPP: dict[str, float] = {
    "BF16": 16.0,
    "FP16": 16.0,
    "FP32": 32.0,
    "F16": 16.0,
    "F32": 32.0,
    "FP8": 8.0,
    "BF8": 8.0,
    "NVFP4": 4.0,
    "FP4": 4.0,
    "NF4": 4.0,
    "INT4": 4.0,
    "INT8": 8.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5,
    "Q5_K_M": 5.5,
    "Q5_K_S": 5.5,
    "Q5_1": 5.5,
    "Q5_0": 5.5,
    "Q4_K_M": 4.5,
    "Q4_K_S": 4.5,
    "Q4_1": 4.5,
    "Q4_0": 4.5,
    "Q3_K_M": 3.5,
    "Q3_K_S": 3.5,
    "Q3_K_L": 3.5,
    "Q2_K": 2.5,
    "Q2_K_L": 2.5,
    "IQ4_NL": 4.25,
    "IQ4_XS": 4.0,
    "IQ3_M": 3.5,
    "IQ3_XXS": 3.0,
    "IQ2_M": 2.5,
    "IQ2_XS": 2.0,
    "IQ1_M": 1.5,
    "TQ1_0": 1.5,
    "TQ2_0": 2.0,
}

# Quant tokens we look for in filenames, longest first so Q5_K_M wins over Q5_K.
_QUANT_TOKENS = sorted(QUANT_BPP.keys(), key=len, reverse=True)

# Base-model families widely considered agentic. Heuristic — extend as needed.
# NOTE: 'instruct' alone is intentionally NOT here (too broad — would mark every
# instruction-tuned model as agentic). Only known strong-agent families.
AGENTIC_FAMILIES: tuple[str, ...] = (
    "kimi-k2", "kimi-k1",
    "gpt-oss",
    "ornith",
    "glm-4.5", "glm-4.6", "glm-4-5", "glm-4-6", "glm-4.5v", "glm5.2", "glm-5",
    "deepseek-v3", "deepseek-v3.1", "deepseek-v3.2", "deepseek-v4",
    "lfm2", "lfm-2",
    "agent",
    # Qwen3 Coder / Instruct families — strong tool-use & agent capabilities
    "qwen3-coder", "qwen3.5-coder", "qwen3.6-coder",
    "qwen3-instruct", "qwen3.5-instruct", "qwen3.6-instruct",
)

# Stable category list — UI filter order depends on this.
CATEGORIES: tuple[str, ...] = (
    "text", "vlm", "coding", "agentic", "ocr",
    "audio", "image", "embedding", "multimodal",
)

# Regex helpers
_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([BM])\b", re.IGNORECASE)
# matches Q-quant tokens at word boundaries or after a dash
_QUANT_TOKEN_RE = re.compile(
    r"(?<![A-Z0-9])(" + "|".join(re.escape(t) for t in _QUANT_TOKENS) + r")(?![A-Z0-9])"
)
_CODER_RE = re.compile(r"(?i)(coder|code|deepseek-coder|qwen\d?-coder)")
_OCR_RE = re.compile(r"(?i)\b(ocr|got-?ocr|nanonets-?ocr)\b")
_AUDIO_NAME_RE = re.compile(r"(?i)\b(whisper|tts|orpheus|bark|spark-?tts)\b")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class QuantVariant:
    """A single quantization variant of a model."""

    quant: str
    bits_per_param: float
    est_bytes: int | None
    file_path: str | None = None


@dataclass
class ClassifiedModel:
    """Output of `classify_model`. Consumed by `db.upsert`."""

    id: str  # "unsloth/<name>"
    name: str  # "<name>" without namespace
    repo_url: str
    pipeline_tag: str | None
    family: str | None
    base_model: str | None
    params_b: float | None  # billions of params
    size_bucket: str | None  # "27B", "1.5B", ...
    arch: str | None
    context_length: int | None
    license: str | None
    downloads: int
    likes: int
    trending_score: float | None
    gated: bool
    created_at: str | None
    last_modified: str | None
    gguf_total_bytes: int | None
    categories: list[str] = field(default_factory=list)
    quant_variants: list[QuantVariant] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # quant_variants serialized as list of plain dicts for raw_json storage
        return d


# ---------------------------------------------------------------------------
# Field extractors (small, testable)
# ---------------------------------------------------------------------------


def _get_tags(raw: dict) -> list[str]:
    return list(raw.get("tags") or [])


def _get_base_model(raw: dict) -> str | None:
    """First non-quantized, non-finetune base_model tag, or cardData.base_model[0]."""
    for t in _get_tags(raw):
        if t.startswith("base_model:"):
            inner = t.split(":", 1)[1]
            if not inner.startswith("quantized:") and not inner.startswith("finetune:"):
                return inner
    # cardData fallback (often a list)
    cd = raw.get("cardData") or {}
    bm = cd.get("base_model")
    if isinstance(bm, list) and bm:
        return bm[0]
    if isinstance(bm, str):
        return bm
    return None


def _family_from(base_model: str | None, name: str) -> str | None:
    """Family = base_model short name (last path segment) without quant suffix,
    else heuristic from model name."""
    if base_model:
        fam = base_model.split("/")[-1]
        # strip common quant/format suffixes ONLY (NOT 'instruct'/'it'/'chat' —
        # those are part of the model variant identity, not a quantization tag)
        fam = re.sub(
            r"(?i)[-_](gguf|bf16|fp16|fp8|awq|nvfp4|int4|int8|bnb-?4bit)$",
            "",
            fam,
        )
        return fam or None
    # No base_model — derive from local name: drop trailing size + format tokens.
    cleaned = name
    cleaned = re.sub(r"(?i)[-_](gguf|bf16|fp16|fp8|awq|nvfp4|int4|int8|bnb-?4bit)$", "", cleaned)
    cleaned = re.sub(r"(?i)[-_]\d+(?:\.\d+)?[bm](?:[-_].*)?$", "", cleaned)
    cleaned = re.sub(r"(?i)[-_](instruct|it|chat|qwen|gemma|llama)$", "", cleaned)
    return cleaned or None


def _params_from_name(name: str) -> tuple[float | None, str | None]:
    """Return (params_b, size_bucket) parsed from the model name."""
    # Find param tokens; prefer the largest when several appear (e.g. "30B-A3B"
    # → total 30B, not the A3B active-param suffix). Skip MoE-active 'A<b>B' suffix.
    candidates: list[tuple[float, str]] = []
    for m in _PARAM_RE.finditer(name):
        val = float(m.group(1))
        unit = m.group(2).upper()
        params_b = val if unit == "B" else val / 1000.0  # M → B
        tok = f"{val:g}{unit}"
        # Skip 'A3B'/'A10B' style active-param suffixes (MoE) for the primary
        # param count — but still consider them if nothing else matches.
        prefix = name[max(0, m.start() - 1): m.start()]
        if prefix.upper() == "A":
            continue
        candidates.append((params_b, tok))
    if not candidates:
        # fall back to MoE active-param tokens if those were the only ones
        for m in _PARAM_RE.finditer(name):
            val = float(m.group(1))
            unit = m.group(2).upper()
            params_b = val if unit == "B" else val / 1000.0
            tok = f"{val:g}{unit}"
            candidates.append((params_b, tok))
    if not candidates:
        return None, None
    params_b, tok = max(candidates, key=lambda c: c[0])
    return params_b, tok


def _extract_quants(raw: dict) -> list[QuantVariant]:
    """Extract distinct quant variants from sibling GGUF filenames.

    For multi-file quants (BF16 split into N shards), we record the quant once.
    file_path holds the first matching filename (representative).
    """
    siblings = raw.get("siblings") or []
    gguf_files = [s.get("rfilename", "") for s in siblings if str(s.get("rfilename", "")).endswith(".gguf")]
    if not gguf_files:
        return []

    variants: dict[str, QuantVariant] = {}
    for path in gguf_files:
        upper = path.upper()
        # 1) subdir tag (e.g. "BF16/..." or "FP8/...")
        subdir = path.split("/", 1)[0].upper() if "/" in path else None
        token = None
        if subdir and subdir in QUANT_BPP:
            token = subdir
        else:
            m = _QUANT_TOKEN_RE.search(upper)
            if m:
                token = m.group(1)
        if not token:
            continue
        if token not in variants:
            variants[token] = QuantVariant(
                quant=token,
                bits_per_param=QUANT_BPP[token],
                est_bytes=None,  # filled in by caller once params_b is known
                file_path=path,
            )
    return list(variants.values())


def _assign_quant_sizes(quants: list[QuantVariant], params_b: float | None) -> list[QuantVariant]:
    """Fill est_bytes for each quant from params_b (theoretical estimate)."""
    if params_b is None:
        return quants
    for q in quants:
        # bytes ≈ params * bits_per_param / 8 ; params in billions
        q.est_bytes = int(params_b * 1e9 * q.bits_per_param / 8)
    return quants


def _categories_for(
    *,
    pipeline_tag: str | None,
    name: str,
    base_model: str | None,
    family: str | None,
    tags: list[str],
) -> list[str]:
    cats: list[str] = []
    text_blob = " ".join([
        name,
        base_model or "",
        family or "",
    ]).lower()

    pipe = (pipeline_tag or "").lower()

    # text vs vlm (mutually informed by pipeline_tag)
    if pipe == "text-generation":
        cats.append("text")
    if pipe in ("image-text-to-text", "image-text-to-image"):
        cats.append("vlm")
    if pipe in ("text-to-image", "image-to-image", "image-to-video"):
        cats.append("image")
    if pipe in ("text-to-speech", "automatic-speech-recognition"):
        cats.append("audio")
    if pipe in ("feature-extraction", "sentence-similarity"):
        cats.append("embedding")
    if pipe == "any-to-any" or "omni" in [t.lower() for t in tags]:
        cats.append("multimodal")

    # name-derived categories (orthogonal to pipeline)
    if _CODER_RE.search(text_blob):
        cats.append("coding")
    if _OCR_RE.search(text_blob):
        cats.append("ocr")
    if _AUDIO_NAME_RE.search(text_blob):
        cats.append("audio")

    # agentic — known families only (heuristic)
    blob_for_agent = " ".join([base_model or "", family or "", name]).lower()
    if any(fam in blob_for_agent for fam in AGENTIC_FAMILIES):
        cats.append("agentic")

    # dedup preserving order
    seen: set[str] = set()
    out: list[str] = []
    for c in cats:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# Top-level classifier
# ---------------------------------------------------------------------------


def classify_model(raw: dict) -> ClassifiedModel:
    """Transform a raw HuggingFace model record into a ClassifiedModel.

    Pure function. Safe to call on partial / malformed dicts — missing fields
    degrade gracefully to None / empty.
    """
    mid = raw.get("id") or raw.get("modelId") or ""
    if not mid:
        raise ValueError("model record has no id/modelId")
    name = mid.split("/", 1)[-1] if "/" in mid else mid
    tags = _get_tags(raw)
    base_model = _get_base_model(raw)
    family = _family_from(base_model, name)
    params_b, size_bucket = _params_from_name(name)

    # Quant variants + estimated sizes
    quants = _extract_quants(raw)
    quants = _assign_quant_sizes(quants, params_b)

    categories = _categories_for(
        pipeline_tag=raw.get("pipeline_tag"),
        name=name,
        base_model=base_model,
        family=family,
        tags=tags,
    )

    # License from tags ("license:xxx") or cardData
    license_ = next(
        (t.split(":", 1)[1] for t in tags if t.startswith("license:") and not t.startswith("license_link:")),
        None,
    )
    if not license_:
        license_ = (raw.get("cardData") or {}).get("license")

    gguf_meta = raw.get("gguf") or {}

    return ClassifiedModel(
        id=mid,
        name=name,
        repo_url=f"https://huggingface.co/{mid}",
        pipeline_tag=raw.get("pipeline_tag"),
        family=family,
        base_model=base_model,
        params_b=params_b,
        size_bucket=size_bucket,
        arch=gguf_meta.get("architecture"),
        context_length=gguf_meta.get("context_length"),
        license=license_,
        downloads=int(raw.get("downloads") or 0),
        likes=int(raw.get("likes") or 0),
        trending_score=raw.get("trendingScore"),
        gated=bool(raw.get("gated")),
        created_at=raw.get("createdAt"),
        last_modified=raw.get("lastModified"),
        gguf_total_bytes=gguf_meta.get("total"),
        categories=categories,
        quant_variants=quants,
    )


def serialize_for_db(cm: ClassifiedModel) -> dict[str, Any]:
    """Compact JSON-serializable view stored in models.raw_json for debugging."""
    d = cm.to_dict()
    return json.loads(json.dumps(d, default=str))
