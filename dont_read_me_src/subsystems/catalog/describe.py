"""Human-readable descriptions of catalogued models.

Generates structured "what is this / what is it for / where to apply" text from
the classified model fields. Output is meant for the /catalog/<id> detail page,
blended with the cached HuggingFace README.

Pure functions — no I/O. Easy to unit-test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from subsystems.catalog.classify import ClassifiedModel


# ---------------------------------------------------------------------------
# Knowledge tables — curated descriptions for known families / categories.
# ---------------------------------------------------------------------------

# Per-family guidance: (short_tagline, recommended_use, watch_out).
# Keys are matched case-insensitively as substrings of the family name.
FAMILY_GUIDES: dict[str, dict[str, str]] = {
    "gemma": {
        "tagline": "Google's lightweight, multilingual instruction-tuned family.",
        "use": "General chat, instruction following, multilingual text tasks. "
               "The 'it' variants are tuned for assistant-style dialogue.",
        "notes": "Vision-Language variants (gemma-3/4 VLM) also accept images.",
    },
    "llama": {
        "tagline": "Meta's open foundation family, widely fine-tuned.",
        "use": "Chat, instruction following, code, agents. The 'Instruct' variants "
               "are dialogue-tuned; 'Vision' variants add image input.",
        "notes": "Llama-3.x is the most common base for community fine-tunes.",
    },
    "qwen": {
        "tagline": "Alibaba's multilingual family with strong reasoning and tool use.",
        "use": "Chat, code, math, multilingual (strong on CN/EN/RU/AR). "
               "Coder variants target software tasks; Instruct variants are "
               "tool/agent-capable.",
        "notes": "MoE 'A<n>B' suffix = active params per token (e.g. A3B in 30B-A3B).",
    },
    "mistral": {
        "tagline": "Mistral AI's efficient European family.",
        "use": "Chat, code, function calling. 'Instruct' variants tuned for dialogue "
               "and tool use; Small variants fit single-GPU.",
        "notes": "Often competitive with much larger models at lower cost.",
    },
    "deepseek": {
        "tagline": "DeepSeek's reasoning- and code-oriented family.",
        "use": "Math, reasoning, code generation. V3/V4 variants are strong "
               "agentic bases; Coder variants target software tasks; R1-style "
               "variants emit chain-of-thought.",
        "notes": "Heavy MoE models — check the active-param count, not just total.",
    },
    "kimi": {
        "tagline": "Moonshot's long-context agentic family.",
        "use": "Tool use, long-document QA, agents. Strong on multi-step reasoning "
               "over very long contexts.",
        "notes": "K2 family is a popular open agent backbone.",
    },
    "gpt-oss": {
        "tagline": "OpenAI's open-weight reasoning model.",
        "use": "Reasoning, agents, tool use. Produces explicit chain-of-thought.",
        "notes": "Has a 'thinking' mode — outputs reasoning steps before the answer.",
    },
    "ornith": {
        "tagline": "Agentic-focused open model family.",
        "use": "Tool use, multi-step agent workflows, function calling.",
        "notes": "Tune the agentic benchmark before deploying at scale.",
    },
    "glm": {
        "tagline": "Zhipu AI's general-purpose family (GLM-4.5 / GLM-5).",
        "use": "Chat, code, agents, tool use. Strong reasoning on CN/EN.",
        "notes": "'Air' variants are smaller / cheaper to run.",
    },
    "whisper": {
        "tagline": "OpenAI's speech-to-text family.",
        "use": "Transcription (ASR) and translation of audio in 90+ languages. "
               "Turbo variants trade a little accuracy for big speedups.",
        "notes": "Not a chat model — input is audio, output is text.",
    },
    "orpheus": {
        "tagline": "Expressive text-to-speech (TTS) voice model.",
        "use": "Generating natural, emotion-controllable speech from text.",
        "notes": "Audio output, not text — different runtime stack from LLMs.",
    },
    "nanonets-ocr": {
        "tagline": "Specialized OCR / document-understanding model.",
        "use": "Extracting text and structure from images of documents, scans, "
               "screenshots.",
        "notes": "Strong on printed and handwritten text in images.",
    },
    "got-ocr": {
        "tagline": "General OCR theory — document image to structured text.",
        "use": "OCR on documents, tables, formulas; outputs Markdown/HTML structure.",
        "notes": "VLM-style: takes an image, returns structured text.",
    },
    "spark-tts": {
        "tagline": "Lightweight text-to-speech model.",
        "use": "Generating speech from text; supports voice cloning.",
        "notes": "Audio output — runtime differs from text LLMs.",
    },
    "lfm": {
        "tagline": "Liquid AI's Liquid Foundation Models.",
        "use": "Efficient chat and reasoning at low compute; strong long-context.",
        "notes": "Based on structured-state-space architectures, not pure Transformer.",
    },
    "cogito": {
        "tagline": "Reasoning model family with dual-mode thinking.",
        "use": "Math, code, reasoning. Supports a 'deep thinking' mode.",
        "notes": "Large MoE variants — check active params.",
    },
    "nemotron": {
        "tagline": "NVIDIA's tuned family for reasoning and alignment.",
        "use": "Chat, reasoning, agentic workflows. Optimised for NVIDIA hardware.",
        "notes": "Some variants ship NVFP4 / FP8 quantizations for Blackwell.",
    },
}


# Per-category guidance — used when no family-specific entry matches.
CATEGORY_GUIDES: dict[str, str] = {
    "text": "General text generation: chat, summaries, drafting, Q&A.",
    "vlm": "Vision-Language: accepts both text and images as input. "
           "Use for image Q&A, OCR-ish tasks, screenshot analysis.",
    "coding": "Tuned for software tasks: code completion, refactoring, "
              "explaining code, writing tests.",
    "agentic": "Capable of tool use / function calling / multi-step planning. "
               "Heuristic — actual agent quality must be benchmarked.",
    "ocr": "Extracts text from images of documents. "
           "Use for scanned pages, screenshots, receipts.",
    "audio": "Audio model — either speech-to-text (ASR) or text-to-speech (TTS). "
             "Different runtime stack from text LLMs.",
    "image": "Generates or edits images from text prompts.",
    "embedding": "Produces vector embeddings for search, clustering, RAG.",
    "multimodal": "Handles multiple modalities (text + audio + image, etc.).",
}


@dataclass
class ModelDescription:
    """Structured description assembled for the detail page."""

    one_liner: str  # what is this model (one sentence)
    family_tagline: str | None
    best_for: list[str]  # bullet points: "good for X"
    where_to_apply: str  # concrete deployment hint
    caveats: list[str]  # watch-outs
    quant_note: str  # explanation of the quantization sizes
    category_blurbs: dict[str, str]  # per-category guidance

    def to_dict(self) -> dict[str, Any]:
        return {
            "one_liner": self.one_liner,
            "family_tagline": self.family_tagline,
            "best_for": self.best_for,
            "where_to_apply": self.where_to_apply,
            "caveats": self.caveats,
            "quant_note": self.quant_note,
            "category_blurbs": self.category_blurbs,
        }


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _match_family_guide(family: str | None) -> dict[str, str] | None:
    if not family:
        return None
    fam_lower = family.lower()
    # Longest-key match wins (so 'gemma-3' beats 'gemma' only if both are keys,
    # but here we want the most specific entry that matches as substring).
    candidates = [
        (key, guide) for key, guide in FAMILY_GUIDES.items() if key in fam_lower
    ]
    if not candidates:
        return None
    # Most specific = longest key.
    candidates.sort(key=lambda kv: len(kv[0]), reverse=True)
    return candidates[0][1]


def _one_liner(cm: ClassifiedModel) -> str:
    parts: list[str] = []
    if cm.params_b is not None:
        parts.append(f"{cm.params_b:g}B-parameter")
    if cm.arch:
        parts.append(f"{cm.arch}-architecture")
    if cm.pipeline_tag:
        parts.append(cm.pipeline_tag.replace("-", " "))
    elif cm.categories:
        parts.append(cm.categories[0])
    if cm.family:
        parts.append(f"from the {cm.family} family")
    if not parts:
        return cm.name
    return f"{cm.name} — a " + " ".join(parts) + " model."


def _best_for(cm: ClassifiedModel, guide: dict[str, str] | None) -> list[str]:
    bullets: list[str] = []
    if guide and guide.get("use"):
        bullets.append(guide["use"])
    for cat in cm.categories:
        if cat in CATEGORY_GUIDES:
            blurb = CATEGORY_GUIDES[cat]
            if blurb not in bullets:
                bullets.append(blurb)
    if not bullets:
        bullets.append("General text generation and chat.")
    return bullets


def _where_to_apply(cm: ClassifiedModel) -> str:
    if cm.params_b is None:
        return "Resource footprint unknown — check the per-quant sizes before deployment."
    p = cm.params_b
    # Rough deployment hints by parameter count (BF16 baseline).
    if p <= 1:
        tier = "CPU/laptop or any GPU; fine for batch or low-latency serving."
    elif p <= 4:
        tier = "Single consumer GPU (e.g. 8-12GB VRAM) at Q4; CPU possible for batch."
    elif p <= 8:
        tier = "Single consumer GPU (16GB VRAM) at Q4; or CPU for batch only."
    elif p <= 14:
        tier = "Single 24GB GPU (e.g. RTX 4090) at Q4-Q6, or 2× consumer GPUs at higher quants."
    elif p <= 35:
        tier = "Single 48-80GB GPU (A6000/A100) at Q4, or 2× 24GB GPUs at Q4."
    elif p <= 70:
        tier = "Multi-GPU server (e.g. 2× A100 80GB) at Q4; or 4× consumer GPUs."
    else:
        tier = "Server cluster (multiple datacenter GPUs) — check MoE active-param count."
    return tier


def _caveats(cm: ClassifiedModel, guide: dict[str, str] | None) -> list[str]:
    out: list[str] = []
    if guide and guide.get("notes"):
        out.append(guide["notes"])
    if cm.gated:
        out.append("Gated on HuggingFace — you must accept the model license on the "
                   "model page before downloading.")
    if not cm.quant_variants:
        out.append("No GGUF quant variants published — only transformers/safetensors "
                   "format is available. Use a runtime that supports the original "
                   "format (transformers, vLLM).")
    if cm.context_length and cm.context_length >= 131072:
        out.append(f"Very long context ({cm.context_length:,} tokens) — memory "
                   "footprint grows quickly with input length; budget VRAM accordingly.")
    if "agentic" in cm.categories:
        out.append("'agentic' is a heuristic label — benchmark tool-use quality "
                   "on your actual tasks before relying on it.")
    if not out:
        out.append("No special caveats noted.")
    return out


def _quant_note(cm: ClassifiedModel) -> str:
    if not cm.quant_variants:
        return ("No quantized GGUF variants available. Sizes shown on the list page "
                "reflect the original (typically BF16/FP16) format.")
    sizes = sorted(cm.quant_variants, key=lambda q: q.bits_per_param)
    smallest = sizes[0]
    largest = sizes[-1]
    return (
        f"{len(cm.quant_variants)} quant variants available. Smallest is "
        f"{smallest.quant} (~{_gb(smallest.est_bytes)} GB), largest is "
        f"{largest.quant} (~{_gb(largest.est_bytes)} GB). "
        f"Q4_K_M is the usual sweet spot for quality vs. size."
    )


def _gb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "?"
    return f"{num_bytes / 1e9:.1f}"


def describe_model(cm: ClassifiedModel) -> ModelDescription:
    """Assemble a human-readable description from classified fields."""
    guide = _match_family_guide(cm.family)
    return ModelDescription(
        one_liner=_one_liner(cm),
        family_tagline=guide["tagline"] if guide else None,
        best_for=_best_for(cm, guide),
        where_to_apply=_where_to_apply(cm),
        caveats=_caveats(cm, guide),
        quant_note=_quant_note(cm),
        category_blurbs={c: CATEGORY_GUIDES[c] for c in cm.categories if c in CATEGORY_GUIDES},
    )
