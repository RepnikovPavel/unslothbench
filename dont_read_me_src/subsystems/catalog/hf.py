"""HuggingFace Hub client for the catalog subsystem.

Wraps `huggingface_hub.HfApi` to fetch all models under the `unsloth` author and
to enrich each with per-model metadata (gguf block, siblings) not present in
the listing endpoint.

Why huggingface_hub (not raw requests):
  - handles cursor pagination transparently via Iterable[ModelInfo]
  - token + retry + rate-limit headers handled by the lib
  - matches the convention used in the user's qwen3_* projects

Pagination:
  The listing endpoint does NOT return X-Total-Count. We page through by
  iterating `list_models(...)` until exhaustion.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Iterator

from huggingface_hub import HfApi, ModelInfo

log = logging.getLogger(__name__)

DEFAULT_AUTHOR = "unsloth"
DEFAULT_PAGE_LIMIT = 100  # per request; lib handles cursor internally
ENRICH_DELAY_S = 0.1  # polite delay between single-model fetches


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def make_api() -> HfApi:
    return HfApi(token=_token())


def iter_all_models(
    *,
    author: str = DEFAULT_AUTHOR,
    page_limit: int = DEFAULT_PAGE_LIMIT,
    full: bool = False,
    sort: str | None = "lastModified",
    direction: int = -1,
) -> Iterator[ModelInfo]:
    """Yield every model for `author`, paginating through cursors.

    With `full=True`, each item already carries siblings/tags/etc., avoiding a
    second per-model fetch. `full` is heavier per request but cuts latency in
    half overall — preferred for the full crawler.
    """
    api = make_api()
    yielded = 0
    # huggingface_hub's list_models returns an iterator that pages lazily.
    # We pass a large `limit` as the page size; the lib keeps going.
    it = api.list_models(
        author=author,
        limit=None,         # iterate until exhausted
        sort=sort,
        direction=direction,
        full=full,
        cardData=False,
    )
    for mi in it:
        yielded += 1
        if yielded % 200 == 0:
            log.info("hf.list_models: fetched %d...", yielded)
        yield mi


def count_all_models(*, author: str = DEFAULT_AUTHOR) -> int:
    """Drain the iterator just to count. Use sparingly — for status display."""
    return sum(1 for _ in iter_all_models(author=author))


def enrich_model(model_id: str, *, delay_s: float = ENRICH_DELAY_S) -> ModelInfo | None:
    """Fetch full per-model metadata (siblings, gguf block, cardData).

    Returns None on 401/404 (gated/missing). Used when `full=False` was used
    for the listing, or to refresh a single model.
    """
    api = make_api()
    try:
        mi = api.model_info(model_id)
    except Exception as e:  # noqa: BLE001 — we want to log any HF error
        log.warning("enrich_model(%s) failed: %s", model_id, e)
        return None
    if delay_s:
        time.sleep(delay_s)
    return mi


def fetch_readme(model_id: str) -> str | None:
    """Fetch the README.md content for a model.

    Tries `README.md` first, then `readme.md` (HF is case-insensitive on the
    API but hf_hub_download respects the requested filename). Returns None
    when no README is published.
    """
    from huggingface_hub import hf_hub_download  # type: ignore
    from huggingface_hub.errors import EntryNotFoundError

    api_token = _token()
    for filename in ("README.md", "readme.md"):
        try:
            path = hf_hub_download(
                repo_id=model_id,
                filename=filename,
                repo_type="model",
                token=api_token,
            )
            with open(path, encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except EntryNotFoundError:
            continue
        except Exception as e:  # noqa: BLE001 — surface into caller for caching
            log.warning("fetch_readme(%s, %s) failed: %s", model_id, filename, e)
            raise
    log.info("fetch_readme(%s): no README file found", model_id)
    return None


def model_info_to_raw(mi: ModelInfo) -> dict:
    """Convert ModelInfo into the plain dict shape classify_model expects.

    classify_model was designed against the JSON REST shape (id, tags,
    siblings[{rfilename}], pipeline_tag, gguf, ...). ModelInfo is a dataclass;
    we project it into that shape.
    """
    siblings = [{"rfilename": s.rfilename} for s in (mi.siblings or [])]
    # ModelInfo carries cardData and other fields; we keep what classify uses.
    raw = {
        "id": mi.id,
        "modelId": mi.id,
        "author": getattr(mi, "author", None),
        "pipeline_tag": getattr(mi, "pipeline_tag", None),
        "tags": list(mi.tags or []),
        "downloads": getattr(mi, "downloads", 0) or 0,
        "likes": getattr(mi, "likes", 0) or 0,
        "trendingScore": getattr(mi, "trendingScore", None),
        "gated": bool(getattr(mi, "gated", False)),
        "createdAt": _iso(getattr(mi, "createdAt", None)),
        "lastModified": _iso(getattr(mi, "lastModified", None)),
        "siblings": siblings,
        "cardData": _carddata_as_dict(getattr(mi, "cardData", None)),
        "gguf": _gguf_block(mi),
        "config": getattr(mi, "config", None) or {},
    }
    return raw


def _iso(dt) -> str | None:
    if dt is None:
        return None
    try:
        return dt.isoformat()
    except AttributeError:
        return str(dt)


def _carddata_as_dict(cd) -> dict:
    if cd is None:
        return {}
    if isinstance(cd, dict):
        return cd
    # dataclass-like: use __dict__ if present
    if hasattr(cd, "__dict__"):
        return {k: v for k, v in vars(cd).items() if not k.startswith("_")}
    return {}


def _gguf_block(mi: ModelInfo) -> dict:
    """The HF JSON API exposes a top-level `gguf` object on GGUF repos.

    huggingface_hub's ModelInfo may surface it via getattr; fall back to {}.
    """
    gguf = getattr(mi, "gguf", None)
    if isinstance(gguf, dict):
        return gguf
    if gguf is None:
        return {}
    if hasattr(gguf, "__dict__"):
        return {k: v for k, v in vars(gguf).items() if not k.startswith("_")}
    return {}
