"""Parameterized read queries for the catalog UI.

All filters compose into a single WHERE clause built from a `Filters` dataclass.
Returns plain dicts ready for Jinja templates.

Supported filters (all optional):
    categories        — list[str]  : model must have ANY of these (OR within)
    family            — str        : exact family match
    families          — list[str]  : model family in set (OR)
    min_params_b      — float      : params_b >= value
    max_params_b      — float      : params_b <= value
    pipeline_tag      — str        : exact pipeline_tag
    quant             — str        : has this quant variant (e.g. 'Q4_K_M')
    max_age_days      — int        : created_at within last N days
    include_gone      — bool       : include gone=1 rows (default False)

Sorting:
    sort              — one of: size_no_quant (params_b), size_with_quant (min
                        quant_variant.est_bytes for the model), downloads, likes,
                        trending, created_at, name
    size_quant        — which quant to use for size_with_quant (default Q4_K_M,
                        falls back to smallest available)
    desc              — bool
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from subsystems.catalog import db


def query_params_to_dict(query_params: Any) -> dict[str, Any]:
    """Convert Starlette/FastAPI QueryParams into a dict that keeps multi-values.

    `dict(request.query_params)` keeps only the *last* value for repeated keys
    (e.g. categories=agentic&categories=vlm → only "vlm"). HTML multi-checkboxes
    and the categories sentinel rely on the full list.
    """
    if query_params is None:
        return {}
    if isinstance(query_params, dict):
        # Already a mapping — normalize multi-value lists but leave as-is.
        return dict(query_params)
    out: dict[str, Any] = {}
    # Starlette QueryParams / MultiDict: keys() is unique; getlist returns all.
    getlist = getattr(query_params, "getlist", None)
    if callable(getlist):
        for key in query_params.keys():
            vals = list(getlist(key))
            out[key] = vals if len(vals) > 1 else (vals[0] if vals else "")
        return out
    # Fallback: iterable of pairs
    for key, value in query_params:
        if key in out:
            prev = out[key]
            if isinstance(prev, list):
                prev.append(value)
            else:
                out[key] = [prev, value]
        else:
            out[key] = value
    return out


@dataclass
class Filters:
    # Default selected categories — 'agentic' is pre-checked so the landing view
    # shows tool-use-capable models first. User can untick it in the UI.
    categories: list[str] = field(default_factory=lambda: ["agentic"])
    family: str | None = None
    families: list[str] = field(default_factory=list)
    min_params_b: float | None = None
    max_params_b: float | None = None
    pipeline_tag: str | None = None
    quant: str | None = None
    # Default freshness window: 90 days. Set to None/0 in the UI to clear.
    max_age_days: int | None = 90
    include_gone: bool = False
    # Default sort: size accounting for quantization (biggest first).
    sort: str = "size_with_quant"
    size_quant: str | None = None  # for sort=size_with_quant
    desc: bool = True
    limit: int = 200
    offset: int = 0

    @classmethod
    def from_query(cls, q: dict[str, Any]) -> "Filters":
        """Parse FastAPI QueryDict / dict of ?key=value into Filters.

        `q` may contain multi-value lists (e.g. categories=['', 'agentic', 'vlm']
        from HTML checkbox groups). Callers must not collapse multi-keys with
        plain `dict(request.query_params)` — use `query_params_to_dict`.
        """
        def _split(v) -> list[str]:
            if v is None:
                return []
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v if x not in (None, "")]
            return [x for x in str(v).split(",") if x]

        def _f(v, default=None):
            if v is None or v == "":
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        def _i(v, default=None):
            if v is None or v == "":
                return default
            try:
                return int(v)
            except (TypeError, ValueError):
                return default

        def _truthy_desc(v) -> bool:
            # HTML checkbox checked value is "on"; also accept common truthies.
            return str(v).lower() in ("1", "true", "yes", "on")

        # categories: special — key absent means "use default ['agentic']";
        # key present but empty means "no category filter" (user unticked it).
        raw_cats = q.get("categories") if "categories" in q else q.get("category") if "category" in q else None
        if raw_cats is None:
            cats = ["agentic"]
        else:
            cats = _split(raw_cats)

        fams = _split(q.get("families") or q.get("family"))
        single_family = q.get("family") if isinstance(q.get("family"), str) else None

        # max_age_days: special — the key being absent means "use the 90-day
        # default"; the key being present but empty/0 means "clear it". We
        # distinguish by checking key presence explicitly.
        raw_age = q.get("max_age_days")
        if raw_age is None:
            max_age = 90
        elif raw_age == "" or raw_age == "0":
            max_age = None
        else:
            try:
                max_age = int(raw_age)
            except (TypeError, ValueError):
                max_age = 90

        return cls(
            categories=cats,
            family=single_family,
            families=fams,
            min_params_b=_f(q.get("min_params_b")),
            max_params_b=_f(q.get("max_params_b")),
            pipeline_tag=q.get("pipeline_tag") or None,
            quant=q.get("quant") or None,
            max_age_days=max_age,
            include_gone=str(q.get("include_gone", "")).lower() in ("1", "true", "yes"),
            # Respect ?sort= explicitly, otherwise default size_with_quant.
            sort=q.get("sort") or "size_with_quant",
            size_quant=q.get("size_quant"),
            # HTML checkboxes send "on" when checked; also accept 1/true/yes.
            # Key absent → default descending (matches the checked "desc" UI default).
            desc=_truthy_desc(q.get("desc")) if "desc" in q else True,
            limit=_i(q.get("limit"), 200) or 200,
            offset=_i(q.get("offset"), 0) or 0,
        )


SORT_COLUMNS = {
    "size_no_quant": "m.params_b",
    "downloads": "m.downloads",
    "likes": "m.likes",
    "trending": "m.trending_score",
    "created_at": "m.created_at",
    "name": "m.name",
}


def _build_where(f: Filters) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []

    if not f.include_gone:
        clauses.append("m.gone = 0")

    if f.categories:
        placeholders = ",".join("?" for _ in f.categories)
        clauses.append(
            f"m.id IN (SELECT model_id FROM model_categories WHERE category IN ({placeholders}))"
        )
        params.extend(f.categories)

    if f.families:
        placeholders = ",".join("?" for _ in f.families)
        clauses.append(f"m.family IN ({placeholders})")
        params.extend(f.families)
    elif f.family:
        clauses.append("m.family = ?")
        params.append(f.family)

    if f.pipeline_tag:
        clauses.append("m.pipeline_tag = ?")
        params.append(f.pipeline_tag)

    if f.min_params_b is not None:
        clauses.append("m.params_b >= ?")
        params.append(f.min_params_b)
    if f.max_params_b is not None:
        clauses.append("m.params_b <= ?")
        params.append(f.max_params_b)

    if f.quant:
        clauses.append(
            "m.id IN (SELECT model_id FROM quant_variants WHERE quant = ?)"
        )
        params.append(f.quant)

    if f.max_age_days is not None:
        # "Freshness" filter: model is recent if EITHER createdAt OR lastModified
        # falls within the window. The HuggingFace listing endpoint (list_models)
        # does NOT return createdAt — only lastModified — so using lastModified
        # alone would be reasonable, but we keep the OR so a future single-model
        # enrichment (which does fill createdAt) improves precision without
        # breaking existing crawls.
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(days=f.max_age_days)).isoformat(timespec="seconds")
        clauses.append(
            "(COALESCE(m.created_at, m.last_modified) >= ?)"
        )
        params.append(cutoff)

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def _resolve_sort(f: Filters) -> str:
    """Translate sort key to a SQL order-by fragment.

    `size_with_quant` is special: it sorts by the est_bytes of the chosen
    quant (or smallest available). Implemented via a correlated subquery.
    """
    desc = "DESC" if f.desc else "ASC"
    # Treat NULLS so missing sizes don't dominate one end
    if f.sort == "size_with_quant":
        # NOTE: the chosen quant value is bound as a parameter in filter_models
        # (this SQL fragment uses ? placeholders, filled there). Default Q4_K_M.
        # Use the chosen quant's est_bytes, else fall back to smallest available.
        return (
            f"COALESCE("
            f" (SELECT est_bytes FROM quant_variants qv "
            f"   WHERE qv.model_id=m.id AND qv.quant=?),"
            f" (SELECT MIN(est_bytes) FROM quant_variants qv2 WHERE qv2.model_id=m.id),"
            f" m.gguf_total_bytes"
            f") IS NULL, "
            f"COALESCE("
            f" (SELECT est_bytes FROM quant_variants qv "
            f"   WHERE qv.model_id=m.id AND qv.quant=?),"
            f" (SELECT MIN(est_bytes) FROM quant_variants qv2 WHERE qv2.model_id=m.id),"
            f" m.gguf_total_bytes"
            f") {desc}"
        )
    col = SORT_COLUMNS.get(f.sort, "m.downloads")
    # NULLS last regardless of direction (SQLite has no NULLS LAST syntax; emulate)
    return f"{col} IS NULL, {col} {desc}"


def filter_models(data_dir: str, f: Filters) -> list[dict]:
    """Run the filter query and return rows with their categories + quants."""
    conn = db.connect(data_dir)
    where, params = _build_where(f)

    if f.sort == "size_with_quant":
        order_sql = _resolve_sort(f)
        # _resolve_sort references ? placeholders for the quant twice
        q = f.size_quant or "Q4_K_M"
        sql = f"""
            SELECT m.*
              FROM models m
            {where}
             ORDER BY {order_sql}
             LIMIT ? OFFSET ?
        """
        all_params = [*params, q, q, f.limit, f.offset]
    else:
        order_sql = _resolve_sort(f)
        sql = f"""
            SELECT m.*
              FROM models m
            {where}
             ORDER BY {order_sql}
             LIMIT ? OFFSET ?
        """
        all_params = [*params, f.limit, f.offset]

    rows = [dict(r) for r in conn.execute(sql, all_params).fetchall()]
    if not rows:
        return []

    # Batch-load categories and quants for the page
    ids = [r["id"] for r in rows]
    cats_by_id = _load_categories(conn, ids)
    quants_by_id = _load_quants(conn, ids)
    for r in rows:
        r["categories"] = cats_by_id.get(r["id"], [])
        r["quant_variants"] = quants_by_id.get(r["id"], [])
    return rows


def _load_categories(conn, ids: list[str]) -> dict[str, list[str]]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    out: dict[str, list[str]] = {i: [] for i in ids}
    for row in conn.execute(
        f"SELECT model_id, category FROM model_categories "
        f"WHERE model_id IN ({placeholders}) ORDER BY category",
        ids,
    ):
        out.setdefault(row["model_id"], []).append(row["category"])
    return out


def _load_quants(conn, ids: list[str]) -> dict[str, list[dict]]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for row in conn.execute(
        f"SELECT model_id, quant, bits_per_param, est_bytes, file_path "
        f"FROM quant_variants WHERE model_id IN ({placeholders}) "
        f"ORDER BY bits_per_param DESC",
        ids,
    ):
        out.setdefault(row["model_id"], []).append(dict(row))
    return out


# ---------------------------------------------------------------------------
# Sidebar option sources
# ---------------------------------------------------------------------------


def distinct_families(data_dir: str) -> list[dict]:
    conn = db.connect(data_dir)
    rows = conn.execute(
        """
        SELECT family, COUNT(*) AS n
          FROM models
         WHERE family IS NOT NULL AND gone=0
         GROUP BY family
         ORDER BY n DESC, family ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def distinct_quants(data_dir: str) -> list[dict]:
    conn = db.connect(data_dir)
    rows = conn.execute(
        """
        SELECT quant, COUNT(*) AS n
          FROM quant_variants
         GROUP BY quant
         ORDER BY n DESC, quant ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def distinct_pipeline_tags(data_dir: str) -> list[dict]:
    conn = db.connect(data_dir)
    rows = conn.execute(
        """
        SELECT pipeline_tag, COUNT(*) AS n
          FROM models
         WHERE pipeline_tag IS NOT NULL AND gone=0
         GROUP BY pipeline_tag
         ORDER BY n DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def catalog_stats(data_dir: str) -> dict:
    conn = db.connect(data_dir)
    n_models = conn.execute("SELECT COUNT(*) FROM models WHERE gone=0").fetchone()[0]
    n_gone = conn.execute("SELECT COUNT(*) FROM models WHERE gone=1").fetchone()[0]
    n_quants = conn.execute("SELECT COUNT(*) FROM quant_variants").fetchone()[0]
    last = db.fetch_last_crawl(data_dir)
    return {
        "models": n_models,
        "gone": n_gone,
        "quant_variants": n_quants,
        "last_crawl": last,
    }


def fetch_one_model(data_dir: str, model_id: str) -> dict | None:
    """Return a single model with its categories and quant_variants attached.

    Used by the detail page. Returns None when the model is not in the catalog.
    """
    conn = db.connect(data_dir)
    row = conn.execute(
        "SELECT * FROM models WHERE id=?", (model_id,)
    ).fetchone()
    if row is None:
        return None
    m = dict(row)
    cats = [
        r[0] for r in conn.execute(
            "SELECT category FROM model_categories WHERE model_id=? ORDER BY category",
            (model_id,),
        )
    ]
    quants = [
        dict(r) for r in conn.execute(
            "SELECT quant, bits_per_param, est_bytes, file_path "
            "FROM quant_variants WHERE model_id=? ORDER BY bits_per_param DESC",
            (model_id,),
        )
    ]
    m["categories"] = cats
    m["quant_variants"] = quants
    return m
