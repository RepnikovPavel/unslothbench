# Architecture

You only need this if you want to understand how unslothbench works internally.
For normal use, see `../prompt.txt` instead.

## Goal

Maintain a fresh, classified catalog of every model under the `unsloth`
HuggingFace author (~1400 repos), expose it through a filterable web UI, and
provide a stable SQL surface that a future on-hardware benchmark subsystem can
build on. Python 3.12, no compiled extensions, single Docker container.

## Module map (all under `../dont_read_me_src/`)

| File                              | Responsibility                                             |
|-----------------------------------|------------------------------------------------------------|
| `subsystems/catalog/hf.py`        | `huggingface_hub` wrapper: list all unsloth models, fetch README. |
| `subsystems/catalog/classify.py`  | Pure functions: derive categories, family, params, quants from a raw HF record. |
| `subsystems/catalog/describe.py`  | Human-readable description generator for the detail page (family/category knowledge tables). |
| `subsystems/catalog/db.py`        | SQLite schema, WAL, migrations, upsert + gone-marking, README cache. |
| `subsystems/catalog/queries.py`   | Parameterized read queries + `Filters` parser used by the UI. |
| `subsystems/catalog/crawl.py`     | Orchestrator: full re-fetch → classify → upsert → mark gone. |
| `subsystems/benchmark/`           | Stub. Future on-hardware timings in a separate `benchmark.db`. |
| `scheduler.py`                    | APScheduler registry. Currently registers only `catalog-refresh`. |
| `web/app.py`                      | FastAPI app, lifespan (init schema + start scheduler), Jinja2 filters. |
| `web/routes_catalog.py`           | `/catalog` page, `/catalog/api/table` HTMX endpoint, `/catalog/model/<id>` detail. |
| `web/routes_benchmark.py`         | `/benchmark` stub page. |
| `web/templates/`, `web/static/`   | Jinja2 templates + CSS. |

## Data flow

```
HuggingFace API ──> hf.iter_all_models() ──> classify_model()
                                                     │
              crawl.run_full_crawl() ────────────────┤
                                                     ▼
                                          db.upsert_model()
                                                     │
              ┌──────────────────────────────────────┤
              ▼                                       ▼
   scheduler.py (daily cron)                web /catalog  ◄── queries.filter_models()
                                                     │
                                                     ▼
                                       /catalog/model/<id>  ◄── describe.describe_model()
                                                                + db.get_cached_readme()
                                                                     (lazy-populated)
```

## Subsystem convention

Each subsystem lives under `subsystems/<name>/` and owns **one SQLite DB**
(`data/<name>.db`) plus **one route prefix** in the web app (`/<name>`).
`catalog` is implemented; `benchmark` is a stub. Adding a subsystem = create the
package, add a `routes_<name>.py`, register it in `web/app.py`, register its
scheduled job in `scheduler.py`.

## Crawl strategy

Full re-fetch + upsert every run (idempotent). ~1400 models finish in ~2s on
the wire because `huggingface_hub` streams gzipped pages and each model is
already fully populated by `list_models(full=True)`. Models absent from the
latest listing are marked `gone=1` (not deleted) — historical rows remain
queryable via `include_gone=1`.

## Schema (catalog.db)

- `models`             — one row per `unsloth/<name>` repo
- `quant_variants`     — per-quant size estimate (Q4_K_M, BF16, …)
- `model_categories`   — many-to-many (model × category)
- `crawl_runs`         — append-only journal of crawler executions
- `model_readmes`      — lazy README cache for the detail page

See `../prompt.txt` for the column lists.

## Freshness filter caveat

The HuggingFace **listing** endpoint does not return `createdAt` — only
`lastModified`. The `max_age_days` filter therefore uses
`COALESCE(created_at, last_modified)`. If you later enrich individual models
via `model_info()` (which does populate `createdAt`), the filter sharpens
automatically without a schema change.

## Quant sizes

Per-quant bytes are theoretical estimates: `params_b * 1e9 * bits_per_param / 8`
from a static bpp table in `classify.py`. To replace them with real sizes, set
`FETCH_SIZES=1` — the crawler then HEAD-probes every `.gguf` URL (≈7K extra
requests per crawl). Off by default.

## Why FastAPI + HTMX (and not a SPA)

One process, no npm toolchain, no API/schema duplication. Filters submit via
HTMX (`hx-get` on the form), the server returns a `<tbody>` fragment, and the
browser swaps just that node. Same code path serves the page and the API, so
`curl` and the UI stay in lockstep.

## Why APScheduler in-process

For ~1400 models a full crawl is ~2s — there is no need for a separate worker
container or queue. The scheduler runs in a daemon thread inside uvicorn and is
started/stopped by the FastAPI lifespan handler. If a future subsystem makes
the workload heavy, the job can be moved into its own container without
changing the storage contract.
