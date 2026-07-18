"""SQLite schema, migrations, and connection helpers for the catalog DB.

One .db per subsystem (convention). WAL mode for concurrent reader (web) and
single writer (crawler). Migrations are forward-only, versioned in PRAGMA
user_version.

Schema overview:
    models              — one row per `unsloth/<name>` repo
    quant_variants      — per-quant size estimate (BF16, Q4_K_M, ...)
    model_categories    — many-to-many (model × category)
    crawl_runs          — append-only log of crawler executions
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from subsystems.catalog.classify import ClassifiedModel, QuantVariant, serialize_for_db

SCHEMA_VERSION = 1

# DDL — kept in one place so migrations stay readable.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id                TEXT PRIMARY KEY,           -- 'unsloth/<name>'
    name              TEXT NOT NULL,
    repo_url          TEXT NOT NULL,
    pipeline_tag      TEXT,
    family            TEXT,
    base_model        TEXT,
    params_b          REAL,                       -- billions of params
    size_bucket       TEXT,                       -- '27B', '1.5B', ...
    arch              TEXT,
    context_length    INTEGER,
    license           TEXT,
    downloads         INTEGER NOT NULL DEFAULT 0,
    likes             INTEGER NOT NULL DEFAULT 0,
    trending_score    REAL,
    gated             INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT,                       -- ISO timestamp from HF
    last_modified     TEXT,
    first_seen_at     TEXT NOT NULL,              -- our local timestamp
    last_seen_at      TEXT NOT NULL,
    gone              INTEGER NOT NULL DEFAULT 0, -- 1 = disappeared from HF listing
    gguf_total_bytes  INTEGER,
    raw_json          TEXT                         -- full classified snapshot, debug
);

CREATE INDEX IF NOT EXISTS idx_models_family        ON models(family);
CREATE INDEX IF NOT EXISTS idx_models_pipeline_tag  ON models(pipeline_tag);
CREATE INDEX IF NOT EXISTS idx_models_params_b      ON models(params_b);
CREATE INDEX IF NOT EXISTS idx_models_created_at    ON models(created_at);
CREATE INDEX IF NOT EXISTS idx_models_last_seen_at  ON models(last_seen_at);
CREATE INDEX IF NOT EXISTS idx_models_gone          ON models(gone);

CREATE TABLE IF NOT EXISTS quant_variants (
    model_id        TEXT NOT NULL,
    quant           TEXT NOT NULL,
    bits_per_param  REAL NOT NULL,
    est_bytes       INTEGER,
    file_path       TEXT,
    PRIMARY KEY (model_id, quant),
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_qv_quant ON quant_variants(quant);

CREATE TABLE IF NOT EXISTS model_categories (
    model_id  TEXT NOT NULL,
    category  TEXT NOT NULL,
    PRIMARY KEY (model_id, category),
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_mc_category ON model_categories(category);

CREATE TABLE IF NOT EXISTS crawl_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL,             -- 'running' | 'ok' | 'error'
    models_seen     INTEGER NOT NULL DEFAULT 0,
    models_added    INTEGER NOT NULL DEFAULT 0,
    models_updated  INTEGER NOT NULL DEFAULT 0,
    models_gone     INTEGER NOT NULL DEFAULT 0,
    error           TEXT
);

-- README cache for the model detail page. Populated lazily on first view.
CREATE TABLE IF NOT EXISTS model_readmes (
    model_id        TEXT PRIMARY KEY,
    readme_md       TEXT,                      -- raw markdown from HF
    fetched_at      TEXT NOT NULL,
    fetch_error     TEXT                       -- non-null if last fetch failed
);
"""

# Thread-local connection cache keyed by absolute DB path. Each thread keeps
# at most one open Connection per database file, so the web handler pool and
# the crawler thread don't share cursors. Different files get different
# connections (important for tests with per-test tmp dirs).
_local = threading.local()


# ---------------------------------------------------------------------------
# Connection / migration
# ---------------------------------------------------------------------------


def db_path(data_dir: str | Path) -> Path:
    return Path(data_dir).resolve() / "catalog.db"


def connect(data_dir: str | Path) -> sqlite3.Connection:
    """Open (or reuse) a thread-local connection to catalog.db, applying PRAGMAs.

    Connections are cached per (thread, absolute path) so repeated calls for the
    same data_dir reuse one connection, while different paths get their own.
    """
    path = db_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = getattr(_local, "conns", None)
    if cache is None:
        cache = {}
        _local.conns = cache
    conn = cache.get(str(path))
    if conn is None:
        conn = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        cache[str(path)] = conn
    return conn


def close_threadlocal() -> None:
    """Close every cached connection in the current thread (mainly for tests)."""
    cache = getattr(_local, "conns", None)
    if cache:
        for conn in cache.values():
            conn.close()
        cache.clear()


def init_schema(data_dir: str | Path) -> None:
    """Apply schema and run pending forward migrations.

    SCHEMA_SQL uses CREATE TABLE IF NOT EXISTS throughout, so re-running on an
    existing DB is safe and will add any new tables introduced in later
    migrations. The PRAGMA user_version is bumped for diagnostics only.
    """
    conn = connect(data_dir)
    conn.executescript(SCHEMA_SQL)
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


# ---------------------------------------------------------------------------
# Crawler-facing writes
# ---------------------------------------------------------------------------


def start_crawl_run(data_dir: str | Path, started_at: str) -> int:
    conn = connect(data_dir)
    cur = conn.execute(
        "INSERT INTO crawl_runs(started_at, status) VALUES (?, 'running')",
        (started_at,),
    )
    return int(cur.lastrowid)


def finish_crawl_run(
    data_dir: str | Path,
    run_id: int,
    *,
    finished_at: str,
    status: str,
    models_seen: int,
    models_added: int,
    models_updated: int,
    models_gone: int,
    error: str | None = None,
) -> None:
    conn = connect(data_dir)
    conn.execute(
        """
        UPDATE crawl_runs
           SET finished_at=?, status=?, models_seen=?, models_added=?,
               models_updated=?, models_gone=?, error=?
         WHERE id=?
        """,
        (
            finished_at, status, models_seen, models_added,
            models_updated, models_gone, error, run_id,
        ),
    )


def upsert_model(data_dir: str | Path, cm: ClassifiedModel, seen_at: str) -> str:
    """Insert a new model or update an existing one. Returns 'added' | 'updated'.

    On update we keep first_seen_at from the prior row and clear `gone=0`.
    Quant variants and categories are replaced wholesale (delete+insert inside
    a transaction).
    """
    conn = connect(data_dir)
    raw_blob = json.dumps(serialize_for_db(cm), ensure_ascii=False)

    existing = conn.execute(
        "SELECT first_seen_at FROM models WHERE id=?", (cm.id,)
    ).fetchone()

    with conn:  # transaction (isolation_level=None + explicit BEGIN)
        conn.execute(
            """
            INSERT INTO models (
                id, name, repo_url, pipeline_tag, family, base_model,
                params_b, size_bucket, arch, context_length, license,
                downloads, likes, trending_score, gated,
                created_at, last_modified, first_seen_at, last_seen_at,
                gguf_total_bytes, raw_json
            ) VALUES (
                ?,?,?,?, ?,?, ?,?,?,?, ?, ?,?,?,?, ?,?,?,?, ?,?
            )
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                repo_url=excluded.repo_url,
                pipeline_tag=excluded.pipeline_tag,
                family=excluded.family,
                base_model=excluded.base_model,
                params_b=excluded.params_b,
                size_bucket=excluded.size_bucket,
                arch=excluded.arch,
                context_length=excluded.context_length,
                license=excluded.license,
                downloads=excluded.downloads,
                likes=excluded.likes,
                trending_score=excluded.trending_score,
                gated=excluded.gated,
                created_at=excluded.created_at,
                last_modified=excluded.last_modified,
                last_seen_at=excluded.last_seen_at,
                gone=0,
                gguf_total_bytes=excluded.gguf_total_bytes,
                raw_json=excluded.raw_json
            """,
            (
                cm.id, cm.name, cm.repo_url, cm.pipeline_tag, cm.family, cm.base_model,
                cm.params_b, cm.size_bucket, cm.arch, cm.context_length, cm.license,
                cm.downloads, cm.likes, cm.trending_score, int(cm.gated),
                cm.created_at, cm.last_modified,
                existing["first_seen_at"] if existing else seen_at,
                seen_at,
                cm.gguf_total_bytes, raw_blob,
            ),
        )
        # Replace children
        conn.execute("DELETE FROM quant_variants WHERE model_id=?", (cm.id,))
        conn.execute("DELETE FROM model_categories WHERE model_id=?", (cm.id,))
        _insert_quants(conn, cm.id, cm.quant_variants)
        _insert_categories(conn, cm.id, cm.categories)

    return "updated" if existing else "added"


def _insert_quants(conn: sqlite3.Connection, model_id: str, quants: Iterable[QuantVariant]) -> None:
    rows = [
        (model_id, q.quant, q.bits_per_param, q.est_bytes, q.file_path)
        for q in quants
    ]
    if rows:
        conn.executemany(
            "INSERT INTO quant_variants(model_id, quant, bits_per_param, est_bytes, file_path) "
            "VALUES (?,?,?,?,?)",
            rows,
        )


def _insert_categories(conn: sqlite3.Connection, model_id: str, cats: Iterable[str]) -> None:
    rows = [(model_id, c) for c in cats]
    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO model_categories(model_id, category) VALUES (?,?)",
            rows,
        )


def mark_missing_as_gone(
    data_dir: str | Path, *, seen_ids: list[str], now: str
) -> int:
    """Set gone=1 on every model NOT in `seen_ids` and currently gone=0.

    Returns count of newly marked gone.
    """
    conn = connect(data_dir)
    if not seen_ids:
        # All models disappeared — extreme edge case, still mark all gone.
        cur = conn.execute(
            "UPDATE models SET gone=1, last_seen_at=? WHERE gone=0", (now,)
        )
        return cur.rowcount or 0
    # Build a parameterized placeholder list and use NOT IN.
    placeholders = ",".join("?" for _ in seen_ids)
    cur = conn.execute(
        f"""
        UPDATE models
           SET gone=1, last_seen_at=?
         WHERE gone=0
           AND id NOT IN ({placeholders})
        """,
        (now, *seen_ids),
    )
    return cur.rowcount or 0


# ---------------------------------------------------------------------------
# Read helpers (for queries.py + tests)
# ---------------------------------------------------------------------------


def count_models(data_dir: str | Path, *, include_gone: bool = False) -> int:
    conn = connect(data_dir)
    sql = "SELECT COUNT(*) FROM models"
    if not include_gone:
        sql += " WHERE gone=0"
    return int(conn.execute(sql).fetchone()[0])


def fetch_model(data_dir: str | Path, model_id: str) -> dict[str, Any] | None:
    conn = connect(data_dir)
    row = conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    return dict(row) if row else None


def fetch_last_crawl(data_dir: str | Path) -> dict[str, Any] | None:
    conn = connect(data_dir)
    row = conn.execute(
        "SELECT * FROM crawl_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# README cache (lazy-populated by the detail page)
# ---------------------------------------------------------------------------


def get_cached_readme(data_dir: str | Path, model_id: str) -> dict[str, Any] | None:
    conn = connect(data_dir)
    row = conn.execute(
        "SELECT model_id, readme_md, fetched_at, fetch_error "
        "FROM model_readmes WHERE model_id=?",
        (model_id,),
    ).fetchone()
    return dict(row) if row else None


def put_cached_readme(
    data_dir: str | Path,
    model_id: str,
    *,
    readme_md: str | None,
    fetched_at: str,
    fetch_error: str | None = None,
) -> None:
    """Insert or refresh the README cache entry for one model."""
    conn = connect(data_dir)
    conn.execute(
        """
        INSERT INTO model_readmes(model_id, readme_md, fetched_at, fetch_error)
        VALUES (?,?,?,?)
        ON CONFLICT(model_id) DO UPDATE SET
            readme_md=excluded.readme_md,
            fetched_at=excluded.fetched_at,
            fetch_error=excluded.fetch_error
        """,
        (model_id, readme_md, fetched_at, fetch_error),
    )
