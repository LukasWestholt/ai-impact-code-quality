"""Permanent, on-disk caching and tidy-data table I/O.

The goal is that a 2nd/3rd run does near-zero git clones and container runs:

* :class:`Store` is a SQLite-backed cache that **never expires**. It holds three
  kinds of entry:
    - generic key/value (API responses, resolved metadata) by
      ``(namespace, key)``;
    - **measurements** keyed by ``(repo_id, commit_hash, tool, image_tag)``:
      commit hashes are immutable, so identical commits hit across runs and
      skip the container measurement entirely;
    - **fuzzy date** entries keyed by ``(namespace, repo_id, subkey)`` plus a
      target date, served back when a later lookup's date is within a
      tolerance (default ±28 days), so a slightly shifted treatment date still
      resolves to the same commit and hits the measurement cache.

* :func:`write_table` / :func:`read_table` persist the ``repos`` / ``snapshots``
  / ``stats`` tables as both Parquet and CSV under ``data/tables/``: the
  publishable, tidy dataset.

SQLite is opened in WAL mode with a busy timeout so the thread pool (pipeline)
and process pool (measurement) can read/write concurrently; each process should
construct its own :class:`Store`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _REPO_ROOT / "data"
TABLES_DIR = DATA_DIR / "tables"
CACHE_DIR = DATA_DIR / "cache"
DEFAULT_DB_PATH = CACHE_DIR / "cache.db"

FUZZY_TOLERANCE_DAYS = 28

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    namespace  TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE TABLE IF NOT EXISTS measurements (
    repo_id     TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    tool        TEXT NOT NULL,
    image_tag   TEXT NOT NULL,
    value       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (repo_id, commit_hash, tool, image_tag)
);
CREATE TABLE IF NOT EXISTS date_cache (
    namespace  TEXT NOT NULL,
    repo_id    TEXT NOT NULL,
    subkey     TEXT NOT NULL,
    target_ord INTEGER NOT NULL,
    value      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS date_cache_lookup
    ON date_cache (namespace, repo_id, subkey);
"""


def _now() -> str:
    return datetime.now().astimezone().isoformat()


class Store:
    """A permanent SQLite cache plus measurement and fuzzy-date stores.

    Each thread gets its own connection (sqlite3 connections are not safe to
    share across threads); WAL mode allows concurrent readers and serialises
    writers, and a busy timeout absorbs write contention. Safe for both the
    thread pool (filter/measure) and process pools.
    """

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        """Open (creating if needed) the cache database at *db_path*."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._local = threading.local()
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path, check_same_thread=False, isolation_level=None
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return this thread's connection, creating it on first use."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
        return conn

    # -- generic key/value -------------------------------------------------
    def get(self, namespace: str, key: str) -> str | None:
        """Return the cached string for ``(namespace, key)`` or None."""
        cur = self._conn.execute(
            "SELECT value FROM kv WHERE namespace=? AND key=?",
            (namespace, key),
        )
        row = cur.fetchone()
        return row[0] if row else None

    def set(self, namespace: str, key: str, value: str) -> None:
        """Store *value* for ``(namespace, key)`` permanently."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv VALUES (?, ?, ?, ?)",
                (namespace, key, value, _now()),
            )

    def get_json(self, namespace: str, key: str) -> Any | None:  # noqa: ANN401
        """Return a JSON-decoded cached value, or None if absent."""
        raw = self.get(namespace, key)
        return json.loads(raw) if raw is not None else None

    def set_json(self, namespace: str, key: str, value: Any) -> None:  # noqa: ANN401
        """Store a JSON-encodable *value* for ``(namespace, key)``."""
        self.set(namespace, key, json.dumps(value))

    # -- measurement cache -------------------------------------------------
    def get_measurement(
        self, repo_id: str, commit_hash: str, tool: str, image_tag: str
    ) -> dict[str, Any] | None:
        """Return a cached tool measurement for an exact commit, or None."""
        cur = self._conn.execute(
            "SELECT value FROM measurements "
            "WHERE repo_id=? AND commit_hash=? AND tool=? AND image_tag=?",
            (repo_id, commit_hash, tool, image_tag),
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def set_measurement(
        self,
        repo_id: str,
        commit_hash: str,
        tool: str,
        image_tag: str,
        value: dict[str, Any],
    ) -> None:
        """Persist a tool measurement for an exact commit."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO measurements VALUES (?, ?, ?, ?, ?, ?)",
                (
                    repo_id,
                    commit_hash,
                    tool,
                    image_tag,
                    json.dumps(value),
                    _now(),
                ),
            )

    # -- fuzzy date cache --------------------------------------------------
    def get_fuzzy(
        self,
        namespace: str,
        repo_id: str,
        subkey: str,
        target: date,
        tolerance_days: int = FUZZY_TOLERANCE_DAYS,
    ) -> Any | None:  # noqa: ANN401
        """Return the nearest cached value whose date is within tolerance."""
        target_ord = target.toordinal()
        cur = self._conn.execute(
            "SELECT value, target_ord FROM date_cache "
            "WHERE namespace=? AND repo_id=? AND subkey=? "
            "AND ABS(target_ord - ?) <= ? "
            "ORDER BY ABS(target_ord - ?) LIMIT 1",
            (
                namespace,
                repo_id,
                subkey,
                target_ord,
                tolerance_days,
                target_ord,
            ),
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def set_fuzzy(
        self,
        namespace: str,
        repo_id: str,
        subkey: str,
        target: date,
        value: Any,  # noqa: ANN401
    ) -> None:
        """Store a date-keyed value for later fuzzy (±tolerance) lookup."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO date_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    namespace,
                    repo_id,
                    subkey,
                    target.toordinal(),
                    json.dumps(value),
                    _now(),
                ),
            )

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()


_store_singleton: Store | None = None


def get_store() -> Store:
    """Return a process-local singleton :class:`Store` (one DB connection)."""
    global _store_singleton  # noqa: PLW0603
    if _store_singleton is None:
        _store_singleton = Store()
    return _store_singleton


# ---------------------------------------------------------------------------
# Tidy-data table I/O (Parquet + CSV): the publishable dataset
# ---------------------------------------------------------------------------


def write_table(df: pd.DataFrame, name: str) -> None:
    """Write *df* to ``data/tables/<name>.parquet`` and ``.csv``."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLES_DIR / f"{name}.parquet", index=False)
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)


def read_table(name: str) -> pd.DataFrame | None:
    """Read ``data/tables/<name>.parquet`` if it exists, else None."""
    path = TABLES_DIR / f"{name}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)
