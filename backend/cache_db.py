"""SQLite cache for analyzed DoomFilter timelines.

The cache lives next to the backend code as ``doomfilter.db`` by default. Set
``DOOMFILTER_DB_PATH`` to override the location (useful for tests or containers).
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BACKEND_DIR / "doomfilter.db"

_init_lock = threading.Lock()
_initialized_paths: set[str] = set()


def get_db_path() -> Path:
    """Return the active database path, honouring ``DOOMFILTER_DB_PATH``."""
    raw = os.getenv("DOOMFILTER_DB_PATH", "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_DB_PATH


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 15000")
    return connection


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    connection = _connect(get_db_path())
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    """Create the analyses table once per database path (idempotent + thread-safe)."""
    path = get_db_path()
    key = str(path.resolve())
    with _init_lock:
        if key in _initialized_paths and path.exists():
            return
        with _connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    url TEXT PRIMARY KEY,
                    timeline_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_analyses_updated_at ON analyses (updated_at)"
            )
        _initialized_paths.add(key)


def get_cached_timeline(url: str) -> dict[str, Any] | None:
    """Return a cached timeline for ``url`` or ``None`` on a miss/corrupt row."""
    init_db()
    try:
        with _connection() as connection:
            row = connection.execute(
                "SELECT timeline_json FROM analyses WHERE url = ?", (url,)
            ).fetchone()
    except sqlite3.Error:
        return None

    if row is None:
        return None
    try:
        timeline = json.loads(row["timeline_json"])
    except (TypeError, json.JSONDecodeError):
        return None
    return timeline if isinstance(timeline, dict) else None


def save_timeline(url: str, timeline: dict[str, Any]) -> None:
    """Insert or replace the cached timeline for ``url``."""
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = json.dumps(timeline, ensure_ascii=False, separators=(",", ":"))
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO analyses (url, timeline_json, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                timeline_json = excluded.timeline_json,
                updated_at = excluded.updated_at
            """,
            (url, payload, now, now),
        )
