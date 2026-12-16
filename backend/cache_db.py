"""SQLite cache for analyzed DoomFilter timelines.

The cache lives next to the backend code as ``doomfilter.db`` by default.
``DOOMFILTER_DB_PATH`` takes precedence, then ``DB_PATH`` (used by
docker-compose to point at the persistent ``doomcheck_data`` volume).

Cache keys are canonicalized URLs (see :func:`canonicalize_url`) so the
same video submitted as ``youtu.be/<id>?t=5``, ``/shorts/<id>``, etc. shares
one entry. Entries expire after ``CACHE_TTL_HOURS`` (default 24); timelines
with no triggers use the shorter ``EMPTY_CACHE_TTL_MINUTES`` (default 30) so
transient search/LLM misses are not frozen forever.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BACKEND_DIR / "doomfilter.db"

_init_lock = threading.Lock()
_initialized_paths: set[str] = set()

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {"youtu.be", "youtube.com", "youtube-nocookie.com"}
_X_HOSTS = {"x.com", "twitter.com"}
_INSTAGRAM_HOSTS = {"instagram.com", "instagr.am"}


def get_db_path() -> Path:
    """Return the active database path.

    Precedence: ``DOOMFILTER_DB_PATH`` (tests/legacy), then ``DB_PATH``
    (docker-compose persistent volume), then ``backend/doomfilter.db``.
    """
    raw = os.getenv("DOOMFILTER_DB_PATH", "").strip() or os.getenv("DB_PATH", "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_DB_PATH


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    return value if math.isfinite(value) else float(default)


def get_cache_ttl_hours() -> float:
    """TTL for non-empty cached timelines in hours (default 24, min 0)."""
    return max(0.0, _env_float("CACHE_TTL_HOURS", 24.0))


def get_empty_cache_ttl_minutes() -> float:
    """TTL for cached timelines with no triggers, in minutes (default 30)."""
    return max(0.0, _env_float("EMPTY_CACHE_TTL_MINUTES", 30.0))


def _host_kind(host: str) -> str | None:
    for suffix, kind in (
        ("youtube.com", "youtube"),
        ("youtube-nocookie.com", "youtube"),
        ("youtu.be", "youtube"),
        ("x.com", "x"),
        ("twitter.com", "x"),
        ("instagram.com", "instagram"),
        ("instagr.am", "instagram"),
    ):
        if host == suffix or host.endswith("." + suffix):
            return kind
    return None


def canonicalize_url(url: str) -> str:
    """Normalize a video URL to a stable cache key (idempotent).

    - YouTube: every variant (watch/youtu.be/shorts/live/embed/v, any host)
      becomes ``https://www.youtube.com/watch?v=<video_id>``.
    - X/Twitter: host normalized to ``https://x.com``, query/fragment dropped.
    - Instagram: ``https://www.instagram.com/<kind>/<id>`` with ``reels``
      folded to ``reel`` and query/fragment/trailing-slash differences dropped.
    - Anything else: scheme/host lowercased, fragment and ``utm_*`` params
      dropped, trailing slash trimmed (except root). Unparseable input is
      returned stripped, unchanged.
    """
    raw = (url or "").strip()
    if not raw:
        return raw
    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return raw

    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or "/"
    parts = [part for part in path.split("/") if part]
    kind = _host_kind(host)

    if kind == "youtube":
        video_id = ""
        if host == "youtu.be" or host.endswith(".youtu.be"):
            video_id = parts[0] if parts else ""
        elif path.startswith("/watch"):
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
        elif parts and parts[0] in {"shorts", "live", "embed", "v"} and len(parts) >= 2:
            video_id = parts[1]
        if _YOUTUBE_ID_RE.fullmatch(video_id or ""):
            return f"https://www.youtube.com/watch?v={video_id}"
        # Unusable YouTube URL: fall through to generic normalization.

    if kind == "x":
        clean_path = path.rstrip("/") or "/"
        clean_path = re.sub(r"/statuses/", "/status/", clean_path, flags=re.IGNORECASE)
        return f"https://x.com{clean_path}"

    if kind == "instagram" and len(parts) >= 2:
        section = parts[0].lower()
        if section == "reels":
            section = "reel"
        if section in {"reel", "p", "tv"}:
            return f"https://www.instagram.com/{section}/{parts[1]}"

    # Generic: keep path/query, drop fragment + tracking params.
    query_items = [
        (key, value)
        for key, values in parse_qs(parsed.query, keep_blank_values=True).items()
        if not key.lower().startswith("utm_")
        for value in values
    ]
    query = urlencode(query_items)
    clean_path = path.rstrip("/") or "/"
    base = f"{parsed.scheme.lower()}://{host}{clean_path}"
    return f"{base}?{query}" if query else base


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


def _parse_iso_epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _migrate_created_epoch(connection: sqlite3.Connection) -> None:
    """Add/backfill the ``created_epoch`` column on pre-existing databases."""
    columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(analyses)").fetchall()
    }
    if "created_epoch" not in columns:
        connection.execute("ALTER TABLE analyses ADD COLUMN created_epoch REAL")
    rows = connection.execute(
        "SELECT url, created_at, updated_at FROM analyses WHERE created_epoch IS NULL"
    ).fetchall()
    for row in rows:
        epoch = _parse_iso_epoch(row["created_at"]) or _parse_iso_epoch(row["updated_at"])
        if epoch is None:
            epoch = time.time()
        connection.execute(
            "UPDATE analyses SET created_epoch = ? WHERE url = ?", (epoch, row["url"])
        )


def init_db() -> None:
    """Create/migrate the analyses table once per database path (idempotent)."""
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
            _migrate_created_epoch(connection)
        _initialized_paths.add(key)


def get_failed_cache_ttl_hours() -> float:
    """TTL (hours) for timelines whose forensics FAILED but fact-checks hit."""
    return max(0.0, _env_float("FAILED_CACHE_TTL_HOURS", 2.0))


def _effective_ttl_seconds(timeline: dict[str, Any]) -> float:
    triggers = timeline.get("triggers")
    if isinstance(triggers, list) and len(triggers) == 0:
        return get_empty_cache_ttl_minutes() * 60.0
    analysis = timeline.get("deepfake_analysis") or {}
    if isinstance(analysis, dict) and str(analysis.get("status") or "") == "FAILED":
        # Valid fact-checks with failed forensics: short TTL so forensics
        # retries soon, but repeat scans stay instant meanwhile.
        return get_failed_cache_ttl_hours() * 3600.0
    return get_cache_ttl_hours() * 3600.0


def get_cached_timeline(url: str) -> dict[str, Any] | None:
    """Return a fresh cached timeline for the canonical URL, else ``None``.

    Expired entries (per ``CACHE_TTL_HOURS`` / ``EMPTY_CACHE_TTL_MINUTES``)
    are deleted lazily and reported as a miss so the caller rescans.
    """
    init_db()
    key = canonicalize_url(url)
    try:
        with _connection() as connection:
            row = connection.execute(
                "SELECT timeline_json, created_at, created_epoch FROM analyses WHERE url = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            try:
                timeline = json.loads(row["timeline_json"])
            except (TypeError, json.JSONDecodeError):
                return None
            if not isinstance(timeline, dict):
                return None
            created_epoch = row["created_epoch"]
            age_base = (
                float(created_epoch)
                if isinstance(created_epoch, (int, float)) and math.isfinite(float(created_epoch))
                else _parse_iso_epoch(row["created_at"])
            )
            if age_base is not None:
                age = time.time() - age_base
                if age < 0:
                    age = 0.0
                if age > _effective_ttl_seconds(timeline):
                    connection.execute("DELETE FROM analyses WHERE url = ?", (key,))
                    return None
            return timeline
    except sqlite3.Error:
        return None


def save_timeline(url: str, timeline: dict[str, Any]) -> None:
    """Insert or replace the cached timeline under the canonical URL key."""
    init_db()
    key = canonicalize_url(url)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    epoch = time.time()
    payload = json.dumps(timeline, ensure_ascii=False, separators=(",", ":"))
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO analyses (url, timeline_json, created_at, updated_at, created_epoch)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                timeline_json = excluded.timeline_json,
                updated_at = excluded.updated_at,
                created_epoch = excluded.created_epoch
            """,
            (key, payload, now, now, epoch),
        )
