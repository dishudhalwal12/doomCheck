"""Timestamped transcript extraction for YouTube, X/Twitter, and Instagram.

YouTube prefers real captions through ``youtube-transcript-api`` (v1.x), then a
signed ``timedtext`` track fetch modelled on live-fact-checker's MAIN-world
extraction: read the freshest player-response caption tracks, preserve the
signed ``baseUrl`` exactly, append ``fmt=json3`` only when missing, and parse
JSON3 (or XML). An extension-supplied trusted timedtext fallback (fetched in
the page context, where YouTube signatures are valid) is tried next. Otherwise
- and for every X/Twitter or Instagram link - yt-dlp downloads the smallest
audio-only stream into a temp folder and faster-whisper produces timestamped
segments. The temp folder is always removed.
"""

from __future__ import annotations

import copy
import html
import inspect
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import parse_qs, urlencode, urlparse

from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL

try:  # Running from backend/ (tests, uvicorn main:app --app-dir backend)
    from ytdlp_utils import apply_alternate_youtube_client, apply_ytdlp_options
except ImportError:  # Running as a package (uvicorn backend.main:app)
    from .ytdlp_utils import apply_alternate_youtube_client, apply_ytdlp_options  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any | None = None
# Hard ceilings so one scan can never freeze the backend behind the shared
# Whisper lock: transcription itself stops after _WHISPER_MAX_SECONDS of
# wall clock (checked between yielded segments), lock waits are timed
# (with live warn heartbeats) instead of blocking forever, and each
# yt-dlp audio download attempt is bounded by _YTDLP_DOWNLOAD_TIMEOUT_SEC.
_WHISPER_MAX_SECONDS = 60.0
_WHISPER_LOCK_TIMEOUT_SEC = 120.0
_YTDLP_DOWNLOAD_TIMEOUT_SEC = 25.0
# Anti-repetition-loop kwargs for faster-whisper: without these, long
# audio can degenerate into repeated-phrase loops that burn minutes.
_WHISPER_ANTI_LOOP_KWARGS: dict[str, Any] = {
    "condition_on_previous_text": False,
    "no_speech_threshold": 0.6,
    "compression_ratio_threshold": 2.4,
    "repetition_penalty": 1.1,
}
# Ephemeral IP-block memory: after youtube-transcript-api reports an
# IP-level block, skip the doomed ~2s caption-API probe on later scans
# for a few minutes and go straight to browser hint / MPS Whisper.
# This caches NO scan results — only the block timestamp.
_CAPTION_IP_BLOCKED_UNTIL = 0.0
_CAPTION_IP_BLOCK_TTL_SEC = 300.0


def _caption_ip_blocked_recently() -> bool:
    return time.monotonic() < _CAPTION_IP_BLOCKED_UNTIL


def _remember_caption_ip_block() -> None:
    global _CAPTION_IP_BLOCKED_UNTIL
    _CAPTION_IP_BLOCKED_UNTIL = time.monotonic() + _CAPTION_IP_BLOCK_TTL_SEC
_YOUTUBE_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
MAX_FALLBACK_SEGMENTS = 8000
# Pin the default faster-whisper snapshot so the Docker image bakes and loads
# the exact same model revision as local runs (PR #3).
WHISPER_MODEL_REVISIONS = {
    "base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    "Systran/faster-whisper-base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
}


class TranscriptError(RuntimeError):
    """Base error for transcript extraction."""


class UnsupportedUrlError(TranscriptError):
    """The URL is not a supported single-video link."""


class TranscriptUnavailableError(TranscriptError):
    """No transcript could be obtained for a supported link."""


class TranscriptSegment(TypedDict):
    start: float
    end: float
    text: str


def classify_video_url(url: str) -> tuple[str, str | None]:
    """Validate ``url`` and return ``(platform, youtube_video_id)``.

    Raises ``UnsupportedUrlError`` with a user-facing reason when the link is not
    a YouTube video, an X/Twitter status, or an Instagram reel/post/TV link.
    """

    raw = (url or "").strip()
    if not raw:
        raise UnsupportedUrlError("No video URL was provided.")

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise UnsupportedUrlError("The video URL must start with http:// or https://.")

    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or "/"
    parts = [part for part in path.split("/") if part]

    if host in {"youtu.be", "www.youtu.be", "m.youtu.be"}:
        candidate = parts[0] if parts else ""
        if not YOUTUBE_ID_RE.fullmatch(candidate):
            raise UnsupportedUrlError("Could not find a valid YouTube video ID in that youtu.be link.")
        return "youtube", candidate

    if (
        host == "youtube.com"
        or host.endswith(".youtube.com")
        or host == "youtube-nocookie.com"
        or host.endswith(".youtube-nocookie.com")
    ):
        candidate = ""
        if path == "/watch" or path.startswith("/watch/"):
            candidate = (parse_qs(parsed.query).get("v") or [""])[0]
        elif parts and parts[0] in {"shorts", "live", "embed", "v"} and len(parts) >= 2:
            candidate = parts[1]
        if not YOUTUBE_ID_RE.fullmatch(candidate):
            raise UnsupportedUrlError(
                "That YouTube link does not point to a single video "
                "(use a watch, Shorts, live, or youtu.be link)."
            )
        return "youtube", candidate

    if host == "x.com" or host.endswith(".x.com") or host == "twitter.com" or host.endswith(".twitter.com"):
        if not re.search(r"/(?:status|statuses)/[^/]+", path, flags=re.IGNORECASE):
            raise UnsupportedUrlError(
                "That X/Twitter link does not point to an individual video post (expected /status/...)."
            )
        return "x", None

    if (
        host == "instagram.com"
        or host.endswith(".instagram.com")
        or host == "instagr.am"
        or host.endswith(".instagr.am")
    ):
        if not re.match(r"^/(?:reel|reels|p|tv)/[^/]+", path, flags=re.IGNORECASE):
            raise UnsupportedUrlError(
                "That Instagram link does not point to a reel, video post, or IGTV link "
                "(expected /reel/..., /p/..., or /tv/...)."
            )
        return "instagram", None

    raise UnsupportedUrlError(
        "Unsupported URL. DoomFilter supports YouTube, X/Twitter, and Instagram video links."
    )


def fetch_transcript(
    url: str, fallback_segments: Sequence[dict[str, Any]] | None = None
) -> list[TranscriptSegment]:
    """Return timestamped transcript segments for a supported video URL.

    ``fallback_segments`` is an optional *trusted* extension-supplied transcript
    (for example signed timedtext segments fetched in the YouTube page
    context). It is used only after the backend's own caption paths fail and
    before the slower yt-dlp + Whisper download/transcription path.
    """
    segments, _source = fetch_transcript_with_source(url, fallback_segments)
    return segments


def _caption_density(segments: Sequence[TranscriptSegment]) -> dict[str, float]:
    """Speech-density metrics for a caption track.

    ``words_per_min`` is total words over the track span; ``max_gap_sec`` is
    the largest silence between consecutive segments (using the running max
    segment end, so rolling/overlapping ASR lines do not fake gaps).
    """
    if not segments:
        return {"words": 0.0, "words_per_min": 0.0, "max_gap_sec": 0.0, "duration_sec": 0.0, "segments": 0.0}
    words = 0
    max_gap = 0.0
    prev_end: float | None = None
    duration = 0.0
    for seg in sorted(segments, key=lambda item: float(item.get("start") or 0.0)):
        words += len(str(seg.get("text") or "").split())
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        duration = max(duration, end)
        if prev_end is not None:
            max_gap = max(max_gap, start - prev_end)
        prev_end = end if prev_end is None else max(prev_end, end)
    words_per_min = words / (duration / 60.0) if duration > 0 else 0.0
    return {
        "words": float(words),
        "words_per_min": words_per_min,
        "max_gap_sec": max_gap,
        "duration_sec": duration,
        "segments": float(len(segments)),
    }


def _is_sparse_caption_track(metrics: dict[str, float]) -> bool:
    """Sparse gate: only meaningful on longer videos (>120s)."""
    return float(metrics.get("duration_sec") or 0.0) > 120.0 and (
        float(metrics.get("words_per_min") or 0.0) < 55.0
        or float(metrics.get("max_gap_sec") or 0.0) > 45.0
    )


def _is_severely_sparse_caption_track(metrics: dict[str, float]) -> bool:
    """Severe gate for the Whisper rescue: almost no words at all."""
    return float(metrics.get("duration_sec") or 0.0) > 120.0 and float(metrics.get("words_per_min") or 0.0) < 35.0


def _sparse_whisper_fallback_enabled() -> bool:
    raw = os.getenv("SPARSE_CAPTION_WHISPER_FALLBACK", "true").strip().lower()
    return raw not in {"false", "0", "no", "off", ""}


def _log_caption_density(url: str, kind: str, metrics: dict[str, float]) -> None:
    logger.info(
        "Caption density for %s (%s): words_per_min=%.1f max_gap_sec=%.1f duration_sec=%.1f segments=%d words=%d.",
        url, kind,
        float(metrics.get("words_per_min") or 0.0),
        float(metrics.get("max_gap_sec") or 0.0),
        float(metrics.get("duration_sec") or 0.0),
        int(metrics.get("segments") or 0),
        int(metrics.get("words") or 0),
    )


def _fetch_youtube_captions_for_language(video_id: str, language: str) -> list[TranscriptSegment]:
    """Fetch one specific caption language track (for density comparisons)."""
    try:
        ytt_api = YouTubeTranscriptApi()
        segments = ytt_api.fetch(video_id, languages=[language]).to_raw_data()
    except Exception as exc:  # The library has several exception types.
        raise TranscriptUnavailableError(_friendly_youtube_error(exc)) from exc
    return _ytt_snippets_to_segments(segments)


def _healthy_browser_hint(
    fallback_segments: Sequence[dict[str, Any]] | None,
) -> list[TranscriptSegment] | None:
    """Sanitized browser hint when it qualifies as the instant first choice:
    at least 10 segments with healthy speech density. Below that it stays a
    last-resort rescue only (see main.py live-captions handling)."""
    hint = sanitize_transcript_segments(fallback_segments)
    if len(hint) < 10:
        return None
    metrics = _caption_density(hint)
    if float(metrics.get("words") or 0.0) < 20:
        return None
    duration = float(metrics.get("duration_sec") or 0.0)
    if duration > 0 and float(metrics.get("words_per_min") or 0.0) < 15.0:
        return None
    return hint


def _is_ip_blocked_caption_error(exc: BaseException) -> bool:
    """True when youtube-transcript-api reports an IP-level block.

    ``_friendly_youtube_error`` maps RequestBlocked/IpBlocked to the
    "blocked the caption request" wording; raw 403/429 text also counts.
    On a blocked IP, sparse-track and any-language retries are pointless.
    """
    message = str(exc or "").lower()
    return "blocked the caption request" in message or "ip blocked" in message or "403" in message or "429" in message


def _transcript_hint_or_whisper(
    url: str,
    caption_error: TranscriptUnavailableError | None,
    fallback_segments: Sequence[dict[str, Any]] | None,
    *,
    warn_callback: Any | None = None,
    video_title: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Extension-supplied trusted hint, else yt-dlp + faster-whisper."""
    trusted_fallback = sanitize_transcript_segments(fallback_segments)
    if trusted_fallback:
        logger.info(
            "Using %d extension-supplied transcript segment(s) for %s before Whisper fallback.",
            len(trusted_fallback),
            url,
        )
        _log_caption_density(url, "extension_hint", _caption_density(trusted_fallback))
        return trusted_fallback, "extension_hint"

    try:
        segments, whisper_source = _transcribe_media_url(
            url, warn_callback=warn_callback, video_title=video_title,
            cancel_event=cancel_event,
        )
        _log_caption_density(url, whisper_source, _caption_density(segments))
        return segments, whisper_source
    except TranscriptUnavailableError as exc:
        if caption_error is not None:
            raise TranscriptUnavailableError(
                f"{exc} YouTube captions were also unavailable: {caption_error}"
            ) from exc
        raise


def _fetch_youtube_transcript_fallbacks(
    url: str,
    video_id: str,
    caption_error: TranscriptUnavailableError | None,
    fallback_segments: Sequence[dict[str, Any]] | None,
    *,
    ip_blocked: bool = False,
    warn_callback: Any | None = None,
    video_title: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """yt-dlp subtitles, then signed timedtext, trusted hint, then Whisper.

    On an IP-level caption block those two caption retries burn ~13s on
    identical 429s, so ``ip_blocked=True`` short-circuits straight to the
    trusted hint / Whisper audio path.
    """
    if ip_blocked:
        logger.info(
            "IP-blocked caption path for %s: skipping yt-dlp subtitles and "
            "timedtext retries, going straight to hint/Whisper.",
            video_id,
        )
        return _transcript_hint_or_whisper(
            url, caption_error, fallback_segments, warn_callback=warn_callback,
            video_title=video_title, cancel_event=cancel_event,
        )
    try:
        segments = _fetch_ytdlp_subtitles(url)
        _log_caption_density(url, "yt_dlp_subtitles", _caption_density(segments))
        return segments, "yt_dlp_subtitles"
    except TranscriptUnavailableError as exc:
        logger.info(
            "yt-dlp subtitle fetch unavailable for %s (%s); trying signed timedtext fallback.",
            video_id,
            exc,
        )
        caption_error = TranscriptUnavailableError(
            f"{caption_error}; yt-dlp subtitles also failed: {exc}"
        )
    try:
        segments = _fetch_youtube_timedtext(video_id)
        _log_caption_density(url, "timedtext", _caption_density(segments))
        return segments, "timedtext"
    except TranscriptUnavailableError as exc:
        logger.info(
            "YouTube timedtext fallback unavailable for %s (%s); checking extension-supplied transcript.",
            video_id,
            exc,
        )
        caption_error = TranscriptUnavailableError(
            f"{caption_error}; timedtext fallback also failed: {exc}"
        )
    return _transcript_hint_or_whisper(
        url, caption_error, fallback_segments, warn_callback=warn_callback,
        video_title=video_title, cancel_event=cancel_event,
    )


def fetch_transcript_with_source(
    url: str,
    fallback_segments: Sequence[dict[str, Any]] | None = None,
    *,
    warn_callback: Any | None = None,
    video_title: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Like :func:`fetch_transcript`, plus which path produced the segments.

    Source is one of ``captions``, ``captions_any_language``, ``timedtext``,
    ``extension_hint`` (client-supplied), or ``whisper``. Callers use this to
    avoid persisting client-hint-derived results into the shared cache.
    """
    ip_blocked = False
    platform, video_id = classify_video_url(url)
    # Browser-first: a healthy extension-supplied transcript (>=10 segments)
    # wins instantly, skipping every Python-side YouTube caption call (and
    # its 403/slowness) entirely. There is no shared cache any more, so a
    # client hint cannot poison other users' scans.
    browser_hint = _healthy_browser_hint(fallback_segments)
    if browser_hint is not None:
        logger.info(
            "Browser-first transcript for %s: %d extension segment(s), skipping backend caption fetch.",
            url,
            len(browser_hint),
        )
        _log_caption_density(url, "extension_hint", _caption_density(browser_hint))
        return browser_hint, "extension_hint"
    caption_error: TranscriptUnavailableError | None = None

    if platform == "youtube" and video_id and _caption_ip_blocked_recently():
        logger.info(
            "Caption IP-block TTL active for %s: skipping caption probe, going straight to hint/Whisper.",
            video_id,
        )
        return _fetch_youtube_transcript_fallbacks(
            url, video_id,
            TranscriptUnavailableError("YouTube caption API IP-blocked (cached 5m TTL)."),
            fallback_segments, warn_callback=warn_callback,
            video_title=video_title, ip_blocked=True, cancel_event=cancel_event,
        )

    if platform == "youtube" and video_id:
        skip_any_language = False
        try:
            primary_segments = _fetch_youtube_captions(video_id)
            primary_metrics = _caption_density(primary_segments)
            _log_caption_density(url, "captions", primary_metrics)
            if not _is_sparse_caption_track(primary_metrics):
                return primary_segments, "captions"
            # Sparse first track: inspect other en/hi tracks only (never an
            # auto-translated any-language track, however dense) and keep
            # whichever carries the most speech per minute.
            logger.info(
                "Sparse captions for %s (words_per_min=%.1f, max_gap_sec=%.1f); inspecting other caption tracks.",
                url,
                float(primary_metrics.get("words_per_min") or 0.0),
                float(primary_metrics.get("max_gap_sec") or 0.0),
            )
            candidates: list[tuple[str, list[TranscriptSegment], dict[str, float]]] = [
                ("captions", primary_segments, primary_metrics)
            ]
            for language in ("hi", "en"):
                try:
                    alt_segments = _fetch_youtube_captions_for_language(video_id, language)
                except Exception as exc:  # noqa: BLE001 - try remaining tracks
                    logger.info(
                        "Caption track %s unavailable for %s (%s).", language, video_id, exc,
                    )
                    continue
                if alt_segments:
                    alt_metrics = _caption_density(alt_segments)
                    _log_caption_density(url, f"captions_{language}", alt_metrics)
                    candidates.append((f"captions_{language}", alt_segments, alt_metrics))
            best_kind, best_segments, best_metrics = max(
                candidates, key=lambda item: float(item[2].get("words_per_min") or 0.0)
            )
            if _is_severely_sparse_caption_track(best_metrics) and _sparse_whisper_fallback_enabled():
                caption_error = TranscriptUnavailableError(
                    "all caption tracks severely sparse "
                    f"(best words_per_min={float(best_metrics.get('words_per_min') or 0.0):.1f})"
                )
                skip_any_language = True
                logger.info(
                    "All caption tracks severely sparse for %s; trying timedtext/extension "
                    "hint, then yt-dlp + Whisper (SPARSE_CAPTION_WHISPER_FALLBACK=true).",
                    url,
                )
            else:
                return best_segments, best_kind
        except TranscriptUnavailableError as exc:
            caption_error = exc
            if _is_ip_blocked_caption_error(exc):
                # IP-level block: sparse/any-language retries on the same IP
                # will fail identically — short-circuit to yt-dlp/Whisper.
                skip_any_language = True
                ip_blocked = True
                _remember_caption_ip_block()
                logger.info(
                    "YouTube caption API IP-blocked for %s (%s); skipping "
                    "sparse/any-language retries, going straight to fallbacks.",
                    video_id,
                    exc,
                )
            else:
                logger.info(
                    "YouTube caption API unavailable for %s (%s); trying other caption tracks.",
                    video_id,
                    exc,
                )

        if skip_any_language:
            return _fetch_youtube_transcript_fallbacks(
                url, video_id, caption_error, fallback_segments, warn_callback=warn_callback,
                video_title=video_title, ip_blocked=ip_blocked, cancel_event=cancel_event,
            )

        try:
            any_language_segments = _fetch_youtube_captions_any_language(video_id)
            _log_caption_density(url, "captions_any_language", _caption_density(any_language_segments))
            return any_language_segments, "captions_any_language"
        except TranscriptUnavailableError as exc:
            logger.info(
                "No usable alternate-language caption track for %s (%s); trying signed timedtext fallback.",
                video_id,
                exc,
            )
            caption_error = TranscriptUnavailableError(
                f"{caption_error}; alternate caption tracks also failed: {exc}"
            )

        return _fetch_youtube_transcript_fallbacks(
            url, video_id, caption_error, fallback_segments, warn_callback=warn_callback,
            video_title=video_title, cancel_event=cancel_event,
        )

    return _transcript_hint_or_whisper(
        url, caption_error, fallback_segments, warn_callback=warn_callback,
        video_title=video_title, cancel_event=cancel_event,
    )


def _fetch_youtube_captions(video_id: str) -> list[TranscriptSegment]:
    try:
        # youtube-transcript-api v1.x API.
        ytt_api = YouTubeTranscriptApi()
        segments = ytt_api.fetch(video_id, languages=["en", "hi"]).to_raw_data()
    except Exception as exc:  # The library has several version-specific exception types.
        raise TranscriptUnavailableError(_friendly_youtube_error(exc)) from exc

    return _ytt_snippets_to_segments(segments)


def _ytt_snippets_to_segments(segments: Any) -> list[TranscriptSegment]:
    normalized: list[TranscriptSegment] = []
    for item in segments or []:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start", 0.0))
            duration = float(item.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        text = " ".join(str(item.get("text", "")).split())
        if not text or not math.isfinite(start) or not math.isfinite(duration):
            continue
        start = max(0.0, start)
        duration = max(0.0, duration)
        normalized.append(
            {
                "start": round(start, 3),
                "end": round(start + duration, 3),
                "text": text,
            }
        )

    normalized.sort(key=lambda segment: segment["start"])
    if not normalized:
        raise TranscriptUnavailableError("YouTube returned an empty caption track.")
    return normalized


def _fetch_youtube_captions_any_language(video_id: str) -> list[TranscriptSegment]:
    """Fetch any available caption track via youtube-transcript-api's listing.

    Used only after the preferred en/hi fetch fails (for example a video whose
    captions exist only in another language). Unlike raw signed timedtext
    URLs fetched outside the browser, these tracks come from YouTube's
    Innertube player response through the library's own session handling.
    """
    try:
        ytt_api = YouTubeTranscriptApi()
        list_method = getattr(ytt_api, "list", None) or getattr(ytt_api, "list_transcripts", None)
        if list_method is None:
            raise TranscriptUnavailableError("youtube-transcript-api has no transcript listing method.")
        transcript_list = list_method(video_id)
        transcripts = list(transcript_list)
    except TranscriptUnavailableError:
        raise
    except Exception as exc:
        raise TranscriptUnavailableError(_friendly_youtube_error(exc)) from exc

    if not transcripts:
        raise TranscriptUnavailableError("YouTube returned no caption tracks.")

    def priority(transcript: Any) -> tuple[int, int]:
        language = str(getattr(transcript, "language_code", "") or "").lower()
        if language == "en":
            language_rank = 0
        elif language.startswith("en-") or language.startswith("en_"):
            language_rank = 1
        elif language == "hi":
            language_rank = 2
        elif language.startswith("hi-") or language.startswith("hi_"):
            language_rank = 3
        elif language.startswith("ar") or language.startswith("ur"):
            # Arabic/Urdu tracks are a last resort only: Whisper/caption
            # script flips into Perso-Arabic must never win over a usable
            # non-Perso-Arabic track.
            language_rank = 9
        else:
            language_rank = 4
        generated_rank = 1 if getattr(transcript, "is_generated", False) else 0
        return (language_rank, generated_rank)

    transcripts.sort(key=priority)
    preferred = [
        t for t in transcripts
        if not str(getattr(t, "language_code", "") or "").lower().startswith(("ar", "ur"))
    ]
    deferred = [t for t in transcripts if t not in preferred]
    ordered_tracks = (preferred or deferred) + (deferred if preferred else [])
    last_error: Exception | None = None
    for transcript in ordered_tracks[:3]:
        try:
            fetched = transcript.fetch()
            raw_segments = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else fetched
            segments = _ytt_snippets_to_segments(raw_segments)
        except Exception as exc:  # Try the next track (e.g. PoToken-required).
            last_error = exc
            continue
        if segments:
            return segments
    detail = _friendly_youtube_error(last_error) if last_error is not None else "caption tracks were empty"
    raise TranscriptUnavailableError(f"No usable alternate caption track could be fetched: {detail}")


def _parse_vtt_timestamp(value: str) -> float | None:
    parts = value.strip().replace(",", ".").split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
        elif len(parts) == 2:
            hours, minutes, seconds = 0, int(parts[0]), float(parts[1])
        else:
            return None
    except (TypeError, ValueError):
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def _parse_webvtt(text: str) -> list[TranscriptSegment]:
    """Parse a WebVTT subtitle file into timestamped transcript segments."""
    import re as _re

    segments: list[TranscriptSegment] = []
    current_start: float | None = None
    current_end: float | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal current_start, current_end, buffer
        cleaned = " ".join(
            _re.sub(r"<[^>]+>", " ", " ".join(buffer)).split()
        )
        cleaned = html.unescape(cleaned).strip()
        buffer = []
        if cleaned and current_start is not None and current_end is not None:
            if not segments or segments[-1]["text"] != cleaned:
                segments.append(
                    {
                        "start": round(max(0.0, current_start), 3),
                        "end": round(max(current_start, current_end), 3),
                        "text": cleaned,
                    }
                )
        current_start = None
        current_end = None

    for line in text.splitlines():
        stripped = line.strip()
        if "-->" in stripped:
            flush()
            start_raw, _, rest = stripped.partition("-->")
            end_raw = rest.strip().split()[0] if rest.strip() else ""
            current_start = _parse_vtt_timestamp(start_raw)
            current_end = _parse_vtt_timestamp(end_raw)
            continue
        if not stripped:
            flush()
            continue
        if stripped.startswith("WEBVTT") or stripped.isdigit():
            continue
        if current_start is not None:
            buffer.append(stripped)
    flush()
    return segments


def _fetch_ytdlp_subtitles(url: str) -> list[TranscriptSegment]:
    """Fetch en/hi subtitles with yt-dlp using the web_safari/visionos
    player clients (avoids SABR/PO-token 403s). No media download.
    """
    with tempfile.TemporaryDirectory(prefix="doomfilter_subs_") as tmp_dir:
        options: dict[str, Any] = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en.*", "hi.*"],
            "subtitlesformat": "vtt/best",
            "outtmpl": os.path.join(tmp_dir, "subs.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            # Fast-fail: a bot-blocked IP will not recover on retries; don't
            # burn 60s+ of socket timeouts before moving on.
            "retries": 0,
            "socket_timeout": 8,
            "restrictfilenames": True,
        }
        apply_ytdlp_options(options, url)
        try:
            with YoutubeDL(options) as ydl:
                ydl.extract_info(url, download=True)
        except Exception as exc:  # noqa: BLE001 - caller falls through to other paths
            raise TranscriptUnavailableError(
                f"yt-dlp subtitle fetch failed: {_clean_error(exc, 220)}"
            ) from exc
        candidates = sorted(Path(tmp_dir).glob("*.vtt"))
        for candidate in candidates:
            try:
                text = candidate.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            segments = _parse_webvtt(text)
            if segments:
                return segments
    raise TranscriptUnavailableError("yt-dlp subtitle fetch returned no usable segments.")


def sanitize_transcript_segments(
    raw_segments: Sequence[dict[str, Any]] | None,
) -> list[TranscriptSegment]:
    """Validate/normalise extension-supplied transcript segments.

    Accepts the canonical ``{start, end, text}`` shape (seconds) plus common
    millisecond aliases, drops invalid/duplicate rows, and caps the payload so
    a misbehaving client cannot send an unbounded transcript.
    """

    if not raw_segments:
        return []

    cleaned: list[TranscriptSegment] = []
    seen: set[tuple[float, float, str]] = set()
    for item in list(raw_segments)[:MAX_FALLBACK_SEGMENTS]:
        if not isinstance(item, dict):
            continue
        raw_start = item.get("start", item.get("startMs", item.get("start_ms", 0)))
        raw_end = item.get("end", item.get("endMs", item.get("end_ms")))
        start_divisor = 1000.0 if "start" not in item and ("startMs" in item or "start_ms" in item) else 1.0
        end_divisor = 1000.0 if "end" not in item and ("endMs" in item or "end_ms" in item) else 1.0
        if raw_end is None and "durationMs" in item:
            raw_end = item.get("startMs", 0) + item.get("durationMs", 0)  # type: ignore[operator]
            end_divisor = 1000.0
        try:
            start = float(raw_start) / start_divisor
            end = float(raw_end) / end_divisor if raw_end is not None else start
        except (TypeError, ValueError):
            continue
        text = " ".join(html.unescape(str(item.get("text", ""))).split())
        if len(text) > 2000:
            text = text[:2000].rstrip()
        if not text or not math.isfinite(start) or not math.isfinite(end):
            continue
        start = max(0.0, start)
        end = max(start, end)
        if end <= start:
            end = start + 1.0
        key = (round(start, 3), round(end, 3), text.casefold())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"start": round(start, 3), "end": round(end, 3), "text": text})

    cleaned.sort(key=lambda segment: (segment["start"], segment["end"]))
    return cleaned[:MAX_FALLBACK_SEGMENTS]


def _make_timedtext_segment(
    segments: list[TranscriptSegment], start: Any, end: Any, text: Any
) -> None:
    cleaned_text = " ".join(html.unescape(str(text or "")).split())
    if not cleaned_text:
        return
    try:
        start_value = float(start)
        end_value = float(end)
    except (TypeError, ValueError):
        return
    if not math.isfinite(start_value) or not math.isfinite(end_value):
        return
    start_value = max(0.0, start_value)
    end_value = max(start_value, end_value)
    if end_value <= start_value:
        end_value = start_value + 1.0
    segments.append(
        {
            "start": round(start_value, 3),
            "end": round(end_value, 3),
            "text": cleaned_text,
        }
    )


def _timedtext_rows_to_segments(
    rows: Sequence[tuple[float, float | None, str]],
) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for index, (start, end, text) in enumerate(rows):
        if end is None or end <= start:
            next_start = rows[index + 1][0] if index + 1 < len(rows) else None
            end = next_start if next_start is not None and next_start > start else start + 2.0
        _make_timedtext_segment(segments, start, end, text)
    segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    return segments


def _timedtext_seconds(value: Any) -> float:
    """Convert a timedtext timestamp/duration to seconds.

    SRV3-style integer values are milliseconds; values written with a decimal
    point (srv1-style) are already seconds.
    """

    if value is None:
        return 0.0
    raw = str(value).strip()
    try:
        number = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return number if "." in raw else number / 1000.0


def _parse_timedtext_json3(body: str) -> list[TranscriptSegment]:
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise TranscriptUnavailableError("YouTube timedtext JSON could not be parsed.") from exc
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        return []

    rows: list[tuple[float, float | None, str]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list):
            continue
        text = "".join(
            str(seg.get("utf8") or seg.get("text") or "") for seg in segs if isinstance(seg, dict)
        )
        text = " ".join(html.unescape(text).split())
        if not text:
            continue
        start_ms = event.get("tStartMs", event.get("tStart", 0))
        duration_ms = event.get("dDurationMs", event.get("dDuration", 0))
        try:
            start = float(start_ms) / 1000.0
            duration = float(duration_ms) / 1000.0
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start):
            continue
        end = start + duration if math.isfinite(duration) and duration > 0 else None
        rows.append((max(0.0, start), end, text))
    return _timedtext_rows_to_segments(rows)


def _parse_timedtext_xml(body: str) -> list[TranscriptSegment]:
    try:
        root = ET.fromstring(body.encode("utf-8"))
    except (ET.ParseError, ValueError) as exc:
        raise TranscriptUnavailableError("YouTube timedtext XML could not be parsed.") from exc

    rows: list[tuple[float, float | None, str]] = []
    for element in root.iter():
        local_name = str(element.tag).rsplit("}", 1)[-1].lower()
        if local_name not in {"p", "text"}:
            continue
        text = " ".join(html.unescape("".join(element.itertext())).split())
        if not text:
            continue
        start = _timedtext_seconds(element.get("t", element.get("start", "0")))
        duration = _timedtext_seconds(element.get("d", element.get("dur")))
        end = start + duration if duration > 0 else None
        rows.append((start, end, text))
    return _timedtext_rows_to_segments(rows)


def _track_language(track: dict[str, Any]) -> str:
    return str(track.get("languageCode") or track.get("lang_code") or track.get("lang") or "").lower()


def _track_kind(track: dict[str, Any]) -> str:
    kind = str(track.get("kind") or "").lower()
    if kind:
        return kind
    name = str(track.get("name") or "").lower()
    return "asr" if "auto" in name else ""


def _track_base_url(track: dict[str, Any]) -> str:
    return str(track.get("baseUrl") or track.get("base_url") or track.get("url") or "")


def _choose_caption_track(tracks: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [track for track in tracks if isinstance(track, dict)]
    if not candidates:
        return None

    def score(track: dict[str, Any]) -> int:
        language = _track_language(track)
        value = 0
        if language == "en":
            value = 100
        elif language.startswith("en-") or language.startswith("en_"):
            value = 92
        elif language == "hi":
            value = 70
        elif language.startswith("hi-") or language.startswith("hi_"):
            value = 62
        elif language.startswith("ar") or language.startswith("ur"):
            value = -50
        if _track_kind(track) != "asr":
            value += 10
        if _track_base_url(track):
            value += 1
        return value

    return max(candidates, key=score)


def _http_get_text(url: str, timeout: float = 15.0, max_bytes: int = 8_000_000) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": _YOUTUBE_USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.youtube.com/",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(max_bytes + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        raise TranscriptUnavailableError(
            f"HTTP fetch failed: {_clean_error(exc, 180)}"
        ) from exc
    if len(raw) > max_bytes:
        raw = raw[:max_bytes]
    return raw.decode("utf-8", "ignore")


def _innertube_client_version() -> str:
    """ANDROID Innertube client version (configurable; YouTube rotates these)."""
    return os.getenv("YOUTUBE_INNERTUBE_CLIENT_VERSION", "").strip() or "20.10.38"


def _fetch_innertube_caption_tracks(video_id: str) -> list[dict[str, Any]]:
    """Fetch caption tracks via YouTube's Innertube player API (ANDROID client).

    The WEB watch-page tracks are currently served with ``exp=xpe``
    (PoToken-required) signatures that return empty bodies when fetched
    directly. The ANDROID Innertube context used by youtube-transcript-api
    returns usable signed tracks; this mirrors that proven path with stdlib
    HTTP only.
    """
    page = _http_get_text(
        f"https://www.youtube.com/watch?v={video_id}&hl=en", timeout=15.0, max_bytes=8_000_000
    )
    match = re.search(r'"INNERTUBE_API_KEY":\s*"([A-Za-z0-9_-]+)"', page)
    if not match:
        raise TranscriptUnavailableError("YouTube Innertube API key was not found.")
    api_key = match.group(1)
    payload = json.dumps(
        {
            "context": {"client": {"clientName": "ANDROID", "clientVersion": _innertube_client_version()}},
            "videoId": video_id,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"https://www.youtube.com/youtubei/v1/player?key={api_key}",
        data=payload,
        method="POST",
        headers={
            "User-Agent": _YOUTUBE_USER_AGENT,
            "Content-Type": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": f"https://www.youtube.com/watch?v={video_id}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20.0) as response:
            raw = response.read(8_000_001)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        raise TranscriptUnavailableError(
            f"Innertube player request failed: {_clean_error(exc, 180)}"
        ) from exc
    try:
        data = json.loads(raw.decode("utf-8", "ignore"))
    except (json.JSONDecodeError, TypeError) as exc:
        raise TranscriptUnavailableError("Innertube player response was not valid JSON.") from exc
    if not isinstance(data, dict):
        return []
    captions = data.get("captions")
    if not isinstance(captions, dict):
        return []
    renderer = captions.get("playerCaptionsTracklistRenderer")
    if not isinstance(renderer, dict):
        return []
    tracks = renderer.get("captionTracks")
    if not isinstance(tracks, list):
        return []
    return [track for track in tracks if isinstance(track, dict)]


def _timedtext_url_variants(video_id: str, track: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    def add(url: str) -> None:
        if url and url not in urls:
            urls.append(url)
    add(_caption_track_url(video_id, track))
    base_url = _track_base_url(track)
    if base_url:
        if "fmt=srv3" in base_url:
            add(base_url.replace("fmt=srv3", "fmt=json3"))
        elif re.search(r"[?&]fmt=", base_url):
            add(re.sub(r"([?&]fmt=)[^&]+", r"\1json3", base_url, count=1))
        else:
            add(base_url + ("&" if "?" in base_url else "?") + "fmt=json3")
    return urls


def _fetch_player_caption_tracks(video_id: str) -> list[dict[str, Any]]:
    body = _http_get_text(
        f"https://www.youtube.com/watch?v={video_id}&hl=en", timeout=15.0, max_bytes=8_000_000
    )
    marker = body.find("ytInitialPlayerResponse")
    if marker == -1:
        raise TranscriptUnavailableError("YouTube player response was not found in the watch page.")
    start = body.find("{", marker)
    if start == -1:
        raise TranscriptUnavailableError("YouTube player response JSON was not found.")
    try:
        data, _end = json.JSONDecoder().raw_decode(body[start:])
    except json.JSONDecodeError as exc:
        raise TranscriptUnavailableError("YouTube player response JSON could not be parsed.") from exc
    if not isinstance(data, dict):
        return []
    captions = data.get("captions")
    if not isinstance(captions, dict):
        return []
    renderer = captions.get("playerCaptionsTracklistRenderer")
    if not isinstance(renderer, dict):
        return []
    tracks = renderer.get("captionTracks")
    if not isinstance(tracks, list):
        return []
    return [track for track in tracks if isinstance(track, dict)]


def _fetch_timedtext_track_list(video_id: str) -> list[dict[str, Any]]:
    query = urlencode({"v": video_id, "type": "list", "hl": "en"})
    body = _http_get_text(
        f"https://www.youtube.com/api/timedtext?{query}", timeout=15.0, max_bytes=2_000_000
    )
    if not body.strip():
        return []
    try:
        root = ET.fromstring(body.encode("utf-8"))
    except (ET.ParseError, ValueError):
        return []
    tracks: list[dict[str, Any]] = []
    for element in root.iter():
        if str(element.tag).rsplit("}", 1)[-1].lower() != "track":
            continue
        attrs = dict(element.attrib)
        tracks.append(
            {
                "id": attrs.get("id", ""),
                "name": attrs.get("name", ""),
                "languageCode": attrs.get("lang_code") or attrs.get("lang") or "",
                "lang_code": attrs.get("lang_code") or attrs.get("lang") or "",
                "kind": attrs.get("kind", ""),
            }
        )
    return tracks


def _caption_track_url(video_id: str, track: dict[str, Any]) -> str:
    base_url = _track_base_url(track)
    if base_url:
        # Preserve the signed URL exactly; only append fmt when it is absent.
        if re.search(r"[?&]fmt=", base_url):
            return base_url
        return base_url + ("&" if "?" in base_url else "?") + "fmt=json3"
    params: dict[str, str] = {
        "v": video_id,
        "lang": _track_language(track) or "en",
        "fmt": "json3",
    }
    name = str(track.get("name") or "")
    if name:
        params["name"] = name
    kind = _track_kind(track)
    if kind:
        params["kind"] = kind
    return "https://www.youtube.com/api/timedtext?" + urlencode(params)


def _fetch_youtube_timedtext(video_id: str) -> list[TranscriptSegment]:
    """Fetch a signed YouTube timedtext track (player response or track list).

    This mirrors live-fact-checker's ``GET_FULL_TRANSCRIPT`` approach:
    use the freshest available caption track list, never rewrite the signed
    ``baseUrl`` (only append ``fmt=json3`` when missing), and parse JSON3 or
    XML segments with millisecond timings.
    """

    attempts: list[str] = []
    sources = (
        ("innertube player", _fetch_innertube_caption_tracks),
        ("player response", _fetch_player_caption_tracks),
        ("timedtext list", _fetch_timedtext_track_list),
    )
    for source_name, getter in sources:
        try:
            tracks = getter(video_id)
            track = _choose_caption_track(tracks)
        except TranscriptUnavailableError as exc:
            attempts.append(f"{source_name}: {exc}")
            continue
        except Exception as exc:  # Defensive: track getters should already wrap errors.
            attempts.append(f"{source_name}: {_clean_error(exc, 160)}")
            continue
        if track is None:
            attempts.append(f"{source_name}: no caption tracks")
            continue

        source_attempts: list[str] = []
        for track_url in _timedtext_url_variants(video_id, track):
            try:
                body = _http_get_text(track_url, timeout=20.0, max_bytes=10_000_000)
            except TranscriptUnavailableError as exc:
                source_attempts.append(str(exc))
                continue
            trimmed = body.lstrip()
            if len(trimmed) < 2:
                source_attempts.append("empty timedtext response")
                continue
            try:
                segments = (
                    _parse_timedtext_json3(body)
                    if trimmed[0] == "{"
                    else _parse_timedtext_xml(body)
                    if trimmed[0] == "<"
                    else []
                )
            except TranscriptUnavailableError as exc:
                source_attempts.append(str(exc))
                continue
            if segments:
                return segments
            source_attempts.append("timedtext contained no segments")
        attempts.append(f"{source_name}: {'; '.join(source_attempts) or 'no segments'}")

    details = "; ".join(attempts) if attempts else "no caption tracks found"
    raise TranscriptUnavailableError(f"YouTube timedtext fallback failed ({details}).")


def _friendly_youtube_error(exc: Exception) -> str:
    name = type(exc).__name__
    if name == "TranscriptsDisabled":
        return "Captions are disabled for this YouTube video."
    if name == "NoTranscriptFound":
        return "No English or Hindi captions were found for this YouTube video."
    if name == "VideoUnavailable":
        return "This YouTube video is unavailable."
    if name in {"IpBlocked", "RequestBlocked"}:
        return "YouTube blocked the caption request from this network."
    cleaned = _clean_error(exc, 220)
    return f"YouTube caption fetch failed: {cleaned}" if cleaned else "YouTube caption fetch failed."


_GROQ_WHISPER_MODEL = "whisper-large-v3"
_GROQ_MAX_AUDIO_BYTES = 24 * 1024 * 1024


def _notify_warn(warn_callback: Any | None, message: str) -> None:
    if warn_callback is None:
        return
    try:
        warn_callback(message)
    except Exception:  # noqa: BLE001 - telemetry must never fail transcription
        logger.debug("warn_callback failed", exc_info=True)


def _transcode_audio_for_groq(audio_path: str, tmp_dir: str) -> str:
    """Downsample to compact mono 16kHz / 32kbps mp3 for Groq's 25MB cap."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise TranscriptUnavailableError("ffmpeg is required for the Groq Whisper fallback.")
    compact_path = os.path.join(tmp_dir, "groq_audio.mp3")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", audio_path, "-vn",
                "-ac", "1", "-ar", "16000", "-b:a", "32k",
                compact_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,
        )
    except Exception as exc:  # noqa: BLE001 - caller falls through to local Whisper
        raise TranscriptUnavailableError(
            f"Audio downsample for Groq failed: {_clean_error(exc, 200)}"
        ) from exc
    if not Path(compact_path).is_file() or Path(compact_path).stat().st_size <= 0:
        raise TranscriptUnavailableError("Audio downsample for Groq produced no file.")
    return compact_path


def _transcribe_groq(audio_path: str, tmp_dir: str) -> list[TranscriptSegment]:
    """Transcribe-and-translate via Groq's /audio/translations endpoint.

    Uses whisper-large-v3 (the turbo model does not support translation)
    with verbose_json segments. The translations endpoint always returns
    English text, so Perso-Arabic script cannot leak from this path. No
    ``task`` field is sent: it is not a valid field on this API.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise TranscriptUnavailableError("GROQ_API_KEY is not set.")
    compact_path = _transcode_audio_for_groq(audio_path, tmp_dir)
    size = Path(compact_path).stat().st_size
    if size > _GROQ_MAX_AUDIO_BYTES:
        raise TranscriptUnavailableError(
            f"Downsampled audio is still {size / (1024 * 1024):.1f}MB (Groq limit 25MB)."
        )
    crlf = (chr(13) + chr(10))
    boundary = "doomfilter" + os.urandom(8).hex()
    chunks: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        chunks.append(
            (f"--{boundary}{crlf}Content-Disposition: form-data; name=\"{name}\"{crlf}{crlf}{value}{crlf}").encode()
        )

    add_field("model", _GROQ_WHISPER_MODEL)
    add_field("response_format", "verbose_json")
    chunks.append(
        (
            f"--{boundary}{crlf}"
            "Content-Disposition: form-data; name=\"file\"; filename=\"groq_audio.mp3\"" + crlf
            + "Content-Type: audio/mpeg" + crlf + crlf
        ).encode("utf-8")
    )
    chunks.append(Path(compact_path).read_bytes())
    chunks.append((crlf + f"--{boundary}--" + crlf).encode("utf-8"))
    body = b"".join(chunks)
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/translations",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "doomfilter/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = _clean_error(exc.read().decode("utf-8", "ignore"), 240)
        except Exception:  # noqa: BLE001 - detail is best-effort
            detail = ""
        raise TranscriptUnavailableError(
            f"Groq transcription failed (HTTP {exc.code})" + (f": {detail}" if detail else "")
        ) from exc
    except Exception as exc:  # noqa: BLE001 - caller falls through to local Whisper
        raise TranscriptUnavailableError(
            f"Groq transcription failed: {_clean_error(exc, 240)}"
        ) from exc
    raw_segments = payload.get("segments") if isinstance(payload, dict) else None
    result: list[TranscriptSegment] = []
    for item in raw_segments or []:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text") or "").split())
        if not text:
            continue
        try:
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        result.append(
            {
                "start": round(max(0.0, start), 3),
                "end": round(max(0.0, end), 3),
                "text": text,
            }
        )
    if not result:
        raise TranscriptUnavailableError("Groq transcription returned no segments.")
    result.sort(key=lambda segment: segment["start"])
    return result


def _transcribe_media_url(
    url: str,
    *,
    warn_callback: Any | None = None,
    video_title: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Download low-bitrate audio with yt-dlp and transcribe it.

    Groq Whisper translation is tried first when ``GROQ_API_KEY`` is set;
    any Groq failure (including audio still over the size cap after
    downsampling) warns and falls through to local faster-whisper.
    Returns ``(segments, "whisper-groq" | "whisper")``.
    """

    tmp_base = Path(__file__).resolve().with_name("tmp_downloads")
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="doomfilter_audio_", dir=str(tmp_base)) as tmp_dir:
        _notify_warn(warn_callback, "Downloading audio...")
        # Signature-guarded call: older test doubles for _download_audio
        # accept only (url, tmp_dir) and must not TypeError on new kwargs.
        _dl_kwargs: dict[str, Any] = {}
        try:
            _dl_params = inspect.signature(_download_audio).parameters
        except (TypeError, ValueError):
            _dl_params = {}
        _dl_var_kw = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in _dl_params.values()
        )
        if _dl_var_kw or "warn_callback" in _dl_params:
            _dl_kwargs["warn_callback"] = warn_callback
        if _dl_var_kw or "cancel_event" in _dl_params:
            _dl_kwargs["cancel_event"] = cancel_event
        audio_path = _download_audio(url, tmp_dir, **_dl_kwargs)
        segments: list[TranscriptSegment] = []
        source = "whisper"
        try:
            if os.getenv("GROQ_API_KEY", "").strip():
                try:
                    segments = _transcribe_groq(audio_path, tmp_dir)
                    source = "whisper-groq"
                except Exception as exc:  # noqa: BLE001 - fall through to local Whisper
                    logger.warning("Groq Whisper fallback failed for %s: %s", url, exc)
                    _notify_warn(
                        warn_callback,
                        f"Groq Whisper unavailable ({_clean_error(exc, 160)}) — falling back to local transcription",
                    )
                    segments = []
                    source = "whisper"
            if not segments:
                _notify_warn(warn_callback, "Transcribing audio locally...")
                try:
                    segments = _transcribe_audio(
                        audio_path, video_title=video_title, cancel_event=cancel_event,
                        warn_callback=warn_callback,
                    )
                except TypeError:
                    # Tolerate older 1-arg test doubles/substitutes.
                    segments = _transcribe_audio(audio_path)  # type: ignore[call-arg]
                source = "whisper"
        finally:
            # yt-dlp usually leaves one audio file; remove it before the directory
            # itself is cleaned up by TemporaryDirectory even if transcription fails.
            try:
                Path(audio_path).unlink(missing_ok=True)
            except OSError:
                pass

        if not segments:
            raise TranscriptUnavailableError("Transcription finished, but no speech was detected in the audio.")
        return segments, source


def _run_ytdlp_download_once(options: dict[str, Any], url: str) -> Any:
    """Run one yt-dlp download attempt bounded by _YTDLP_DOWNLOAD_TIMEOUT_SEC.

    The download runs in a worker thread joined with a hard timeout so a
    hung transfer can never freeze the scan (or the Whisper queue) forever;
    ``socket_timeout`` in the options additionally bounds every underlying
    socket operation so a timed-out worker's transfers die on their own.
    Raises TimeoutError when the attempt overruns its budget.
    """
    holder: dict[str, Any] = {}

    def _run() -> None:
        try:
            with YoutubeDL(options) as ydl:
                holder["info"] = ydl.extract_info(url, download=True)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller thread
            holder["error"] = exc

    worker = threading.Thread(target=_run, name="doomfilter-ytdlp-download", daemon=True)
    worker.start()
    worker.join(timeout=_YTDLP_DOWNLOAD_TIMEOUT_SEC)
    if worker.is_alive():
        raise TimeoutError(
            f"yt-dlp audio download timed out after {_YTDLP_DOWNLOAD_TIMEOUT_SEC:g}s"
        )
    if "error" in holder:
        raise holder["error"]
    return holder.get("info")


def _download_audio(
    url: str,
    tmp_dir: str,
    *,
    warn_callback: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    options: dict[str, Any] = {
        # Prefer the smallest audio-only m4a/mp3 stream; fall back to any low-bitrate audio.
        "format": "worstaudio[ext=m4a]/worstaudio[ext=mp3]/worstaudio/bestaudio",
        "outtmpl": os.path.join(tmp_dir, "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 2,
        "fragment_retries": 2,
        "socket_timeout": 25,
        "restrictfilenames": True,
        "overwrites": True,
    }

    try:
        apply_ytdlp_options(options, url, raise_on_missing_cookie_file=True)
    except FileNotFoundError as exc:
        raise TranscriptUnavailableError(
            "YTDLP_COOKIES_FILE points to a file that does not exist. Check backend/.env."
        ) from exc

    retry_options: dict[str, Any] | None = None
    info: Any = None
    for attempt in (1, 2):
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptUnavailableError("Audio download cancelled.")
        if attempt == 2:
            # Fresh attempt with the alternate player client (--force-ipv4):
            # drop any partial file attempt 1 left behind first.
            retry_options = apply_alternate_youtube_client(copy.deepcopy(options))
            for partial in Path(tmp_dir).glob("audio.*"):
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    pass
            _notify_warn(
                warn_callback,
                "Audio download was rejected (HTTP 403) — retrying with an alternate YouTube client...",
            )
        try:
            info = _run_ytdlp_download_once(
                options if attempt == 1 else retry_options, url
            )
            break
        except TimeoutError as exc:
            logger.warning("yt-dlp download timed out for %s: %s", url, exc)
            raise TranscriptUnavailableError(
                f"Audio download timed out after {_YTDLP_DOWNLOAD_TIMEOUT_SEC:g}s. "
                "Sampling a shorter clip or retrying may help."
            ) from exc
        except Exception as exc:
            cleaned = _clean_error(exc, 600)
            lowered = cleaned.lower()
            if (
                attempt == 1
                and ("403" in lowered or "forbidden" in lowered)
                and not (cancel_event is not None and cancel_event.is_set())
            ):
                logger.warning(
                    "yt-dlp audio download got HTTP 403 for %s; retrying once with "
                    "alternate player client (web_safari,tv) + force-ipv4.",
                    url,
                )
                continue
            logger.warning("yt-dlp failed for %s: %s", url, cleaned)
            if any(term in lowered for term in ("login", "log in", "sign in", "cookies", "authentication", "private")):
                hint = (
                    "This post needs a logged-in session. Set YTDLP_COOKIES_FROM_BROWSER=chrome "
                    "(or edge/firefox) or export browser cookies to a Netscape cookie file and set "
                    "YTDLP_COOKIES_FILE in backend/.env, then try again."
                )
            elif "unsupported url" in lowered:
                hint = "yt-dlp does not support that link."
            elif any(term in lowered for term in ("video unavailable", "not available", "has been removed", "no video")):
                hint = "The video is unavailable, removed, or blocked in this region."
            elif "403" in lowered or "forbidden" in lowered:
                hint = (
                    "YouTube rejected the audio download (HTTP 403) — usually a "
                    "bot check or stale player session. Set YTDLP_COOKIES_FROM_BROWSER=chrome "
                    "(or edge/firefox) or export signed-in cookies to a cookies.txt file and set "
                    "YTDLP_COOKIES_FILE in backend/.env, then restart the server."
                )
            elif "ffmpeg" in lowered:
                hint = "yt-dlp needs ffmpeg for this link. Install ffmpeg and try again."
            else:
                detail = _clean_error(exc, 240)
                hint = f"Audio download failed: {detail}" if detail else "Audio download failed."
            raise TranscriptUnavailableError(hint) from exc

    audio_path = _locate_downloaded_audio(tmp_dir, info)
    if not audio_path:
        raise TranscriptUnavailableError("yt-dlp finished without producing an audio file.")
    return audio_path


def _locate_downloaded_audio(tmp_dir: str, info: Any) -> str | None:
    """Find the actual downloaded audio file regardless of yt-dlp's chosen extension."""

    for candidate in _iter_download_paths(info):
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = Path(tmp_dir) / path
        if path.is_file() and path.stat().st_size > 0:
            return str(path)

    # Some extractors do not populate requested_downloads consistently; scan instead.
    ignored_suffixes = {".part", ".ytdl", ".temp", ".json", ".txt", ".jpg", ".jpeg", ".png", ".webp"}
    files = [
        path
        for path in Path(tmp_dir).rglob("*")
        if path.is_file() and path.suffix.lower() not in ignored_suffixes and not path.name.endswith(".part")
    ]
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_size, reverse=True)
    return str(files[0])


def _iter_download_paths(info: Any) -> Iterator[str | None]:
    if not isinstance(info, dict):
        return
    for download in info.get("requested_downloads") or []:
        if isinstance(download, dict):
            yield download.get("filepath")
            yield download.get("_filename")
            yield download.get("filename")
    yield info.get("filepath")
    yield info.get("_filename")
    entries = info.get("entries")
    if entries:
        for entry in entries:
            yield from _iter_download_paths(entry)


_PERSO_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _perso_arabic_share(text: str) -> float:
    """Fraction of alphabetic characters in Perso-Arabic script (0..1)."""
    letters = [ch for ch in (text or "") if ch.isalpha()]
    if not letters:
        return 0.0
    arabic = sum(1 for ch in letters if _PERSO_ARABIC_RE.match(ch))
    return arabic / len(letters)


def _needs_hindi_pin(detected_language: str | None, video_title: str | None, segments: Sequence[TranscriptSegment]) -> bool:
    """Hindi-speech misdetected as Arabic/Urdu? (audit: 2gtgeTAdT5c → 'ar' 1.00)

    Pin when Whisper auto-detects ar/ur AND the title has Devanagari cues
    OR pass-1 output is majority Perso-Arabic script.
    """
    if (detected_language or "").lower() not in {"ar", "ur"}:
        return False
    if video_title and _DEVANAGARI_RE.search(video_title):
        return True
    joined = " ".join(str(seg.get("text") or "") for seg in segments or [])
    return _perso_arabic_share(joined) > 0.5


def _try_transcribe_mlx(audio_path: str) -> list[TranscriptSegment] | None:
    """MLX Whisper on Apple Silicon — opt-in only (WHISPER_BACKEND=mlx).

    Returns None when mlx-whisper is not installed or transcription fails,
    so callers fall through to faster-whisper. No hard dependency.
    """
    if os.getenv("WHISPER_BACKEND", "").strip().lower() != "mlx":
        return None
    try:
        import mlx_whisper  # type: ignore[import-not-found]
    except Exception:
        logger.info("WHISPER_BACKEND=mlx but mlx-whisper is not installed; using faster-whisper.")
        return None
    try:
        model_name = os.getenv("WHISPER_MODEL", "").strip() or "mlx-community/whisper-base-mlx"
        raw = mlx_whisper.transcribe(audio_path, path_or_hf_repo=model_name, verbose=False)
        result: list[TranscriptSegment] = []
        for item in (raw or {}).get("segments") or []:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text") or "").split())
            if not text:
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            result.append(
                {
                    "start": round(max(0.0, start), 3),
                    "end": round(max(0.0, end), 3),
                    "text": text,
                }
            )
        result.sort(key=lambda segment: segment["start"])
        return result or None
    except Exception as exc:  # noqa: BLE001 - fall through to faster-whisper
        logger.warning("MLX Whisper failed (%s); falling back to faster-whisper.", _clean_error(exc, 160))
        return None


def _supported_transcribe_kwargs(model: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter transcribe kwargs to what this faster-whisper build accepts.

    Older builds lack newer anti-loop options (e.g. ``repetition_penalty``);
    passing them would raise TypeError and kill the scan, so unsupported
    keys are dropped silently. Builds accepting ``**kwargs`` get everything.
    """
    try:
        params = inspect.signature(model.transcribe).parameters
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if k not in _WHISPER_ANTI_LOOP_KWARGS}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _acquire_whisper_lock(
    cancel_event: threading.Event | None = None,
    warn_callback: Any | None = None,
) -> bool:
    """Acquire _WHISPER_LOCK with a timed wait, heartbeats, and cancel support.

    Returns True with the lock held. Raises TranscriptUnavailableError when
    the scan is cancelled while queued or when the wait exceeds
    _WHISPER_LOCK_TIMEOUT_SEC — never blocks forever behind another scan.
    """
    if _WHISPER_LOCK.acquire(timeout=0):
        return True
    logger.info("Whisper queue: waiting on _WHISPER_LOCK (another transcription in progress)")
    _notify_warn(warn_callback, "Waiting for local Whisper...")
    deadline = time.monotonic() + _WHISPER_LOCK_TIMEOUT_SEC
    last_heartbeat = time.monotonic()
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptUnavailableError(
                "Transcription cancelled while waiting for local Whisper."
            )
        if time.monotonic() >= deadline:
            raise TranscriptUnavailableError(
                "Timed out waiting for local Whisper (another transcription is stuck)."
            )
        if _WHISPER_LOCK.acquire(timeout=0.25):
            return True
        if time.monotonic() - last_heartbeat >= 5.0:
            last_heartbeat = time.monotonic()
            _notify_warn(warn_callback, "Waiting for local Whisper...")


def _transcribe_audio(
    audio_path: str,
    video_title: str | None = None,
    cancel_event: threading.Event | None = None,
    warn_callback: Any | None = None,
) -> list[TranscriptSegment]:
    try:
        size = Path(audio_path).stat().st_size
    except OSError as exc:
        raise TranscriptUnavailableError("The downloaded audio file could not be read.") from exc
    if size <= 0:
        raise TranscriptUnavailableError("The downloaded audio file is empty.")

    mlx_result = _try_transcribe_mlx(audio_path)
    if mlx_result:
        return mlx_result

    # Serialise Whisper work: the base int8 model is CPU-heavy and one cached
    # instance is shared across FastAPI's worker threads. The wait is timed
    # and cancellable so a superseded scan releases the queue immediately.
    _acquire_whisper_lock(cancel_event=cancel_event, warn_callback=warn_callback)
    try:
        model = _get_whisper_model_locked()
        try:
            # Default (and overwhelmingly common) path: translate straight
            # to English in one pass — beam_size=1 vad_filter=True. This
            # cannot emit Urdu/Arabic script for Hindi/Urdu speech.
            task = os.getenv("WHISPER_TASK", "translate").strip().lower()
            raw_kwargs: dict[str, Any] = {
                "vad_filter": True,
                "beam_size": 1,
                **_WHISPER_ANTI_LOOP_KWARGS,
            }
            if task == "transcribe":
                # Explicit non-translate mode is pinned to Hindi with a
                # Devanagari prompt so Whisper can never auto-detect Urdu.
                raw_kwargs.update(
                    task="transcribe",
                    language="hi",
                    initial_prompt="नमस्ते, यह हिंदी में एक समाचार और बहस का वीडियो है।",
                )
            else:
                raw_kwargs["task"] = "translate"
            transcribe_kwargs = _supported_transcribe_kwargs(model, raw_kwargs)
            deadline = time.monotonic() + _WHISPER_MAX_SECONDS

            def _collect(segment_iter: Any) -> list[TranscriptSegment]:
                collected: list[TranscriptSegment] = []
                for segment in segment_iter:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TranscriptUnavailableError("Transcription cancelled.")
                    if time.monotonic() > deadline:
                        raise TranscriptUnavailableError(
                            f"Transcription timed out after {_WHISPER_MAX_SECONDS:g}s "
                            "(local Whisper ceiling); try a shorter clip."
                        )
                    text = " ".join(str(getattr(segment, "text", "")).split())
                    if not text:
                        continue
                    start = float(segment.start)
                    end = float(segment.end)
                    if not math.isfinite(start) or not math.isfinite(end):
                        continue
                    if end < start:
                        start, end = end, start
                    collected.append(
                        {
                            "start": round(max(0.0, start), 3),
                            "end": round(max(0.0, end), 3),
                            "text": text,
                        }
                    )
                return collected

            segment_iter, _info = model.transcribe(audio_path, **transcribe_kwargs)
            result = _collect(segment_iter)
            # Hindi/Arabic misdetect guard (audit: Hindi speech → 'ar' 1.00):
            # re-run pinned to hi+translate and keep the cleaner output.
            if _needs_hindi_pin(getattr(_info, "language", None), video_title, result):
                detected = getattr(_info, "language", None)
                logger.warning(
                    "Whisper detected %r for likely-Hindi audio; re-running pinned language='hi' task='translate'.",
                    detected,
                )
                pinned_kwargs = _supported_transcribe_kwargs(
                    model,
                    {
                        "task": "translate",
                        "language": "hi",
                        "vad_filter": True,
                        "beam_size": 1,
                        **_WHISPER_ANTI_LOOP_KWARGS,
                    },
                )
                pinned_iter, _pinned_info = model.transcribe(audio_path, **pinned_kwargs)
                pinned = _collect(pinned_iter)
                if pinned:
                    first_share = _perso_arabic_share(" ".join(seg.get("text", "") for seg in result))
                    pinned_share = _perso_arabic_share(" ".join(seg.get("text", "") for seg in pinned))
                    if pinned_share < first_share:
                        result = pinned
        except TranscriptUnavailableError:
            raise
        except Exception as exc:
            cleaned = _clean_error(exc, 260)
            raise TranscriptUnavailableError(
                f"Audio transcription failed: {cleaned}" if cleaned else "Audio transcription failed."
            ) from exc
    finally:
        _WHISPER_LOCK.release()

    result.sort(key=lambda segment: segment["start"])
    return result


def _whisper_model_name() -> str:
    """faster-whisper model size: ``WHISPER_MODEL`` wins, ``WHISPER_MODEL_SIZE`` is an alias."""
    return (
        os.getenv("WHISPER_MODEL", "").strip()
        or os.getenv("WHISPER_MODEL_SIZE", "").strip()
        or "base"
    )


def _get_whisper_model_locked() -> Any:
    """Load the cached faster-whisper model. Caller must hold ``_WHISPER_LOCK``."""

    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise TranscriptUnavailableError(
            "faster-whisper is not available. Install backend requirements and retry."
        ) from exc

    model_name = _whisper_model_name()
    revision = WHISPER_MODEL_REVISIONS.get(model_name)
    # WHISPER_DEVICE: explicit cpu/mps/cuda, or "auto" (default). On Apple
    # Silicon, ctranslate2's MPS backend is ~2x faster than CPU int8; try
    # it first and fall back cleanly on unsupported-op errors.
    requested_device = os.getenv("WHISPER_DEVICE", "auto").strip().lower() or "auto"
    try:
        whisper_kwargs: dict[str, Any] = {"device": "cpu", "compute_type": "int8"}
        if requested_device == "mps" or (
            requested_device == "auto"
            and sys.platform == "darwin"
            and "arm" in platform.machine().lower()
        ):
            whisper_kwargs = {"device": "mps", "compute_type": "float32"}
        elif requested_device not in ("auto", "cpu"):
            whisper_kwargs = {"device": requested_device, "compute_type": "float32"}
        if revision:
            whisper_kwargs["revision"] = revision
        try:
            _WHISPER_MODEL = WhisperModel(model_name, **whisper_kwargs)
        except Exception:
            if whisper_kwargs.get("device") == "mps":
                logger.warning("Whisper MPS backend unavailable; falling back to CPU int8.")
                whisper_kwargs = {"device": "cpu", "compute_type": "int8"}
                if revision:
                    whisper_kwargs["revision"] = revision
                _WHISPER_MODEL = WhisperModel(model_name, **whisper_kwargs)
            else:
                raise
        logger.info(
            "Whisper model '%s' loaded on device=%s compute=%s",
            model_name, whisper_kwargs.get("device"), whisper_kwargs.get("compute_type"),
        )
    except Exception as exc:
        cleaned = _clean_error(exc, 220)
        raise TranscriptUnavailableError(
            f"Could not load the faster-whisper '{model_name}' model: {cleaned}"
        ) from exc
    return _WHISPER_MODEL


def _clean_error(value: Any, limit: int = 300) -> str:
    text = _ANSI_RE.sub("", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^ERROR:\s*", "", text, flags=re.IGNORECASE)
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text
