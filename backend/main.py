"""DoomFilter FastAPI backend.

Run from this directory:
    python main.py
    # or: uvicorn main:app --host 127.0.0.1 --port 8000

Endpoints:
    POST /analyze        Analyze a YouTube, X/Twitter, or Instagram video URL.
    GET  /demo-timeline  Three mock checkpoints at 10s, 25s, and 42s.
    GET  /health         Lightweight connectivity check.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import shutil
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

# Load backend/.env before importing modules that read environment settings.
load_dotenv(Path(__file__).resolve().with_name(".env"))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # noqa: E402

try:  # Running as a package: uvicorn backend.main:app
    from .cache_db import (
        canonicalize_url,
        get_cache_ttl_hours,
        get_cached_timeline,
        init_db,
        save_timeline,
    )
    from .deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
        deepfake_enabled,
        get_deepfake_runtime_status,
    )
    from .deepfake_service import analyze_video as analyze_deepfake_video  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
    from .factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        LLMRateLimitError,
        _skipped_deepfake_analysis,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
        analyze_text_claims,
        build_timeline,
        ensure_llm_configured,
        get_demo_timeline,
        get_llm_config,
        iter_part_timelines,
    )
    from .transcript_service import (
        TranscriptError,
        TranscriptUnavailableError,
        UnsupportedUrlError,
        classify_video_url,
        fetch_transcript_with_source,
        sanitize_transcript_segments,
    )
except ImportError:  # Running from inside backend/: uvicorn main:app / python main.py
    from cache_db import (
        canonicalize_url,
        get_cache_ttl_hours,
        get_cached_timeline,
        init_db,
        save_timeline,
    )
    from deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
        deepfake_enabled,
        get_deepfake_runtime_status,
    )
    from deepfake_service import analyze_video as analyze_deepfake_video  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
    from factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        LLMRateLimitError,
        _skipped_deepfake_analysis,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
        analyze_text_claims,
        build_timeline,
        ensure_llm_configured,
        get_demo_timeline,
        get_llm_config,
        iter_part_timelines,
    )
    from transcript_service import (
        TranscriptError,
        TranscriptUnavailableError,
        UnsupportedUrlError,
        classify_video_url,
        fetch_transcript_with_source,
        sanitize_transcript_segments,
    )

def _ensure_ffmpeg_on_path() -> None:
    """If ffmpeg is not on PATH (e.g. a fresh winget install), locate it.

    No-op on macOS/Linux and whenever ffmpeg already resolves.
    """
    if shutil.which("ffmpeg"):
        return
    local_app_data = os.getenv("LOCALAPPDATA")
    if not local_app_data:
        return
    winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
    if not winget_root.is_dir():
        return
    for candidate in winget_root.rglob("ffmpeg.exe"):
        os.environ["PATH"] = f"{candidate.parent}{os.pathsep}{os.environ.get('PATH', '')}"
        break


_ensure_ffmpeg_on_path()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# Keep third-party HTTP/search client chatter out of normal DoomFilter logs.
for _noisy_logger in ("primp", "httpx", "httpx2", "httpcore", "httpcore2"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger("doomfilter")


class _NoisyAccessLogFilter(logging.Filter):
    """Silence health/model-probe access lines; keep analyze + errors visible."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return '"GET /health' not in message and "/v1/models" not in message


logging.getLogger("uvicorn.access").addFilter(_NoisyAccessLogFilter())

Verdict = Literal["OUT_OF_CONTEXT", "FALSE", "MISLEADING", "VERIFIED"]
Sticker = Literal["TONY_DONT_LIE", "HULK_NO_CAP", "DOOM_CONTEXT", "VERIFIED_SHIELD"]


class AnalyzeRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="Active tab video URL (YouTube, X/Twitter, or Instagram).",
    )
    # Deliberately loose dicts: sanitize_transcript_segments() validates and
    # drops bad rows, because this hint is a best-effort fallback only.
    transcript_segments: list[dict] | None = Field(
        default=None,
        max_length=8000,
        description=(
            "Optional extension-supplied transcript fallback. Trusted "
            "'youtube-timedtext' segments are used before Whisper; "
            "'live-captions' segments are used only if all other transcript paths fail."
        ),
    )
    transcript_source: str | None = Field(default=None, max_length=40)
    force_refresh: bool = Field(
        default=False,
        description="Bypass the SQLite cache and run a fresh scan (overwrites the cached timeline).",
    )

    @field_validator("url")
    @classmethod
    def strip_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("url must not be blank")
        return stripped


class Source(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    url: str


class Trigger(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    trigger_sec: float = Field(ge=0)
    verdict: Verdict
    sticker: Sticker
    headline: str
    claim: str
    explanation: str
    voice_script: str
    sources: list[Source]
    # V2: "deepfake" for forensics-injected checkpoints, else "factcheck".
    kind: str = "factcheck"
    deepfake_score: float | None = Field(default=None, ge=0, le=1)
    lip_sync_status: str | None = None
    lip_sync_correlation: float | None = Field(default=None, ge=-1, le=1)


class DeepfakeAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str = "SKIPPED"
    verdict: str = "UNKNOWN"
    deepfake_score: float = Field(default=0.0, ge=0, le=1)
    visual_vit_prob: float | None = Field(default=None, ge=0, le=1)
    fft_artifact_score: float | None = Field(default=None, ge=0, le=1)
    lip_sync_correlation: float | None = Field(default=None, ge=-1, le=1)
    lip_sync_status: str = "UNKNOWN"
    lip_sync_lag_ms: float | None = None
    sampled_window_sec: list[float] = Field(default_factory=lambda: [5.0, 9.0])
    frames_analyzed: int = Field(default=0, ge=0)


class TimelineResponse(BaseModel):
    url: str
    deepfake_analysis: DeepfakeAnalysis = Field(default_factory=DeepfakeAnalysis)
    # Deprecated V1 alias, now mirrors deepfake_analysis.status (the legacy
    # "PENDING_V2" placeholder is retired; old caches migrate to SKIPPED).
    deepfake_status: str = "SKIPPED"
    triggers: list[Trigger]
    # Set only when this response was deliberately not written to the shared
    # cache (e.g. "client_hint" for extension-supplied transcripts).
    cache_skipped_reason: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _fill_deepfake_defaults(cls, data: object) -> object:
        if isinstance(data, dict):
            data = dict(data)
            analysis = data.get("deepfake_analysis")
            if not isinstance(analysis, dict):
                analysis = {}
            data["deepfake_analysis"] = analysis
            status = str(analysis.get("status") or "") or None
            data["deepfake_status"] = status or "SKIPPED"
        return data


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the SQLite cache at startup (not at import time)."""
    init_db()
    yield


app = FastAPI(
    title="DoomFilter API",
    description=(
        "Instant timestamped video fact-checking with V2 multimodal deepfake & "
        "lip-sync forensics. Covers transcript extraction, live web verification "
        "(including out-of-context quotes), overlay triggers, and claim-guided "
        "deepfake_analysis on every timeline."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def _cors_settings() -> tuple[list[str], str | None]:
    """CORS allowlist: extension origins + loopback by default.

    ``CORS_ALLOW_ORIGINS`` (comma-separated) overrides with exact origins
    for custom deployments.
    """
    raw = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()], None
    return [], r"^(chrome-extension://.*|moz-extension://.*|https?://(localhost|127\.0\.0\.1)(:\d+)?)$"


_cors_origins, _cors_origin_regex = _cors_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


class _SlidingWindowRateLimiter:
    """In-memory per-key sliding-window limiter (local abuse protection)."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._events.clear()

    def check(self, key: str, limit_per_minute: int, window_seconds: float = 60.0) -> tuple[bool, int]:
        """Record one attempt; return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= limit_per_minute:
                retry_after = max(1, math.ceil(events[0] + window_seconds - now))
                return False, retry_after
            events.append(now)
            return True, 0


_ANALYZE_RATE_LIMITER = _SlidingWindowRateLimiter()


def _analyze_rate_limit_per_min() -> int:
    raw = os.getenv("ANALYZE_RATE_LIMIT_PER_MIN", "").strip()
    if not raw:
        return 10
    try:
        value = int(float(raw))
    except ValueError:
        return 10
    return max(0, min(100_000, value))


# TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: uncomment to re-enable video forensics triggers
_DISABLED_DEEPFAKE_PLACEHOLDER: dict = {
    "status": "SKIPPED",
    "verdict": "DISABLED_FOR_FACTCHECK_MODE",
    "frames_analyzed": 0,
}


def _strip_deepfake_triggers(timeline: dict) -> dict:
    """Drop deepfake-kind triggers (e.g. from pre-disable cache rows)."""
    triggers = timeline.get("triggers")
    if isinstance(triggers, list):
        kept = [t for t in triggers if not (isinstance(t, dict) and t.get("kind") == "deepfake")]
        if len(kept) != len(triggers):
            timeline = {**timeline, "triggers": kept}
    return timeline


def _enforce_analyze_access(request: Request) -> None:
    """Optional API-key check + per-IP rate limit for ``POST /analyze``.

    Zero-friction locally: the key is enforced only when
    ``DOOMFILTER_API_KEY`` is set, and a limit of ``0`` disables throttling.
    """
    configured_key = os.getenv("DOOMFILTER_API_KEY", "").strip()
    if configured_key:
        provided = (request.headers.get("X-API-Key") or "").strip()
        if not hmac.compare_digest(provided, configured_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key header. Set DOOMFILTER_API_KEY in backend/.env (or leave it empty).",
            )
    limit = _analyze_rate_limit_per_min()
    if limit > 0:
        client_ip = request.client.host if request.client is not None else "unknown"
        allowed, retry_after = _ANALYZE_RATE_LIMITER.check(client_ip, limit)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for /analyze. Wait a moment and retry.",
                headers={"Retry-After": str(retry_after)},
            )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "DoomFilter",
        "version": "2.0.0",
        "health": "/health",
        "demo": "/demo-timeline",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    """Honest runtime status: real forensics mode, LLM config, cache TTL."""
    try:
        get_llm_config()
        llm_configured = True
    except Exception:
        llm_configured = False
    ttl_hours = get_cache_ttl_hours()
    return {
        "status": "ok",
        "service": "DoomFilter",
        "version": "2.0.0",
        "deepfake_status": get_deepfake_runtime_status()["status"],
        "deepfake_engine": "multimodal-v2",
        "llm_configured": llm_configured,
        "cache_ttl_hours": int(ttl_hours) if float(ttl_hours).is_integer() else ttl_hours,
    }


@app.get("/demo-timeline", response_model=TimelineResponse)
def demo_timeline() -> dict:
    """Return three realistic mock triggers at 10s, 25s, and 42s."""
    return get_demo_timeline()


@app.post("/analyze", response_model=TimelineResponse)
def analyze(payload: AnalyzeRequest, request: Request) -> dict:
    """Analyze a video URL, returning a cached timeline when available."""

    _enforce_analyze_access(request)

    url = payload.url
    cache_key = canonicalize_url(url)

    # 1. Local cache first: an already-analyzed URL returns immediately, with no
    # LLM key check, transcript fetch, or live web work. ``force_refresh``
    # bypasses the lookup (the fresh result overwrites the row on success).
    cached = None if payload.force_refresh else get_cached_timeline(cache_key)
    if cached is not None:
        logger.info("Cache hit for %s", cache_key)
        return _strip_deepfake_triggers(cached)

    # 2. Validate the URL shape before config/transcription so users get an
    # immediate, specific error for unsupported or non-video links.
    try:
        classify_video_url(url)
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        # Fail before downloading audio / running Whisper if the LLM is not configured.
        ensure_llm_configured()
        raw_hint = payload.transcript_segments if payload.transcript_segments else None
        hint_source = (payload.transcript_source or "").strip().lower()
        trusted_hint = (
            raw_hint
            if hint_source in {"youtube-timedtext", "timedtext", "player"}
            else None
        )
        live_hint = (
            sanitize_transcript_segments(raw_hint) if hint_source == "live-captions" else []
        )
        relied_on_client_hint = False
        try:
            segments, transcript_kind = (
                fetch_transcript_with_source(url, fallback_segments=trusted_hint)
                if trusted_hint
                else fetch_transcript_with_source(url)
            )
            relied_on_client_hint = transcript_kind == "extension_hint"
        except TranscriptUnavailableError:
            if len(live_hint) >= 3:
                logger.info(
                    "Using %d extension live-caption segment(s) for %s after backend transcript paths failed.",
                    len(live_hint),
                    url,
                )
                segments = live_hint
                relied_on_client_hint = True
            else:
                raise
        timeline = build_timeline(url, segments)

        # V2: claim-guided deepfake & lip-sync forensics on the timeline.
        # Fail-soft: forensics problems never discard the fact-check timeline.
        try:
            deepfake_analysis = analyze_deepfake_video(url, timeline.get("triggers") or [])
        except Exception:
            logger.exception("Deepfake forensics failed for %s; continuing without it.", url)
            deepfake_analysis = dict(timeline.get("deepfake_analysis") or {})
            deepfake_analysis.update({"status": "FAILED", "verdict": "UNKNOWN"})
        timeline = dict(timeline)
        timeline["deepfake_analysis"] = deepfake_analysis
        timeline["deepfake_status"] = str(deepfake_analysis.get("status") or "COMPLETED")
#         # V2: claim-guided deepfake & lip-sync forensics on the timeline.
#         # Fail-soft: forensics problems never discard the fact-check timeline.
#         try:
#             deepfake_analysis = analyze_deepfake_video(url, timeline.get("triggers") or [])
#         except Exception:
#             logger.exception("Deepfake forensics failed for %s; continuing without it.", url)
#             deepfake_analysis = dict(timeline.get("deepfake_analysis") or {})
#             deepfake_analysis.update({"status": "FAILED", "verdict": "UNKNOWN"})
#         timeline = dict(timeline)
#         timeline["deepfake_analysis"] = deepfake_analysis
#         timeline["deepfake_status"] = str(deepfake_analysis.get("status") or "COMPLETED")
#         deepfake_trigger = build_deepfake_trigger(
#             deepfake_analysis, len(timeline.get("triggers") or [])
#         )
#         if deepfake_trigger is not None:
#             merged_triggers = [*(timeline.get("triggers") or []), deepfake_trigger]
#             merged_triggers.sort(key=lambda item: float(item.get("trigger_sec") or 0.0))
#             timeline["triggers"] = merged_triggers
#             logger.info(
#                 "Injected deepfake checkpoint at %.2fs for %s (verdict=%s, lip_sync=%s).",
#                 float(deepfake_trigger.get("trigger_sec") or 0.0),
#                 url,
#                 deepfake_analysis.get("verdict"),
#                 deepfake_analysis.get("lip_sync_status"),
#             )
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FactCheckConfigError as exc:
        logger.warning("LLM configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMRateLimitError as exc:
        logger.warning("LLM rate limit exceeded for %s: %s", url, exc)
        headers = (
            {"Retry-After": str(math.ceil(exc.retry_after))}
            if exc.retry_after is not None
            else None
        )
        raise HTTPException(status_code=429, detail=str(exc), headers=headers) from exc
    except TranscriptUnavailableError as exc:
        logger.info("Transcript unavailable for %s: %s", url, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TranscriptError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FactCheckError as exc:
        logger.warning("Fact-check failed for %s: %s", url, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive last resort
        logger.exception("Unexpected error while analyzing %s", url)
        raise HTTPException(
            status_code=500,
            detail="Unexpected DoomFilter backend error. Check the server logs and try again.",
        ) from exc

    # Cache policy: never persist client-hint-derived results (poisoning
    # guard) or FAILED-forensics results (transient; retry next scan). Empty
    # timelines ARE cached but expire under EMPTY_CACHE_TTL_MINUTES on read.
    cache_skipped_reason: str | None = None
    if relied_on_client_hint:
        cache_skipped_reason = "client_hint"
    elif (
        str(deepfake_analysis.get("status") or "") == "FAILED"
        and deepfake_enabled()
        and not timeline.get("triggers")
    ):
        # FAILED forensics WITH fact-check triggers still caches (2h TTL on
        # read) instead of re-burning minutes of LLM calls on every rescan.
        cache_skipped_reason = "deepfake_failed"
    if cache_skipped_reason is not None:
        timeline = dict(timeline)
        timeline["cache_skipped_reason"] = cache_skipped_reason
        logger.info(
            "Not caching timeline for %s (reason: %s)", cache_key, cache_skipped_reason
        )
    else:
        try:
            save_timeline(cache_key, timeline)
        except Exception:  # A cache-write failure should not throw away a completed analysis.
            logger.exception("Could not cache timeline for %s", url)

    return timeline


def _resolve_segments(payload: AnalyzeRequest, url: str) -> tuple[list, bool, str]:
    """Resolve transcript segments + client-hint reliance for stream/sync paths."""
    raw_hint = payload.transcript_segments if payload.transcript_segments else None
    hint_source = (payload.transcript_source or "").strip().lower()
    trusted_hint = (
        raw_hint if hint_source in {"youtube-timedtext", "timedtext", "player"} else None
    )
    live_hint = (
        sanitize_transcript_segments(raw_hint) if hint_source == "live-captions" else []
    )
    try:
        segments, transcript_kind = (
            fetch_transcript_with_source(url, fallback_segments=trusted_hint)
            if trusted_hint
            else fetch_transcript_with_source(url)
        )
        return segments, transcript_kind == "extension_hint", transcript_kind
    except TranscriptUnavailableError:
        if len(live_hint) >= 3:
            logger.info(
                "Using %d extension live-caption segment(s) for %s after backend transcript paths failed.",
                len(live_hint), url,
            )
            return live_hint, True, "live-captions"
        raise


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)


class AnalyzeImageRequest(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None


@app.post("/analyze-text")
def analyze_text_endpoint(payload: AnalyzeTextRequest, request: Request) -> dict:
    """Extract claims from arbitrary text, search live, and verify via LLM.

    Powers the right-click "Fact-Check Selected Text" menu. Same API-key /
    rate-limit guard as /analyze.
    """
    _enforce_analyze_access(request)
    try:
        ensure_llm_configured()
        return analyze_text_claims(payload.text)
    except FactCheckConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FactCheckError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive catch-all
        logger.exception("Unexpected error in /analyze-text")
        raise HTTPException(status_code=500, detail="Text fact-check failed.") from exc


@app.post("/analyze-image")
def analyze_image_endpoint(payload: AnalyzeImageRequest, request: Request) -> dict:
    """Analyze a standalone image URL/base64 payload for deepfake artifacts.

    Powers the right-click "Check Image for Deepfake" menu. Same API-key /
    rate-limit guard as /analyze.
    """
    _enforce_analyze_access(request)
    if payload.image_base64:
        import base64

        raw = payload.image_base64.split(",")[-1]
        try:
            image_bytes = base64.b64decode(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image data.") from exc
        return {"deepfake_analysis": analyze_image_bytes(image_bytes)}
    if payload.image_url:
        return {"deepfake_analysis": analyze_image_url(payload.image_url)}
    raise HTTPException(status_code=400, detail="Provide either image_url or image_base64.")


@app.post("/analyze/stream")
def analyze_stream(payload: AnalyzeRequest, request: Request) -> StreamingResponse:
    """Progressive NDJSON streaming: cached | meta | part_ready* | forensics_ready | done."""
    _enforce_analyze_access(request)
    url = payload.url
    cache_key = canonicalize_url(url)

    if not payload.force_refresh:
        cached = get_cached_timeline(cache_key)
        if cached is not None:
            logger.info("Cache hit (stream) for %s", cache_key)

            def _cached_stream():
                yield json.dumps({"type": "cached", "payload": _strip_deepfake_triggers(cached)}, ensure_ascii=False) + "\n"

            return StreamingResponse(_cached_stream(), media_type="application/x-ndjson")

    try:
        classify_video_url(url)
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        ensure_llm_configured()
    except FactCheckConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    def _generate():
        def emit(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        try:
            segments, relied_on_client_hint, transcript_source = _resolve_segments(payload, url)
        except TranscriptUnavailableError as exc:
            yield emit({"type": "error", "detail": str(exc)})
            return
        except UnsupportedUrlError as exc:
            yield emit({"type": "error", "detail": str(exc)})
            return
        except Exception:
            logger.exception("Streaming transcript resolution failed for %s", url)
            yield emit({"type": "error", "detail": "Transcript resolution failed. Check server logs."})
            return

        all_triggers: list[dict] = []
        timeline: dict | None = None
        duration_sec = 0.0

        # Async forensics: spawned as soon as Part 1 completes (anchored on
        # Part 1's first claim via analyze_deepfake_video, or the default
        # [5s, 9s] window when Part 1 produced no claims) while Parts 2-5
        # keep streaming. forensics_ready is emitted between parts as soon
        # as the thread finishes, or right after Part 5 if still running.
        forensics_thread: threading.Thread | None = None
        forensics_holder: dict[str, Any] = {}  # noqa: F841  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS (used by commented forensics thread)
        forensics_emitted = False
        deepfake_trigger: dict | None = None
        deepfake_analysis: dict | None = None

        # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: uncomment to re-enable video forensics triggers
#         def _run_forensics(anchor_triggers: list[dict]) -> None:
#             try:
#                 forensics_holder["analysis"] = analyze_deepfake_video(url, anchor_triggers)
#             except Exception:
#                 logger.exception("Deepfake forensics failed for %s; continuing without it.", url)
#                 failed = _skipped_deepfake_analysis()
#                 failed.update({"status": "FAILED", "verdict": "UNKNOWN"})
#                 forensics_holder["analysis"] = failed
#             finally:
#                 forensics_holder["done"] = True
#
        def _start_forensics(anchor_triggers: list[dict]) -> None:
            nonlocal forensics_thread
            # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: uncomment to re-enable video forensics triggers
#             forensics_thread = threading.Thread(
#                 target=_run_forensics,
#                 args=(list(anchor_triggers),),
#                 name="doomfilter-forensics",
#                 daemon=True,
#             )
            return None
#             forensics_thread.start()
#             logger.info(
#                 "Deepfake forensics started after Part 1 for %s (anchor triggers=%d).",
#                 url, len(anchor_triggers),
#             )

        def _ready_forensics_event() -> dict | None:
            nonlocal forensics_emitted, deepfake_trigger, deepfake_analysis
            if forensics_emitted:
                return None
            forensics_emitted = True
            deepfake_analysis = dict(_DISABLED_DEEPFAKE_PLACEHOLDER)
#             deepfake_analysis = forensics_holder.get("analysis") or {
#                 **_skipped_deepfake_analysis(),
#                 "status": "FAILED",
#                 "verdict": "UNKNOWN",
#             }
#             raw_trigger = build_deepfake_trigger(deepfake_analysis, len(all_triggers))
#             if raw_trigger is not None:
#                 # Stable unique id: at early-emission time later fact
#                 # triggers (claim_3, claim_4, ...) are not numbered yet.
#                 deepfake_trigger = {**raw_trigger, "id": "claim_deepfake"}
            logger.info(
                "Emitting forensics_ready for %s (verdict=%s) after %d trigger(s).",
                url, deepfake_analysis.get("verdict"), len(all_triggers),
            )
            return {
                "type": "forensics_ready",
                "deepfake_analysis": deepfake_analysis,
                "deepfake_trigger": deepfake_trigger,
            }

        try:
            for event in iter_part_timelines(url, segments):
                kind = event.get("kind")
                if kind == "meta":
                    duration_sec = float(event.get("duration_sec") or 0.0)
                    yield emit({
                        "type": "meta",
                        "total_parts": event.get("total_parts"),
                        "duration_sec": duration_sec,
                        "transcript_source": transcript_source,
                    })
                elif kind == "part":
                    part_triggers = list(event.get("triggers") or [])
                    all_triggers = [*all_triggers, *part_triggers]
                    if event.get("part") == 1 and forensics_thread is None:
                        _start_forensics(part_triggers)
                    ready_event = _ready_forensics_event()
                    if ready_event is not None:
                        yield emit(ready_event)
                    yield emit({
                        "type": "part_ready",
                        "part": event.get("part"),
                        "total_parts": event.get("total_parts"),
                        "triggers": part_triggers,
                    })
                elif kind == "done":
                    timeline = dict(event.get("timeline") or {})
        except LLMRateLimitError as exc:
            yield emit({"type": "error", "detail": str(exc), "error": "rate_limited"})
            return
        except FactCheckError as exc:
            logger.warning("Streaming fact-check failed for %s: %s", url, exc)
            yield emit({"type": "error", "detail": str(exc)})
            return
        except Exception:
            logger.exception("Unexpected streaming error for %s", url)
            yield emit({"type": "error", "detail": "Unexpected DoomFilter backend error."})
            return

        if timeline is None:
            yield emit({"type": "error", "detail": "Fact-check pipeline produced no timeline."})
            return

        if not forensics_emitted:
            ready_event = _ready_forensics_event()
            if ready_event is not None:
                yield emit(ready_event)
#         if not forensics_emitted:
#             if forensics_thread is not None:
#                 forensics_thread.join()
#             else:
#                 _run_forensics(all_triggers)
#             ready_event = _ready_forensics_event()
#             if ready_event is not None:
#                 yield emit(ready_event)
#         if deepfake_analysis is None:
#             deepfake_analysis = forensics_holder.get("analysis") or {
#                 **_skipped_deepfake_analysis(),
#                 "status": "FAILED",
#                 "verdict": "UNKNOWN",
#             }
#
        merged = list(all_triggers)
        # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: uncomment to re-enable video forensics triggers
#         if deepfake_trigger is not None:
#             merged = [*merged, deepfake_trigger]
#             merged.sort(key=lambda item: float(item.get("trigger_sec") or 0.0))
        timeline = dict(timeline)
        timeline["deepfake_analysis"] = deepfake_analysis
        timeline["deepfake_status"] = str(deepfake_analysis.get("status") or "COMPLETED")
        timeline["triggers"] = merged

        cache_skipped_reason: str | None = None
        if relied_on_client_hint:
            cache_skipped_reason = "client_hint"
        elif (
            str(deepfake_analysis.get("status") or "") == "FAILED"
            and deepfake_enabled()
            and not merged
        ):
            cache_skipped_reason = "deepfake_failed"
        cached_flag = False
        if cache_skipped_reason is not None:
            timeline["cache_skipped_reason"] = cache_skipped_reason
            logger.info("Not caching streamed timeline for %s (reason: %s)", cache_key, cache_skipped_reason)
        else:
            try:
                save_timeline(cache_key, timeline)
                cached_flag = True
            except Exception:
                logger.exception("Could not cache streamed timeline for %s", url)

        yield emit({"type": "done", "total_triggers": len(merged), "cached": cached_flag})

    return StreamingResponse(_generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
