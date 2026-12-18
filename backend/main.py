"""DoomFilter FastAPI backend.

Run from this directory:
    python main.py
    # or: uvicorn main:app --host 127.0.0.1 --port 8000

Endpoints:
    POST /analyze           Fact-check pipeline: transcript -> claims -> web verification.
    POST /analyze/stream    Streaming fact-check pipeline (NDJSON).
    POST /analyze-deepfake  Independent deepfake forensics pipeline (no LLM needed).
    GET  /demo-timeline     Three mock checkpoints at 10s, 25s, and 42s.
    GET  /health            Lightweight connectivity check.
"""

from __future__ import annotations

import base64
import hmac
import inspect
import json
import logging
import math
import os
import queue
import shutil
import threading
import time
from collections import deque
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
    from .deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,
        get_deepfake_runtime_status,
    )
    from .deepfake_service import analyze_video_full as analyze_deepfake_video_full
    from .factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        LLMRateLimitError,
        _skipped_deepfake_analysis,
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
    from deepfake_service import (
        analyze_audio_bytes,
        analyze_image_bytes,
        analyze_image_url,
        analyze_video_frames_base64,
        build_deepfake_trigger,
        get_deepfake_runtime_status,
    )
    from deepfake_service import analyze_video_full as analyze_deepfake_video_full
    from factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        LLMRateLimitError,
        _skipped_deepfake_analysis,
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
    transcript_hint_debug: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Optional extension transcript-hint diagnostics, e.g. "
            "'pot-timedtext: 312 segs in 0.4s' or 'tier2: stale-ytInitialData'. "
            "Telemetry only — shown in the pipeline feed, never trusted as transcript data."
        ),
    )
    video_title: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Optional active-tab page title (extension strips ' - YouTube' / ' / X'). "
            "Injected into Phase-1/Phase-2 prompts for speaker/event/topic resolution."
        ),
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
    # Engaging 10-parameter checkpoint label (additive; verdict/sticker
    # enums unchanged). Validated against factcheck_service.BADGE_TAG_ALLOWLIST
    # plus "DEEPFAKE / AI ALERT" for deepfake checkpoints.
    badge_tag: str | None = None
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
    ai_generated_score: float | None = Field(default=None, ge=0, le=1)
    face_swap_score: float | None = Field(default=None, ge=0, le=1)
    models_used: list[str] = Field(default_factory=list)
    capture_source: str | None = None
    face_detected: bool | None = None
    forensic_tags: list[str] = Field(default_factory=list)
    plain_verdict: str | None = None
    plain_reason: str | None = None
    provenance: dict[str, Any] | None = None
    roi_applied: bool = False
    selected_window_sec: list[float] | None = None
    audio_clone_score: float | None = Field(default=None, ge=0, le=1)
    semantic_check: dict[str, Any] | None = None
    model_trace: list[dict[str, Any]] = Field(default_factory=list)
    face_detector_used: str | None = None
    face_boxes: list[dict[str, Any]] = Field(default_factory=list)


class TimelineResponse(BaseModel):
    url: str
    deepfake_analysis: DeepfakeAnalysis = Field(default_factory=DeepfakeAnalysis)
    # Deprecated V1 alias, now mirrors deepfake_analysis.status (the legacy
    # "PENDING_V2" placeholder is retired; old caches migrate to SKIPPED).
    deepfake_status: str = "SKIPPED"
    triggers: list[Trigger]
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


app = FastAPI(
    title="DoomFilter API",
    description=(
        "Instant timestamped video fact-checking (transcript extraction + live web "
        "verification + overlay triggers) and an independent deepfake detection "
        "pipeline (POST /analyze-deepfake: ViT face forensics, FFT, and lip-sync)."
    ),
    version="2.0.0",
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
_TRACK_RATE_LIMITER = _SlidingWindowRateLimiter()
_TRACK_RATE_PER_MIN = 1800


def _analyze_rate_limit_per_min() -> int:
    raw = os.getenv("ANALYZE_RATE_LIMIT_PER_MIN", "").strip()
    if not raw:
        return 10
    try:
        value = int(float(raw))
    except ValueError:
        return 10
    return max(0, min(100_000, value))


# Fact-check timelines keep an explicit placeholder: deepfake forensics runs
# only through its own pipeline (POST /analyze-deepfake).
_DISABLED_DEEPFAKE_PLACEHOLDER: dict = {
    "status": "SKIPPED",
    "verdict": "DISABLED_FOR_FACTCHECK_MODE",
    "frames_analyzed": 0,
}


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


def _enforce_track_access(request: Request) -> None:
    """API-key check (same as /analyze) + dedicated high-FPS tracking bucket.

    Tracking runs at ~20 FPS from the extension, so it gets its own
    generous 1800/min sliding bucket instead of the 15/min analyze limit;
    the API key is still enforced whenever DOOMFILTER_API_KEY is set.
    """
    configured_key = os.getenv("DOOMFILTER_API_KEY", "").strip()
    if configured_key:
        provided = (request.headers.get("X-API-Key") or "").strip()
        if not hmac.compare_digest(provided, configured_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key header. Set DOOMFILTER_API_KEY in backend/.env (or leave it empty).",
            )
    client_ip = request.client.host if request.client is not None else "unknown"
    allowed, retry_after = _TRACK_RATE_LIMITER.check("track:" + client_ip, _TRACK_RATE_PER_MIN)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="OpenCV tracking rate limit exceeded. Wait a moment and retry.",
            headers={"Retry-After": str(retry_after)},
        )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "DoomFilter",
        "version": "2.0.0",
        "health": "/health",
        "analyze": "/analyze",
        "analyze_deepfake": "/analyze-deepfake",
        "demo": "/demo-timeline",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    """Honest runtime status: real forensics mode and LLM config."""
    try:
        get_llm_config()
        llm_configured = True
    except Exception:
        llm_configured = False
    return {
        "status": "ok",
        "service": "DoomFilter",
        "version": "2.0.0",
        "deepfake_status": get_deepfake_runtime_status()["status"],
        "deepfake_engine": "multimodal-v2",
        "llm_configured": llm_configured,
    }


@app.get("/demo-timeline", response_model=TimelineResponse)
def demo_timeline() -> dict:
    """Return three realistic mock triggers at 10s, 25s, and 42s."""
    return get_demo_timeline()


@app.post("/analyze", response_model=TimelineResponse)
def analyze(payload: AnalyzeRequest, request: Request) -> dict:
    """Analyze a video URL live. Every call is 100% fresh — no caching."""

    _enforce_analyze_access(request)

    url = payload.url

    # Validate the URL shape before config/transcription so users get an
    # immediate, specific error for unsupported or non-video links.
    try:
        classify_video_url(url)
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        # Fail before downloading audio / running Whisper if the LLM is not configured.
        ensure_llm_configured()
        segments, _relied_on_client_hint, _transcript_kind = _resolve_segments(payload, url)
        timeline = build_timeline(url, segments, video_title=_clean_video_title(payload))

        # Fact-check pipeline only: deepfake forensics is an independent
        # pipeline exposed at POST /analyze-deepfake. Never mix the two.
        timeline = dict(timeline)
        timeline["deepfake_analysis"] = dict(_DISABLED_DEEPFAKE_PLACEHOLDER)
        timeline["deepfake_status"] = "SKIPPED"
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

    return timeline


def _clean_video_title(payload: AnalyzeRequest) -> str | None:
    """Sanitized video title for prompt context (None when absent/blank)."""
    title = " ".join(str(payload.video_title or "").split()).strip()
    return title[:300] or None


# In-flight transcript dedup (concurrency-only, NOT a cache): entries live
# only while a leader resolution is running and are deleted on completion,
# preserving the zero-cache guarantee.
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_TRANSCRIPTS: dict[str, dict[str, Any]] = {}


def _accepts_kwarg(func: Any, name: str) -> bool:
    """True when ``func`` accepts ``name`` (explicitly or via ``**kwargs``)."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_with_optional_cancel(
    func: Any, *args: Any, cancel_event: Any = None, **kwargs: Any
) -> Any:
    """Call ``func`` passing ``cancel_event`` only when it accepts it.

    Keeps older monkeypatched test doubles (fixed signatures) working while
    real implementations receive the disconnect/cancel signal.
    """
    if cancel_event is not None and _accepts_kwarg(func, "cancel_event"):
        kwargs["cancel_event"] = cancel_event
    return func(*args, **kwargs)


def _resolve_segments_once(
    payload: AnalyzeRequest,
    url: str,
    *,
    warn_callback: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list, bool, str]:
    raw_hint = payload.transcript_segments if payload.transcript_segments else None
    hint = sanitize_transcript_segments(raw_hint) if raw_hint else []
    if payload.transcript_hint_debug:
        logger.info(
            "Extension transcript hint for %s: %s (sent_segments=%d, usable=%d)",
            url, payload.transcript_hint_debug, len(raw_hint or []), len(hint),
        )
    try:
        segments, transcript_kind = _call_with_optional_cancel(
            fetch_transcript_with_source,
            url, fallback_segments=hint or None, warn_callback=warn_callback,
            video_title=_clean_video_title(payload), cancel_event=cancel_event,
        )
        return segments, transcript_kind == "extension_hint", transcript_kind
    except TranscriptUnavailableError:
        if len(hint) >= 3:
            logger.info(
                "Using %d extension-supplied segment(s) for %s after backend transcript paths failed.",
                len(hint), url,
            )
            return hint, True, "live-captions"
        raise


def _resolve_segments(
    payload: AnalyzeRequest,
    url: str,
    *,
    warn_callback: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list, bool, str]:
    """Resolve transcript segments + client-hint reliance for stream/sync paths.

    The sanitized browser hint is always offered to the transcript service,
    which uses it instantly when healthy (>=10 segments, browser-first) and
    otherwise only after backend caption paths fail. A >=3-segment hint is
    also the final last-resort rescue if every backend path raises.

    Concurrent same-video resolutions are deduplicated: followers wait on
    the leader’s ``threading.Event`` and receive its exact outcome instead
    of launching a duplicate yt-dlp/Whisper job behind the Whisper lock.
    """
    try:
        _platform, video_id = classify_video_url(url)
    except UnsupportedUrlError:
        video_id = None
    if not video_id:
        return _resolve_segments_once(
            payload, url, warn_callback=warn_callback, cancel_event=cancel_event
        )

    with _INFLIGHT_LOCK:
        entry = _INFLIGHT_TRANSCRIPTS.get(video_id)
        if entry is None:
            entry = {"event": threading.Event(), "result": None, "error": None}
            _INFLIGHT_TRANSCRIPTS[video_id] = entry
            is_leader = True
        else:
            is_leader = False

    if not is_leader:
        # Wait in slices so a disconnected follower stops waiting (and can
        # release its resources) instead of parking behind the leader.
        _wait_deadline = time.monotonic() + 900
        while not entry["event"].wait(timeout=0.5):
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptUnavailableError("Scan cancelled.")
            if time.monotonic() >= _wait_deadline:
                break
        if entry.get("result") is not None:
            return entry["result"]
        if entry.get("error") is not None:
            raise entry["error"]
        # Leader vanished without an outcome (should not happen): resolve directly.
        return _resolve_segments_once(
            payload, url, warn_callback=warn_callback, cancel_event=cancel_event
        )

    try:
        result = _resolve_segments_once(
            payload, url, warn_callback=warn_callback, cancel_event=cancel_event
        )
        entry["result"] = result
        return result
    except BaseException as exc:  # noqa: BLE001 - followers receive the same failure
        entry["error"] = exc
        raise
    finally:
        entry["event"].set()
        with _INFLIGHT_LOCK:
            if _INFLIGHT_TRANSCRIPTS.get(video_id) is entry:
                del _INFLIGHT_TRANSCRIPTS[video_id]


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)


class AnalyzeImageRequest(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None


_AUDIO_MAX_BYTES = 15 * 1024 * 1024


class AnalyzeAudioRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    filename: str | None = Field(default=None, max_length=255)


class AnalyzeDeepfakeRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="Video URL to analyze for deepfake artifacts (YouTube, X/Twitter, or Instagram).",
    )
    video_title: str | None = Field(default=None, max_length=300)
    video_frames: list[str] | None = Field(
        default=None,
        max_length=8,
        description="Optional browser-captured JPEG frames (base64, each <=500 KB decoded). When non-empty, analysis runs in memory with zero yt-dlp/ffmpeg.",
    )
    frame_timestamps_sec: list[float] | None = Field(default=None, max_length=8)
    capture_source: str | None = Field(default=None, max_length=32)
    # Extension-supplied authenticity signals (verified badge / author),
    # used only to raise the consensus bar for verified accounts.
    page_metadata: dict[str, Any] | None = None
    start_sec: float | None = Field(default=None, ge=0)
    end_sec: float | None = Field(default=None, gt=0)
    crop_box: dict[str, Any] | None = None
    # Opt-in targeted audio/lip-sync pass on [start_sec, end_sec]; default
    # OFF so ROI scans stay fast (~2-3s) with zero yt-dlp dependency.
    include_audio_lipsync: bool = False
    # Cross-modal transcript fact-check (bounded, fail-soft; browser
    # segments only — the backend never downloads captions for this).
    include_factcheck: bool = True
    transcript_segments: list[dict[str, Any]] | None = Field(default=None, max_length=120)
    transcript_source: str | None = Field(default=None, max_length=40)

    @field_validator("crop_box", mode="after")
    @classmethod
    def _validate_crop_box(cls, value: Any) -> dict[str, float] | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("crop_box must be an object with x, y, w, h")
        keys = set(value.keys())
        if keys != {"x", "y", "w", "h"}:
            raise ValueError("crop_box requires exactly x, y, w, h")
        cleaned: dict[str, float] = {}
        for key in ("x", "y", "w", "h"):
            try:
                number = float(value[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"crop_box.{key} must be a number") from exc
            if not math.isfinite(number) or number < 0.0 or number > 1.0:
                raise ValueError(f"crop_box.{key} must be within [0.0, 1.0]")
            cleaned[key] = number
        if cleaned["w"] < 0.05 or cleaned["h"] < 0.05:
            raise ValueError("crop_box w and h must be at least 0.05")
        if cleaned["x"] + cleaned["w"] > 1.001 or cleaned["y"] + cleaned["h"] > 1.001:
            raise ValueError("crop_box must fit inside the frame")
        return cleaned

    @model_validator(mode="after")
    def _validate_time_range(self):
        if self.start_sec is not None and self.end_sec is not None:
            if not self.end_sec > self.start_sec:
                raise ValueError("end_sec must be greater than start_sec")
            if self.end_sec - self.start_sec > 120.0:
                raise ValueError("selected range must not exceed 120 seconds")
        return self

    @field_validator("capture_source", mode="before")
    @classmethod
    def _clean_capture_source(cls, value: object) -> str | None:
        text = str(value or "").strip().lower()
        return text if text in {"canvas", "tab_capture"} else None

    @field_validator("url")
    @classmethod
    def strip_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("url must not be blank")
        return stripped


def _is_platform_family_host(url: str) -> bool:
    """True for any YouTube/X/Twitter/Instagram URL (feed pages included)."""
    from urllib.parse import urlparse

    host = (urlparse(url or "").hostname or "").lower().rstrip(".")
    roots = (
        "youtube.com",
        "youtube-nocookie.com",
        "youtu.be",
        "x.com",
        "twitter.com",
        "instagram.com",
    )
    return any(host == root or host.endswith(f".{root}") for root in roots)


def _execute_deepfake_scan(
    payload: AnalyzeDeepfakeRequest,
    step_callback: Any = None,
) -> dict:
    """Shared deepfake scan body for the JSON and NDJSON-stream endpoints."""
    url = payload.url
    try:
        classify_video_url(url)
    except UnsupportedUrlError as exc:
        # Browser-frame scans may target feed pages (x.com/home, IG /reels/)
        # because the evidence is the captured pixels, not the URL media.
        if not (payload.video_frames and _is_platform_family_host(url)):
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        if payload.video_frames:
            import base64 as _b64mod

            valid_frames: list[str] = []
            valid_timestamps: list[float] = []
            timestamps_in = payload.frame_timestamps_sec or []
            for index, frame_text in enumerate(payload.video_frames):
                raw_text = str(frame_text or "").strip().split(",")[-1].strip()
                try:
                    decoded = _b64mod.b64decode(raw_text, validate=False) if raw_text else b""
                except Exception:
                    logger.warning("Dropping invalid base64 frame %s at endpoint", index)
                    continue
                if not decoded or len(decoded) > 500 * 1024:
                    logger.warning("Dropping empty/oversize browser frame %s at endpoint", index)
                    continue
                valid_frames.append(frame_text)
                ts_value = timestamps_in[index] if index < len(timestamps_in) else 0.0
                try:
                    ts_float = float(ts_value)
                except (TypeError, ValueError):
                    ts_float = 0.0
                valid_timestamps.append(ts_float if math.isfinite(ts_float) and ts_float >= 0 else 0.0)
            # Only forward non-default ROI/range kwargs so default scans keep
            # the historical call shape (existing service fakes/clients).
            extra_kwargs: dict[str, Any] = {}
            if payload.crop_box is not None:
                extra_kwargs["crop_box"] = payload.crop_box
            if payload.start_sec is not None:
                extra_kwargs["start_sec"] = payload.start_sec
            if payload.end_sec is not None:
                extra_kwargs["end_sec"] = payload.end_sec
            if payload.include_audio_lipsync:
                extra_kwargs["include_audio_lipsync"] = True
                extra_kwargs["url"] = url
            if payload.transcript_segments is not None or payload.video_title:
                extra_kwargs["include_factcheck"] = payload.include_factcheck
                if payload.video_title:
                    extra_kwargs["video_title"] = payload.video_title
                if payload.transcript_segments is not None:
                    extra_kwargs["transcript_segments"] = payload.transcript_segments
                if payload.transcript_source:
                    extra_kwargs["transcript_source"] = payload.transcript_source
            if step_callback is not None:
                extra_kwargs["step_callback"] = step_callback
            if payload.page_metadata is not None:
                extra_kwargs["page_metadata"] = payload.page_metadata
            if valid_frames:
                analysis = analyze_video_frames_base64(
                    valid_frames, valid_timestamps, payload.capture_source, **extra_kwargs
                )
            else:
                # Frames were supplied but every one invalid: honest FAILED,
                # no silent yt-dlp fallback (fallback is absent/empty only).
                analysis = analyze_video_frames_base64([], [], payload.capture_source, **extra_kwargs)
        else:
            # No frames at all: explicit yt-dlp full-scan path (the popup
            # surfaces an error instead of silently landing here when its
            # capture attempt produced nothing).
            _full_kwargs: dict[str, Any] = {}
            if payload.page_metadata is not None:
                _full_kwargs["page_metadata"] = payload.page_metadata
            if payload.start_sec is not None and payload.end_sec is not None:
                _full_kwargs["windows"] = [[payload.start_sec, payload.end_sec]]
            if payload.crop_box is not None:
                _full_kwargs["crop_box"] = payload.crop_box
            if payload.transcript_segments is not None or payload.video_title:
                _full_kwargs["include_factcheck"] = payload.include_factcheck
                if payload.video_title:
                    _full_kwargs["video_title"] = payload.video_title
                if payload.transcript_segments is not None:
                    _full_kwargs["transcript_segments"] = payload.transcript_segments
                if payload.transcript_source:
                    _full_kwargs["transcript_source"] = payload.transcript_source
            if step_callback is not None:
                _full_kwargs["step_callback"] = step_callback
            analysis = analyze_deepfake_video_full(url, **_full_kwargs)
    except Exception:
        logger.exception("Standalone deepfake scan failed for %s", url)
        analysis = {
            **_skipped_deepfake_analysis(),
            "status": "FAILED",
            "verdict": "UNKNOWN",
        }

    trigger = build_deepfake_trigger(analysis, 0)
    if trigger is not None:
        trigger = {**trigger, "id": "claim_deepfake"}
    triggers = [trigger] if trigger is not None else []
    logger.info(
        "Standalone deepfake scan for %s: verdict=%s score=%s windows=%s "
        "capture_source=%s frames_in=%s face=%s wvolf=%s ffpp=%s siglip_ai=%s fft=%s",
        url,
        analysis.get("verdict"),
        analysis.get("deepfake_score"),
        len(analysis.get("windows_analyzed") or []),
        payload.capture_source,
        len(payload.video_frames or []),
        analysis.get("face_detected"),
        analysis.get("visual_vit_prob"),
        analysis.get("ffpp_score"),
        analysis.get("ai_generated_score"),
        analysis.get("fft_artifact_score"),
    )
    return {
        "url": url,
        "deepfake_status": str(analysis.get("status") or "COMPLETED"),
        "deepfake_analysis": analysis,
        "deepfake_trigger": trigger,
        "triggers": triggers,
    }


@app.post("/analyze-deepfake")
def analyze_deepfake_endpoint(payload: AnalyzeDeepfakeRequest, request: Request) -> dict:
    """Independent deepfake detection pipeline (no LLM / fact-check required).

    Samples multiple windows across the whole video, scores face crops with the
    ViT deepfake model + FFT auxiliary signal, and returns the analysis plus an
    optional deepfake overlay trigger. Backward-compatible JSON endpoint;
    see /analyze-deepfake/stream for live per-model NDJSON steps.
    """
    _enforce_analyze_access(request)
    return _execute_deepfake_scan(payload)


@app.post("/analyze-deepfake/stream")
def analyze_deepfake_stream_endpoint(payload: AnalyzeDeepfakeRequest, request: Request) -> StreamingResponse:
    """Live NDJSON deepfake scan: step events per model, then a result event.

    Events: {"type":"step","step_id","status","message","elapsed_sec"}
    finishing with {"type":"result","payload":<analyze-deepfake JSON>} or
    {"type":"error","detail":...}. Same request schema and access guard
    as /analyze-deepfake.
    """
    _enforce_analyze_access(request)
    events: queue.Queue = queue.Queue()
    started = time.monotonic()

    def _step(step_id: str, status: str, message: str, extra: Any = None) -> None:
        event: dict[str, Any] = {
            "type": "step",
            "step_id": step_id,
            "status": status,
            "message": message,
            "elapsed_sec": round(time.monotonic() - started, 3),
        }
        if isinstance(extra, dict):
            if extra.get("model") is not None:
                event["model"] = str(extra.get("model"))
            score = extra.get("score")
            event["score"] = (
                round(float(score), 4)
                if isinstance(score, (int, float)) and not isinstance(score, bool)
                else None
            )
            if extra.get("model_status") is not None:
                event["model_status"] = str(extra.get("model_status"))
            latency = extra.get("latency_ms")
            event["latency_ms"] = (
                int(latency)
                if isinstance(latency, (int, float)) and not isinstance(latency, bool)
                else None
            )
            boxes = extra.get("face_boxes")
            if isinstance(boxes, list):
                event["face_boxes"] = [dict(box) for box in boxes if isinstance(box, dict)]
        events.put(event)

    def _run() -> None:
        try:
            result = _execute_deepfake_scan(payload, step_callback=_step)
            events.put({"type": "result", "payload": result})
        except HTTPException as exc:
            events.put({"type": "error", "detail": str(exc.detail)})
        except Exception as exc:  # noqa: BLE001 - surfaced as NDJSON error event
            logger.exception("Streaming deepfake scan failed")
            events.put({"type": "error", "detail": str(exc)})

    def _generate():
        from concurrent.futures import ThreadPoolExecutor

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run)
        try:
            while True:
                try:
                    event = events.get(timeout=0.1)
                except queue.Empty:
                    if future.done():
                        break
                    continue
                yield json.dumps(event) + "\n"
                if event.get("type") in ("result", "error"):
                    break
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    return StreamingResponse(_generate(), media_type="application/x-ndjson")


class TrackInitRequest(BaseModel):
    frame_b64: str = Field(min_length=1, max_length=700_000)
    crop_box: dict[str, Any]


class TrackUpdateRequest(BaseModel):
    session_id: str = Field(min_length=1)
    frame_b64: str = Field(min_length=1, max_length=700_000)


class TrackCloseRequest(BaseModel):
    session_id: str = Field(min_length=1)


_TRACK_FRAME_MAX_BYTES = 500 * 1024


def _decode_track_frame(frame_b64: str) -> bytes:
    raw = str(frame_b64 or "").strip().rsplit(",", 1)[-1].strip()
    try:
        decoded = base64.b64decode(raw, validate=True)
    except Exception:
        raise HTTPException(status_code=422, detail="frame_b64 is not valid base64") from None
    if not decoded:
        raise HTTPException(status_code=422, detail="frame_b64 decoded to an empty frame")
    if len(decoded) > _TRACK_FRAME_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Tracking frame exceeds the 500 KB limit")
    return decoded


@app.post("/track-opencv/init")
def track_opencv_init_endpoint(payload: TrackInitRequest, request: Request) -> dict:
    """Lock a native OpenCV tracker onto the ROI face/item in one frame."""
    _enforce_track_access(request)
    from opencv_tracker import LIVE_TRACKER, OpenCVTrackerError

    frame_bytes = _decode_track_frame(payload.frame_b64)
    try:
        return LIVE_TRACKER.init_session(frame_bytes, payload.crop_box)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OpenCVTrackerError as exc:
        status = 503 if "session limit" in str(exc) else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/track-opencv/update")
def track_opencv_update_endpoint(payload: TrackUpdateRequest, request: Request) -> dict:
    """Advance one OpenCV tracking session by a single live frame."""
    _enforce_track_access(request)
    from opencv_tracker import LIVE_TRACKER, OpenCVTrackerError, SessionNotFoundError

    frame_bytes = _decode_track_frame(payload.frame_b64)
    try:
        return LIVE_TRACKER.update_session(payload.session_id, frame_bytes)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OpenCVTrackerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/track-opencv/close")
def track_opencv_close_endpoint(payload: TrackCloseRequest, request: Request) -> dict:
    """Free an OpenCV tracking session immediately."""
    _enforce_track_access(request)
    from opencv_tracker import LIVE_TRACKER, SessionNotFoundError

    try:
        LIVE_TRACKER.close_session(payload.session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "session_id": payload.session_id}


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


@app.post("/analyze-audio")
def analyze_audio_endpoint(payload: AnalyzeAudioRequest, request: Request) -> dict:
    """Voice-clone check for a short audio clip (JSON base64).

    Powers the Advanced-panel "Check Audio Clip" picker. Same API-key /
    rate-limit guard as /analyze. Decoded audio is capped at 15 MB,
    resampled to 16 kHz mono and truncated to 10 s in the service.
    """
    _enforce_analyze_access(request)
    import base64

    raw_text = payload.audio_base64.strip().split(",")[-1].strip()
    try:
        audio_bytes = base64.b64decode(raw_text, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data.") from exc
    if len(audio_bytes) > _AUDIO_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Audio clip exceeds the 15 MB limit.")
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio data.")
    return analyze_audio_bytes(audio_bytes)


@app.post("/analyze/stream")
def analyze_stream(payload: AnalyzeRequest, request: Request) -> StreamingResponse:
    """Progressive NDJSON streaming (always live, never cached):
    step* | meta | (forensics_ready | part_ready)* | step(scan done) | done."""
    _enforce_analyze_access(request)
    url = payload.url

    try:
        classify_video_url(url)
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        ensure_llm_configured()
    except FactCheckConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Set when the client disconnects (or the generator is torn down) so
    # the transcript worker, Whisper lock queue, and Part 1-5 pipeline
    # abort promptly instead of finishing a scan nobody is listening to.
    cancel_event = threading.Event()

    def _client_disconnected() -> bool:
        if cancel_event.is_set():
            return True
        try:
            probe = request.is_disconnected()
        except Exception:  # noqa: BLE001 - a probe error must never kill a scan
            return False
        if inspect.iscoroutine(probe):
            # Starlette's is_disconnected is async but this generator runs
            # in a sync thread; close the probe (no coroutine warnings)
            # and rely on generator teardown (the wrapper's finally sets
            # cancel_event) for real disconnects.
            try:
                probe.close()
            except Exception:  # noqa: BLE001
                pass
            return False
        return bool(probe)

    def _generate():
        def emit(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        stream_start = time.monotonic()
        step_queue: queue.Queue = queue.Queue()

        def _step_obj(step_id: str, status: str, message: str) -> dict:
            return {
                "type": "step",
                "step_id": step_id,
                "status": status,
                "message": message,
                "elapsed_sec": round(time.monotonic() - stream_start, 1),
            }

        def _step_cb(step_id: str, status: str, message: str) -> None:
            # Thread-safe: part workers call this; elapsed is stamped now.
            step_queue.put(_step_obj(step_id, status, message))

        def _warn_cb(message: str) -> None:
            step_queue.put(_step_obj("transcript-warn", "warn", message))

        def _drain_steps() -> list[dict]:
            drained: list[dict] = []
            while True:
                try:
                    drained.append(step_queue.get_nowait())
                except queue.Empty:
                    return drained

        # Honest first label: only claim browser subtitles when a healthy
        # hint (>=10 segments) actually arrived with this request.
        _hint_count = len(payload.transcript_segments or [])
        if _hint_count >= 10:
            yield emit(_step_obj("transcript", "running", "Receiving browser subtitles…"))
        else:
            _reason = (payload.transcript_hint_debug or "").strip() or "no browser hint"
            yield emit(_step_obj(
                "transcript", "running",
                f"Browser subtitles unavailable ({_reason}) — fetching from backend…",
            ))
        # Non-blocking resolution: run in a worker thread while this
        # generator keeps draining step events every 0.5s (+4s heartbeat),
        # so the popup feed and on-video pill never freeze.
        _resolve_holder: dict[str, Any] = {}
        _resolve_phase = {"kind": "fetch"}

        def _resolve_warn_cb(message: str) -> None:
            lowered = str(message).lower()
            if "whisper" in lowered or "transcri" in lowered:
                _resolve_phase["kind"] = "audio"
            _warn_cb(message)

        def _run_resolution() -> None:
            try:
                _resolve_holder["result"] = _call_with_optional_cancel(
                    _resolve_segments,
                    payload, url, warn_callback=_resolve_warn_cb,
                    cancel_event=cancel_event,
                )
            except BaseException as exc:  # noqa: BLE001 - surfaced below as NDJSON error
                _resolve_holder["error"] = exc
            finally:
                _resolve_holder["done"] = True

        _resolve_thread = threading.Thread(
            target=_run_resolution, name="doomfilter-transcript", daemon=True
        )
        _resolve_thread.start()
        _last_emit_at = time.monotonic()
        _last_drain_at = 0.0
        while not _resolve_holder.get("done"):
            if _client_disconnected():
                cancel_event.set()
                return
            _now = time.monotonic()
            if _now - _last_drain_at >= 0.5:
                _last_drain_at = _now
                for _queued_step in _drain_steps():
                    yield emit(_queued_step)
                    _last_emit_at = time.monotonic()
            if time.monotonic() - _last_emit_at >= 4.0:
                _elapsed = int(time.monotonic() - stream_start)
                _e_min, _e_sec = _elapsed // 60, _elapsed % 60
                _stamp = f"{_e_min}:{_e_sec:02d}"
                if _resolve_phase.get("kind") == "audio":
                    _hb = f"Still transcribing audio… ({_stamp})"
                else:
                    _hb = f"Still fetching transcript… ({_stamp})"
                yield emit(_step_obj("transcript", "running", _hb))
                _last_emit_at = time.monotonic()
            _resolve_thread.join(timeout=0.1)
        for _queued_step in _drain_steps():
            yield emit(_queued_step)
        if "error" in _resolve_holder:
            _exc = _resolve_holder["error"]
            if isinstance(_exc, (TranscriptUnavailableError, UnsupportedUrlError)):
                _detail = str(_exc)
                if payload.transcript_hint_debug:
                    _detail += f" Browser hint: {payload.transcript_hint_debug}."
                yield emit({"type": "error", "detail": _detail})
                return
            logger.error(
                "Streaming transcript resolution failed for %s",
                url, exc_info=(_exc.__class__, _exc, _exc.__traceback__),
            )
            yield emit({"type": "error", "detail": "Transcript resolution failed. Check server logs."})
            return
        if _client_disconnected():
            cancel_event.set()
            return
        segments, _relied_on_client_hint, transcript_source = _resolve_holder["result"]
        _source_labels = {
            "extension_hint": "browser",
            "yt_dlp_subtitles": "yt-dlp subtitles",
            "whisper-groq": "Groq Whisper",
            "whisper": "local Whisper",
            "live-captions": "browser live captions",
        }
        _duration = 0.0
        try:
            _duration = float(segments[-1].get("end") or 0.0) if segments else 0.0
        except Exception:  # noqa: BLE001 - label is best-effort telemetry
            _duration = 0.0
        _mins, _secs = int(_duration // 60), int(_duration % 60)
        _duration_label = f"{_mins}m {_secs:02d}s" if _mins else f"{_secs}s"
        yield emit(_step_obj(
            "transcript", "done",
            f"✓ Transcript ready ({len(segments)} segments · {_duration_label} via "
            f"{_source_labels.get(transcript_source, transcript_source)})",
        ))

        all_triggers: list[dict] = []
        timeline: dict | None = None
        duration_sec = 0.0

        # Fact-check streaming pipeline: deepfake forensics is intentionally
        # NOT run here. A single skipped placeholder event is emitted so older
        # clients keep a compatible NDJSON shape (zero download/inference cost).
        forensics_emitted = False
        deepfake_analysis: dict = dict(_DISABLED_DEEPFAKE_PLACEHOLDER)

        def _ready_forensics_event() -> dict | None:
            nonlocal forensics_emitted
            if forensics_emitted:
                return None
            forensics_emitted = True
            return {
                "type": "forensics_ready",
                "deepfake_analysis": deepfake_analysis,
                "deepfake_trigger": None,
            }

        try:
            for event in _call_with_optional_cancel(
                iter_part_timelines,
                url, segments, video_title=_clean_video_title(payload),
                step_callback=_step_cb, cancel_event=cancel_event,
            ):
                if _client_disconnected():
                    cancel_event.set()
                    return
                for _queued_step in _drain_steps():
                    yield emit(_queued_step)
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

        merged = list(all_triggers)
        timeline = dict(timeline)
        timeline["deepfake_analysis"] = deepfake_analysis
        timeline["deepfake_status"] = str(deepfake_analysis.get("status") or "SKIPPED")
        timeline["triggers"] = merged

        for _queued_step in _drain_steps():
            yield emit(_queued_step)
        _elapsed = round(time.monotonic() - stream_start, 1)
        yield emit(_step_obj(
            "scan", "done",
            f"✓ Scan complete — {len(merged)} checkpoint(s) armed in {_elapsed:.1f}s",
        ))
        yield emit({"type": "done", "total_triggers": len(merged)})

    def _generate_wrapped():
        try:
            yield from _generate()
        finally:
            # Generator teardown (client disconnect / response close):
            # signal the transcript worker + Whisper queue to abort.
            cancel_event.set()

    return StreamingResponse(_generate_wrapped(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
