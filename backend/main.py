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
        build_deepfake_trigger,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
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
    from deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,  # noqa: F401  # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS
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
        "Instant timestamped video fact-checking with V2 multimodal deepfake & "
        "lip-sync forensics. Covers transcript extraction, live web verification "
        "(including out-of-context quotes), overlay triggers, and claim-guided "
        "deepfake_analysis on every timeline."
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

        # TEMP_DISABLED_DEEPFAKE_VIDEO_CHECKPOINTS: uncomment to re-enable video forensics triggers
        deepfake_analysis = dict(_DISABLED_DEEPFAKE_PLACEHOLDER)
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


def _resolve_segments_once(
    payload: AnalyzeRequest, url: str, *, warn_callback: Any | None = None
) -> tuple[list, bool, str]:
    raw_hint = payload.transcript_segments if payload.transcript_segments else None
    hint = sanitize_transcript_segments(raw_hint) if raw_hint else []
    if payload.transcript_hint_debug:
        logger.info(
            "Extension transcript hint for %s: %s (sent_segments=%d, usable=%d)",
            url, payload.transcript_hint_debug, len(raw_hint or []), len(hint),
        )
    try:
        segments, transcript_kind = fetch_transcript_with_source(
            url, fallback_segments=hint or None, warn_callback=warn_callback,
            video_title=_clean_video_title(payload),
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
    payload: AnalyzeRequest, url: str, *, warn_callback: Any | None = None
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
        return _resolve_segments_once(payload, url, warn_callback=warn_callback)

    with _INFLIGHT_LOCK:
        entry = _INFLIGHT_TRANSCRIPTS.get(video_id)
        if entry is None:
            entry = {"event": threading.Event(), "result": None, "error": None}
            _INFLIGHT_TRANSCRIPTS[video_id] = entry
            is_leader = True
        else:
            is_leader = False

    if not is_leader:
        entry["event"].wait(timeout=900)
        if entry.get("result") is not None:
            return entry["result"]
        if entry.get("error") is not None:
            raise entry["error"]
        # Leader vanished without an outcome (should not happen): resolve directly.
        return _resolve_segments_once(payload, url, warn_callback=warn_callback)

    try:
        result = _resolve_segments_once(payload, url, warn_callback=warn_callback)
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
                _resolve_holder["result"] = _resolve_segments(
                    payload, url, warn_callback=_resolve_warn_cb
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
            for event in iter_part_timelines(
                url, segments, video_title=_clean_video_title(payload), step_callback=_step_cb
            ):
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

        for _queued_step in _drain_steps():
            yield emit(_queued_step)
        _elapsed = round(time.monotonic() - stream_start, 1)
        yield emit(_step_obj(
            "scan", "done",
            f"✓ Scan complete — {len(merged)} checkpoint(s) armed in {_elapsed:.1f}s",
        ))
        yield emit({"type": "done", "total_triggers": len(merged)})

    return StreamingResponse(_generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
