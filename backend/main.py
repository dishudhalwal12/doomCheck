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

import logging
import os
import shutil
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load backend/.env before importing modules that read environment settings.
load_dotenv(Path(__file__).resolve().with_name(".env"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # noqa: E402

try:  # Running as a package: uvicorn backend.main:app
    from .cache_db import get_cached_timeline, init_db, save_timeline
    from .deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,
    )
    from .deepfake_service import analyze_video as analyze_deepfake_video
    from .factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        analyze_text_claims,
        build_timeline,
        ensure_llm_configured,
        get_demo_timeline,
    )
    from .transcript_service import (
        TranscriptError,
        TranscriptUnavailableError,
        UnsupportedUrlError,
        classify_video_url,
        fetch_transcript,
        sanitize_transcript_segments,
    )
except ImportError:  # Running from inside backend/: uvicorn main:app / python main.py
    from cache_db import get_cached_timeline, init_db, save_timeline
    from deepfake_service import (
        analyze_image_bytes,
        analyze_image_url,
        build_deepfake_trigger,
    )
    from deepfake_service import analyze_video as analyze_deepfake_video
    from factcheck_service import (
        FactCheckConfigError,
        FactCheckError,
        analyze_text_claims,
        build_timeline,
        ensure_llm_configured,
        get_demo_timeline,
    )
    from transcript_service import (
        TranscriptError,
        TranscriptUnavailableError,
        UnsupportedUrlError,
        classify_video_url,
        fetch_transcript,
        sanitize_transcript_segments,
    )

def _ensure_ffmpeg_on_path() -> None:
    """If ffmpeg is not on PATH (e.g. fresh winget install), locate it and prepend to PATH."""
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

# Browser extensions send Origin: chrome-extension://... or moz-extension://...
# Credentials are not used, so a permissive wildcard is safe and simple here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Make sure the SQLite file/table exists even when the module is imported by
# tests or by a server runner that does not use the lifespan context.
init_db()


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
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "DoomFilter",
        "version": "2.0.0",
        "deepfake_status": "ACTIVE_V2",
        "deepfake_engine": "multimodal-v2",
    }


@app.get("/demo-timeline", response_model=TimelineResponse)
def demo_timeline() -> dict:
    """Return three realistic mock triggers at 10s, 25s, and 42s."""
    return get_demo_timeline()


@app.post("/analyze", response_model=TimelineResponse)
def analyze(payload: AnalyzeRequest) -> dict:
    """Analyze a video URL, returning a cached timeline when available."""

    url = payload.url

    # 1. Local cache first: an already-analyzed URL returns immediately, with no
    # LLM key check, transcript fetch, or live web work.
    cached = get_cached_timeline(url)
    if cached is not None and cached.get("deepfake_status") != "FAILED":
        logger.info("Cache hit for %s", url)
        return cached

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
        from concurrent.futures import ThreadPoolExecutor

        def _run_factcheck() -> dict:
            try:
                segments = (
                    fetch_transcript(url, fallback_segments=trusted_hint)
                    if trusted_hint
                    else fetch_transcript(url)
                )
                try:
                    return build_timeline(url, segments)
                except FactCheckConfigError:
                    raise
                except FactCheckError as exc:
                    logger.warning("Fact-check failed for %s (%s); continuing with deepfake forensics.", url, exc)
                    return {"url": url, "deepfake_status": "PENDING_V2", "triggers": []}
            except TranscriptUnavailableError as exc:
                if len(live_hint) >= 3:
                    logger.info(
                        "Using %d extension live-caption segment(s) for %s after backend transcript paths failed.",
                        len(live_hint),
                        url,
                    )
                    return build_timeline(url, live_hint)
                logger.info(
                    "Transcript unavailable for %s (%s); continuing with deepfake forensics only.",
                    url,
                    exc,
                )
                return {"url": url, "deepfake_status": "PENDING_V2", "triggers": []}

        def _run_deepfake() -> dict:
            try:
                return analyze_deepfake_video(url, [])
            except Exception:
                logger.exception("Deepfake forensics failed for %s; continuing without it.", url)
                return {"status": "FAILED", "verdict": "UNKNOWN", "reason": "Could not analyze media frames."}

        with ThreadPoolExecutor(max_workers=2) as pool:
            fc_future = pool.submit(_run_factcheck)
            df_future = pool.submit(_run_deepfake)
            timeline = fc_future.result()
            deepfake_analysis = df_future.result()
        timeline = dict(timeline)
        timeline["deepfake_analysis"] = deepfake_analysis
        timeline["deepfake_status"] = str(deepfake_analysis.get("status") or "COMPLETED")
        deepfake_trigger = build_deepfake_trigger(
            deepfake_analysis, len(timeline.get("triggers") or [])
        )
        if deepfake_trigger is not None:
            merged_triggers = [*(timeline.get("triggers") or []), deepfake_trigger]
            merged_triggers.sort(key=lambda item: float(item.get("trigger_sec") or 0.0))
            timeline["triggers"] = merged_triggers
            logger.info(
                "Injected deepfake checkpoint at %.2fs for %s (verdict=%s, lip_sync=%s).",
                float(deepfake_trigger.get("trigger_sec") or 0.0),
                url,
                deepfake_analysis.get("verdict"),
                deepfake_analysis.get("lip_sync_status"),
            )
    except UnsupportedUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FactCheckConfigError as exc:
        logger.warning("LLM configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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

    try:
        save_timeline(url, timeline)
    except Exception:  # A cache-write failure should not throw away a completed analysis.
        logger.exception("Could not cache timeline for %s", url)

    return timeline


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)


class AnalyzeImageRequest(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None


@app.post("/analyze-text")
def analyze_text_endpoint(payload: AnalyzeTextRequest) -> dict:
    """Extract claims from arbitrary text, run parallel web search, and verify via LLM."""
    try:
        ensure_llm_configured()
        return analyze_text_claims(payload.text)
    except FactCheckConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FactCheckError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected error in /analyze-text")
        raise HTTPException(status_code=500, detail="Text fact-check failed.") from exc


@app.post("/analyze-image")
def analyze_image_endpoint(payload: AnalyzeImageRequest) -> dict:
    """Analyze a standalone image URL or base64 payload for AI-generated / deepfake artifacts."""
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
