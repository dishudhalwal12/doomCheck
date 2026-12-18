"""Multimodal deepfake & lip-sync forensics (DoomFilter V2).

Claim-Guided Adaptive Sampling: instead of scanning a whole long video, the
service inspects one targeted 4-second window — the 4s ending at the first
flagged fact-check trigger, or [5s, 9s] when no claim was flagged. Only that
short clip is downloaded (yt-dlp ranged download, <=480p) and analyzed on CPU:

1. Spatial ViT deepfake classifier on face crops (local `transformers`, or the
   Hugging Face Inference API when `HF_TOKEN` is set).
2. Frequency-domain FFT high-energy ratio on 128x128 grayscale face crops
   (GAN/diffusion upsampling grid artifacts).
3. Audio-visual lip-sync: MediaPipe FaceLandmarker mouth aspect ratio (MAR)
   vs. frame-aligned RMS speech energy (Pearson correlation + lag).

Heavy dependencies (cv2/numpy/scipy/torch/mediapipe) are imported lazily so
`GET /demo-timeline`, the fact-check pipeline, and unit tests stay light when
optional V2 dependencies are not installed. Every public entry point fails
soft: missing deps/models/faces degrade the relevant signal to ``None``
(UNKNOWN) instead of breaking `/analyze`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:  # Running from backend/ (tests, uvicorn main:app --app-dir backend)
    from ytdlp_utils import apply_ytdlp_options
except ImportError:  # Running as a package (uvicorn backend.main:app)
    from .ytdlp_utils import apply_ytdlp_options  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

# Wvolf first: empirically near-perfect on Hemg/deepfake-and-real-images
# (20+20 balanced local benchmark), while prithivMLmods' probabilities were
# inverted/unreliable on the same samples (benchmark ROC-AUC 0.0175 with it
# as primary). Using the inverted model made real videos report ~45% "REAL".
DEFAULT_VIT_MODEL = "Wvolf/ViT_Deepfake_Detection"
DEFAULT_VIT_FALLBACK_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"
DEFAULT_SECONDARY_MODEL = "prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2"
DEFAULT_AI_IMAGE_MODEL = "Ateeqq/ai-vs-human-image-detector"
DEFAULT_AUDIO_MODEL = "MelodyMachine/Deepfake-audio-detection-V2"
_ENSEMBLE_SUSPICIOUS_THRESHOLD = 0.50
_ENSEMBLE_DEEPFAKE_THRESHOLD = 0.78
# Consensus guardrail (from teammate branch): a single signal family spiking
# high is never enough for DEEPFAKE_DETECTED; two families must agree.
_CONSENSUS_WVOLF_MIN = 0.70
_CONSENSUS_SIGLIP2_MIN = 0.65
_CONSENSUS_STRONG_VISUAL_MIN = 0.85
_CONSENSUS_FFT_MIN = 0.35
_VERIFIED_WVOLF_MIN = 0.78
_VERIFIED_SIGLIP2_MIN = 0.75
# FF++ EfficientNet-B0 (Xicor9) local face-swap signal, added as an extra
# family beside Wvolf/SigLIP2 — never a replacement for the calibrated core.
FFPP_MODEL_ID = "Xicor9/efficientnet-b0-ffpp-c23"
FFPP_MODEL_FILE = "efficientnet_b0_ffpp_c23.pth"
# SOTA primary face-forensics backbone (WACV 2026, arXiv:2508.06248):
# CLIP ViT-L/14 + linear probe head, custom modeling code vendored in
# backend/gend_modeling.py (MIT). Pinned to the exact HF commit probed live.
GEND_MODEL_ID = "yermandy/GenD_CLIP_L_14"
GEND_MODEL_REVISION = "891ce014a0308386c4d7d25b3dcf436a22db5504"
GEND_CLIP_BACKBONE = "openai/clip-vit-large-patch14"
# TwinD (Nov 2026) evaluated in the Step-1 probe but NOT wired: its HF repo
# ships weights only (no modeling code/config), so loading it would require
# vendoring the authors' external GitHub inference code. SHA recorded here
# for a future vendoring pass; GenD_CLIP_L_14 is the sole SOTA backbone.
TWIND_MODEL_ID = "yermandy/TwinD"
TWIND_MODEL_REVISION = "e9557c68533b6ec2388973e7f5eba456536892bb"
_FFPP_INPUT_SIZE = 224
_FFPP_MIN_FACE_WIDTH = 64
_FFPP_BLUR_VAR_MIN = 18.0
# Two sharp crops are enough for FF++ consensus on short captures (PR #3);
# per-frame gates stay >=100px wide and Laplacian variance >=60.
_SHARP_FACE_MIN_FRAMES = 2
_FFPP_MIN_SHARP_FRAMES = _SHARP_FACE_MIN_FRAMES
# Pin every local model to the exact Hugging Face commit used by the
# reference image (PR #3). Docker pre-downloads these snapshots at build
# time (backend/scripts/prefetch_models.py) and runs offline, so local and
# Docker runs load identical weights.
MODEL_REVISIONS: dict[str, str] = {
    DEFAULT_VIT_MODEL: "f7f34ca885b39dfa712057fa3cc34c9372003003",
    DEFAULT_VIT_FALLBACK_MODEL: "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093",
    DEFAULT_SECONDARY_MODEL: "4b0c6081b9c9d890cf0251d7a5e736adc10f2d49",
    DEFAULT_AI_IMAGE_MODEL: "60e82406916921b823616bee33397baab38af3f0",
    DEFAULT_AUDIO_MODEL: "de3cde5a29c449bb5268814e421b46bf6ebdcd72",
    FFPP_MODEL_ID: "21aebf2d1c8a7ba85eb61734884c50c877c38ea3",
    GEND_MODEL_ID: GEND_MODEL_REVISION,
    TWIND_MODEL_ID: TWIND_MODEL_REVISION,
}
# RAIW source classifier (fail-soft third consensus family; see _raiw_*).
RAIW_SOURCE_MODEL_ID = "wiltodelta/raiw-source-classify"
_RAIW_HIT_PROB = 0.80
_RAIW_DEEPFAKE_HITS = 2
# RAIW (wiltodelta/raiw-source-classify) is intentionally NOT wired in yet:
# its package is undeclared upstream, so it stays out until pinned in
# requirements and verified on Apple Silicon (see plan).
_MODEL_DISABLE_VALUES = {"off", "false", "none", "0"}
_MAX_FRAME_BASE64_BYTES = 500 * 1024
_AUDIO_MAX_BYTES = 15 * 1024 * 1024
_AUDIO_SAMPLE_RATE = 16000
_AUDIO_MAX_SECONDS = 10.0
DEFAULT_DETECTION_THRESHOLD = 0.5
DEFAULT_WINDOW_SEC = 4.0
DEFAULT_NO_CLAIM_WINDOW = (5.0, 9.0)
DEFAULT_FRAMES = 8
DEFAULT_TARGET_HEIGHT = 720
DEFAULT_SCAN_WINDOWS = 3
TARGET_FACE_SIZE = 128
# Lip-sync needs a real time series. With only a handful of detected faces a
# spurious cross-correlation lag is easy (e.g. 4 static frames reported a
# -977ms "mismatch" on a real video), so require at least 5 paired samples.
MIN_LIP_SYNC_SAMPLES = 5

_YOUTUBE_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel MacOS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
_FACELANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

_VIT_LOCK = threading.Lock()
_VIT_PIPELINES: dict[str, Any] = {}
# Failure registries map model -> monotonic failure time. A failed model is
# retried after the cooldown instead of being dead until process restart.
_VIT_FAILED_MODELS: dict[str, float] = {}
_IMAGE_MODEL_LOCK = threading.Lock()
_IMAGE_PIPELINES: dict[str, Any] = {}
_IMAGE_FAILED_MODELS: dict[str, float] = {}
_AUDIO_MODEL_LOCK = threading.Lock()
_AUDIO_PIPELINES: dict[str, Any] = {}
_AUDIO_FAILED_MODELS: dict[str, float] = {}
_FFPP_MODEL_LOCK = threading.Lock()
_FFPP_MODEL: Any | None = None
_FFPP_MODEL_FAILED_AT: float | None = None
_RAIW_LOCK = threading.Lock()
_RAIW_FAILED_AT: float | None = None
_FACE_CASCADE: Any | None = None
_FACE_CASCADE_TRIED = False
_YUNET_DETECTORS: dict[str, Any] = {}

# MediaPipe FaceMesh inner-lip indices (468-topology, also present in 478 output).
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291
_MOUTH_TOP = 13
_MOUTH_BOTTOM = 14


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return float(default)
    return value if math.isfinite(value) else float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return int(default)
    try:
        return int(float(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return int(default)


def deepfake_enabled() -> bool:
    raw = os.getenv("DEEPFAKE_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off", ""}


def get_window_seconds() -> float:
    return max(2.0, min(10.0, _env_float("DEEPFAKE_WINDOW_SEC", DEFAULT_WINDOW_SEC)))


def get_frame_count() -> int:
    return max(4, min(16, _env_int("DEEPFAKE_FRAMES", DEFAULT_FRAMES)))


def get_target_height() -> int:
    return max(144, min(1080, _env_int("DEEPFAKE_TARGET_HEIGHT", DEFAULT_TARGET_HEIGHT)))


def get_scan_windows() -> int:
    return max(1, min(6, _env_int("DEEPFAKE_SCAN_WINDOWS", DEFAULT_SCAN_WINDOWS)))


def get_detection_threshold() -> float:
    return max(0.0, min(1.0, _env_float("DEEPFAKE_THRESHOLD", DEFAULT_DETECTION_THRESHOLD)))


def get_lip_rms_threshold() -> float:
    return max(0.0, min(0.5, _env_float("DEEPFAKE_LIP_RMS_THRESHOLD", 0.02)))


def model_revision(model_id: str | None) -> str | None:
    """Pinned Hugging Face revision for a local model, or None for custom ids."""
    if not model_id:
        return None
    return MODEL_REVISIONS.get(str(model_id).strip())


def get_vit_models() -> list[str]:
    primary = os.getenv("DEEPFAKE_VIT_MODEL", DEFAULT_VIT_MODEL).strip() or DEFAULT_VIT_MODEL
    fallback = (
        os.getenv("DEEPFAKE_FALLBACK_MODEL", DEFAULT_VIT_FALLBACK_MODEL).strip()
        or DEFAULT_VIT_FALLBACK_MODEL
    )
    return [primary] if primary == fallback else [primary, fallback]


def _configured_model(env_name: str, default: str) -> str | None:
    """Model id from env; unset -> default, disable sentinel -> None."""
    raw = os.getenv(env_name)
    if raw is None:
        return default
    value = raw.strip()
    if value.lower() in _MODEL_DISABLE_VALUES:
        return None
    return value or default


def get_secondary_model() -> str | None:
    return _configured_model("DEEPFAKE_SECONDARY_MODEL", DEFAULT_SECONDARY_MODEL)


def get_ai_image_model() -> str | None:
    return _configured_model("AI_IMAGE_DETECTOR_MODEL", DEFAULT_AI_IMAGE_MODEL)


def get_audio_model() -> str | None:
    return _configured_model("AUDIO_DEEPFAKE_MODEL", DEFAULT_AUDIO_MODEL)


def _hf_token_configured() -> bool:
    return bool((os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip())


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _module_available(name: str) -> bool:
    """True when ``name`` is importable (presence check, no heavy import)."""
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def deepfake_strict() -> bool:
    """Strict transparency is the default: no silent failure hiding.

    With strict mode on, model failures are NOT cached behind a 300s
    cooldown that quietly returns ``None`` on later scans; the trace
    surfaces every error and the next scan retries the load. Set
    ``DEEPFAKE_STRICT=false`` to restore the legacy 300s cooldown.
    """
    return os.getenv("DEEPFAKE_STRICT", "true").strip().lower() not in {"0", "false", "no", "off"}


def _model_failure_cooldown_sec() -> float:
    override = os.getenv("DEEPFAKE_MODEL_FAILURE_COOLDOWN_SEC", "").strip()
    if override:
        return max(0.0, _env_float("DEEPFAKE_MODEL_FAILURE_COOLDOWN_SEC", 0.0))
    return 0.0 if deepfake_strict() else 300.0


def _model_in_failure_cooldown(failed: dict[str, float], model_id: str) -> bool:
    """True while a failed model should not be retried yet."""
    failed_at = failed.get(model_id)
    if failed_at is None:
        return False
    if time.monotonic() - failed_at >= _model_failure_cooldown_sec():
        failed.pop(model_id, None)
        return False
    return True


def _mark_model_failed(failed: dict[str, float], model_id: str) -> None:
    failed[model_id] = time.monotonic()


def _classifier_id2label(classifier: Any) -> dict[str, str]:
    """Read ``model.config.id2label`` dynamically; never assume class indexes."""
    model = getattr(classifier, "model", None)
    config = getattr(model, "config", None) or getattr(classifier, "config", None)
    mapping = getattr(config, "id2label", None)
    if not isinstance(mapping, dict):
        return {}
    return {str(key): str(value) for key, value in mapping.items()}


def _relabel_outputs_from_id2label(raw: Any, id2label: dict[str, str]) -> Any:
    """Resolve LABEL_n / numeric labels through the model's id2label mapping."""
    if not id2label:
        return raw
    if isinstance(raw, list):
        return [_relabel_outputs_from_id2label(item, id2label) for item in raw]
    if isinstance(raw, tuple):
        return tuple(_relabel_outputs_from_id2label(item, id2label) for item in raw)
    if isinstance(raw, dict):
        label = str(raw.get("label") or "")
        mapped = id2label.get(label)
        if mapped is None and label.lower().startswith("label_"):
            mapped = id2label.get(label.rsplit("_", 1)[-1])
        if mapped and mapped != label:
            return {**raw, "label": mapped}
    return raw


def _cached_id2label(model_id: str | None, registry: dict[str, Any]) -> dict[str, str]:
    if not model_id:
        return {}
    return _classifier_id2label(registry.get(model_id))


# ---------------------------------------------------------------------------
# Sampling window selection
# ---------------------------------------------------------------------------

def choose_sampling_window(
    triggers: Sequence[dict[str, Any]] | None = None,
    window_sec: float | None = None,
) -> list[float]:
    """Pick the 4s window to inspect: ending at the first flagged trigger.

    Falls back to [5s, 9s] (scaled by the configured window length) when no
    usable trigger timestamp exists.
    """
    duration = get_window_seconds() if window_sec is None else max(0.5, float(window_sec))
    target: float | None = None
    for trigger in triggers or []:
        if not isinstance(trigger, dict):
            continue
        try:
            value = float(trigger.get("trigger_sec"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            target = value if target is None else min(target, value)
    if target is None:
        start = DEFAULT_NO_CLAIM_WINDOW[0]
        return [round(start, 3), round(start + duration, 3)]
    start = max(0.0, target - duration)
    return [round(start, 3), round(start + duration, 3)]


def choose_full_scan_windows(
    duration_sec: float | None,
    window_sec: float | None = None,
    max_windows: int | None = None,
) -> list[list[float]]:
    """Pick up to ``max_windows`` non-overlapping windows spread over the video.

    The standalone deepfake pipeline must not rely on a single 4s claim window:
    manipulation can appear anywhere. Falls back to the claim-guided default
    window when the duration cannot be probed.
    """
    duration = get_window_seconds() if window_sec is None else max(0.5, float(window_sec))
    limit = get_scan_windows() if max_windows is None else max(1, int(max_windows))
    if duration_sec is None:
        return [choose_sampling_window(None, duration)]
    try:
        total = float(duration_sec)
    except (TypeError, ValueError):
        return [choose_sampling_window(None, duration)]
    if not math.isfinite(total) or total <= 0:
        return [choose_sampling_window(None, duration)]
    if total <= duration:
        return [[0.0, round(total, 3)]]
    count = min(limit, max(1, int(total // duration)))
    if count == 1:
        start = max(0.0, (total - duration) / 2.0)
        return [[round(start, 3), round(start + duration, 3)]]
    last_start = max(0.0, total - duration)
    windows: list[list[float]] = []
    for index in range(count):
        start = round(index * last_start / (count - 1), 3)
        windows.append([start, round(start + duration, 3)])
    return windows


def _build_deepfake_reason(
    status: str,
    verdict: str,
    score: float,
    visual: float | None,
    fft: float | None,
    lip_status: str,
) -> str:
    if status == "SKIPPED":
        return "Deepfake forensics skipped."
    if status == "FAILED":
        return "Could not analyze media frames for deepfake artifacts."
    if verdict == "NO_FACE_DETECTED":
        return "No human face detected in the sampled frames."
    parts: list[str] = []
    if visual is not None:
        parts.append(f"ViT AI-score: {round(_clamp01(visual) * 100)}%")
    if fft is not None:
        parts.append(f"FFT artifact score: {round(_clamp01(fft) * 100)}%")
    if lip_status in {"SYNCED", "LIP_SYNC_MISMATCH"}:
        parts.append(f"Lip-sync: {lip_status.replace('_', ' ').lower()}")
    detail = f" ({', '.join(parts)})" if parts else ""
    if verdict == "DEEPFAKE_DETECTED":
        return f"Likely AI-generated or manipulated{detail}."
    if verdict == "SUSPICIOUS_MANIPULATION":
        return f"Suspicious manipulation signals detected{detail}."
    if verdict == "AUTHENTIC":
        return f"Appears natural / authentic{detail}."
    return f"Forensics inconclusive{detail}."


def _base_analysis(
    status: str,
    verdict: str,
    window: Sequence[float],
    *,
    score: float = 0.0,
    visual: float | None = None,
    fft: float | None = None,
    corr: float | None = None,
    lip_status: str = "UNKNOWN",
    lag_ms: float | None = None,
    frames: int = 0,
    windows_analyzed: Sequence[Sequence[float]] | None = None,
    trigger_sec: float | None = None,
    ai_generated: float | None = None,
    face_swap: float | None = None,
    models_used: Sequence[str] | None = None,
    capture_source: str | None = None,
    face_detected: bool | None = None,
    provenance: dict[str, Any] | None = None,
    roi_applied: bool = False,
    selected_window_sec: Sequence[float] | None = None,
    audio_clone_score: float | None = None,
    platform_ai_disclosure: dict[str, Any] | None = None,
    model_trace: Sequence[dict[str, Any]] | None = None,
    face_detector_used: str | None = None,
    face_boxes: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    analysis: dict[str, Any] = {
        "status": status,
        "verdict": verdict,
        "reason": _build_deepfake_reason(status, verdict, score, visual, fft, lip_status),
        "deepfake_score": round(_clamp01(score), 4),
        "visual_vit_prob": round(_clamp01(visual), 4) if visual is not None else None,
        "fft_artifact_score": round(_clamp01(fft), 4) if fft is not None else None,
        "lip_sync_correlation": round(max(-1.0, min(1.0, float(corr))), 4) if corr is not None else None,
        "lip_sync_status": lip_status,
        "lip_sync_lag_ms": round(float(lag_ms), 1) if lag_ms is not None and math.isfinite(float(lag_ms)) else None,
        "sampled_window_sec": [round(float(window[0]), 3), round(float(window[1]), 3)],
        "frames_analyzed": int(frames),
    }
    if windows_analyzed:
        analysis["windows_analyzed"] = [
            [round(float(item[0]), 3), round(float(item[1]), 3)] for item in windows_analyzed
        ]
    if trigger_sec is not None and math.isfinite(float(trigger_sec)):
        analysis["trigger_sec"] = round(float(trigger_sec), 3)
    if ai_generated is not None:
        analysis["ai_generated_score"] = round(_clamp01(ai_generated), 4)
    if face_swap is not None:
        analysis["face_swap_score"] = round(_clamp01(face_swap), 4)
    if models_used:
        analysis["models_used"] = [str(m) for m in models_used]
    if capture_source:
        analysis["capture_source"] = str(capture_source)
    if face_detected is not None:
        analysis["face_detected"] = bool(face_detected)
    if provenance is not None:
        analysis["provenance"] = provenance
    analysis["roi_applied"] = bool(roi_applied)
    if selected_window_sec is not None:
        try:
            analysis["selected_window_sec"] = [
                round(float(selected_window_sec[0]), 3),
                round(float(selected_window_sec[1]), 3),
            ]
        except Exception:
            pass
    if audio_clone_score is not None:
        analysis["audio_clone_score"] = round(_clamp01(float(audio_clone_score)), 4)
    if platform_ai_disclosure is not None:
        analysis["platform_ai_disclosure"] = platform_ai_disclosure
    analysis["model_trace"] = [dict(entry) for entry in (model_trace or [])]
    if face_detector_used:
        analysis["face_detector_used"] = str(face_detector_used)
    analysis["face_boxes"] = [dict(box) for box in (face_boxes or []) if isinstance(box, dict)]
    return _attach_forensic_summary(analysis)


# ---------------------------------------------------------------------------
# Provenance (pure-Python C2PA/XMP/EXIF scan), ROI crop, forensic tags
# ---------------------------------------------------------------------------

_GENERATIVE_PROVENANCE_MARKERS: tuple[str, ...] = (
    "google deepmind",
    "made with google ai",
    "imagen",
    "synthid",
    "seedance",
    "dreamina",
    "openai",
    "dall-e",
    "dall\u00b7e",
    "sora",
    "chatgpt",
    "midjourney",
    "stable diffusion",
    "flux.1",
    "comfyui",
    "adobe firefly",
    "elevenlabs",
    "runwayml",
    "kling ai",
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "c2pa.ai_generative",
)
_C2PA_PRESENT_MARKERS: tuple[str, ...] = ("jumb", "c2pa")
_PROVENANCE_SCAN_CAP = 4 * 1024 * 1024
_PROVENANCE_NOTE = (
    "Metadata absence never proves authenticity: social platforms strip "
    "C2PA/EXIF metadata during re-encoding."
)


def inspect_media_provenance(raw_bytes: bytes) -> dict[str, Any]:
    """Zero-dependency binary scan for C2PA / generative metadata markers.

    Generative markers (explicit AI-tool signatures) set
    ``generative_found``; generic C2PA/JUMBF presence (including camera
    ``digitalCapture`` credentials) only sets ``c2pa_present`` and is never
    treated as AI evidence. Bare vendor strings like "Google" or
    "ByteDance" are deliberately NOT matched (real camera EXIF false
    positives). Uses the optional ``c2pa`` library only if importable.
    """
    data = bytes(raw_bytes or b"")[:_PROVENANCE_SCAN_CAP] if raw_bytes else b""
    lowered = data.lower()
    generative_hits = [
        marker for marker in _GENERATIVE_PROVENANCE_MARKERS
        if marker.encode("utf-8") in lowered
    ]
    c2pa_present = any(marker.encode("utf-8") in lowered for marker in _C2PA_PRESENT_MARKERS)
    digital_capture = b"digitalcapture" in lowered
    c2pa_library = False
    try:
        import c2pa  # noqa: F401  (optional; never required)

        c2pa_library = True
    except Exception:
        c2pa_library = False
    generative_found = bool(generative_hits)
    return {
        "found": generative_found,
        "generative_found": generative_found,
        "c2pa_present": c2pa_present,
        "markers": generative_hits,
        "sources": {
            "c2pa": c2pa_present,
            "generative": generative_found,
            "digital_capture": digital_capture,
            "c2pa_library": c2pa_library,
        },
        "note": _PROVENANCE_NOTE,
    }


def _normalize_crop_box(crop_box: Any) -> tuple[float, float, float, float] | None:
    """Validate/clamp a normalized ``{x,y,w,h}`` box; ``None`` when invalid."""
    if not isinstance(crop_box, dict):
        return None
    try:
        x = float(crop_box.get("x"))
        y = float(crop_box.get("y"))
        w = float(crop_box.get("w"))
        h = float(crop_box.get("h"))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return None
    x = min(1.0, max(0.0, x))
    y = min(1.0, max(0.0, y))
    w = min(1.0 - x, max(0.0, w))
    h = min(1.0 - y, max(0.0, h))
    if w < 0.01 or h < 0.01:
        return None
    return (x, y, w, h)


def _crop_box_is_full(crop_box: tuple[float, float, float, float] | None) -> bool:
    return crop_box is None or (
        crop_box[0] <= 0.0 and crop_box[1] <= 0.0 and crop_box[2] >= 0.999 and crop_box[3] >= 0.999
    )


def _apply_crop_box(frame_bgr: Any, crop_box: Any) -> Any:
    """Crop a decoded frame to a normalized ROI box (no-op when full/invalid).

    Applied BEFORE face detection and every visual model on both paths so
    out-of-ROI tickers/logos/ads can never pollute the forensic signals.
    """
    box = _normalize_crop_box(crop_box) if not isinstance(crop_box, tuple) else crop_box
    if box is None or _crop_box_is_full(box):
        return frame_bgr
    try:
        height_px, width_px = frame_bgr.shape[:2]
    except Exception:
        return frame_bgr
    if width_px <= 0 or height_px <= 0:
        return frame_bgr
    x, y, w, h = box
    x1 = min(width_px - 1, max(0, int(round(x * width_px))))
    y1 = min(height_px - 1, max(0, int(round(y * height_px))))
    x2 = min(width_px, max(x1 + 1, int(round((x + w) * width_px))))
    y2 = min(height_px, max(y1 + 1, int(round((y + h) * height_px))))
    cropped = frame_bgr[y1:y2, x1:x2]
    return cropped if getattr(cropped, "size", 0) else frame_bgr


def _project_face_box_to_full_frame(
    box: Any,
    frame_w: float,
    frame_h: float,
    crop_box: tuple[float, float, float, float] | None,
    roi_applied: bool,
    timestamp_sec: float,
    frame_index: int,
    detector: str,
    confidence: Any = None,
) -> dict[str, Any] | None:
    """Project a pixel face box detected in an (ROI-)cropped frame back to
    full-frame normalized ``[0, 1]`` coordinates.

    ``box`` is ``(x, y, w, h)`` in cropped-frame pixels; ``frame_w``/``frame_h``
    are that cropped frame's dimensions. When ``roi_applied`` the crop offset
    and scale are composed so the result addresses the ORIGINAL video frame.
    """
    try:
        bx, by, bw, bh = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        fw = float(frame_w)
        fh = float(frame_h)
    except (TypeError, ValueError, IndexError):
        return None
    if fw <= 0 or fh <= 0 or bw <= 0 or bh <= 0:
        return None
    nx, ny, nw, nh = bx / fw, by / fh, bw / fw, bh / fh
    if roi_applied and crop_box is not None:
        cx, cy, cw, ch = crop_box
        nx = cx + nx * cw
        ny = cy + ny * ch
        nw = nw * cw
        nh = nh * ch
    nx = min(1.0, max(0.0, nx))
    ny = min(1.0, max(0.0, ny))
    nw = min(1.0 - nx, max(0.0, nw))
    nh = min(1.0 - ny, max(0.0, nh))
    if nw <= 0.0 or nh <= 0.0:
        return None
    conf: float | None = None
    try:
        if confidence is not None:
            conf = round(min(1.0, max(0.0, float(confidence))), 4)
    except (TypeError, ValueError):
        conf = None
    return {
        "frame_index": int(frame_index),
        "timestamp_sec": round(float(timestamp_sec), 3),
        "x": round(nx, 4),
        "y": round(ny, 4),
        "w": round(nw, 4),
        "h": round(nh, 4),
        "detector": str(detector),
        "confidence": conf,
    }


_PLAIN_VERDICTS: dict[str, str] = {
    "DEEPFAKE_DETECTED": "FAKE \u2014 DEEPFAKE DETECTED",
    "VOICE_CLONE_DETECTED": "FAKE \u2014 VOICE CLONE DETECTED",
    "AI_GENERATED": "AI-GENERATED CONTENT",
    "SUSPICIOUS_MANIPULATION": "SUSPICIOUS \u2014 NEEDS REVIEW",
    "AUTHENTIC": "AUTHENTIC \u2014 LIKELY REAL",
    "NO_FACE_DETECTED": "NO FACE DETECTED",
    "ERROR": "SCAN ERROR \u2014 CORE MODELS FAILED",
}


def _crop_laplacian_var(crop: Any) -> float:
    """Laplacian variance of a face crop (FF++ sharpness evidence for traces)."""
    try:
        import cv2

        if crop is None or getattr(crop, "size", 0) == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if getattr(crop, "ndim", 2) == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return 0.0


def _ffpp_min_sharp_frames(face_count: int) -> int:
    """FF++ needs >=2 sharp faces when >=3 exist, else >=1 (short captures)."""
    return _SHARP_FACE_MIN_FRAMES if face_count >= 3 else 1


def _attach_forensic_summary(analysis: dict[str, Any]) -> dict[str, Any]:
    """Attach deterministic forensic tags + plain-language verdict/reason.

    Pure function of the analysis dict; idempotent and safe to re-run after
    late fields (provenance, verified flag, audio boost) are added.
    """
    verdict = str(analysis.get("verdict") or "UNKNOWN")
    def _num(key: str) -> float | None:
        value = analysis.get(key)
        try:
            return float(value) if value is not None and math.isfinite(float(value)) else None
        except (TypeError, ValueError):
            return None

    face_swap = _num("face_swap_score")
    if face_swap is None:
        face_swap = _num("visual_vit_prob")
    ai_generated = _num("ai_generated_score")
    audio_clone = _num("audio_clone_score")
    if audio_clone is None:
        audio_clone = _num("fake_probability")
    fft_score = _num("fft_artifact_score")
    lip_status = str(analysis.get("lip_sync_status") or "UNKNOWN")
    provenance = analysis.get("provenance") if isinstance(analysis.get("provenance"), dict) else {}
    disclosure = (
        analysis.get("platform_ai_disclosure")
        if isinstance(analysis.get("platform_ai_disclosure"), dict)
        else {}
    )
    tags: list[str] = []
    if face_swap is not None and face_swap >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
        tags.append("FACE SWAP")
    if ai_generated is not None and ai_generated >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
        tags.append("AI GENERATED")
    if (audio_clone is not None and audio_clone >= _ENSEMBLE_DEEPFAKE_THRESHOLD) or verdict == "VOICE_CLONE_DETECTED":
        tags.append("VOICE CLONE")
    if lip_status == "LIP_SYNC_MISMATCH":
        tags.append("LIP-SYNC MISMATCH")
    if (
        fft_score is not None
        and fft_score >= _CONSENSUS_FFT_MIN
        and verdict in {"DEEPFAKE_DETECTED", "SUSPICIOUS_MANIPULATION", "VOICE_CLONE_DETECTED"}
    ):
        tags.append("SYNTHETIC ARTIFACTS")
    if provenance.get("generative_found") or provenance.get("found"):
        tags.append("AI METADATA / C2PA")
    if disclosure.get("detected"):
        tags.append("PLATFORM AI LABEL")
    if provenance.get("c2pa_present") and "AI METADATA / C2PA" not in tags:
        tags.append("C2PA PRESENT")
    if analysis.get("roi_applied"):
        tags.append("ROI SCOPED")
    if analysis.get("verified_account"):
        tags.append("VERIFIED ACCOUNT")
    if analysis.get("guardrail_note"):
        tags.append("CONSENSUS CAPPED")
    if verdict == "AUTHENTIC":
        tags.append("AUTHENTIC SIGNAL")
    if verdict == "NO_FACE_DETECTED":
        tags.append("NO FACE DETECTED")
    for extra_tag in analysis.pop("extra_tags", None) or []:
        if extra_tag not in tags:
            tags.append(str(extra_tag))
    analysis["forensic_tags"] = tags
    plain_override = analysis.pop("_plain_verdict_override", None)
    analysis["plain_verdict"] = plain_override or _PLAIN_VERDICTS.get(
        verdict, "UNKNOWN \u2014 COULD NOT VERIFY"
    )
    drivers: list[str] = []
    if "FACE SWAP" in tags:
        drivers.append("face-swap signals")
    if "AI GENERATED" in tags:
        drivers.append("AI-generation signals")
    if "VOICE CLONE" in tags:
        drivers.append("voice-clone signals")
    if "LIP-SYNC MISMATCH" in tags:
        drivers.append("lip-sync mismatch")
    if "AI METADATA / C2PA" in tags:
        drivers.append("generative metadata")
    if "PLATFORM AI LABEL" in tags:
        drivers.append("the platform's own AI label")
    if verdict == "DEEPFAKE_DETECTED":
        reason = "Multiple forensic signals agree this media was manipulated or synthetically generated."
    elif verdict == "VOICE_CLONE_DETECTED":
        reason = "The voice in this media sounds synthetically cloned."
    elif verdict == "AI_GENERATED":
        reason = "This media looks AI-generated."
    elif verdict == "SUSPICIOUS_MANIPULATION":
        reason = "Some signals look manipulated, but corroboration is incomplete \u2014 treat with caution."
    elif verdict == "AUTHENTIC":
        reason = "No manipulation signals were found in the analyzed region."
    elif verdict == "NO_FACE_DETECTED":
        reason = "No face was found in the analyzed frames, so face forensics could not run."
    elif verdict == "ERROR":
        reason = "Core visual detectors failed to run, so no verdict can be trusted."
    else:
        reason = "Forensics could not reach a conclusion on this media."
    if drivers and verdict in {"DEEPFAKE_DETECTED", "VOICE_CLONE_DETECTED", "SUSPICIOUS_MANIPULATION", "AI_GENERATED"}:
        joined = ", ".join(drivers)
        reason = f"Driven by {joined}. " + reason[0].lower() + reason[1:]
    analysis["plain_reason"] = reason
    return analysis


def build_forensic_tags_and_summary(analysis: dict[str, Any]) -> dict[str, Any]:
    """Public wrapper: (re)attach forensic tags + plain-language summary."""
    return _attach_forensic_summary(analysis)


def skipped_analysis(
    triggers: Sequence[dict[str, Any]] | None = None,
    window_sec: float | None = None,
) -> dict[str, Any]:
    """Analysis placeholder used when forensics are disabled/not yet run."""
    return _base_analysis("SKIPPED", "UNKNOWN", choose_sampling_window(triggers, window_sec))


def failed_analysis(
    window: Sequence[float],
    triggers: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _base_analysis("FAILED", "UNKNOWN", window)


# ---------------------------------------------------------------------------
# Signal 2 - FFT spectral artifact score (pure numpy, unit-testable)
# ---------------------------------------------------------------------------

def compute_fft_artifact_score(face_gray: Any) -> float:
    """High-frequency energy ratio of a grayscale face crop, mapped to 0..1.

    GAN/diffusion upsampling leaves periodic grid energy at high spatial
    frequencies. We FFT the (Hann-windowed) 128x128 crop and measure the
    fraction of spectral energy outside 35% of the normalized radius, then
    linearly map the natural-face band (~0.06) to synthetic-heavy band (~0.34).
    """
    import numpy as np

    arr = np.asarray(face_gray)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    arr = arr.astype(np.float32)
    if arr.shape != (TARGET_FACE_SIZE, TARGET_FACE_SIZE):
        # Nearest-neighbour resize without cv2 to keep this pure-numpy path.
        rows = (np.linspace(0, arr.shape[0] - 1, TARGET_FACE_SIZE)).astype(int)
        cols = (np.linspace(0, arr.shape[1] - 1, TARGET_FACE_SIZE)).astype(int)
        arr = arr[np.ix_(rows, cols)]
    arr = arr - float(arr.mean())
    window_1d = np.hanning(TARGET_FACE_SIZE).astype(np.float32)
    window = np.outer(window_1d, window_1d)
    spectrum = np.fft.fftshift(np.fft.fft2(arr * window))
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float64)
    total = float(power.sum())
    if total <= 0 or not math.isfinite(total):
        return 0.0
    yy, xx = np.indices((TARGET_FACE_SIZE, TARGET_FACE_SIZE), dtype=np.float64)
    center = (TARGET_FACE_SIZE - 1) / 2.0
    dist = np.sqrt((yy - center) ** 2 + (xx - center) ** 2) / (center * math.sqrt(2.0))
    ratio = float(power[dist > 0.35].sum()) / total
    return _clamp01((ratio - 0.06) / 0.28)


# ---------------------------------------------------------------------------
# Signal 3 helpers - MAR, Pearson correlation, lag (pure, unit-testable)
# ---------------------------------------------------------------------------

def compute_mouth_aspect_ratio(
    landmarks: Sequence[Any], width: float, height: float
) -> float | None:
    """Mouth Aspect Ratio from normalized landmarks: |13-14| / |61-291|."""
    needed = (_MOUTH_LEFT, _MOUTH_RIGHT, _MOUTH_TOP, _MOUTH_BOTTOM)
    if landmarks is None or len(landmarks) <= max(needed):
        return None

    def point(index: int) -> tuple[float, float] | None:
        item = landmarks[index]
        try:
            if isinstance(item, dict):
                x, y = float(item.get("x", 0.0)), float(item.get("y", 0.0))
            else:
                x, y = float(item.x), float(item.y)  # MediaPipe NormalizedLandmark
        except (AttributeError, TypeError, ValueError):
            try:
                x, y = float(item[0]), float(item[1])
            except Exception:
                return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (x * float(width), y * float(height))

    left = point(_MOUTH_LEFT)
    right = point(_MOUTH_RIGHT)
    top = point(_MOUTH_TOP)
    bottom = point(_MOUTH_BOTTOM)
    if None in (left, right, top, bottom):
        return None
    assert left and right and top and bottom
    width_px = math.hypot(left[0] - right[0], left[1] - right[1])
    height_px = math.hypot(top[0] - bottom[0], top[1] - bottom[1])
    if width_px <= 1e-9:
        return None
    return height_px / width_px


def _pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float | None:
    import numpy as np

    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.size < 3 or left.size != right.size:
        return None
    if float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return None
    try:
        from scipy.stats import pearsonr

        value, _pvalue = pearsonr(left, right)
        result = float(value)
    except Exception:
        matrix = np.corrcoef(left, right)
        result = float(matrix[0, 1]) if matrix.shape == (2, 2) else float("nan")
    if not math.isfinite(result):
        return None
    return max(-1.0, min(1.0, result))


def _cross_correlation_lag_ms(
    lip_signal: Sequence[float],
    energy: Sequence[float],
    sample_times_sec: Sequence[float],
) -> float | None:
    import numpy as np

    lip = np.asarray(lip_signal, dtype=np.float64)
    power = np.asarray(energy, dtype=np.float64)
    if lip.size < 3 or lip.size != power.size:
        return None
    if float(np.std(lip)) <= 1e-12 or float(np.std(power)) <= 1e-12:
        return None
    lip_demeaned = lip - float(lip.mean())
    power_demeaned = power - float(power.mean())
    correlation = np.correlate(lip_demeaned, power_demeaned, mode="full")
    lag_samples = int(np.argmax(correlation)) - (lip.size - 1)
    times = [float(t) for t in sample_times_sec]
    diffs = [times[i + 1] - times[i] for i in range(len(times) - 1) if times[i + 1] > times[i]]
    interval = float(np.median(diffs)) if diffs else 0.25
    return float(lag_samples) * interval * 1000.0


def _lip_sync_metrics(
    mar_values: Sequence[float],
    energy_values: Sequence[float],
    sample_times_sec: Sequence[float],
    speech_active: bool,
) -> tuple[float | None, float | None, str]:
    """Return (correlation, lag_ms, lip_sync_status) for aligned series."""
    if (
        len(mar_values) < MIN_LIP_SYNC_SAMPLES
        or len(mar_values) != len(energy_values)
        or len(mar_values) != len(sample_times_sec)
    ):
        return None, None, "UNKNOWN"
    # A motionless mouth cannot be "out of sync" with anything: tiny numerical
    # noise in near-flat MAR values should remain inconclusive.
    mar_span = max(mar_values) - min(mar_values)
    if not math.isfinite(mar_span) or mar_span < 0.015:
        return None, None, "UNKNOWN"
    corr = _pearson_correlation(mar_values, energy_values)
    lag_ms = _cross_correlation_lag_ms(mar_values, energy_values, sample_times_sec)
    if corr is None:
        return None, lag_ms, "UNKNOWN"
    if not speech_active:
        return corr, lag_ms, "NO_SPEECH"
    if corr < 0.25 or (lag_ms is not None and abs(lag_ms) > 180.0):
        return corr, lag_ms, "LIP_SYNC_MISMATCH"
    return corr, lag_ms, "SYNCED"


# ---------------------------------------------------------------------------
# Late fusion
# ---------------------------------------------------------------------------

def fuse_deepfake_scores(
    visual_prob: float | None,
    fft_score: float | None,
    lip_correlation: float | None,
    lip_status: str,
    frames_with_face: int,
) -> tuple[str, float]:
    """Combine ViT / FFT / lip-sync risk into (verdict, deepfake_score)."""
    if frames_with_face <= 0:
        return "NO_FACE_DETECTED", 0.0

    components: list[tuple[float, float]] = []
    # The ViT classifier is the primary signal; FFT is only a weak auxiliary
    # artifact cue (compressed video / scaled faces make FFT noisy).
    if visual_prob is not None and math.isfinite(float(visual_prob)):
        components.append((0.85, _clamp01(float(visual_prob))))
    if fft_score is not None and math.isfinite(float(fft_score)):
        components.append((0.15, _clamp01(float(fft_score))))

    # Only a real lip-sync verdict contributes. UNKNOWN / NO_SPEECH / sparse
    # samples are inconclusive and must not dilute or inflate the score.
    lip_risk: float | None = None
    if lip_status == "LIP_SYNC_MISMATCH":
        lip_risk = 1.0
    elif lip_status == "SYNCED":
        lip_risk = 0.0
    if lip_risk is not None:
        components.append((0.10, lip_risk))

    if not components:
        return "UNKNOWN", 0.0
    total_weight = sum(weight for weight, _value in components)
    score = _clamp01(sum(weight * value for weight, value in components) / total_weight)

    threshold = get_detection_threshold()
    deepfake_threshold = max(threshold, _ENSEMBLE_DEEPFAKE_THRESHOLD)
    # Never let one visual signal alone trigger DEEPFAKE_DETECTED: the fused
    # score must clear the deepfake bar AND the visual family must be
    # corroborated by FFT (second independent family in this legacy helper).
    visual_ok = visual_prob is not None and float(visual_prob) >= _CONSENSUS_WVOLF_MIN
    fft_ok = fft_score is not None and float(fft_score) >= _CONSENSUS_FFT_MIN
    if score >= deepfake_threshold and visual_ok and fft_ok:
        return "DEEPFAKE_DETECTED", score
    if score >= threshold or (
        lip_status == "LIP_SYNC_MISMATCH" and score >= max(0.35, threshold - 0.15)
    ):
        return "SUSPICIOUS_MANIPULATION", score
    return "AUTHENTIC", score


def build_deepfake_trigger(
    analysis: dict[str, Any], existing_trigger_count: int
) -> dict[str, Any] | None:
    """Build the high-priority overlay trigger for a deepfake/lip-sync hit."""
    verdict = str(analysis.get("verdict") or "")
    lip_status = str(analysis.get("lip_sync_status") or "")
    is_deepfake = verdict == "DEEPFAKE_DETECTED"
    is_lip_mismatch = lip_status == "LIP_SYNC_MISMATCH" and verdict in {
        "DEEPFAKE_DETECTED",
        "SUSPICIOUS_MANIPULATION",
    }
    if not is_deepfake and not is_lip_mismatch:
        return None

    window = analysis.get("sampled_window_sec") or choose_sampling_window()
    try:
        trigger_sec = float(analysis["trigger_sec"])
    except (KeyError, TypeError, ValueError):
        try:
            trigger_sec = float(window[1])
        except (TypeError, ValueError, IndexError):
            trigger_sec = 9.0
    score = analysis.get("deepfake_score")
    visual = analysis.get("visual_vit_prob")
    fft = analysis.get("fft_artifact_score")
    corr = analysis.get("lip_sync_correlation")
    lag = analysis.get("lip_sync_lag_ms")

    def fmt(value: Any, digits: int = 2) -> str:
        return f"{float(value):.{digits}f}" if value is not None else "n/a"

    if is_deepfake:
        headline = "Deepfake Detected"
        sticker = "HULK_NO_CAP"
        trigger_verdict = "FALSE"
        claim = "Synthetic face artifacts detected in this clip."
        voice_script = (
            "Hold up! Visual and lip-sync forensics detected synthetic face "
            "artifacts in this clip."
        )
    else:
        headline = "Lip-Sync Mismatch"
        sticker = "TONY_DONT_LIE"
        trigger_verdict = "MISLEADING"
        claim = "Speech and lip movement are out of sync in this clip."
        voice_script = (
            "Hold up! Lip-sync forensics detected speech that does not match "
            "the speaker's mouth movement in this clip."
        )

    explanation = (
        f"Forensics sampled {float(window[0]):.1f}-{float(window[1]):.1f}s: "
        f"deepfake score {fmt(score)}, ViT {fmt(visual)}, FFT {fmt(fft)}, "
        f"lip-sync {lip_status} (corr {fmt(corr)}, lag {fmt(lag, 0)}ms)."
    )
    return {
        "id": f"claim_{int(existing_trigger_count) + 1}",
        "trigger_sec": round(trigger_sec, 3),
        "verdict": trigger_verdict,
        "sticker": sticker,
        "headline": headline,
        "claim": claim,
        "explanation": explanation,
        "voice_script": voice_script,
        "sources": [],
        "kind": "deepfake",
        "badge_tag": "DEEPFAKE / AI ALERT",
        "deepfake_score": score,
        "lip_sync_status": lip_status,
        "lip_sync_correlation": corr,
    }


# ---------------------------------------------------------------------------
# Face detection (OpenCV Haar default; optional YuNet DNN via env path)
# ---------------------------------------------------------------------------

def _get_face_cascade() -> Any | None:
    global _FACE_CASCADE, _FACE_CASCADE_TRIED
    if _FACE_CASCADE_TRIED:
        return _FACE_CASCADE
    _FACE_CASCADE_TRIED = True
    try:
        import cv2

        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(path))
        if not cascade.empty():
            _FACE_CASCADE = cascade
    except Exception as exc:
        logger.debug("Haar cascade unavailable: %s", exc)
        _FACE_CASCADE = None
    return _FACE_CASCADE


def _detect_face_box(frame_bgr: Any) -> tuple[int, int, int, int] | None:
    """Return the largest face box (x, y, w, h), or None."""
    try:
        import cv2
    except Exception:
        return None
    if frame_bgr is None:
        return None

    # Optional OpenCV-DNN YuNet detector when a model path is configured.
    yunet_path = os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()
    if yunet_path and Path(yunet_path).expanduser().is_file():
        try:
            detector = _YUNET_DETECTORS.get(yunet_path)
            if detector is None and hasattr(cv2, "FaceDetectorYN"):
                detector = cv2.FaceDetectorYN.create(yunet_path, (320, 320), 0.7, 0.3, 5000)
                _YUNET_DETECTORS[yunet_path] = detector
            if detector is not None:
                _retval, faces = detector.detect(frame_bgr)
                if faces is not None and len(faces):
                    best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))
        except Exception as exc:
            logger.debug("YuNet detection failed, falling back to Haar: %s", exc)

    cascade = _get_face_cascade()
    if cascade is None:
        return None
    try:
        gray = frame_bgr if len(getattr(frame_bgr, "shape", [])) == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    except Exception:
        return None
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))


def _crop_face(frame_bgr: Any, box: tuple[int, int, int, int], pad_frac: float = 0.15) -> Any:
    """Square face crop with ``pad_frac`` margin (ViT/CLIP input is 224x224).

    GenD/CLIP face-swap detectors use generous crops (pad_frac~0.28) because
    blending boundaries live at the jaw/cheek/hairline, not the tight face.
    """
    height, width = frame_bgr.shape[:2]
    x, y, w, h = box
    pad_x, pad_y = int(w * pad_frac), int(h * pad_frac)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    # Expand the shorter side so resizing to a square does not distort the face.
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(width, x1 + side)
    y2 = min(height, y1 + side)
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return frame_bgr[y:y + h, x:x + w]
    return crop


# ---------------------------------------------------------------------------
# Signal 1 - ViT deepfake classifier (HF Inference API or local transformers)
# ---------------------------------------------------------------------------

def _fake_prob_from_label_scores(items: Any) -> float | None:
    """Extract a fake probability from HF label/score output of any shape."""
    flat: list[dict[str, Any]] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if "label" in value or "score" in value:
                flat.append(value)
            else:
                for nested in value.values():
                    collect(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect(nested)

    collect(items)
    fake_score: float | None = None
    real_score: float | None = None
    for item in flat:
        label = str(item.get("label") or "").lower()
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        if score > 1.0 and score <= 100.0:
            score /= 100.0
        score = _clamp01(score)
        if any(token in label for token in ("fake", "deepfake", "synthetic", "artificial", "spoof", "manipulat", "generated")):
            fake_score = score if fake_score is None else max(fake_score, score)
        elif any(token in label for token in ("real", "authentic", "genuine", "original", "human")):
            real_score = score if real_score is None else max(real_score, score)
    if fake_score is not None and real_score is not None and (fake_score + real_score) > 0:
        return _clamp01(fake_score / (fake_score + real_score))
    if fake_score is not None:
        return fake_score
    if real_score is not None:
        return _clamp01(1.0 - real_score)
    return None


def _hf_inference_probabilities(crops_bgr: Sequence[Any]) -> list[float | None] | None:
    """Run crops through the HF Inference API. Returns None if unavailable."""
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        return None
    try:
        import cv2
    except Exception:
        return None

    for model in get_vit_models():
        results: list[float | None] = []
        failed = False
        for crop in crops_bgr:
            try:
                ok, encoded = cv2.imencode(".jpg", crop)
                if not ok:
                    results.append(None)
                    continue
                request = urllib.request.Request(
                    f"https://router.hf.co/hf-inference/models/{model}",
                    data=encoded.tobytes(),
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "image/jpeg",
                        "X-Wait-For-Model": "true",
                    },
                )
                with urllib.request.urlopen(request, timeout=60.0) as response:
                    payload = json.loads(response.read().decode("utf-8", "ignore"))
                prob = _fake_prob_from_label_scores(payload)
                if prob is None and isinstance(payload, dict) and payload.get("error"):
                    failed = True
                    break
                results.append(prob)
            except Exception as exc:
                logger.debug("HF Inference API failed for %s: %s", model, exc)
                failed = True
                break
        if not failed and any(value is not None for value in results):
            return results
    return None


def _local_vit_probabilities(crops_bgr: Sequence[Any]) -> list[float | None] | None:
    """Run crops through a locally cached transformers pipeline (CPU)."""
    try:
        from PIL import Image
        from transformers import pipeline as hf_pipeline
    except Exception as exc:
        logger.debug("transformers/Pillow unavailable for ViT scoring: %s", exc)
        return None
    try:
        import cv2
    except Exception:
        return None

    images = []
    for crop in crops_bgr:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(rgb))

    for model in get_vit_models():
        with _VIT_LOCK:
            if _model_in_failure_cooldown(_VIT_FAILED_MODELS, model):
                continue
            classifier = _VIT_PIPELINES.get(model)
            if classifier is None:
                try:
                    classifier = hf_pipeline(
                        "image-classification", model=model, revision=model_revision(model), device=-1
                    )
                    _VIT_PIPELINES[model] = classifier
                except Exception as exc:
                    logger.warning("Could not load ViT model %s: %s", model, exc)
                    _mark_model_failed(_VIT_FAILED_MODELS, model)
                    continue
            try:
                raw = classifier(images)
            except Exception as exc:
                logger.warning("ViT model %s inference failed: %s", model, exc)
                _mark_model_failed(_VIT_FAILED_MODELS, model)
                continue
        raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
        if isinstance(raw, dict):
            raw = [raw]
        results = [_fake_prob_from_label_scores(item) for item in raw]
        if len(results) == len(images) and any(value is not None for value in results):
            return results
    return None


def _v2_model_id() -> str:
    raw = os.getenv("DEEPFAKE_V2_MODEL", "").strip()
    return raw if raw and "/" in raw else DEFAULT_VIT_FALLBACK_MODEL


def _v2_enabled() -> bool:
    raw = os.getenv("DEEPFAKE_V2_MODEL", "").strip().lower()
    return raw not in {"off", "false", "none", "0"}


def _v2_face_fake_probabilities(crops_bgr: Sequence[Any]) -> list[float | None]:
    """prithivMLmods Deep-Fake-Detector-v2 as an independent face-swap voter.

    Returns the RAW "Deepfake" class probability. An earlier 1-p
    correction was an artifact of the Hemg whole-face-synthesis subset
    (raw AUC 0.049 there); on real face-swap footage the raw score is
    correctly oriented (0.73 on the known Obama deepfake live test).
    Local pipeline only (shared _VIT_PIPELINES cache); fail-soft to Nones.
    """
    if not crops_bgr or not _v2_enabled():
        return [None] * len(crops_bgr) if crops_bgr else []
    try:
        from PIL import Image
        from transformers import pipeline as hf_pipeline
    except Exception:
        return [None] * len(crops_bgr)
    try:
        import cv2
    except Exception:
        return [None] * len(crops_bgr)
    model_id = _v2_model_id()
    images = []
    for crop in crops_bgr:
        if crop is None or getattr(crop, "size", 0) == 0:
            images.append(None)
        else:
            images.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    valid = [img for img in images if img is not None]
    if not valid:
        return [None] * len(crops_bgr)
    with _VIT_LOCK:
        if _model_in_failure_cooldown(_VIT_FAILED_MODELS, model_id):
            return [None] * len(crops_bgr)
        classifier = _VIT_PIPELINES.get(model_id)
        if classifier is None:
            try:
                classifier = hf_pipeline(
                    "image-classification", model=model_id,
                    revision=model_revision(model_id), device=-1,
                )
                _VIT_PIPELINES[model_id] = classifier
            except Exception as exc:
                logger.warning("Could not load v2 face-swap model %s: %s", model_id, exc)
                _mark_model_failed(_VIT_FAILED_MODELS, model_id)
                return [None] * len(crops_bgr)
        try:
            raw = classifier(valid)
        except Exception as exc:
            logger.warning("v2 face-swap inference failed: %s", exc)
            _mark_model_failed(_VIT_FAILED_MODELS, model_id)
            return [None] * len(crops_bgr)
    raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
    if isinstance(raw, dict):
        raw = [raw]
    # Raw "Deepfake" class probability, NO inversion: the 1-p correction
    # from the previous calibration was an artifact of the Hemg dataset
    # (whose label-0 "fakes" are largely whole-face syntheses this model
    # calls Realism; raw AUC there is 0.049). On real face-swap footage
    # (the Obama live test) the raw score is correctly oriented (0.73 on
    # a known deepfake), and class semantics are literally "Deepfake".
    raw_by_valid_index = {}
    for position, item in enumerate(raw if isinstance(raw, list) else []):
        prob = _fake_prob_from_label_scores(item)
        raw_by_valid_index[position] = _clamp01(float(prob)) if prob is not None else None
    results: list[float | None] = []
    valid_position = 0
    for image in images:
        if image is None:
            results.append(None)
        else:
            results.append(raw_by_valid_index.get(valid_position))
            valid_position += 1
    return results


_GEND_MODEL: Any = None
_GEND_MODEL_DEVICE: str | None = None
_GEND_FAILED_AT: float | None = None
_GEND_LOCK = threading.Lock()
GEND_MODEL_NAME = "GenD CLIP-L/14 (WACV 2026)"


def _gend_enabled() -> bool:
    raw = os.getenv("DEEPFAKE_GEND_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _gend_device() -> str:
    """Resolve the GenD inference device: DEEPFAKE_DEVICE=auto|mps|cpu|cuda."""
    requested = os.getenv("DEEPFAKE_DEVICE", "auto").strip().lower() or "auto"
    try:
        import torch
    except Exception:
        return "cpu"
    if requested in {"cpu", "cuda"}:
        return requested
    if requested == "mps":
        try:
            return "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:
            return "cpu"
    # auto: Apple Silicon MPS when available, else CPU (Linux/Docker).
    try:
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_gend_model() -> tuple[Any, str] | None:
    """Lazy-load the vendored GenD model + CLIP-L/14 backbone (cached)."""
    global _GEND_MODEL, _GEND_MODEL_DEVICE, _GEND_FAILED_AT
    if _GEND_MODEL is not None:
        return _GEND_MODEL, _GEND_MODEL_DEVICE or "cpu"
    if _GEND_FAILED_AT is not None and time.monotonic() - _GEND_FAILED_AT < _model_failure_cooldown_sec():
        return None
    with _GEND_LOCK:
        if _GEND_MODEL is not None:
            return _GEND_MODEL, _GEND_MODEL_DEVICE or "cpu"
        try:
            try:
                from gend_modeling import GenD
            except ImportError:
                from .gend_modeling import GenD  # type: ignore[no-redef]
            model = GenD.from_pretrained(GEND_MODEL_ID, revision=GEND_MODEL_REVISION)
            device = _gend_device()
            model.to(device)
            model.eval()
            _GEND_MODEL = model
            _GEND_MODEL_DEVICE = device
            _GEND_FAILED_AT = None
            logger.info("Loaded GenD face-forensics model %s on %s", GEND_MODEL_ID, device)
            return model, device
        except Exception as exc:
            _GEND_FAILED_AT = time.monotonic()
            logger.warning("Could not load GenD model %s: %s", GEND_MODEL_ID, exc)
            return None


def _gend_fake_probabilities(crops_bgr: Sequence[Any]) -> list[float | None]:
    """GenD (WACV 2026) fake probabilities via the model's own preprocess.

    Uses ``model.feature_extractor.preprocess`` (CLIPProcessor) exactly as
    upstream — no hand-rolled normalization. Polarity verified live on
    Hemg (12 fake + 12 real): softmax index 1 is the Fake class
    (AUC 0.639 raw direction vs 0.361 inverted; ~47ms/crop MPS warm).
    Generous crops are the caller's job (pad_frac=0.28); fail-soft to Nones.
    """
    if not crops_bgr:
        return []
    if not _gend_enabled():
        return [None] * len(crops_bgr)
    loaded = _load_gend_model()
    if loaded is None:
        return [None] * len(crops_bgr)
    model, device = loaded
    try:
        import cv2
        import torch
        from PIL import Image
    except Exception as exc:
        logger.debug("GenD preprocessing deps unavailable: %s", exc)
        return [None] * len(crops_bgr)
    valid_positions: list[int] = []
    tensors = []
    for index, crop in enumerate(crops_bgr):
        if crop is None or getattr(crop, "size", 0) == 0:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if getattr(crop, "ndim", 2) == 3 else crop
        tensors.append(model.feature_extractor.preprocess(Image.fromarray(rgb)))
        valid_positions.append(index)
    if not tensors:
        return [None] * len(crops_bgr)
    try:
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=-1)[:, 1].detach().cpu().tolist()
    except Exception as exc:
        logger.warning("GenD inference failed: %s", exc)
        return [None] * len(crops_bgr)
    results: list[float | None] = [None] * len(crops_bgr)
    for position, prob in zip(valid_positions, probs, strict=False):
        results[position] = _clamp01(float(prob))
    return results


def _vit_fake_probabilities(crops_bgr: Sequence[Any]) -> list[float | None]:
    """Mean per-crop fake probabilities; None entries when a signal is absent."""
    if not crops_bgr:
        return []
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()
    results = _hf_inference_probabilities(crops_bgr) if token else None
    if results is None and token:
        # Token configured => API mode chosen to save local RAM; do not load torch.
        return [None] * len(crops_bgr)
    if results is None:
        results = _local_vit_probabilities(crops_bgr)
    if results is None:
        return [None] * len(crops_bgr)
    if len(results) < len(crops_bgr):
        results = list(results) + [None] * (len(crops_bgr) - len(results))
    return results[: len(crops_bgr)]


# ---------------------------------------------------------------------------
# Ensemble helpers (v1.3.0): label normalization, secondary image models,
# calibrated late fusion, browser-frame analysis, image ensemble, audio.
# Legacy fuse_deepfake_scores above is intentionally unchanged.
# ---------------------------------------------------------------------------

def _label_scores_flat(items: Any) -> list[tuple[str, float]]:
    flat: list[dict[str, Any]] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if "label" in value or "score" in value:
                flat.append(value)
            else:
                for nested in value.values():
                    collect(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect(nested)

    collect(items)
    out: list[tuple[str, float]] = []
    for item in flat:
        label = str(item.get("label") or "").strip().lower()
        if not label:
            continue
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        if score > 1.0 and score <= 100.0:
            score /= 100.0
        out.append((label, _clamp01(score)))
    return out


def _siglip2_scores_from_labels(items: Any) -> dict[str, float] | None:
    """Normalize SigLIP2 output to {real, deepfake, ai_generated} by label name."""
    groups: dict[str, float] = {}
    for label, score in _label_scores_flat(items):
        if "ai" in label or "generated" in label or "artificial" in label or "synthetic" in label:
            key = "ai_generated"
        elif "deepfake" in label or "fake" in label or "spoof" in label or "manipulat" in label:
            key = "deepfake"
        elif "real" in label or "human" in label or "authentic" in label or "genuine" in label:
            key = "real"
        else:
            continue
        groups[key] = max(groups.get(key, 0.0), score)
    if "ai_generated" not in groups and "deepfake" not in groups:
        return None
    total = sum(groups.values())
    if total <= 0:
        return None
    return {
        "real": round(_clamp01(groups.get("real", 0.0) / total), 4),
        "deepfake": round(_clamp01(groups.get("deepfake", 0.0) / total), 4),
        "ai_generated": round(_clamp01(groups.get("ai_generated", 0.0) / total), 4),
    }


def _ai_generated_prob_from_labels(items: Any) -> float | None:
    ai_score: float | None = None
    human_score: float | None = None
    for label, score in _label_scores_flat(items):
        if (
            "ai-generated" in label or "ai generated" in label or label.startswith("ai")
            or "artificial" in label or "synthetic" in label or "generated" in label
        ):
            ai_score = score if ai_score is None else max(ai_score, score)
        elif "human" in label or label.startswith("hum") or "real" in label or "authentic" in label or "genuine" in label:
            # Ateeqq's human class is literally labelled "hum" in its config.
            human_score = score if human_score is None else max(human_score, score)
    if ai_score is not None and human_score is not None and (ai_score + human_score) > 0:
        return _clamp01(ai_score / (ai_score + human_score))
    if ai_score is not None:
        return _clamp01(ai_score)
    if human_score is not None:
        return _clamp01(1.0 - human_score)
    return None


def _audio_probs_from_labels(items: Any) -> tuple[float | None, float | None]:
    fake_score: float | None = None
    real_score: float | None = None
    for label, score in _label_scores_flat(items):
        if any(t in label for t in ("fake", "spoof", "deepfake", "clone", "synthetic", "generated")):
            fake_score = score if fake_score is None else max(fake_score, score)
        elif any(t in label for t in ("real", "human", "bonafide", "bona fide", "authentic", "genuine")):
            real_score = score if real_score is None else max(real_score, score)
    if fake_score is not None and real_score is not None and (fake_score + real_score) > 0:
        fake = _clamp01(fake_score / (fake_score + real_score))
        return round(fake, 4), round(_clamp01(1.0 - fake), 4)
    if fake_score is not None:
        fake = _clamp01(fake_score)
        return round(fake, 4), round(_clamp01(1.0 - fake), 4)
    if real_score is not None:
        real = _clamp01(real_score)
        return round(_clamp01(1.0 - real), 4), round(real, 4)
    return None, None


def _image_pipeline_raw(model_id: str, images_bgr: Sequence[Any]) -> list[Any]:
    """Run a lazy local image-classification pipeline; [None]*n on any failure."""
    none_results: list[Any] = [None] * len(images_bgr)
    if not model_id or not images_bgr:
        return none_results
    try:
        import cv2
        from PIL import Image
        from transformers import pipeline as hf_pipeline
    except Exception as exc:
        logger.debug("transformers/Pillow unavailable for image ensemble: %s", exc)
        return none_results
    images = []
    for image in images_bgr:
        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
            images.append(Image.fromarray(rgb))
        except Exception:
            return none_results
    with _IMAGE_MODEL_LOCK:
        if _model_in_failure_cooldown(_IMAGE_FAILED_MODELS, model_id):
            return none_results
        classifier = _IMAGE_PIPELINES.get(model_id)
        if classifier is None:
            try:
                classifier = hf_pipeline(
                    "image-classification", model=model_id, revision=model_revision(model_id), device=-1
                )
                _IMAGE_PIPELINES[model_id] = classifier
            except Exception as exc:
                logger.warning("Could not load image model %s: %s", model_id, exc)
                _mark_model_failed(_IMAGE_FAILED_MODELS, model_id)
                return none_results
        try:
            raw = classifier(images)
        except Exception as exc:
            logger.warning("Image model %s inference failed: %s", model_id, exc)
            _mark_model_failed(_IMAGE_FAILED_MODELS, model_id)
            return none_results
        raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return none_results
    if len(raw) < len(images_bgr):
        raw = list(raw) + [None] * (len(images_bgr) - len(raw))
    return list(raw)[: len(images_bgr)]


def _secondary_siglip2_probabilities(images_bgr: Sequence[Any]) -> list[dict[str, float] | None]:
    """Per-image {real, deepfake, ai_generated} from the SigLIP2 model, or None."""
    if not images_bgr:
        return []
    model_id = get_secondary_model()
    if model_id is None or _hf_token_configured():
        # HF-token mode preserves minimal-RAM locals: skip local secondaries.
        return [None] * len(images_bgr)
    raw = _image_pipeline_raw(model_id, images_bgr)
    return [_siglip2_scores_from_labels(item) if item is not None else None for item in raw]


def _ai_image_probabilities(images_bgr: Sequence[Any]) -> list[float | None]:
    """Per-image AI-generated probability from Ateeqq (or configured model)."""
    if not images_bgr:
        return []
    model_id = get_ai_image_model()
    if model_id is None or _hf_token_configured():
        return [None] * len(images_bgr)
    raw = _image_pipeline_raw(model_id, images_bgr)
    return [_ai_generated_prob_from_labels(item) if item is not None else None for item in raw]


def _is_verified_account(page_metadata: dict[str, Any] | None) -> bool:
    return isinstance(page_metadata, dict) and bool(page_metadata.get("is_verified_account"))


def _siglip2_fake_probability(siglip_scores: dict[str, float] | None) -> float | None:
    """Combined SigLIP2 fake probability (deepfake + AI-generated classes)."""
    if not isinstance(siglip_scores, dict):
        return None
    deepfake = siglip_scores.get("deepfake")
    ai_generated = siglip_scores.get("ai_generated")
    if deepfake is None and ai_generated is None:
        return None
    return _clamp01(float(deepfake or 0.0) + float(ai_generated or 0.0))


def _has_deepfake_consensus(
    face_swap_fake: float | None,
    siglip2_fake: float | None,
    fft_score: float | None,
    *,
    is_verified_account: bool,
    raiw_high: bool = False,
) -> bool:
    if is_verified_account:
        # RAIW never satisfies the verified-account bar.
        return (
            face_swap_fake is not None
            and siglip2_fake is not None
            and float(face_swap_fake) >= _VERIFIED_WVOLF_MIN
            and float(siglip2_fake) >= _VERIFIED_SIGLIP2_MIN
        )
    both_visual_models = (
        face_swap_fake is not None
        and siglip2_fake is not None
        and float(face_swap_fake) >= _CONSENSUS_WVOLF_MIN
        and float(siglip2_fake) >= _CONSENSUS_SIGLIP2_MIN
    )
    visual_plus_fft = (
        fft_score is not None
        and float(fft_score) >= _CONSENSUS_FFT_MIN
        and (
            (face_swap_fake is not None and float(face_swap_fake) >= _CONSENSUS_STRONG_VISUAL_MIN)
            or (siglip2_fake is not None and float(siglip2_fake) >= _CONSENSUS_STRONG_VISUAL_MIN)
        )
    )
    raiw_plus_other = raiw_high and (
        (face_swap_fake is not None and float(face_swap_fake) >= _CONSENSUS_WVOLF_MIN)
        or (siglip2_fake is not None and float(siglip2_fake) >= _CONSENSUS_SIGLIP2_MIN)
        or (fft_score is not None and float(fft_score) >= _CONSENSUS_FFT_MIN)
    )
    return both_visual_models or visual_plus_fft or raiw_plus_other


def _ensemble_verdict_with_note(
    score: float,
    *,
    face_swap_fake: float | None = None,
    siglip2_fake: float | None = None,
    fft_score: float | None = None,
    page_metadata: dict[str, Any] | None = None,
    raiw_high: bool = False,
) -> tuple[str, str | None]:
    """Score thresholds plus the two-family consensus guardrail.

    Callers that pass no per-model signals keep the legacy score-only
    behaviour (backwards compatible with score_image_ensemble callers and
    the boundary unit tests). With signals, a high fused score without
    corroboration caps at SUSPICIOUS_MANIPULATION and never arms a
    checkpoint (only DEEPFAKE_DETECTED does, via build_deepfake_trigger).
    """
    score = _clamp01(score)
    has_signals = raiw_high or any(v is not None for v in (face_swap_fake, siglip2_fake, fft_score))
    if not has_signals:
        if score >= _ENSEMBLE_DEEPFAKE_THRESHOLD:
            return "DEEPFAKE_DETECTED", None
        if score >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
            return "SUSPICIOUS_MANIPULATION", None
        return "AUTHENTIC", None
    if score < _ENSEMBLE_SUSPICIOUS_THRESHOLD:
        return "AUTHENTIC", None
    if score < _ENSEMBLE_DEEPFAKE_THRESHOLD:
        return "SUSPICIOUS_MANIPULATION", None
    verified = _is_verified_account(page_metadata)
    if _has_deepfake_consensus(
        face_swap_fake, siglip2_fake, fft_score, is_verified_account=verified, raiw_high=raiw_high
    ):
        return "DEEPFAKE_DETECTED", None
    if verified:
        note = (
            "Verified account requires face-swap >= 0.78 and SigLIP2 >= 0.75; "
            "checkpoint withheld."
        )
    else:
        note = (
            "High fused score without two-family consensus "
            "(face-swap+SigLIP2, strong visual+FFT, or raiw+other); checkpoint withheld."
        )
    return "SUSPICIOUS_MANIPULATION", note


def _ensemble_verdict(
    score: float,
    *,
    face_swap_fake: float | None = None,
    siglip2_fake: float | None = None,
    fft_score: float | None = None,
    page_metadata: dict[str, Any] | None = None,
    raiw_high: bool = False,
) -> str:
    verdict, _note = _ensemble_verdict_with_note(
        score,
        face_swap_fake=face_swap_fake,
        siglip2_fake=siglip2_fake,
        fft_score=fft_score,
        page_metadata=page_metadata,
        raiw_high=raiw_high,
    )
    return verdict


def fuse_ensemble_frame(
    wvolf_prob: float | None,
    siglip_scores: dict[str, float] | None,
    fft_score: float | None,
) -> float | None:
    """Per-frame calibrated fusion (new paths only).

    0.50*Wvolf + 0.35*SigLIP2(fake+ai) + 0.15*FFT; without Model B use
    0.65*Wvolf + 0.35*FFT; renormalize when a signal is missing.
    """
    wvolf = _clamp01(wvolf_prob) if wvolf_prob is not None and math.isfinite(float(wvolf_prob)) else None
    fft = _clamp01(fft_score) if fft_score is not None and math.isfinite(float(fft_score)) else None
    siglip_fake_ai: float | None = None
    if siglip_scores is not None:
        siglip_fake_ai = _clamp01(
            float(siglip_scores.get("deepfake", 0.0)) + float(siglip_scores.get("ai_generated", 0.0))
        )
    if siglip_fake_ai is None:
        if wvolf is not None and fft is not None:
            return _clamp01(0.65 * wvolf + 0.35 * fft)
        if wvolf is not None:
            return wvolf
        return fft
    components: list[tuple[float, float]] = []
    if wvolf is not None:
        components.append((0.50, wvolf))
    components.append((0.35, siglip_fake_ai))
    if fft is not None:
        components.append((0.15, fft))
    total_weight = sum(weight for weight, _value in components)
    return _clamp01(sum(weight * value for weight, value in components) / total_weight)


def fuse_dual_track_scores(
    wvolf_prob: float | None,
    ffpp_prob: float | None,
    siglip_fake_ai: float | None,
    raiw_score: float | None,
    raiw_hits: int,
    fft_score: float | None,
    *,
    generative_provenance: bool = False,
    audio_clone: float | None = None,
    lip_mismatch: bool = False,
    is_verified: bool = False,
    v2_prob: float | None = None,
    gend_prob: float | None = None,
    semantic_verdict: str | None = None,
    faces_detected: int = 0,
    frames_analyzed: int = 0,
    sharp_ffpp: int = 0,
) -> dict[str, Any]:
    """Dual-track fusion: Face-Swap and AI-Generation tracks never dilute.

    The legacy single linear blend let a SigLIP2/FFT 0.0 veto a 0.97
    face-swap consensus down to 0.485 (AUTHENTIC on a known deepfake).
    Tracks are scored independently and combined with ``max``; FFT is a
    +0.04 tiebreaker bonus, never a denominator. Returns the fused score,
    verdict, per-track scores, extra forensic tags, and an optional plain
    verdict override (AI-track-driven deepfakes read "AI-GENERATED").
    """
    def _num(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return _clamp01(number) if math.isfinite(number) else None

    wvolf = _num(wvolf_prob)
    ffpp = _num(ffpp_prob)
    siglip = _num(siglip_fake_ai)
    raiw = _num(raiw_score)
    fft = _num(fft_score)
    clone = _num(audio_clone)
    hits = int(raiw_hits or 0)

    # Track 1 — Face-Swap (median of Wvolf / FF++ / Deep-Fake-Detector-v2).
    # The median stops one over-sensitive model (Wvolf=1.00 on compressed
    # broadcast footage) from dragging a borderline FF++ up to a conviction.
    v2 = _num(v2_prob)
    voters = [v for v in (wvolf, ffpp, v2) if v is not None]
    ai_all_low = all(v is None or v < 0.15 for v in (siglip, raiw, fft))
    coverage_ok = not (frames_analyzed >= 3 and faces_detected < 3)
    ffpp_coverage_gap = (
        ffpp is not None and ffpp >= 0.82 and frames_analyzed >= 3 and sharp_ffpp < 3
    )
    face_swap_track: float | None = None
    disagreement = False
    single_face_swap = False
    fs_corroborated = False
    fs_corroborated_verified = False
    gend = _num(gend_prob)
    if gend is not None:
        # GenD-primary branch (sole SOTA backbone wired): the GenD score IS
        # the face-swap track; demoted Wvolf can never override it alone.
        face_swap_track = gend
        _corr_candidates = [v for v in (v2, wvolf, siglip) if v is not None]
        _corr_max = max(_corr_candidates) if _corr_candidates else None
        _gend_corroborated = (
            (v2 is not None and v2 >= 0.65)
            or (wvolf is not None and wvolf >= 0.75)
            or (siglip is not None and siglip >= 0.60)
        )
        fs_corroborated = gend >= 0.82 and _gend_corroborated and coverage_ok
        fs_corroborated_verified = (
            gend >= 0.85
            and _corr_max is not None
            and _corr_max >= 0.70
            and coverage_ok
        )
        if wvolf is not None and wvolf >= 0.85 and gend < 0.45:
            disagreement = True
    elif len(voters) >= 2:
        fs_median = _median_or_none(voters)
        high_voters = sum(1 for v in voters if v >= 0.80)
        if max(voters) >= 0.75 and min(voters) < 0.35:
            # Strong contradiction (e.g. isolated Wvolf spike on a real
            # anchor while another voter says real): cap below suspicious.
            face_swap_track = min(0.45, fs_median if fs_median is not None else 0.45)
            disagreement = True
        else:
            face_swap_track = fs_median
        if ai_all_low:
            # Broadcast false-positive guard: when every AI-gen signal is
            # ~0, face-swap conviction needs a high median, a high FF++,
            # >=2 voters >=0.80, and >=3 clear face frames.
            fs_corroborated = (
                fs_median is not None
                and fs_median >= 0.85
                and ffpp is not None
                and ffpp >= 0.82
                and high_voters >= 2
                and coverage_ok
                and not ffpp_coverage_gap
            )
        else:
            fs_corroborated = (
                sum(1 for v in voters if v >= 0.72) >= 2
                and fs_median is not None
                and fs_median >= 0.72
                and coverage_ok
                and not ffpp_coverage_gap
            )
        fs_corroborated_verified = (
            fs_median is not None
            and fs_median >= 0.88
            and ffpp is not None
            and ffpp >= 0.86
            and (v2 is None or v2 >= 0.75)
            and coverage_ok
            and not ffpp_coverage_gap
        )
    elif voters:
        face_swap_track = voters[0]
        single_face_swap = True

    # Track 2 — AI-Generation (SigLIP2 + RAIW + generative provenance)
    ai_parts = [v for v in (siglip, raiw) if v is not None]
    if generative_provenance:
        ai_parts.append(0.85)
    ai_track = max(ai_parts) if ai_parts else None
    ai_corroborated = (
        (siglip is not None and siglip >= 0.75 and raiw is not None and raiw >= 0.65)
        or (siglip is not None and siglip >= 0.88)
        or (raiw is not None and raiw >= 0.85 and hits >= 2)
        or (
            generative_provenance
            and any(v >= 0.55 for v in (siglip, raiw) if v is not None)
        )
    )
    ai_corroborated_verified = (
        siglip is not None
        and siglip >= 0.75
        and ((raiw is not None and raiw >= 0.75) or (wvolf is not None and wvolf >= 0.75))
    )

    # Track 3 — Audio / lip-sync corroboration (never diluted either).
    audio_corroborated = (clone is not None and clone >= 0.78) or bool(lip_mismatch)

    score = min(
        1.0,
        max(face_swap_track or 0.0, ai_track or 0.0, clone or 0.0)
        + (0.04 if fft is not None and fft >= _CONSENSUS_FFT_MIN else 0.0),
    )
    tags: list[str] = []
    if disagreement:
        tags.append("MODEL DISAGREEMENT")
    plain_verdict: str | None = None
    if is_verified:
        if (
            fs_corroborated_verified
            or ai_corroborated_verified
            or (audio_corroborated and max(face_swap_track or 0.0, ai_track or 0.0) >= 0.78)
        ):
            verdict = "DEEPFAKE_DETECTED"
        elif score >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
            verdict = "SUSPICIOUS_MANIPULATION"
            if single_face_swap and face_swap_track is not None and face_swap_track >= 0.78:
                tags.append("SINGLE MODEL SIGNAL")
        else:
            verdict = "AUTHENTIC"
    else:
        if fs_corroborated or ai_corroborated:
            verdict = "DEEPFAKE_DETECTED"
        elif single_face_swap and face_swap_track is not None and face_swap_track >= 0.78 and not audio_corroborated:
            # A second family present at moderate strength (SigLIP2/RAIW
            # >=0.65, or strong visual + FFT corroboration) still convicts;
            # a truly lone signal caps at SUSPICIOUS, never AUTHENTIC.
            if (
                (fft is not None and fft >= _CONSENSUS_FFT_MIN and face_swap_track >= _CONSENSUS_STRONG_VISUAL_MIN)
                or (siglip is not None and siglip >= 0.65)
                or (raiw is not None and raiw >= 0.65)
            ):
                verdict = "DEEPFAKE_DETECTED"
            else:
                verdict = "SUSPICIOUS_MANIPULATION"
                tags.append("SINGLE MODEL SIGNAL")
        elif score >= _ENSEMBLE_DEEPFAKE_THRESHOLD and (audio_corroborated or not single_face_swap):
            if gend is not None and not fs_corroborated and not ai_corroborated:
                verdict = "SUSPICIOUS_MANIPULATION"
            else:
                verdict = "DEEPFAKE_DETECTED"
        elif score >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
            verdict = "SUSPICIOUS_MANIPULATION"
            if single_face_swap and face_swap_track is not None and face_swap_track >= 0.78:
                tags.append("SINGLE MODEL SIGNAL")
        else:
            verdict = "AUTHENTIC"
    # Cross-modal visual x fact-check fusion (semantic verdict may dampen
    # borderline visuals for verified real events, or boost corroborated
    # deepfakes/false speech — strong visuals are never downgraded).
    _semantic = str(semantic_verdict or "").upper()
    _visual_score = score
    if _semantic == "VERIFIED_REAL_EVENT" and _visual_score < 0.82:
        score = round(max(0.0, _visual_score - 0.18), 4)
        verdict = "AUTHENTIC"
        tags.append("VERIFIED NEWS CONTEXT")
    elif _semantic == "KNOWN_DEEPFAKE_OR_PARODY" and (
        (gend is not None and gend >= 0.50) or (ai_track is not None and ai_track >= 0.50)
    ):
        score = max(score, 0.88)
        verdict = "DEEPFAKE_DETECTED"
        tags.append("FACT-CHECK CORROBORATED")
        tags.append("KNOWN DEEPFAKE / PARODY")
    elif _semantic == "FABRICATED_OR_FALSE" and _visual_score < 0.45:
        verdict = "SUSPICIOUS_MANIPULATION"
        plain_verdict = "REAL VISUALS \u00b7 FALSE CLAIM"
        tags.append("FALSE SPEECH")
        tags.append("AUTHENTIC VISUALS")
    elif _semantic == "FABRICATED_OR_FALSE" and (
        (gend is not None and gend >= 0.55) or (ai_track is not None and ai_track >= 0.55)
    ):
        score = min(0.95, round(score + 0.18, 4))
        if score >= 0.78:
            verdict = "DEEPFAKE_DETECTED"
            tags.append("FACT-CHECK FLAGGED")
        else:
            verdict = "SUSPICIOUS_MANIPULATION"
    if (
        verdict == "SUSPICIOUS_MANIPULATION"
        and ai_all_low
        and _semantic not in {"FABRICATED_OR_FALSE", "KNOWN_DEEPFAKE_OR_PARODY"}
        and gend is not None
        and gend < 0.62
    ):
        # Jitter floor: borderline GenD scores with silent AI-gen models
        # and no semantic red flag do not earn SUSPICIOUS.
        verdict = "AUTHENTIC"
    if verdict == "DEEPFAKE_DETECTED" and frames_analyzed >= 3 and faces_detected < 3:
        # Too few clear front-facing frames (profile/mic/glasses) — never
        # convict on a multi-frame scan with <3 detected faces.
        verdict = "SUSPICIOUS_MANIPULATION"
        tags.append(f"LOW FACE COVERAGE ({faces_detected}/{frames_analyzed})")
    if verdict == "DEEPFAKE_DETECTED" and ai_corroborated and not fs_corroborated:
        plain_verdict = "AI-GENERATED CONTENT"
    return {
        "score": round(_clamp01(score), 4),
        "verdict": verdict,
        "face_swap_track": round(face_swap_track, 4) if face_swap_track is not None else None,
        "ai_track": round(ai_track, 4) if ai_track is not None else None,
        "audio_track": round(clone, 4) if clone is not None else None,
        "tags": tags,
        "plain_verdict": plain_verdict,
        "face_swap_corroborated": fs_corroborated,
        "ai_corroborated": ai_corroborated,
        "single_face_swap": single_face_swap,
    }


def _ffpp_model_path() -> Path:
    configured = os.getenv("DEEPFAKE_FFPP_MODEL_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    from huggingface_hub import hf_hub_download

    cache_dir = os.getenv("DEEPFAKE_MODEL_CACHE_DIR", "").strip() or None
    return Path(
        hf_hub_download(
            FFPP_MODEL_ID,
            FFPP_MODEL_FILE,
            revision=model_revision(FFPP_MODEL_ID),
            cache_dir=cache_dir,
        )
    )


def _ffpp_enabled() -> bool:
    # FF++ is retired from the default scoring path: live probes showed the
    # checkpoint is uncalibrated at every input scaling (AUC ~0.50 at /255,
    # 0.67 at raw 0-255 on Hemg). Opt back in with DEEPFAKE_FFPP_ENABLED=true.
    raw = os.getenv("DEEPFAKE_FFPP_ENABLED", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _get_ffpp_model() -> Any | None:
    """Lazy-load EfficientNet-B0 FF++ C23 once on CPU (bounded-retry on failure)."""
    global _FFPP_MODEL, _FFPP_MODEL_FAILED_AT
    if _FFPP_MODEL is not None:
        return _FFPP_MODEL
    if _FFPP_MODEL_FAILED_AT is not None and (
        time.monotonic() - _FFPP_MODEL_FAILED_AT < _model_failure_cooldown_sec()
    ):
        return None
    with _FFPP_MODEL_LOCK:
        if _FFPP_MODEL is not None:
            return _FFPP_MODEL
        if _FFPP_MODEL_FAILED_AT is not None and (
            time.monotonic() - _FFPP_MODEL_FAILED_AT < _model_failure_cooldown_sec()
        ):
            return None
        try:
            import torch
            from torchvision import models as tv_models

            model_path = _ffpp_model_path()
            model = tv_models.efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(in_features, 2)
            state = torch.load(str(model_path), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and any(str(k).startswith("module.") for k in state):
                state = {str(k).removeprefix("module."): v for k, v in state.items()}
            model.load_state_dict(state)
            model.to("cpu")
            model.eval()
            _FFPP_MODEL = model
            _FFPP_MODEL_FAILED_AT = None
            logger.info("Loaded local FF++ face-swap model %s on CPU", FFPP_MODEL_ID)
        except Exception as exc:
            logger.warning("Could not load local FF++ model %s: %s", FFPP_MODEL_ID, exc)
            _FFPP_MODEL_FAILED_AT = time.monotonic()
            _FFPP_MODEL = None
    return _FFPP_MODEL


def _is_sharp_crop(crop: Any) -> bool:
    """OpenCV Laplacian-variance blur gate for FF++ face crops."""
    try:
        import cv2

        if crop is None or getattr(crop, "size", 0) == 0:
            return False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if getattr(crop, "ndim", 2) == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= _FFPP_BLUR_VAR_MIN
    except Exception:
        return False


def _ffpp_face_crop(frame_bgr: Any, box: tuple[int, int, int, int]) -> Any | None:
    """Validate >=100px-wide face box, 15%-pad crop, reject blur (branch gate)."""
    try:
        _x, _y, w, _h = box
    except Exception:
        return None
    if int(w) < _FFPP_MIN_FACE_WIDTH:
        return None
    try:
        crop = _crop_face(frame_bgr, box)
    except Exception:
        return None
    if crop is None or getattr(crop, "size", 0) == 0 or not _is_sharp_crop(crop):
        return None
    return crop


def _ffpp_fake_probabilities(crops_bgr: Sequence[Any]) -> list[float | None]:
    """Per-crop fake probability from local CPU EfficientNet-B0 FF++ C23."""
    if not crops_bgr or not _ffpp_enabled():
        return [None] * len(crops_bgr)
    model = _get_ffpp_model()
    if model is None:
        return [None] * len(crops_bgr)
    try:
        import cv2
        import numpy as np
        import torch
    except Exception as exc:
        logger.warning("FF++ preprocessing deps unavailable: %s", exc)
        return [None] * len(crops_bgr)
    tensors = []
    for crop in crops_bgr:
        if crop is None or getattr(crop, "size", 0) == 0:
            return [None] * len(crops_bgr)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if getattr(crop, "ndim", 2) == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        if rgb.shape[0] != _FFPP_INPUT_SIZE or rgb.shape[1] != _FFPP_INPUT_SIZE:
            rgb = cv2.resize(rgb, (_FFPP_INPUT_SIZE, _FFPP_INPUT_SIZE))
        # NOTE: raw 0-255 float32, deliberately NO /255 scaling and NO
        # ImageNet normalization. Live probe on Hemg/deepfake-and-real-images
        # (12 fake + 12 real, 0=Fake/1=Real): /255 saturates every input to
        # ~1.0 (AUC 0.497, useless), ImageNet norm inverts (AUC 0.396),
        # raw 0-255 separates best (AUC 0.667, reals all 0.0). This
        # checkpoint was evidently trained on unscaled inputs.
        arr = np.ascontiguousarray(rgb, dtype=np.float32)
        tensors.append(np.transpose(arr, (2, 0, 1)))
    try:
        batch = torch.from_numpy(np.stack(tensors))
        with _FFPP_MODEL_LOCK, torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        return [_clamp01(float(v)) for v in probs]
    except Exception as exc:
        logger.warning("Local FF++ model inference failed: %s", exc)
        return [None] * len(crops_bgr)


def _raiw_enabled() -> bool:
    """Fail-soft gate: sentinel env values disable RAIW entirely."""
    for env_name in ("RAIW_SOURCE_CLASSIFY_WEIGHTS", "DEEPFAKE_RAIW_ENABLED"):
        raw = os.getenv(env_name, "").strip().lower()
        if raw in {"off", "false", "none", "0"}:
            return False
    return True


def _raiw_weights_path() -> Path | None:
    raw = os.getenv("RAIW_SOURCE_CLASSIFY_WEIGHTS", "").strip()
    if not raw or raw.lower() in {"off", "false", "none", "0"}:
        return None
    path = Path(raw).expanduser()
    return path / "multi-provider-source-v12.npz" if path.is_dir() else path


def _bgr_to_pil_image(image_bgr: Any) -> Any:
    """Convert an OpenCV BGR numpy image to an RGB ``PIL.Image``."""
    import cv2
    from PIL import Image

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if getattr(image_bgr, "ndim", 2) == 3 else image_bgr
    return Image.fromarray(rgb)


def _raiw_classify_frames(frames_bgr: Sequence[Any]) -> list[dict[str, Any] | None]:
    """Run raiw-source-classify on full frames; fail-soft to [None]*n.

    Honors RAIW_SOURCE_CLASSIFY_WEIGHTS (baked Docker path or local cache),
    the off/false/none/0 disable sentinel, and the shared 300s failure
    cooldown — an uninstalled package (minimal CI) simply yields no signal.
    """
    global _RAIW_FAILED_AT
    if not frames_bgr:
        return []
    none_results: list[dict[str, Any] | None] = [None] * len(frames_bgr)
    if not _raiw_enabled():
        return none_results
    if _RAIW_FAILED_AT is not None and (
        time.monotonic() - _RAIW_FAILED_AT < _model_failure_cooldown_sec()
    ):
        return none_results
    try:
        from raiw_source_classify import classify_source
    except Exception as exc:
        logger.warning("raiw-source-classify unavailable (fail-soft): %s", exc)
        _RAIW_FAILED_AT = time.monotonic()
        return none_results
    weights_path = _raiw_weights_path()
    results: list[dict[str, Any] | None] = []
    failures = 0
    with _RAIW_LOCK:
        for frame in frames_bgr:
            try:
                result = classify_source(_bgr_to_pil_image(frame), weights_path=weights_path)
                results.append({
                    "label": str(getattr(result, "label", "unknown") or "unknown"),
                    "synthetic_detected": bool(getattr(result, "synthetic_detected", False)),
                    "synthetic_probability": _clamp01(
                        float(getattr(result, "synthetic_probability", 0.0) or 0.0)
                    ),
                })
            except Exception as exc:
                failures += 1
                logger.warning("raiw-source-classify inference failed (fail-soft): %s", exc)
                results.append(None)
    if failures and all(item is None for item in results):
        _RAIW_FAILED_AT = time.monotonic()
    return results


def _summarize_raiw_results(
    results: Sequence[dict[str, Any] | None],
) -> tuple[float | None, int, str, bool]:
    """Return (median_prob, hits, dominant_label, any_synthetic_detected)."""
    probs: list[float] = []
    labels: list[str] = []
    hits = 0
    synthetic_any = False
    for item in results:
        if not isinstance(item, dict):
            continue
        prob = _clamp01(float(item.get("synthetic_probability", 0.0) or 0.0))
        probs.append(prob)
        detected = bool(item.get("synthetic_detected", False))
        synthetic_any = synthetic_any or detected
        if detected or prob >= _RAIW_HIT_PROB:
            hits += 1
        label = str(item.get("label") or "unknown")
        if label:
            labels.append(label)
    non_unknown = [label for label in labels if label.lower() != "unknown"]
    if non_unknown:
        label = max(set(non_unknown), key=non_unknown.count)
    elif labels:
        label = labels[0]
    else:
        label = "unknown"
    return _median_or_none(probs), hits, label, synthetic_any


def _local_landmarker_model_path() -> Path | None:
    """Landmarker model path only when already present locally (no download)."""
    configured = os.getenv("DEEPFAKE_FACELANDMARKER_MODEL_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    cache_dir = Path(
        os.getenv("DEEPFAKE_MODEL_CACHE_DIR", "").strip()
        or str(Path(__file__).resolve().parent / "model_cache")
    )
    candidate = cache_dir / "face_landmarker.task"
    return candidate if candidate.is_file() and candidate.stat().st_size > 100_000 else None


_LANDMARKER_ENSURE_FAILED_AT: float | None = None


def _new_frame_tracker() -> Any | None:
    """Tracker for the browser-frame path with MediaPipe-first localization.

    Ensures the FaceLandmarker model via the existing fail-soft helper
    (with a failure cooldown so a network-less process does not retry the
    download on every scan), falling back to OpenCV detection when the
    model or MediaPipe runtime is unavailable.
    """
    global _LANDMARKER_ENSURE_FAILED_AT
    if not _module_available("mediapipe"):
        return None
    if _local_landmarker_model_path() is None:
        if _LANDMARKER_ENSURE_FAILED_AT is not None and (
            time.monotonic() - _LANDMARKER_ENSURE_FAILED_AT < _model_failure_cooldown_sec()
        ):
            return None
        if _ensure_landmarker_model() is None:
            _LANDMARKER_ENSURE_FAILED_AT = time.monotonic()
            logger.warning(
                "MediaPipe frame tracker unavailable (landmarker ensure failed); "
                "falling back to OpenCV face detection"
            )
            return None
    try:
        return _LipLandmarkTracker()
    except Exception as exc:
        logger.warning("MediaPipe frame tracker unavailable: %s", exc)
        return None


def _face_box_with_tracker(
    frame_bgr: Any,
    tracker: Any | None,
    timestamp_sec: float,
) -> tuple[tuple[int, int, int, int] | None, list[Any] | None]:
    """MediaPipe landmark box first, then the OpenCV detector fallback."""
    landmarks = None
    if tracker is not None and getattr(tracker, "available", False):
        landmarks = tracker.landmarks(frame_bgr, timestamp_sec)
    if landmarks:
        height_px, width_px = frame_bgr.shape[:2]
        box = _landmark_bbox(landmarks, width_px, height_px)
        if box is not None:
            return box, landmarks
    return _detect_face_box(frame_bgr), None


def extract_panels(frame_bgr: Any, min_area_ratio: float = 0.12) -> list[dict[str, Any]]:
    """Detect distinct rectangular sub-panels in split-screen/collage frames."""
    import cv2
    import numpy as np

    h, w = frame_bgr.shape[:2]
    frame_area = max(1, h * w)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panels: list[dict[str, Any]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area_ratio = (cw * ch) / frame_area
        if min_area_ratio <= area_ratio <= 0.85:
            crop = frame_bgr[y : y + ch, x : x + cw]
            if crop.size > 0 and float(np.std(crop)) > 25.0:
                panels.append({"box": (int(x), int(y), int(cw), int(ch)), "image": crop})
    if not panels:
        panels.append({"box": (0, 0, int(w), int(h)), "image": frame_bgr})
    return panels


def _median_or_none(values: Sequence[float]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    clean.sort()
    middle = len(clean) // 2
    if len(clean) % 2 == 1:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2.0


def _decode_base64_frame(frame_b64: str) -> bytes | None:
    if not isinstance(frame_b64, str) or not frame_b64.strip():
        return None
    import base64 as _b64

    raw_text = frame_b64.strip().split(",")[-1].strip()
    try:
        decoded = _b64.b64decode(raw_text, validate=False)
    except Exception:
        return None
    if not decoded or len(decoded) > _MAX_FRAME_BASE64_BYTES:
        return None
    return decoded


def _resolve_semantic_check(
    *,
    include_factcheck: bool,
    transcript_segments: Any,
    transcript_source: str | None,
    video_title: str | None,
    page_metadata: dict[str, Any] | None,
    url: str | None,
    start_sec: float | None,
    end_sec: float | None,
    fallback_times: Sequence[float] | None,
    trace: list[dict[str, Any]],
    emit: Any,
) -> dict[str, Any] | None:
    """Bounded (8s) transcript fact-check cross-check for one scan window.

    Slices browser-supplied transcript segments to the selected window
    (+10s cushion, or ±15s around captured-frame timestamps), emits the
    transcript/factcheck stream steps, appends the Fact-Check Context
    trace entry, and returns the semantic_check dict (or None when the
    caller did not opt in). Fail-soft: timeouts/errors never fail the scan.
    """
    started = time.monotonic()

    def _emit_safe(step_id: str, status: str, message: str, extra: dict[str, Any] | None = None) -> None:
        if callable(emit):
            try:
                emit(step_id, status, message, extra)
            except TypeError:
                try:
                    emit(step_id, status, message)
                except Exception:
                    pass
            except Exception:
                pass

    # --- slice transcript to the selected window (+ cushion) --------------
    if start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec):
        lo = max(0.0, float(start_sec) - 10.0)
        hi = float(end_sec) + 10.0
    elif fallback_times:
        finite_times = [float(t) for t in fallback_times if t is not None and math.isfinite(float(t))]
        if finite_times:
            lo = max(0.0, min(finite_times) - 15.0)
            hi = max(finite_times) + 15.0
        else:
            lo, hi = 0.0, float("inf")
    else:
        lo, hi = 0.0, float("inf")
    sliced: list[dict[str, Any]] = []
    total_chars = 0
    for segment in transcript_segments or []:
        if not isinstance(segment, dict):
            continue
        try:
            seg_start = float(segment.get("start"))
            seg_end = float(segment.get("end")) if segment.get("end") is not None else seg_start + 2.0
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(seg_start) and math.isfinite(seg_end)):
            continue
        if seg_end < lo or seg_start > hi:
            continue
        text = re.sub(r"\s+", " ", str(segment.get("text") or "")).strip()
        if not text:
            continue
        if len(sliced) >= 60 or total_chars + len(text) > 3500:
            continue
        total_chars += len(text)
        sliced.append({"start": seg_start, "end": seg_end, "text": text[:500]})
    source_label = (transcript_source or "browser").strip() or "browser"
    if sliced:
        _emit_safe("transcript", "done", f"Transcript Context: {len(sliced)} lines in window ({source_label})")
    else:
        _emit_safe("transcript", "warn", "Transcript Context: none available \u2014 checking title & visuals")
    if not include_factcheck:
        trace.append({
            "model": "Fact-Check Context", "status": "skipped", "score": None,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "detail": "not enabled by caller",
        })
        _emit_safe(
            "factcheck", "warn", "Fact-Check Cross-Check: skipped (not enabled)",
            {"model": "Fact-Check Context", "score": None, "model_status": "skipped",
             "latency_ms": int((time.monotonic() - started) * 1000)},
        )
        return None
    spoken_text = " ".join(seg["text"] for seg in sliced)[:1200]
    author = ""
    if isinstance(page_metadata, dict):
        author = str(page_metadata.get("author_name") or page_metadata.get("author") or "")

    def _call() -> dict[str, Any]:
        import factcheck_service as fc  # lazy: avoids import cycle at module load

        return fc.verify_clip_authenticity_context(
            video_title=video_title,
            channel_author=author or None,
            spoken_text=spoken_text,
            url=url,
        )

    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_call)
    try:
        semantic = future.result(timeout=8.0)
        if not isinstance(semantic, dict):
            semantic = {"status": "error", "detail": "semantic verifier returned no result"}
    except FuturesTimeoutError:
        semantic = {"status": "error", "detail": "timed out after 8s"}
        logger.debug("Semantic fact-check exceeded 8s budget; discarded")
    except Exception as exc:  # noqa: BLE001 - fail-soft by contract
        semantic = {"status": "error", "detail": str(exc)[:200]}
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    status = str(semantic.get("status") or "error")
    trace_status = {"completed": "ran", "skipped": "skipped", "error": "error"}.get(status, "error")
    detail_text = str(semantic.get("summary") or semantic.get("reason") or semantic.get("detail") or "")
    trace.append({
        "model": "Fact-Check Context",
        "status": trace_status,
        "score": semantic.get("credibility_risk") if isinstance(semantic.get("credibility_risk"), (int, float)) else None,
        "latency_ms": int(semantic.get("latency_ms") or 0) if status != "error" else int((time.monotonic() - started) * 1000),
        "detail": f"{semantic.get('verdict') or status}" + (f" \u2014 {detail_text}" if detail_text else ""),
    })
    _factcheck_extra = {
        "model": "Fact-Check Context",
        "score": semantic.get("credibility_risk") if isinstance(semantic.get("credibility_risk"), (int, float)) else None,
        "model_status": trace_status,
        "latency_ms": int(semantic.get("latency_ms") or 0) if status != "error" else int((time.monotonic() - started) * 1000),
    }
    if status == "completed":
        _emit_safe(
            "factcheck", "done",
            f"Fact-Check Cross-Check: {semantic.get('verdict')} \u2014 {detail_text} ({int(semantic.get('latency_ms') or 0)}ms)",
            _factcheck_extra,
        )
    elif status == "skipped":
        _emit_safe("factcheck", "warn", f"Fact-Check Cross-Check: skipped ({detail_text or semantic.get('reason') or 'no context'})", _factcheck_extra)
    else:
        _emit_safe("factcheck", "warn", f"Fact-Check Cross-Check: error ({detail_text or 'failed'})", _factcheck_extra)
    return semantic


def analyze_video_frames_base64(
    video_frames: Sequence[str],
    frame_timestamps_sec: Sequence[float] | None = None,
    capture_source: str | None = None,
    page_metadata: dict[str, Any] | None = None,
    crop_box: Any = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    include_audio_lipsync: bool = False,
    url: str | None = None,
    step_callback: Any = None,
    video_title: str | None = None,
    transcript_segments: Any = None,
    transcript_source: str | None = None,
    include_factcheck: bool = False,
) -> dict[str, Any]:
    """Analyze browser-captured JPEG frames in memory (zero yt-dlp/ffmpeg).

    Ensemble: Wvolf ViT on MediaPipe-first face crops + SigLIP2
    (real/deepfake/ai) + FFT, with the local FF++ model as an extra
    face-swap family member, fused per frame and aggregated by median.
    Verdict thresholds 0.50/0.78 plus the two-family consensus guardrail;
    SUSPICIOUS never arms a checkpoint (build_deepfake_trigger only arms
    DEEPFAKE_DETECTED). Frames decoded but no face found is an honest
    COMPLETED/NO_FACE_DETECTED — never AUTHENTIC on missing evidence.
    """
    if not deepfake_enabled():
        return _base_analysis("SKIPPED", "UNKNOWN", (0.0, 0.0), capture_source=capture_source)
    trace: list[dict[str, Any]] = []

    def _emit(step_id: str, status: str, message: str, extra: dict[str, Any] | None = None) -> None:
        if callable(step_callback):
            try:
                step_callback(step_id, status, message, extra)
            except TypeError:
                try:
                    step_callback(step_id, status, message)
                except Exception:
                    pass
            except Exception:
                pass

    def _trace(model: str, status: str, score: Any, started: float, detail: str) -> None:
        trace.append({
            "model": model,
            "status": status,
            "score": round(float(score), 4) if score is not None else None,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "detail": detail,
        })

    timestamps: list[float] = []
    if frame_timestamps_sec is not None:
        for value in frame_timestamps_sec:
            try:
                ts = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                ts = 0.0
            timestamps.append(ts if math.isfinite(ts) and ts >= 0 else 0.0)
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        logger.warning("OpenCV unavailable for browser-frame analysis: %s", exc)
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0), capture_source=capture_source)

    decoded_frames: list[Any] = []
    decoded_timestamps: list[float] = []
    provenance_raw: bytes | None = None
    for index, frame_b64 in enumerate(video_frames or []):
        decoded = _decode_base64_frame(frame_b64)
        if decoded is None:
            logger.warning("Dropping undecodable/oversize browser frame %s", index)
            continue
        if provenance_raw is None:
            provenance_raw = decoded
        try:
            arr = np.frombuffer(decoded, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            frame_bgr = None
        if frame_bgr is None:
            logger.warning("Dropping browser frame %s: cv2 could not decode", index)
            continue
        try:
            if float(frame_bgr.mean()) < 2.0:
                logger.warning("Dropping black browser frame %s", index)
                continue
        except Exception:
            pass
        decoded_frames.append(frame_bgr)
        decoded_timestamps.append(timestamps[index] if index < len(timestamps) else 0.0)

    if not decoded_frames:
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0), capture_source=capture_source)

    # ROI crop applies before face detection and every visual model.
    crop_box_norm = _normalize_crop_box(crop_box)
    roi_applied = not _crop_box_is_full(crop_box_norm)
    if roi_applied:
        decoded_frames = [_apply_crop_box(frame, crop_box_norm) for frame in decoded_frames]
    provenance = inspect_media_provenance(provenance_raw) if provenance_raw else None
    explicit_window: tuple[float, float] | None = None
    try:
        if start_sec is not None and end_sec is not None:
            _start = float(start_sec)
            _end = float(end_sec)
            if math.isfinite(_start) and math.isfinite(_end) and _end > _start:
                explicit_window = (_start, _end)
    except (TypeError, ValueError):
        explicit_window = None
    window: tuple[float, float] = explicit_window or (min(decoded_timestamps), max(decoded_timestamps))
    selected_window = list(explicit_window) if explicit_window else None
    _first_shape = decoded_frames[0].shape[:2] if decoded_frames else (0, 0)
    _emit(
        "decode", "done",
        f"Decoded {len(decoded_frames)}/{len(video_frames or [])} frames "
        f"({capture_source or 'browser'}) \u00b7 ROI {_first_shape[1]}x{_first_shape[0]}px"
        + (f" \u00b7 crop {crop_box_norm}" if roi_applied else ""),
    )
    _prov_started = time.monotonic()
    _trace(
        "C2PA/EXIF Provenance", "ran",
        0.85 if provenance and provenance.get("generative_found") else None,
        _prov_started,
        "generative metadata found" if provenance and provenance.get("generative_found")
        else ("C2PA present (camera/generic)" if provenance and provenance.get("c2pa_present") else "no provenance markers"),
    )
    _emit(
        "provenance", "done",
        "Provenance (C2PA/EXIF): "
        + ("generative markers found" if provenance and provenance.get("generative_found")
           else "C2PA present (camera/generic)" if provenance and provenance.get("c2pa_present") else "none"),
        {"model": "C2PA/EXIF Provenance", "score": 0.85 if provenance and provenance.get("generative_found") else None, "model_status": "ran", "latency_ms": int((time.monotonic() - _prov_started) * 1000)},
    )
    face_entries: list[dict[str, Any]] = []
    tracker = _new_frame_tracker()
    tracker_available = tracker is not None and bool(getattr(tracker, "available", False))
    landmarks_used = 0
    fallback_faces = 0
    _faces_started = time.monotonic()
    try:
        for _frame_index, (frame_bgr, ts) in enumerate(zip(decoded_frames, decoded_timestamps, strict=False)):
            box, _landmarks = _face_box_with_tracker(frame_bgr, tracker, float(ts))
            if box is None:
                continue
            if _landmarks:
                landmarks_used += 1
                _detector = "mediapipe"
            else:
                fallback_faces += 1
                _yunet_path = os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()
                _detector = "opencv-yunet" if _yunet_path and Path(_yunet_path).expanduser().is_file() else "opencv-haar"
            _projected_box = None
            try:
                _projected_box = _project_face_box_to_full_frame(
                    box, int(frame_bgr.shape[1]), int(frame_bgr.shape[0]),
                    crop_box_norm, roi_applied, float(ts), _frame_index, _detector,
                )
            except Exception:
                _projected_box = None
            try:
                crop = _crop_face(frame_bgr, box)
            except Exception:
                x, y, w, h = box
                crop = frame_bgr[max(0, y) : y + h, max(0, x) : x + w]
            if crop is None or getattr(crop, "size", 0) == 0:
                continue
            try:
                gend_crop = _crop_face(frame_bgr, box, pad_frac=0.28)
            except Exception:
                gend_crop = crop
            face_entries.append({
                "crop": crop,
                "gend_crop": gend_crop,
                "face_box": _projected_box,
                "timestamp": float(ts),
                "ffpp_crop": _ffpp_face_crop(frame_bgr, box),
                "box_w": int(box[2]),
                "laplacian": round(_crop_laplacian_var(crop), 1),
            })
    finally:
        if tracker is not None:
            tracker.close()
    _yunet_configured = bool(
        os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()
        and Path(os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()).expanduser().is_file()
    )
    _fallback_name = "OpenCV YuNet (fallback)" if _yunet_configured else "OpenCV Haar (fallback)"
    face_detector_used = "MediaPipe FaceLandmarker" if landmarks_used else _fallback_name
    if landmarks_used:
        _trace("MediaPipe FaceLandmarker", "ran", None, _faces_started, f"{landmarks_used}/{len(decoded_frames)} faces via landmarks")
    elif tracker_available:
        _trace("MediaPipe FaceLandmarker", "skipped", None, _faces_started, "tracker available but returned no landmarks; OpenCV fallback used")
    else:
        _trace("MediaPipe FaceLandmarker", "error", None, _faces_started, "FaceLandmarker unavailable (missing model/runtime or ensure failed); OpenCV fallback used")
    if fallback_faces:
        _trace(_fallback_name, "ran", None, _faces_started, f"{fallback_faces} faces via fallback detector")
    _median_face_w = _median_or_none([float(e["box_w"]) for e in face_entries])
    _median_lap = _median_or_none([float(e["laplacian"]) for e in face_entries])
    face_boxes = [entry["face_box"] for entry in face_entries if entry.get("face_box")]
    _emit(
        "faces", "done" if face_entries else "warn",
        f"Face detection ({face_detector_used}): {len(face_entries)}/{len(decoded_frames)} faces found"
        + (f" (median {int(_median_face_w)}px, blur {_median_lap if _median_lap is None else int(_median_lap)})" if face_entries else ""),
        {"model": face_detector_used, "score": None,
         "model_status": "ran" if landmarks_used else ("ran" if fallback_faces else "skipped"),
         "latency_ms": int((time.monotonic() - _faces_started) * 1000),
         "face_boxes": face_boxes},
    )

    if not face_entries:
        semantic_nf = _resolve_semantic_check(
            include_factcheck=include_factcheck,
            transcript_segments=transcript_segments,
            transcript_source=transcript_source,
            video_title=video_title,
            page_metadata=page_metadata,
            url=url,
            start_sec=explicit_window[0] if explicit_window else None,
            end_sec=explicit_window[1] if explicit_window else None,
            fallback_times=decoded_timestamps,
            trace=trace,
            emit=_emit,
        )
        nf_result = _base_analysis(
            "COMPLETED", "NO_FACE_DETECTED", window,
            score=0.0, frames=len(decoded_frames),
            capture_source=capture_source, face_detected=False,
            provenance=provenance, roi_applied=roi_applied,
            selected_window_sec=selected_window,
            model_trace=trace, face_detector_used=face_detector_used,
        )
        if semantic_nf is not None:
            nf_result["semantic_check"] = semantic_nf
        return nf_result

    # RAIW scores the (ROI-cropped) full frames (third AI-family; see _raiw_*).
    _raiw_started = time.monotonic()
    _raiw_error: str | None = None
    try:
        raiw_results = _raiw_classify_frames(decoded_frames)
    except Exception as exc:
        _raiw_error = str(exc)
        raiw_results = [None] * len(decoded_frames)
    raiw_med, raiw_hits, _raiw_label, _raiw_synthetic = _summarize_raiw_results(raiw_results)
    _trace(
        "RAIW", "error" if _raiw_error else ("ran" if raiw_med is not None else "skipped"),
        raiw_med, _raiw_started,
        _raiw_error or (f"synthetic_probability median; hits={raiw_hits}" if raiw_med is not None else "RAIW unavailable or returned no scores"),
    )
    crops = [entry["crop"] for entry in face_entries]
    resized = [cv2.resize(crop, (TARGET_FACE_SIZE, TARGET_FACE_SIZE)) for crop in crops]
    _fft_started = time.monotonic()
    fft_scores: list[float] = []
    for crop_resized in resized:
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY) if crop_resized.ndim == 3 else crop_resized
        fft_scores.append(float(compute_fft_artifact_score(gray)))
    _median_fft_early = _median_or_none(fft_scores)
    _trace("OpenCV FFT", "ran", _median_fft_early, _fft_started, f"median of {len(fft_scores)} crops")
    _wvolf_started = time.monotonic()
    _wvolf_error: str | None = None
    try:
        wvolf_probs = _vit_fake_probabilities(resized)
    except Exception as exc:
        _wvolf_error = str(exc)
        logger.warning("Wvolf scoring failed for browser frames: %s", exc)
        wvolf_probs = [None] * len(resized)
    _wvolf_med_early = _median_or_none([float(v) for v in wvolf_probs if v is not None])
    _trace(
        "Wvolf ViT", "error" if _wvolf_error else ("ran" if _wvolf_med_early is not None else "skipped"),
        _wvolf_med_early, _wvolf_started,
        _wvolf_error or ("median fake probability" if _wvolf_med_early is not None else "returned no scores"),
    )
    _emit("wvolf", "error" if _wvolf_error else "done", f"Wvolf ViT (Face-Swap): {int(_wvolf_med_early * 100) if _wvolf_med_early is not None else 'n/a'}% ({int((time.monotonic() - _wvolf_started) * 1000)}ms)" + (f" \u2014 error: {_wvolf_error}" if _wvolf_error else ""), {"model": "Wvolf ViT", "score": _wvolf_med_early, "model_status": "error" if _wvolf_error else ("ran" if _wvolf_med_early is not None else "skipped"), "latency_ms": int((time.monotonic() - _wvolf_started) * 1000)})
    _siglip_started = time.monotonic()
    _siglip_error: str | None = None
    try:
        siglip_results = _secondary_siglip2_probabilities(crops)
    except Exception as exc:
        _siglip_error = str(exc)
        logger.warning("SigLIP2 scoring failed for browser frames: %s", exc)
        siglip_results = [None] * len(crops)
    _siglip_fake_early = _median_or_none([
        float(v) for v in (_siglip2_fake_probability(item) for item in siglip_results) if v is not None
    ])
    _trace(
        "SigLIP2", "error" if _siglip_error else ("ran" if _siglip_fake_early is not None else "skipped"),
        _siglip_fake_early, _siglip_started,
        _siglip_error or ("median fake+AI probability" if _siglip_fake_early is not None else "returned no scores"),
    )
    _emit("siglip", "error" if _siglip_error else "done", f"SigLIP2 (AI-Gen): {int(_siglip_fake_early * 100) if _siglip_fake_early is not None else 'n/a'}% ({int((time.monotonic() - _siglip_started) * 1000)}ms)" + (f" \u2014 error: {_siglip_error}" if _siglip_error else ""), {"model": "SigLIP2", "score": _siglip_fake_early, "model_status": "error" if _siglip_error else ("ran" if _siglip_fake_early is not None else "skipped"), "latency_ms": int((time.monotonic() - _siglip_started) * 1000)})
    _emit("raiw_fft", "done", f"RAIW (AI-Gen): {int(raiw_med * 100) if raiw_med is not None else 'n/a'}% \u00b7 FFT: {int(_median_fft_early * 100) if _median_fft_early is not None else 'n/a'}%", {"model": "RAIW + FFT", "score": raiw_med, "model_status": "ran" if raiw_med is not None else "skipped", "latency_ms": int((time.monotonic() - _raiw_started) * 1000)})

    # FF++ counts with enough sharp faces (relaxed gates: >=64px wide,
    # Laplacian >=18; >=2 sharp when >=3 faces exist else >=1). Probs are
    # index-aligned back onto face_entries for the dual-track fusion.
    sharp_indexes = [i for i, e in enumerate(face_entries) if e.get("ffpp_crop") is not None]
    ffpp_aligned: list[float | None] = [None] * len(face_entries)
    _min_sharp = _ffpp_min_sharp_frames(len(face_entries))
    _ffpp_started = time.monotonic()
    _ffpp_error: str | None = None
    if len(sharp_indexes) >= _min_sharp:
        try:
            sharp_probs = _ffpp_fake_probabilities([face_entries[i]["ffpp_crop"] for i in sharp_indexes])
        except Exception as exc:
            _ffpp_error = str(exc)
            logger.warning("FF++ scoring failed for browser frames: %s", exc)
            sharp_probs = [None] * len(sharp_indexes)
        for pos, prob in zip(sharp_indexes, sharp_probs, strict=False):
            ffpp_aligned[pos] = prob
    _ffpp_med_early = _median_or_none([float(v) for v in ffpp_aligned if v is not None])
    _ffpp_detail = (
        _ffpp_error
        or (
            f"{len(sharp_indexes)}/{len(face_entries)} sharp "
            f"(>=64px, Laplacian>=18, need >={_min_sharp}; laps={[e.get('laplacian') for e in face_entries]})"
        )
    )
    _trace(
        "FF++ EfficientNet",
        "error" if _ffpp_error else ("ran" if _ffpp_med_early is not None else "skipped"),
        _ffpp_med_early, _ffpp_started, _ffpp_detail,
    )
    _emit("ffpp", "error" if _ffpp_error else ("done" if _ffpp_med_early is not None else "warn"), f"FF++ EfficientNet (Face-Swap): {int(_ffpp_med_early * 100) if _ffpp_med_early is not None else 'n/a'}% \u00b7 {len(sharp_indexes)}/{len(face_entries)} sharp ({int((time.monotonic() - _ffpp_started) * 1000)}ms)" + (f" \u2014 error: {_ffpp_error}" if _ffpp_error else ""), {"model": "FF++ EfficientNet", "score": _ffpp_med_early, "model_status": "error" if _ffpp_error else ("ran" if _ffpp_med_early is not None else "skipped"), "latency_ms": int((time.monotonic() - _ffpp_started) * 1000)})
    # Deep-Fake-Detector-v2 tiebreaker voter: runs when a face-swap model
    # scores high (the median-of-voters then decides, not Wvolf alone).
    _v2_started = time.monotonic()
    _v2_error: str | None = None
    median_v2: float | None = None
    _need_v2 = (
        (_wvolf_med_early is not None and _wvolf_med_early >= 0.70)
        or (_ffpp_med_early is not None and _ffpp_med_early >= 0.70)
    )
    if _need_v2 and _v2_enabled():
        try:
            _v2_probs = _v2_face_fake_probabilities(crops)
        except Exception as exc:
            _v2_error = str(exc)
            _v2_probs = [None] * len(crops)
        median_v2 = _median_or_none([float(v) for v in _v2_probs if v is not None])
        _trace(
            "Deep-Fake-Detector-v2",
            "error" if _v2_error else ("ran" if median_v2 is not None else "skipped"),
            median_v2, _v2_started,
            _v2_error or ("corrected (1-p) median; raw score inverted on benchmark" if median_v2 is not None else "returned no scores"),
        )
        _emit("v2", "error" if _v2_error else "done", f"Deep-Fake-Detector-v2 (Face-Swap tiebreak): {int(median_v2 * 100) if median_v2 is not None else 'n/a'}% ({int((time.monotonic() - _v2_started) * 1000)}ms)" + (f" \u2014 error: {_v2_error}" if _v2_error else ""), {"model": "Deep-Fake-Detector-v2", "score": median_v2, "model_status": "error" if _v2_error else "ran", "latency_ms": int((time.monotonic() - _v2_started) * 1000)})
    else:
        _trace(
            "Deep-Fake-Detector-v2", "skipped", None, _v2_started,
            "disabled via DEEPFAKE_V2_MODEL" if not _v2_enabled()
            else "not run (face-swap scores below 0.70 tiebreaker threshold)",
        )
    # GenD (WACV 2026) primary backbone on generous 28%-pad crops.
    _gend_started = time.monotonic()
    _gend_error: str | None = None
    median_gend: float | None = None
    _gend_crops = [entry["gend_crop"] if entry.get("gend_crop") is not None else entry["crop"] for entry in face_entries]
    try:
        _gend_probs = _gend_fake_probabilities(_gend_crops)
    except Exception as exc:
        _gend_error = str(exc)
        _gend_probs = [None] * len(_gend_crops)
    median_gend = _median_or_none([float(v) for v in _gend_probs if v is not None])
    _trace(
        GEND_MODEL_NAME,
        "error" if _gend_error else ("ran" if median_gend is not None else "skipped"),
        median_gend, _gend_started,
        _gend_error or (f"median fake probability on device={_GEND_MODEL_DEVICE or _gend_device()}; per-frame={[round(float(v), 3) if v is not None else None for v in _gend_probs]}" if median_gend is not None else "GenD unavailable or returned no scores"),
    )
    _emit("gend", "error" if _gend_error else ("done" if median_gend is not None else "warn"), f"GenD CLIP-L/14 (WACV 2026): {int(median_gend * 100) if median_gend is not None else 'n/a'}% ({int((time.monotonic() - _gend_started) * 1000)}ms)" + (f" \u2014 error: {_gend_error}" if _gend_error else ""), {"model": GEND_MODEL_NAME, "score": median_gend, "model_status": "error" if _gend_error else ("ran" if median_gend is not None else "skipped"), "latency_ms": int((time.monotonic() - _gend_started) * 1000)})
    fused_scores: list[float] = []
    face_timestamps: list[float] = []
    wvolf_values: list[float] = []
    ffpp_values: list[float] = []
    siglip_fake_values: list[float] = []
    ai_values: list[float] = []
    for idx, (entry, wvolf, siglip, fft) in enumerate(
        zip(face_entries, wvolf_probs, siglip_results, fft_scores, strict=False)
    ):
        ffpp_prob = ffpp_aligned[idx] if idx < len(ffpp_aligned) else None
        family_vals = [float(v) for v in (wvolf, ffpp_prob) if v is not None]
        face_swap_prob = (sum(family_vals) / len(family_vals)) if family_vals else None
        fused = fuse_ensemble_frame(face_swap_prob, siglip, fft)
        if fused is None:
            continue
        fused_scores.append(fused)
        face_timestamps.append(float(entry["timestamp"]))
        if wvolf is not None:
            wvolf_values.append(float(wvolf))
        if ffpp_prob is not None:
            ffpp_values.append(float(ffpp_prob))
        if siglip is not None:
            ai_values.append(float(siglip.get("ai_generated", 0.0)))
            siglip_fake = _siglip2_fake_probability(siglip)
            if siglip_fake is not None:
                siglip_fake_values.append(float(siglip_fake))
    median_wvolf = _median_or_none(wvolf_values)
    median_ffpp = _median_or_none(ffpp_values)
    family_medians = [v for v in (median_wvolf, median_ffpp) if v is not None]
    face_swap_family = _median_or_none(family_medians)
    siglip_ai_med = _median_or_none(ai_values)
    median_siglip_fake = _median_or_none(siglip_fake_values)
    median_fft = _median_or_none(fft_scores)
    trigger_sec = _median_or_none(face_timestamps)
    _core_ran = sum(
        1 for entry in trace if entry["model"] in {"Wvolf ViT", "FF++ EfficientNet", "SigLIP2"} and entry["status"] == "ran"
    )
    if _core_ran == 0:
        _core_errors = [
            f"{entry['model']}: {entry['detail']}"
            for entry in trace
            if entry["model"] in {"Wvolf ViT", "FF++ EfficientNet", "SigLIP2"} and entry["status"] in {"error", "skipped"}
        ]
        if _core_errors and deepfake_strict():
            strict_result = _base_analysis(
                "FAILED", "ERROR", window, frames=len(face_entries),
                capture_source=capture_source, face_detected=True,
                provenance=provenance, roi_applied=roi_applied,
                selected_window_sec=selected_window,
                model_trace=trace, face_detector_used=face_detector_used,
                face_boxes=face_boxes,
            )
            strict_result = build_forensic_tags_and_summary(strict_result)
            strict_result["plain_reason"] = (
                "Core visual detectors failed: " + "; ".join(_core_errors) + "."
            )
            _emit("verdict", "error", "Verdict: SCAN ERROR \u2014 CORE MODELS FAILED", {"model": "Verdict", "score": None, "model_status": "error", "latency_ms": None})
            return strict_result
        return _base_analysis(
            "FAILED", "UNKNOWN", window, frames=len(face_entries),
            capture_source=capture_source, face_detected=True,
            provenance=provenance, roi_applied=roi_applied,
            selected_window_sec=selected_window,
            model_trace=trace, face_detector_used=face_detector_used,
            face_boxes=face_boxes,
        )
    semantic_check = _resolve_semantic_check(
        include_factcheck=include_factcheck,
        transcript_segments=transcript_segments,
        transcript_source=transcript_source,
        video_title=video_title,
        page_metadata=page_metadata,
        url=url,
        start_sec=explicit_window[0] if explicit_window else None,
        end_sec=explicit_window[1] if explicit_window else None,
        fallback_times=decoded_timestamps,
        trace=trace,
        emit=_emit,
    )
    dual = fuse_dual_track_scores(
        median_wvolf,
        median_ffpp,
        median_siglip_fake,
        raiw_med,
        raiw_hits,
        median_fft,
        generative_provenance=bool(provenance and provenance.get("generative_found")),
        is_verified=_is_verified_account(page_metadata),
        v2_prob=median_v2,
        gend_prob=median_gend,
        semantic_verdict=(
            str(semantic_check.get("verdict"))
            if isinstance(semantic_check, dict) and semantic_check.get("status") == "completed"
            else None
        ),
        faces_detected=len(face_entries),
        frames_analyzed=len(decoded_frames),
        sharp_ffpp=len(sharp_indexes),
    )
    median_score = float(dual["score"])
    verdict = str(dual["verdict"])
    guardrail_note = None
    if verdict == "SUSPICIOUS_MANIPULATION" and median_score >= _ENSEMBLE_DEEPFAKE_THRESHOLD:
        if "SINGLE MODEL SIGNAL" in dual["tags"]:
            guardrail_note = "Single-model signal without corroboration; checkpoint withheld."
        elif _is_verified_account(page_metadata):
            guardrail_note = "Verified account requires corroboration on one track; checkpoint withheld."
        else:
            guardrail_note = "High score without track corroboration; checkpoint withheld."
    ai_candidates = [v for v in (siglip_ai_med, raiw_med) if v is not None]
    median_ai = max(ai_candidates) if ai_candidates else None
    logger.info(
        "Browser-frame deepfake: frames=%d faces=%d sharp_ffpp=%d wvolf=%s ffpp=%s "
        "gend=%s v2=%s siglip_fake=%s fft=%s raiw=%s raiw_hits=%d score=%s verdict=%s source=%s",
        len(decoded_frames), len(face_entries), len(sharp_indexes),
        median_wvolf, median_ffpp, median_gend, median_v2,
        median_siglip_fake, median_fft, raiw_med, raiw_hits,
        round(median_score, 4), verdict, capture_source,
    )
    models_used: list[str] = []
    if wvolf_values:
        models_used.append(get_vit_models()[0])
    if ffpp_values:
        models_used.append(FFPP_MODEL_ID)
    if median_v2 is not None:
        models_used.append(_v2_model_id())
    if median_gend is not None:
        models_used.append(GEND_MODEL_ID)
    if any(item is not None for item in raiw_results):
        models_used.append(RAIW_SOURCE_MODEL_ID)
    if ai_values:
        secondary = get_secondary_model()
        if secondary:
            models_used.append(secondary)
    if fft_scores:
        models_used.append("FFT")
    result = _base_analysis(
        "COMPLETED", verdict, window,
        score=median_score, visual=median_wvolf, fft=median_fft,
        frames=len(fused_scores) or len(face_entries),
        windows_analyzed=[[round(window[0], 3), round(window[1], 3)]],
        trigger_sec=trigger_sec,
        ai_generated=median_ai,
        face_swap=dual["face_swap_track"] if dual["face_swap_track"] is not None else face_swap_family,
        models_used=models_used, capture_source=capture_source,
        face_detected=True, provenance=provenance, roi_applied=roi_applied,
        selected_window_sec=selected_window,
        model_trace=trace, face_detector_used=face_detector_used,
        face_boxes=face_boxes,
    )
    if dual["tags"]:
        result["extra_tags"] = list(dual["tags"])
    if dual.get("plain_verdict"):
        result["_plain_verdict_override"] = dual["plain_verdict"]
    result["face_swap_track"] = dual["face_swap_track"]
    result["ai_track"] = dual["ai_track"]
    if semantic_check is not None:
        result["semantic_check"] = semantic_check
    if median_ffpp is not None:
        result["ffpp_score"] = round(_clamp01(float(median_ffpp)), 4)
    if raiw_med is not None:
        result["raiw_score"] = round(_clamp01(float(raiw_med)), 4)
        result["raiw_hits"] = int(raiw_hits)
    result["sharp_face_frames"] = len(sharp_indexes)
    if guardrail_note:
        result["guardrail_note"] = guardrail_note
        result["reason"] = f"{result['reason']} {guardrail_note}"
    if _is_verified_account(page_metadata):
        result["verified_account"] = True
    _disclosure = page_metadata.get("platform_ai_disclosure") if isinstance(page_metadata, dict) else None
    if isinstance(_disclosure, dict) and _disclosure.get("detected"):
        result["platform_ai_disclosure"] = _disclosure
    # Targeted audio/lip-sync boost (opt-in, strictly budgeted, fail-soft):
    # any timeout/403/login-wall leaves the visual ensemble result untouched,
    # but the outcome is always recorded explicitly in model_trace.
    _audio_started = time.monotonic()
    if not include_audio_lipsync:
        _trace("Audio/Lip-Sync", "skipped", None, _audio_started, "not enabled by caller")
        _emit("audio", "warn", "Audio/Lip-Sync: skipped (not enabled)", {"model": "Audio/Lip-Sync", "score": None, "model_status": "skipped", "latency_ms": int((time.monotonic() - _audio_started) * 1000)})
    elif not url or explicit_window is None:
        _trace("Audio/Lip-Sync", "skipped", None, _audio_started, "needs a URL and an explicit 2-30s range")
        _emit("audio", "warn", "Audio/Lip-Sync: skipped (needs URL + selected range)", {"model": "Audio/Lip-Sync", "score": None, "model_status": "skipped", "latency_ms": int((time.monotonic() - _audio_started) * 1000)})
    if include_audio_lipsync and url and explicit_window is not None:
        _span = explicit_window[1] - explicit_window[0]
        if 2.0 <= _span <= 30.0:
            boost = _run_targeted_boost_bounded(
                url,
                explicit_window[0],
                min(explicit_window[1], explicit_window[0] + 6.0),
                crop_box_norm,
            )
            if not boost:
                _trace("Audio/Lip-Sync", "error", None, _audio_started, "timed out after 10s or media unreachable (403/login wall); visual result preserved")
                _emit("audio", "warn", "Audio/Lip-Sync: timed out / unreachable \u2014 visual result preserved", {"model": "Audio/Lip-Sync", "score": None, "model_status": "error", "latency_ms": int((time.monotonic() - _audio_started) * 1000)})
            if boost:
                clone = boost.get("audio_clone_score")
                _trace(
                    "Audio/Lip-Sync", "ran", clone, _audio_started,
                    f"voice_clone={clone} lip_corr={boost.get('lip_corr')} lip_status={boost.get('lip_status')}",
                )
                _emit("audio", "done", f"Audio/Lip-Sync: voice_clone={int(float(clone) * 100) if clone is not None else 'n/a'}% lip={boost.get('lip_status') or 'UNKNOWN'}", {"model": "Audio/Lip-Sync", "score": clone, "model_status": "ran", "latency_ms": int((time.monotonic() - _audio_started) * 1000)})
                if clone is not None:
                    result["audio_clone_score"] = clone
                    if str(get_audio_model() or ""):
                        _used = list(result.get("models_used") or [])
                        if get_audio_model() not in _used:
                            _used.append(str(get_audio_model()))
                        result["models_used"] = _used
                if boost.get("lip_corr") is not None and str(result.get("lip_sync_status") or "UNKNOWN") == "UNKNOWN":
                    result["lip_sync_correlation"] = round(float(boost["lip_corr"]), 4)
                    result["lip_sync_status"] = str(boost.get("lip_status") or "UNKNOWN")
                    if boost.get("lip_lag_ms") is not None:
                        result["lip_sync_lag_ms"] = round(float(boost["lip_lag_ms"]), 1)
                clone_high = clone is not None and float(clone) >= _ENSEMBLE_DEEPFAKE_THRESHOLD
                lip_high = str(boost.get("lip_status") or "") == "LIP_SYNC_MISMATCH"
                if (clone_high or lip_high) and not result.get("verified_account"):
                    if clone_high:
                        result["verdict"] = (
                            "DEEPFAKE_DETECTED"
                            if median_score >= _ENSEMBLE_DEEPFAKE_THRESHOLD
                            else "VOICE_CLONE_DETECTED"
                        )
                    elif str(result.get("verdict")) == "SUSPICIOUS_MANIPULATION" and median_score >= _ENSEMBLE_DEEPFAKE_THRESHOLD:
                        result["verdict"] = "DEEPFAKE_DETECTED"
                    if str(result.get("verdict")) == "DEEPFAKE_DETECTED":
                        result.pop("guardrail_note", None)
                        result["reason"] = _build_deepfake_reason(
                            "COMPLETED", "DEEPFAKE_DETECTED", median_score,
                            median_wvolf, median_fft,
                            str(result.get("lip_sync_status") or "UNKNOWN"),
                        )
    result["model_trace"] = trace
    result = build_forensic_tags_and_summary(result)
    _emit(
        "verdict", "done" if str(result.get("verdict")) != "ERROR" else "error",
        f"Verdict: {result.get('plain_verdict') or result.get('verdict')} "
        f"(Face-Swap Track {int(float(dual['face_swap_track']) * 100) if dual['face_swap_track'] is not None else 'n/a'}% \u00b7 "
        f"AI-Gen Track {int(float(dual['ai_track']) * 100) if dual['ai_track'] is not None else 'n/a'}%)",
        {"model": "Verdict", "score": result.get("deepfake_score"), "model_status": str(result.get("verdict") or ""), "latency_ms": None},
    )
    return result


def score_image_ensemble(image_bgr: Any) -> dict[str, Any]:
    """Dual-detector image score: Ateeqq (full image) + Wvolf/FFT (face only).

    Overall score is max(ai_generated, face_swap) when both are present:
    the detectors catch distinct fake types, so averaging would dilute
    single-type fakes. Used by analyze_image_bytes and the benchmark's
    --ensemble mode. score_face_image (legacy benchmark) is untouched.
    """
    import numpy as np

    arr = np.asarray(image_bgr)
    if arr.size == 0:
        return {
            "deepfake_score": 0.0, "verdict": "UNKNOWN", "ai_generated_score": None,
            "face_swap_score": None, "visual_vit_prob": None, "fft_artifact_score": None,
            "face_detected": False, "models_used": [],
        }
    tracker = _new_frame_tracker()
    try:
        box, _landmarks = _face_box_with_tracker(arr, tracker, 0.0)
    finally:
        if tracker is not None:
            tracker.close()
    face_detected = box is not None
    models_used: list[str] = []
    try:
        ai_values = _ai_image_probabilities([arr])
    except Exception as exc:
        logger.warning("AI-image detector failed: %s", exc)
        ai_values = [None]
    ai_generated = ai_values[0] if ai_values else None
    if ai_generated is not None and get_ai_image_model():
        models_used.append(str(get_ai_image_model()))
    # RAIW as a fail-soft second AI-family opinion on still images:
    # overall AI score is the max of Ateeqq and RAIW (distinct detectors).
    try:
        raiw_items = _raiw_classify_frames([arr])
    except Exception as exc:
        logger.warning("RAIW image scoring failed (fail-soft): %s", exc)
        raiw_items = [None]
    raiw_item = raiw_items[0] if raiw_items else None
    if isinstance(raiw_item, dict):
        raiw_prob = _clamp01(float(raiw_item.get("synthetic_probability", 0.0) or 0.0))
        ai_generated = raiw_prob if ai_generated is None else max(float(ai_generated), raiw_prob)
        models_used.append(RAIW_SOURCE_MODEL_ID)
    face_swap: float | None = None
    visual_prob: float | None = None
    fft_score: float | None = None
    ffpp_prob: float | None = None
    if face_detected:
        import cv2

        crop = _crop_face(arr, box) if box is not None else arr
        if crop.size == 0:
            crop = arr
        crop_resized = cv2.resize(crop, (TARGET_FACE_SIZE, TARGET_FACE_SIZE))
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY) if crop_resized.ndim == 3 else crop_resized
        fft_score = float(compute_fft_artifact_score(gray))
        try:
            vit_probs = _vit_fake_probabilities([crop_resized])
        except Exception as exc:
            logger.warning("Wvolf scoring failed for image: %s", exc)
            vit_probs = [None]
        visual_prob = next((p for p in vit_probs if p is not None), None)
        # FF++ joins the face-swap family when the single crop passes the
        # sharpness gate (video paths additionally require >=3 sharp frames).
        # GenD is the image face-swap voter now (FF++ retired by default);
        # variable keeps the legacy name so result fields stay compatible.
        gend_crop = _crop_face(arr, box, pad_frac=0.28) if box is not None else None
        if gend_crop is not None:
            try:
                gend_probs = _gend_fake_probabilities([gend_crop])
            except Exception as exc:
                logger.warning("GenD scoring failed for image: %s", exc)
                gend_probs = [None]
            ffpp_prob = next((p for p in gend_probs if p is not None), None)
            if ffpp_prob is not None:
                models_used.append(GEND_MODEL_ID)
        family_vals = [float(v) for v in (visual_prob, ffpp_prob) if v is not None]
        family_prob = (sum(family_vals) / len(family_vals)) if family_vals else None
        if family_prob is not None:
            face_swap = _clamp01(0.85 * float(family_prob) + 0.15 * float(fft_score))
            if visual_prob is not None:
                models_used.append(get_vit_models()[0])
        else:
            face_swap = _clamp01(float(fft_score))
        models_used.append("FFT")
    present = [v for v in (ai_generated, face_swap) if v is not None]
    if not present:
        return {
            "deepfake_score": 0.0, "verdict": "UNKNOWN", "ai_generated_score": None,
            "face_swap_score": round(face_swap, 4) if face_swap is not None else None,
            "visual_vit_prob": round(float(visual_prob), 4) if visual_prob is not None else None,
            "ffpp_score": round(float(ffpp_prob), 4) if ffpp_prob is not None else None,
            "fft_artifact_score": round(float(fft_score), 4) if fft_score is not None else None,
            "face_detected": face_detected, "models_used": models_used,
        }
    # NOTE: the two-family consensus guardrail is a video-path rule. Still
    # images keep max() fusion because Ateeqq (AI-generated) and face-swap
    # are distinct fake types a single detector must be able to catch alone.
    score = max(float(v) for v in present)
    return {
        "deepfake_score": round(_clamp01(score), 4),
        "verdict": _ensemble_verdict(score),
        "ai_generated_score": round(float(ai_generated), 4) if ai_generated is not None else None,
        "face_swap_score": round(float(face_swap), 4) if face_swap is not None else None,
        "visual_vit_prob": round(float(visual_prob), 4) if visual_prob is not None else None,
        "ffpp_score": round(float(ffpp_prob), 4) if ffpp_prob is not None else None,
        "fft_artifact_score": round(float(fft_score), 4) if fft_score is not None else None,
        "face_detected": face_detected,
        "models_used": models_used,
    }


def _decode_audio_pcm16k(audio_bytes: bytes) -> tuple[Any | None, float]:
    """Decode audio to 16 kHz mono float32 via PyAV (in-memory, no ffmpeg)."""
    if not audio_bytes:
        return None, 0.0
    try:
        import av
        import numpy as np
    except Exception as exc:
        logger.warning("PyAV unavailable for audio decoding: %s", exc)
        return None, 0.0
    import io

    max_samples = int(_AUDIO_SAMPLE_RATE * _AUDIO_MAX_SECONDS)
    chunks: list[Any] = []
    total = 0

    def _frame_float32(frame: Any) -> Any:
        try:
            arr = frame.to_ndarray()
        except TypeError:
            arr = frame.to_ndarray(format="fltp")
        arr_np = np.asarray(arr)
        if arr_np.dtype == np.float32:
            return arr_np.reshape(-1)
        if arr_np.dtype == np.float64:
            return arr_np.astype(np.float32).reshape(-1)
        if arr_np.dtype in (np.int16, np.int32):
            return (arr_np.astype(np.float32) / 32768.0).reshape(-1)
        return arr_np.astype(np.float32).reshape(-1)
    try:
        container = av.open(io.BytesIO(audio_bytes), mode="r")
        try:
            audio_streams = list(container.streams.audio)
            if not audio_streams:
                return None, 0.0
            stream = audio_streams[0]
            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout="mono", rate=_AUDIO_SAMPLE_RATE
            )
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    samples = _frame_float32(resampled)
                    if samples.size:
                        chunks.append(samples)
                        total += int(samples.size)
                if total >= max_samples:
                    break
            for resampled in resampler.resample(None):
                samples = _frame_float32(resampled)
                if samples.size:
                    chunks.append(samples)
                    total += int(samples.size)
        finally:
            container.close()
    except Exception as exc:
        logger.warning("Audio decode failed: %s", exc)
        return None, 0.0
    if not chunks:
        return None, 0.0
    import numpy as np

    merged = np.concatenate(chunks)[:max_samples].astype(np.float32, copy=False)
    if merged.size == 0:
        return None, 0.0
    return merged, round(float(merged.size) / float(_AUDIO_SAMPLE_RATE), 3)


def _audio_fake_probabilities(samples: Any) -> tuple[float | None, float | None, str | None]:
    """Run the audio-classification pipeline on raw PCM dict input."""
    model_id = get_audio_model()
    if model_id is None:
        return None, None, None
    try:
        from transformers import pipeline as hf_pipeline
    except Exception as exc:
        logger.debug("transformers unavailable for audio scoring: %s", exc)
        return None, None, model_id
    with _AUDIO_MODEL_LOCK:
        if _model_in_failure_cooldown(_AUDIO_FAILED_MODELS, model_id):
            return None, None, model_id
        classifier = _AUDIO_PIPELINES.get(model_id)
        if classifier is None:
            try:
                classifier = hf_pipeline(
                    "audio-classification", model=model_id, revision=model_revision(model_id), device=-1
                )
                _AUDIO_PIPELINES[model_id] = classifier
            except Exception as exc:
                logger.warning("Could not load audio model %s: %s", model_id, exc)
                _mark_model_failed(_AUDIO_FAILED_MODELS, model_id)
                return None, None, model_id
        try:
            raw = classifier({"raw": samples, "sampling_rate": _AUDIO_SAMPLE_RATE})
        except Exception as exc:
            logger.warning("Audio model %s inference failed: %s", model_id, exc)
            _mark_model_failed(_AUDIO_FAILED_MODELS, model_id)
            return None, None, model_id
        raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
    fake, real = _audio_probs_from_labels(raw)
    return fake, real, model_id


def analyze_audio_bytes(audio_bytes: bytes) -> dict[str, Any]:
    """Voice-clone check: 16 kHz mono (<=10 s) through the audio classifier."""
    base: dict[str, Any] = {
        "status": "FAILED", "verdict": "UNKNOWN", "fake_probability": None,
        "real_probability": None, "model_used": None, "duration_sec": 0.0,
    }
    if not deepfake_enabled():
        return {**base, "status": "SKIPPED"}
    if not audio_bytes:
        return base
    samples, duration_sec = _decode_audio_pcm16k(audio_bytes)
    if samples is None:
        return base
    try:
        fake, real, model_used = _audio_fake_probabilities(samples)
    except Exception as exc:
        logger.warning("Audio fake scoring failed: %s", exc)
        fake, real, model_used = None, None, get_audio_model()
    base["model_used"] = model_used
    base["duration_sec"] = duration_sec
    if fake is None:
        return base
    fake_value = _clamp01(float(fake))
    real_value = _clamp01(float(real)) if real is not None else _clamp01(1.0 - fake_value)
    if fake_value >= _ENSEMBLE_DEEPFAKE_THRESHOLD:
        verdict = "VOICE_CLONE_DETECTED"
    elif fake_value >= _ENSEMBLE_SUSPICIOUS_THRESHOLD:
        verdict = "SUSPICIOUS_MANIPULATION"
    else:
        verdict = "AUTHENTIC"
    return _attach_forensic_summary({
        "status": "COMPLETED", "verdict": verdict,
        "fake_probability": round(fake_value, 4), "real_probability": round(real_value, 4),
        "audio_clone_score": round(fake_value, 4),
        "model_trace": [{
            "model": "Audio/Lip-Sync", "status": "ran", "score": round(fake_value, 4),
            "latency_ms": 0, "detail": f"voice_clone={round(fake_value, 4)}",
        }],
        "model_used": model_used, "duration_sec": duration_sec,
    })


def score_face_image(image_bgr: Any) -> dict[str, Any]:
    """Score one face/image with the ViT + FFT duo (used by the benchmark).

    Returns ``visual_fake_prob``, ``fft_artifact_score``, fused
    ``deepfake_score`` (thresholded by the benchmark at 0.5), and whether a
    face was detected (whole image is scored when no face is found, which is
    the norm for pre-cropped benchmark face datasets).
    """
    import numpy as np

    arr = np.asarray(image_bgr)
    if arr.size == 0:
        return {"visual_fake_prob": None, "fft_artifact_score": 0.0, "deepfake_score": 0.0, "face_detected": False}
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if float(arr.max()) <= 1.0 else arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        import cv2

        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    box = _detect_face_box(arr)
    try:
        crop = _crop_face(arr, box) if box is not None else arr
    except Exception:
        crop = arr
    fft_score = compute_fft_artifact_score(crop)
    probs = _vit_fake_probabilities([crop])
    visual = probs[0] if probs else None
    if visual is not None:
        score = _clamp01(0.85 * float(visual) + 0.15 * float(fft_score))
    else:
        score = float(fft_score)
    return {
        "visual_fake_prob": round(float(visual), 4) if visual is not None else None,
        "fft_artifact_score": round(float(fft_score), 4),
        "deepfake_score": round(_clamp01(score), 4),
        "face_detected": box is not None,
    }


# ---------------------------------------------------------------------------
# MediaPipe lip-landmark tracking (FaceLandmarker tasks, legacy fallback)
# ---------------------------------------------------------------------------

def _ensure_landmarker_model() -> Path | None:
    configured = os.getenv("DEEPFAKE_FACELANDMARKER_MODEL_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    cache_dir = Path(
        os.getenv("DEEPFAKE_MODEL_CACHE_DIR", "").strip()
        or str(Path(__file__).resolve().parent / "model_cache")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "face_landmarker.task"
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path
    try:
        request = urllib.request.Request(_FACELANDMARKER_URL, headers={"User-Agent": _YOUTUBE_USER_AGENT})
        with urllib.request.urlopen(request, timeout=60.0) as response:
            data = response.read()
        if len(data) <= 100_000:
            return None
        model_path.write_bytes(data)
        return model_path
    except Exception as exc:
        logger.warning("FaceLandmarker model download failed: %s", exc)
        return None


def _landmark_bbox(landmarks: Sequence[Any], width: float, height: float) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, w, h) from normalized face landmarks."""
    xs: list[float] = []
    ys: list[float] = []
    for item in landmarks or []:
        try:
            if isinstance(item, dict):
                x, y = float(item.get("x", 0.0)), float(item.get("y", 0.0))
            else:
                x, y = float(item.x), float(item.y)
        except Exception:
            try:
                x, y = float(item[0]), float(item[1])
            except Exception:
                continue
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    if len(xs) < 10 or not width or not height:
        return None
    x1 = max(0, int(min(xs) * float(width)))
    y1 = max(0, int(min(ys) * float(height)))
    x2 = min(int(float(width)), int(math.ceil(max(xs) * float(width))))
    y2 = min(int(float(height)), int(math.ceil(max(ys) * float(height))))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


class _LipLandmarkTracker:
    """Per-video MediaPipe landmark tracker (tasks VIDEO mode, FaceMesh fallback)."""

    def __init__(self) -> None:
        self._mode: str | None = None
        self._landmarker: Any | None = None
        self._mesh: Any | None = None
        self._mp: Any | None = None
        self._last_timestamp_ms = -1
        self._init_tasks()
        if self._mode is None:
            self._init_mesh()

    def _init_tasks(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
        except Exception as exc:
            logger.debug("MediaPipe tasks unavailable: %s", exc)
            return
        model_path = _ensure_landmarker_model()
        if model_path is None:
            return
        try:
            try:
                from mediapipe.tasks.python import BaseOptions
            except Exception:
                BaseOptions = vision.BaseOptions  # older mediapipe layouts
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
            self._mode = "tasks"
        except Exception as exc:
            logger.debug("FaceLandmarker init failed: %s", exc)
            self._landmarker = None

    def _init_mesh(self) -> None:
        try:
            import mediapipe as mp

            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1, refine_landmarks=True
            )
            self._mp = mp
            self._mode = "mesh"
        except Exception as exc:
            logger.debug("MediaPipe FaceMesh unavailable: %s", exc)
            self._mesh = None

    @property
    def available(self) -> bool:
        return self._mode is not None

    def landmarks(self, frame_bgr: Any, timestamp_sec: float) -> list[Any] | None:
        if self._mode == "tasks" and self._landmarker is not None:
            try:
                import cv2

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(int(float(timestamp_sec) * 1000), self._last_timestamp_ms + 1)
                self._last_timestamp_ms = timestamp_ms
                result = self._landmarker.detect_for_video(image, timestamp_ms)
                faces = getattr(result, "face_landmarks", None)
                if faces:
                    return list(faces[0])
            except Exception as exc:
                logger.debug("FaceLandmarker detect failed: %s", exc)
            return None
        if self._mode == "mesh" and self._mesh is not None:
            try:
                import cv2

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = self._mesh.process(rgb)
                faces = getattr(result, "multi_face_landmarks", None)
                if faces:
                    return list(faces[0].landmark)
            except Exception as exc:
                logger.debug("FaceMesh detect failed: %s", exc)
        return None

    def close(self) -> None:
        for resource in (self._landmarker, self._mesh):
            try:
                if resource is not None and hasattr(resource, "close"):
                    resource.close()
            except Exception:
                pass
        self._landmarker = None
        self._mesh = None


# ---------------------------------------------------------------------------
# Clip acquisition (yt-dlp ranged download + ffmpeg exact extraction)
# ---------------------------------------------------------------------------

def _locate_downloaded_file(tmp_dir: str) -> Path | None:
    ignored = {".part", ".ytdl", ".json", ".txt", ".jpg", ".jpeg", ".png", ".webp"}
    files = [
        path
        for path in Path(tmp_dir).rglob("*")
        if path.is_file() and path.suffix.lower() not in ignored and not path.name.endswith(".part")
    ]
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_size, reverse=True)
    return files[0]


def _direct_formats(
    info: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Pick (combined, video_only, audio_only) format dicts at <=480p."""
    combined: tuple[dict[str, Any], int] | None = None
    video_only: tuple[dict[str, Any], int] | None = None
    audio_only: dict[str, Any] | None = None
    formats = info.get("formats") if isinstance(info, dict) else None
    for fmt in formats or []:
        if not isinstance(fmt, dict):
            continue
        fmt_url = str(fmt.get("url") or "")
        if not fmt_url:
            continue
        protocol = str(fmt.get("protocol") or "")
        # Storyboard / HLS manifests are not directly seekable media streams.
        if protocol.startswith("m3u8") or fmt.get("ext") == "mhtml":
            continue
        vcodec = str(fmt.get("vcodec") or "none")
        acodec = str(fmt.get("acodec") or "none")
        try:
            height = int(fmt.get("height") or 0)
        except (TypeError, ValueError):
            height = 0
        if vcodec != "none" and acodec != "none" and height <= 480:
            if combined is None or height > combined[1]:
                combined = (fmt, height)
        elif vcodec != "none" and acodec == "none" and height <= 480:
            if video_only is None or height > video_only[1]:
                video_only = (fmt, height)
        elif acodec != "none" and vcodec == "none" and audio_only is None:
            audio_only = fmt
    return (
        combined[0] if combined else None,
        video_only[0] if video_only else None,
        audio_only,
    )


def _direct_format_urls(info: Any) -> tuple[str | None, str | None, str | None]:
    """Pick (combined, video_only, audio_only) direct URLs at <=480p."""
    combined, video_only, audio_only = _direct_formats(info)
    return (
        str(combined.get("url")) if combined else None,
        str(video_only.get("url")) if video_only else None,
        str(audio_only.get("url")) if audio_only else None,
    )


def _ffmpeg_http_input_args(fmt: dict[str, Any] | None) -> list[str]:
    """Pass yt-dlp's signed-URL HTTP headers to ffmpeg for reliable 200/206s."""
    args: list[str] = []
    headers = fmt.get("http_headers") if isinstance(fmt, dict) else None
    if isinstance(headers, dict):
        user_agent = headers.get("User-Agent") or headers.get("user-agent")
        if user_agent:
            args += ["-user_agent", str(user_agent)]
        extra = [
            f"{key}: {value}"
            for key, value in headers.items()
            if key and value and str(key).lower() != "user-agent"
        ]
        if extra:
            args += ["-headers", "\r\n".join(extra) + "\r\n"]
    args += [
        "-rw_timeout", "15000000",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "2",
    ]
    return args


def _build_ffmpeg_direct_commands(info: Any, window: Sequence[float], out_path: Path) -> list[list[str]]:
    """FFmpeg argv builder for direct-URL clip extraction (pure, testable)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    start, end = float(window[0]), float(window[1])
    duration = max(0.5, end - start)
    combined_fmt, video_fmt, audio_fmt = _direct_formats(info)
    base = [ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]
    video_filter = ["-vf", "scale=640:-2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    audio_codec = ["-c:a", "aac", "-b:a", "64k"]
    tail = ["-movflags", "+faststart", str(out_path)]
    commands: list[list[str]] = []
    if combined_fmt:
        commands.append(
            base
            + ["-ss", f"{start:.3f}", *_ffmpeg_http_input_args(combined_fmt), "-i", str(combined_fmt.get("url"))]
            + ["-t", f"{duration:.3f}", *video_filter, *audio_codec, *tail]
        )
    if video_fmt and audio_fmt:
        commands.append(
            base
            + [
                "-ss", f"{start:.3f}", *_ffmpeg_http_input_args(video_fmt),
                "-i", str(video_fmt.get("url")),
                "-ss", f"{start:.3f}", *_ffmpeg_http_input_args(audio_fmt),
                "-i", str(audio_fmt.get("url")),
            ]
            + ["-t", f"{duration:.3f}", "-map", "0:v:0", "-map", "1:a:0", *video_filter, *audio_codec, *tail]
        )
    elif video_fmt:
        commands.append(
            base
            + ["-ss", f"{start:.3f}", *_ffmpeg_http_input_args(video_fmt), "-i", str(video_fmt.get("url"))]
            + ["-t", f"{duration:.3f}", *video_filter, *tail]
        )
    return commands


def _resolve_video_info(url: str) -> dict[str, Any] | None:
    """Resolve yt-dlp metadata (duration + direct format URLs) once, no download."""
    try:
        from yt_dlp import YoutubeDL
    except Exception as exc:
        logger.debug("yt-dlp unavailable: %s", exc)
        return None
    options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 30,
    }
    apply_ytdlp_options(options, url)
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
        return info if isinstance(info, dict) else None
    except Exception as exc:
        logger.debug("yt-dlp metadata resolution failed for %s: %s", url, exc)
        return None


def _duration_from_info(info: Any) -> float | None:
    if not isinstance(info, dict):
        return None
    try:
        duration = float(info.get("duration") or 0.0)
    except (TypeError, ValueError):
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def _download_clip_direct(
    url: str,
    window: Sequence[float],
    tmp_dir: str,
    resolved_info: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve direct media URLs and extract the clip with ffmpeg (primary path)."""
    info = resolved_info if isinstance(resolved_info, dict) else _resolve_video_info(url)
    if not isinstance(info, dict):
        return None
    out_path = Path(tmp_dir) / "direct.mp4"
    last_error = ""
    for attempt in range(2):
        if attempt:
            # Re-resolve once in case the signed googlevideo URLs just expired
            # or YouTube rotated them while the scan was running.
            fresh = _resolve_video_info(url)
            if not isinstance(fresh, dict) or fresh is info:
                break
            info = fresh
        commands = _build_ffmpeg_direct_commands(info, window, out_path)
        if not commands:
            break
        for command in commands:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                completed = subprocess.run(command, capture_output=True, timeout=60, check=False)
            except Exception as exc:
                last_error = str(exc)
                logger.debug("Direct ffmpeg clip failed: %s", exc)
                continue
            if completed.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 10_000:
                return out_path
            stderr = completed.stderr.decode("utf-8", "ignore").strip()
            last_error = f"rc={completed.returncode}: {stderr[-300:]}"
            logger.debug("Direct ffmpeg clip failed (%s); trying next attempt.", last_error)
    if last_error:
        logger.debug("Direct clip extraction failed for %s: %s", url, last_error[-400:])
    return None


def _download_clip(
    url: str,
    window: Sequence[float],
    tmp_dir: str,
    resolved_info: dict[str, Any] | None = None,
) -> tuple[Path, float]:
    """Download only the sampled window. Returns (path, clip_offset_sec).

    ``clip_offset_sec`` is 0.0 when ffmpeg extracted an exact clip, or the
    window start when the fallback download is used as-is.
    """
    direct = _download_clip_direct(url, window, tmp_dir, resolved_info)
    if direct is not None:
        return direct, 0.0

    from yt_dlp import YoutubeDL

    start, end = float(window[0]), float(window[1])
    target_height = get_target_height()
    # Direct ffmpeg extraction failed (usually an expired signed URL or a
    # transient CDN block). Fall back to yt-dlp without download_ranges /
    # force_keyframes_at_cuts: yt-dlp's range cutter shells out to ffmpeg in
    # a way that can crash on Windows, and a full 720p multi-minute download
    # is both slow and more likely to hit 403. Cap at a small stream instead.
    fallback_height = max(144, min(target_height, 360))
    options: dict[str, Any] = {
        "format": (
            f"bv*[height<={fallback_height}][protocol^=http]+ba[protocol^=http]"
            f"/best[height<={fallback_height}]/worst"
        ),
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(tmp_dir, "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 2,
        "fragment_retries": 2,
        "socket_timeout": 30,
        "restrictfilenames": True,
        "overwrites": True,
    }
    try:
        apply_ytdlp_options(options, url, raise_on_missing_cookie_file=True)
    except FileNotFoundError as exc:
        raise RuntimeError("YTDLP_COOKIES_FILE does not exist; check backend/.env.") from exc

    logger.info("Direct clip download failed; falling back to full <=%dp yt-dlp download.", fallback_height)
    with YoutubeDL(options) as ydl:
        ydl.extract_info(url, download=True)

    source = _locate_downloaded_file(tmp_dir)
    if source is None:
        raise RuntimeError("yt-dlp produced no media file for the sampled window.")

    # yt-dlp ranged downloads often already contain ONLY the sampled window
    # (timestamps rebased to 0). Seeking into them again at `start` would
    # produce an empty clip, so detect that case by probing the duration.
    window_duration = max(0.5, end - start)
    source_duration = _probe_duration_seconds(source)
    already_window = source_duration is not None and source_duration <= window_duration + 1.5
    if already_window:
        return source, 0.0

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        clip_path = Path(tmp_dir) / "clip.mp4"
        duration = max(0.5, end - start)
        command = [
            ffmpeg, "-y",
            "-ss", f"{start:.3f}", "-i", str(source),
            "-t", f"{duration:.3f}",
            "-vf", f"scale=-2:{target_height}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k",
            "-movflags", "+faststart",
            str(clip_path),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, timeout=90, check=False)
            if completed.returncode == 0 and clip_path.is_file() and clip_path.stat().st_size > 10_000:
                return clip_path, 0.0
            logger.debug("ffmpeg clip extraction failed (rc=%s); using ranged download as-is.", completed.returncode)
        except Exception as exc:
            logger.debug("ffmpeg clip extraction error: %s", exc)
    return source, start


def _probe_duration_seconds(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            completed = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                capture_output=True, timeout=20, check=False,
            )
            if completed.returncode == 0:
                data = json.loads(completed.stdout.decode("utf-8", "ignore") or "{}")
                value = float((data.get("format") or {}).get("duration"))
                if math.isfinite(value) and value > 0:
                    return value
        except Exception:
            pass
    try:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if fps > 0 and frames > 0:
                return frames / fps
        finally:
            capture.release()
    except Exception:
        pass
    return None


def _extract_frames(
    clip_path: Path, clip_offset: float, window: Sequence[float], frame_count: int
) -> list[tuple[float, Any]]:
    """Sample evenly spaced frames. Returns [(clip_relative_sec, frame_bgr)]."""
    import cv2

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        return []
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_total = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps > 0 and frame_total > 0:
            clip_duration = frame_total / fps
        elif float(clip_offset) == 0.0:
            clip_duration = max(0.5, float(window[1]) - float(window[0]))
        else:
            clip_duration = max(0.5, float(window[1]) - float(window[0]))
        margin = min(0.25, clip_duration * 0.05)
        relative_times = [
            margin + (clip_duration - 2 * margin) * (i / max(1, frame_count - 1))
            for i in range(frame_count)
        ] if frame_count > 1 else [clip_duration / 2.0]

        sampled: list[tuple[float, Any]] = []
        for rel_time in relative_times:
            absolute_ms = (clip_offset + rel_time) * 1000.0
            capture.set(cv2.CAP_PROP_POS_MSEC, absolute_ms)
            ok, frame = capture.read()
            if ok and frame is not None:
                sampled.append((float(rel_time), frame))
        if len(sampled) >= max(2, frame_count // 2):
            return sampled

        # Sequential fallback: decode once and pick nearest target frames.
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        targets = sorted(
            int(round((clip_offset + t) * fps)) if fps > 0 else int(t * 25)
            for t in relative_times
        )
        sampled = []
        target_pos = 0
        frame_index = 0
        while target_pos < len(targets):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_index >= targets[target_pos]:
                rel = relative_times[target_pos]
                sampled.append((float(rel), frame.copy()))
                target_pos += 1
            frame_index += 1
        return sampled
    finally:
        capture.release()


def _extract_audio_envelope(
    clip_path: Path,
    clip_offset: float,
    window: Sequence[float],
    frame_rel_times: Sequence[float],
    tmp_dir: str,
) -> list[float] | None:
    """Frame-aligned RMS energy envelope from the clip's 16kHz mono audio."""
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not frame_rel_times:
        return None
    wav_path = Path(tmp_dir) / "window_audio.wav"
    duration = max(0.5, float(window[1]) - float(window[0]))
    command = [
        ffmpeg, "-y",
        "-ss", f"{float(clip_offset):.3f}", "-i", str(clip_path),
        "-t", f"{duration:.3f}",
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
        str(wav_path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, timeout=60, check=False)
        if completed.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size == 0:
            return None
    except Exception:
        return None

    try:
        import wave

        with wave.open(str(wav_path), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            sample_rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
        if sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return None
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        if sample_rate <= 0 or samples.size == 0:
            return None
    except Exception as exc:
        logger.debug("WAV decode failed: %s", exc)
        return None

    times = [float(t) for t in frame_rel_times]
    diffs = [times[i + 1] - times[i] for i in range(len(times) - 1) if times[i + 1] > times[i]]
    half_window = min(0.25, (float(np.median(diffs)) / 2.0) if diffs else 0.125)
    envelope: list[float] = []
    for rel_time in times:
        center = int(rel_time * sample_rate)
        half = max(1, int(half_window * sample_rate))
        segment = samples[max(0, center - half): center + half]
        envelope.append(float(np.sqrt(np.mean(segment ** 2))) if segment.size else 0.0)
    return envelope


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _probe_video_duration(url: str) -> float | None:
    """Best-effort duration probe via yt-dlp metadata (no download)."""
    return _duration_from_info(_resolve_video_info(url))


def _run_bounded_subprocess(command: Sequence[str], timeout_sec: float) -> bool:
    """Run a subprocess with a hard timeout; kill it on expiry (no zombies)."""
    if timeout_sec <= 0:
        return False
    try:
        proc = subprocess.Popen(
            [str(part) for part in command],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        return False
    try:
        return_code = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        return False
    except Exception:
        return False
    return return_code == 0


def _targeted_audio_lipsync_boost(
    url: str,
    start_sec: float,
    end_sec: float,
    crop_box: Any = None,
) -> dict[str, Any] | None:
    """Fail-soft targeted audio-clone + lip-sync pass over a short window.

    Extracts up to the requested clip via direct ffmpeg, runs the
    voice-clone classifier on its audio and MediaPipe MAR/RMS lip-sync
    inside the ROI crop. Every stage degrades to ``None`` independently;
    callers enforce the overall 10s budget and discard partial results.
    """
    clone_score: float | None = None
    lip_corr: float | None = None
    lip_status = "UNKNOWN"
    lip_lag_ms: float | None = None
    try:
        info = _resolve_video_info(url)
        if not isinstance(info, dict):
            return None
        with tempfile.TemporaryDirectory(prefix="doomfilter_boost_") as tmp_dir:
            clip_path = Path(tmp_dir) / "clip.mp4"
            commands = _build_ffmpeg_direct_commands(info, (start_sec, end_sec), clip_path)
            clipped = False
            for command in commands or []:
                try:
                    clip_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if _run_bounded_subprocess(command, 8.0) and clip_path.is_file() and clip_path.stat().st_size > 10_000:
                    clipped = True
                    break
            if not clipped:
                return None
            try:
                audio_result = analyze_audio_bytes(clip_path.read_bytes())
                fake = audio_result.get("fake_probability")
                if fake is not None:
                    clone_score = round(_clamp01(float(fake)), 4)
            except Exception as exc:
                logger.debug("Targeted voice-clone boost failed (fail-soft): %s", exc)
            try:
                import numpy as np

                frames = _extract_frames(clip_path, 0.0, (start_sec, end_sec), 8)
                tracker = _LipLandmarkTracker()
                mar_values: list[float] = []
                mar_times: list[float] = []
                try:
                    for rel_time, frame in frames:
                        if frame is None or getattr(frame, "size", 0) == 0:
                            continue
                        cropped = _apply_crop_box(frame, crop_box)
                        if not tracker.available:
                            continue
                        landmarks = tracker.landmarks(cropped, float(rel_time))
                        if not landmarks:
                            continue
                        height_px, width_px = cropped.shape[:2]
                        mar = compute_mouth_aspect_ratio(landmarks, width_px, height_px)
                        if mar is not None and math.isfinite(mar):
                            mar_values.append(float(mar))
                            mar_times.append(float(rel_time))
                finally:
                    tracker.close()
                if len(mar_values) >= 3:
                    velocity = np.abs(np.gradient(np.asarray(mar_values, dtype=np.float64)))
                    if float(np.max(velocity)) <= 1e-6:
                        mar_values = []
                if len(mar_values) >= MIN_LIP_SYNC_SAMPLES:
                    envelope = _extract_audio_envelope(
                        clip_path, 0.0, (start_sec, end_sec), mar_times, tmp_dir
                    )
                    if envelope and len(envelope) == len(mar_values):
                        speech_active = max(envelope) > get_lip_rms_threshold()
                        if speech_active:
                            lip_corr, lip_lag_ms, lip_status = _lip_sync_metrics(
                                mar_values, envelope, mar_times, True
                            )
            except Exception as exc:
                logger.debug("Targeted lip-sync boost failed (fail-soft): %s", exc)
    except Exception as exc:
        logger.debug("Targeted audio/lip-sync boost failed (fail-soft): %s", exc)
    if clone_score is None and lip_corr is None and lip_status == "UNKNOWN":
        return None
    return {
        "audio_clone_score": clone_score,
        "lip_corr": lip_corr,
        "lip_status": lip_status,
        "lip_lag_ms": lip_lag_ms,
    }


def _run_targeted_boost_bounded(
    url: str,
    start_sec: float,
    end_sec: float,
    crop_box: Any = None,
    budget_sec: float = 10.0,
) -> dict[str, Any] | None:
    """Run the targeted boost under a hard wall-clock budget (discard on timeout)."""
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_targeted_audio_lipsync_boost, url, start_sec, end_sec, crop_box)
    try:
        return future.result(timeout=budget_sec)
    except FuturesTimeoutError:
        logger.debug("Targeted audio/lip-sync boost exceeded %.0fs budget; discarded", budget_sec)
        future.cancel()
        return None
    except Exception:
        return None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _analyze_windows(
    url: str,
    windows: Sequence[Sequence[float]],
    resolved_info: dict[str, Any] | None = None,
    page_metadata: dict[str, Any] | None = None,
    crop_box: Any = None,
    step_callback: Any = None,
    video_title: str | None = None,
    transcript_segments: Any = None,
    transcript_source: str | None = None,
    include_factcheck: bool = False,
) -> dict[str, Any]:
    """Run face/FFT/lip-sync forensics over one or more sampled windows."""
    windows = [list(window) for window in windows] or [choose_sampling_window()]
    fallback_window = windows[0]
    trace: list[dict[str, Any]] = []

    def _emit(step_id: str, status: str, message: str, extra: dict[str, Any] | None = None) -> None:
        if callable(step_callback):
            try:
                step_callback(step_id, status, message, extra)
            except TypeError:
                try:
                    step_callback(step_id, status, message)
                except Exception:
                    pass
            except Exception:
                pass

    def _trace(model: str, status: str, score: Any, started: float, detail: str) -> None:
        trace.append({
            "model": model,
            "status": status,
            "score": round(float(score), 4) if score is not None else None,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "detail": detail,
        })
    if not deepfake_enabled():
        logger.info("Deepfake forensics disabled via DEEPFAKE_ENABLED; returning SKIPPED analysis.")
        return _base_analysis("SKIPPED", "UNKNOWN", fallback_window)

    try:
        import cv2  # noqa: F401  (fail soft below if unavailable)
        import numpy as np
    except Exception as exc:
        logger.warning("Deepfake forensics unavailable (missing cv2/numpy): %s", exc)
        return _base_analysis("FAILED", "UNKNOWN", fallback_window)

    try:
        tmp_base = Path(__file__).resolve().with_name("tmp_downloads")
        tmp_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="doomfilter_deepfake_", dir=str(tmp_base)) as tmp_dir:
            tracker_seen_available = False
            all_crops: list[Any] = []
            all_gend_crops: list[Any] = []
            all_frames: list[Any] = []
            all_fft: list[float] = []
            window_records: list[dict[str, Any]] = []
            successful_windows = 0
            crop_box_norm = _normalize_crop_box(crop_box)
            roi_applied = not _crop_box_is_full(crop_box_norm)

            for window_index, window in enumerate(windows):
                window_dir = Path(tmp_dir) / f"w{window_index}"
                window_dir.mkdir(parents=True, exist_ok=True)
                try:
                    clip_path, clip_offset = _download_clip(url, window, str(window_dir), resolved_info)
                except Exception as exc:
                    logger.warning(
                        "Deepfake forensics: clip download failed for %s window %s: %s",
                        url, window, exc,
                    )
                    continue
                successful_windows += 1
                frames = _extract_frames(clip_path, clip_offset, window, get_frame_count())
                if not frames:
                    logger.info("Deepfake forensics: no frames decoded from sampled clip %s", window)
                    continue

                # One pass over frames: prefer MediaPipe landmark faces (accurate
                # bbox + MAR from the same detection); fall back to OpenCV
                # YuNet/Haar boxes when landmarks are unavailable.
                tracker = _LipLandmarkTracker()
                if getattr(tracker, "available", False):
                    tracker_seen_available = True
                crops: list[Any] = []
                gend_crops: list[Any] = []
                mar_values: list[float] = []
                mar_times: list[float] = []
                try:
                    for rel_time, frame in frames:
                        if frame is None or getattr(frame, "size", 0) == 0:
                            continue
                        frame = _apply_crop_box(frame, crop_box_norm)
                        all_frames.append(frame)
                        landmarks = tracker.landmarks(frame, rel_time) if tracker.available else None
                        crop = None
                        active_box = None
                        if landmarks:
                            height_px, width_px = frame.shape[:2]
                            mar = compute_mouth_aspect_ratio(landmarks, width_px, height_px)
                            if mar is not None and math.isfinite(mar):
                                mar_values.append(float(mar))
                                mar_times.append(float(rel_time))
                            landmark_box = _landmark_bbox(landmarks, width_px, height_px)
                            if landmark_box is not None:
                                try:
                                    crop = _crop_face(frame, landmark_box)
                                    active_box = landmark_box
                                except Exception:
                                    crop = None
                        if crop is None:
                            box = _detect_face_box(frame)
                            if box is None:
                                continue
                            try:
                                crop = _crop_face(frame, box)
                                active_box = box
                            except Exception:
                                continue
                        if crop is not None and getattr(crop, "size", 0):
                            crops.append(crop)
                            try:
                                gend_crops.append(
                                    _crop_face(frame, active_box, pad_frac=0.28) if active_box is not None else crop
                                )
                            except Exception:
                                gend_crops.append(crop)
                finally:
                    tracker.close()

                if not crops:
                    window_records.append({
                        "window": window,
                        "slice": (len(all_crops), len(all_crops)),
                        "corr": None,
                        "lag": None,
                        "lip_status": "UNKNOWN",
                        "fft_mean": None,
                    })
                    continue

                # MAR velocity (movement magnitude) - static-mouth detection.
                if len(mar_values) >= 3:
                    mar_velocity = np.abs(np.gradient(np.asarray(mar_values, dtype=np.float64)))
                    if float(np.max(mar_velocity)) <= 1e-6:
                        mar_values = []

                # Do not attempt lip-sync from fewer than a handful of detected
                # face frames; report inconclusive instead of a false mismatch.
                corr, lag_ms, lip_status = None, None, "UNKNOWN"
                if len(mar_values) >= MIN_LIP_SYNC_SAMPLES:
                    envelope = _extract_audio_envelope(
                        clip_path, clip_offset, window, mar_times, str(window_dir)
                    )
                    speech_active = False
                    if envelope:
                        threshold = get_lip_rms_threshold()
                        speech_active = max(envelope) > threshold
                    if envelope and len(envelope) == len(mar_values):
                        corr, lag_ms, lip_status = _lip_sync_metrics(
                            mar_values, envelope, mar_times, speech_active
                        )
                    elif envelope and not speech_active:
                        lip_status = "NO_SPEECH"

                start_index = len(all_crops)
                all_crops.extend(crops)
                all_gend_crops.extend(gend_crops)
                fft_values = [compute_fft_artifact_score(crop) for crop in crops]
                all_fft.extend(fft_values)
                window_records.append({
                    "window": window,
                    "slice": (start_index, len(all_crops)),
                    "corr": corr,
                    "lag": lag_ms,
                    "lip_status": lip_status,
                    "fft_mean": sum(fft_values) / len(fft_values) if fft_values else None,
                })

            windows_analyzed = [list(window) for window in windows]
            _yunet_configured = bool(
                os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()
                and Path(os.getenv("DEEPFAKE_YUNET_MODEL_PATH", "").strip()).expanduser().is_file()
            )
            face_detector_used = (
                "MediaPipe FaceLandmarker" if tracker_seen_available
                else "OpenCV YuNet (fallback)" if _yunet_configured
                else "OpenCV Haar (fallback)"
            )
            if not tracker_seen_available:
                _trace("MediaPipe FaceLandmarker", "error", None, time.monotonic(), "FaceLandmarker unavailable in windows path; OpenCV fallback used")
            _emit("decode", "done", f"Decoded {len(all_frames)} frames from {successful_windows}/{len(windows)} windows")
            _emit("faces", "done" if all_crops else "warn", f"Face detection ({face_detector_used}): {len(all_crops)} crops", {"model": face_detector_used, "score": None, "model_status": "ran" if all_crops else "skipped", "latency_ms": None, "face_boxes": []})
            if successful_windows == 0:
                return _base_analysis("FAILED", "UNKNOWN", fallback_window, windows_analyzed=windows_analyzed)
            if not all_crops:
                return _base_analysis(
                    "COMPLETED", "NO_FACE_DETECTED", fallback_window,
                    windows_analyzed=windows_analyzed, roi_applied=roi_applied,
                    model_trace=trace, face_detector_used=face_detector_used,
                )

            _vit_started = time.monotonic()
            _vit_error: str | None = None
            try:
                visual_probs = _vit_fake_probabilities(all_crops)
            except Exception as exc:
                _vit_error = str(exc)
                logger.warning("Wvolf scoring failed for windows: %s", exc)
                visual_probs = [None] * len(all_crops)
            visual_values = [float(v) for v in visual_probs if v is not None and math.isfinite(float(v))]
            visual_mean = sum(visual_values) / len(visual_values) if visual_values else None
            _trace("Wvolf ViT", "error" if _vit_error else ("ran" if visual_mean is not None else "skipped"), visual_mean, _vit_started, _vit_error or ("mean fake probability" if visual_mean is not None else "returned no scores"))
            _emit("wvolf", "error" if _vit_error else "done", f"Wvolf ViT (Face-Swap): {int(visual_mean * 100) if visual_mean is not None else 'n/a'}% ({int((time.monotonic() - _vit_started) * 1000)}ms)" + (f" \u2014 error: {_vit_error}" if _vit_error else ""), {"model": "Wvolf ViT", "score": visual_mean, "model_status": "error" if _vit_error else ("ran" if visual_mean is not None else "skipped"), "latency_ms": int((time.monotonic() - _vit_started) * 1000)})
            fft_mean = sum(all_fft) / len(all_fft) if all_fft else None
            median_fft = _median_or_none(all_fft)
            # FF++ extra family member over sharp crops (same gates as frames),
            # index-aligned back onto all_crops for per-frame fusion parity.
            ffpp_mean: float | None = None
            ffpp_aligned: list[float | None] = [None] * len(all_crops)
            sharp_indexes = [
                idx for idx, c in enumerate(all_crops)
                if getattr(c, "shape", (0, 0))[1] >= _FFPP_MIN_FACE_WIDTH and _is_sharp_crop(c)
            ]
            sharp_crops = [all_crops[idx] for idx in sharp_indexes]
            _ffpp_started = time.monotonic()
            _ffpp_error: str | None = None
            if len(sharp_crops) >= _ffpp_min_sharp_frames(len(all_crops)):
                try:
                    sharp_probs = _ffpp_fake_probabilities(sharp_crops)
                except Exception as exc:
                    _ffpp_error = str(exc)
                    logger.warning("FF++ scoring failed for windows: %s", exc)
                    sharp_probs = [None] * len(sharp_crops)
                for pos, prob in zip(sharp_indexes, sharp_probs, strict=False):
                    ffpp_aligned[pos] = prob
                ffpp_values = [
                    float(v) for v in ffpp_aligned
                    if v is not None and math.isfinite(float(v))
                ]
                if ffpp_values:
                    ffpp_mean = sum(ffpp_values) / len(ffpp_values)
            _trace("FF++ EfficientNet", "error" if _ffpp_error else ("ran" if ffpp_mean is not None else "skipped"), ffpp_mean, _ffpp_started, _ffpp_error or f"{len(sharp_crops)}/{len(all_crops)} sharp (>=64px, Laplacian>=18)")
            _emit("ffpp", "error" if _ffpp_error else ("done" if ffpp_mean is not None else "warn"), f"FF++ EfficientNet (Face-Swap): {int(ffpp_mean * 100) if ffpp_mean is not None else 'n/a'}% \u00b7 {len(sharp_crops)}/{len(all_crops)} sharp", {"model": "FF++ EfficientNet", "score": ffpp_mean, "model_status": "error" if _ffpp_error else ("ran" if ffpp_mean is not None else "skipped"), "latency_ms": int((time.monotonic() - _ffpp_started) * 1000)})
            _v2_started = time.monotonic()
            _v2_error: str | None = None
            median_v2: float | None = None
            _need_v2 = (
                (visual_mean is not None and visual_mean >= 0.70)
                or (ffpp_mean is not None and ffpp_mean >= 0.70)
            )
            if _need_v2 and _v2_enabled():
                try:
                    _v2_probs = _v2_face_fake_probabilities(all_crops)
                except Exception as exc:
                    _v2_error = str(exc)
                    _v2_probs = [None] * len(all_crops)
                median_v2 = _median_or_none([float(v) for v in _v2_probs if v is not None])
                _trace("Deep-Fake-Detector-v2", "error" if _v2_error else ("ran" if median_v2 is not None else "skipped"), median_v2, _v2_started, _v2_error or ("corrected (1-p) median" if median_v2 is not None else "returned no scores"))
                _emit("v2", "error" if _v2_error else "done", f"Deep-Fake-Detector-v2 (Face-Swap tiebreak): {int(median_v2 * 100) if median_v2 is not None else 'n/a'}% ({int((time.monotonic() - _v2_started) * 1000)}ms)", {"model": "Deep-Fake-Detector-v2", "score": median_v2, "model_status": "error" if _v2_error else "ran", "latency_ms": int((time.monotonic() - _v2_started) * 1000)})
            else:
                _trace("Deep-Fake-Detector-v2", "skipped", None, _v2_started, "disabled via DEEPFAKE_V2_MODEL" if not _v2_enabled() else "not run (face-swap scores below 0.70 tiebreaker threshold)")
            _gend_started = time.monotonic()
            _gend_error: str | None = None
            median_gend: float | None = None
            try:
                _gend_probs = _gend_fake_probabilities(all_gend_crops)
            except Exception as exc:
                _gend_error = str(exc)
                _gend_probs = [None] * len(all_gend_crops)
            median_gend = _median_or_none([float(v) for v in _gend_probs if v is not None])
            _trace("GenD CLIP-L/14 (WACV 2026)", "error" if _gend_error else ("ran" if median_gend is not None else "skipped"), median_gend, _gend_started, _gend_error or (f"median fake probability on device={_GEND_MODEL_DEVICE or _gend_device()}" if median_gend is not None else "GenD unavailable or returned no scores"))
            _emit("gend", "error" if _gend_error else ("done" if median_gend is not None else "warn"), f"GenD CLIP-L/14 (WACV 2026): {int(median_gend * 100) if median_gend is not None else 'n/a'}% ({int((time.monotonic() - _gend_started) * 1000)}ms)", {"model": GEND_MODEL_NAME, "score": median_gend, "model_status": "error" if _gend_error else ("ran" if median_gend is not None else "skipped"), "latency_ms": int((time.monotonic() - _gend_started) * 1000)})
            family_values = [v for v in (visual_mean, ffpp_mean) if v is not None]
            visual_family = (sum(family_values) / len(family_values)) if family_values else None
            # SigLIP2 fused per crop exactly as on the browser-frame path
            # (Path A/B parity; previously Path B ignored SigLIP2 entirely).
            _siglip_started = time.monotonic()
            _siglip_error: str | None = None
            try:
                siglip_results = _secondary_siglip2_probabilities(all_crops)
            except Exception as exc:
                _siglip_error = str(exc)
                logger.warning("SigLIP2 scoring failed for windows: %s", exc)
                siglip_results = [None] * len(all_crops)
            siglip_fake_med = _median_or_none([
                float(v) for v in (_siglip2_fake_probability(item) for item in siglip_results)
                if v is not None
            ])
            siglip_ai_med = _median_or_none([
                float(item.get("ai_generated", 0.0)) for item in siglip_results if isinstance(item, dict)
            ])
            _trace("SigLIP2", "error" if _siglip_error else ("ran" if siglip_fake_med is not None else "skipped"), siglip_fake_med, _siglip_started, _siglip_error or ("median fake+AI probability" if siglip_fake_med is not None else "returned no scores"))
            _emit("siglip", "error" if _siglip_error else "done", f"SigLIP2 (AI-Gen): {int(siglip_fake_med * 100) if siglip_fake_med is not None else 'n/a'}% ({int((time.monotonic() - _siglip_started) * 1000)}ms)" + (f" \u2014 error: {_siglip_error}" if _siglip_error else ""), {"model": "SigLIP2", "score": siglip_fake_med, "model_status": "error" if _siglip_error else ("ran" if siglip_fake_med is not None else "skipped"), "latency_ms": int((time.monotonic() - _siglip_started) * 1000)})
            fused_scores: list[float] = []
            for crop_index in range(len(all_crops)):
                family_vals = [
                    float(v) for v in (
                        visual_probs[crop_index] if crop_index < len(visual_probs) else None,
                        ffpp_aligned[crop_index] if crop_index < len(ffpp_aligned) else None,
                    ) if v is not None
                ]
                face_swap_prob = (sum(family_vals) / len(family_vals)) if family_vals else None
                fused = fuse_ensemble_frame(
                    face_swap_prob,
                    siglip_results[crop_index] if crop_index < len(siglip_results) else None,
                    all_fft[crop_index] if crop_index < len(all_fft) else None,
                )
                if fused is not None:
                    fused_scores.append(fused)
            # RAIW cropped-frame third family (fail-soft; absent when unavailable).
            _raiw_started = time.monotonic()
            _raiw_error: str | None = None
            try:
                raiw_results = _raiw_classify_frames(all_frames)
            except Exception as exc:
                _raiw_error = str(exc)
                raiw_results = [None] * len(all_frames)
            raiw_med, raiw_hits, _raiw_label, _raiw_synthetic = _summarize_raiw_results(raiw_results)
            raiw_high = raiw_hits >= _RAIW_DEEPFAKE_HITS
            _trace("RAIW", "error" if _raiw_error else ("ran" if raiw_med is not None else "skipped"), raiw_med, _raiw_started, _raiw_error or (f"hits={raiw_hits}" if raiw_med is not None else "RAIW unavailable or returned no scores"))
            _fft_started = time.monotonic()
            _trace("OpenCV FFT", "ran", median_fft if median_fft is not None else fft_mean, _fft_started, f"median of {len(all_fft)} crops")
            _emit("raiw_fft", "done", f"RAIW (AI-Gen): {int(raiw_med * 100) if raiw_med is not None else 'n/a'}% \u00b7 FFT: {int((median_fft or 0) * 100)}%", {"model": "RAIW + FFT", "score": raiw_med, "model_status": "ran" if raiw_med is not None else "skipped", "latency_ms": int((time.monotonic() - _raiw_started) * 1000)})

            # Pick the highest-risk window for the overlay trigger timestamp.
            best_window = fallback_window
            best_window_score = -1.0
            for record in window_records:
                start_idx, end_idx = record["slice"]
                slice_values = [
                    float(v) for v in visual_probs[start_idx:end_idx]
                    if v is not None and math.isfinite(float(v))
                ]
                candidates = []
                if slice_values:
                    candidates.append(sum(slice_values) / len(slice_values))
                if record.get("fft_mean") is not None:
                    candidates.append(float(record["fft_mean"]))
                window_score = max(candidates) if candidates else 0.0
                if window_score > best_window_score:
                    best_window_score = window_score
                    best_window = list(record["window"])

            # Aggregate lip-sync across windows: mismatch wins, then synced.
            lip_status = "UNKNOWN"
            corr = None
            lag_ms = None
            for preferred in ("LIP_SYNC_MISMATCH", "SYNCED", "NO_SPEECH"):
                matches = [r for r in window_records if r.get("lip_status") == preferred]
                if matches:
                    lip_status = preferred
                    corr = matches[0].get("corr")
                    lag_ms = matches[0].get("lag")
                    break
            if lip_status == "UNKNOWN":
                valid_corrs = [float(r["corr"]) for r in window_records if r.get("corr") is not None]
                if valid_corrs:
                    corr = sum(valid_corrs) / len(valid_corrs)

            verdict, score = fuse_deepfake_scores(
                visual_family, fft_mean, corr, lip_status, len(all_crops)
            )
            guardrail_note: str | None = None
            verified_account = _is_verified_account(page_metadata)
            _win_start = min(float(w[0]) for w in windows) if windows else None
            _win_end = max(float(w[1]) for w in windows) if windows else None
            semantic_check = _resolve_semantic_check(
                include_factcheck=include_factcheck,
                transcript_segments=transcript_segments,
                transcript_source=transcript_source,
                video_title=video_title,
                page_metadata=page_metadata,
                url=url,
                start_sec=_win_start,
                end_sec=_win_end,
                fallback_times=None,
                trace=trace,
                emit=_emit,
            )
            dual = fuse_dual_track_scores(
                visual_mean,
                ffpp_mean,
                siglip_fake_med,
                raiw_med,
                raiw_hits,
                median_fft if median_fft is not None else fft_mean,
                lip_mismatch=(lip_status == "LIP_SYNC_MISMATCH"),
                is_verified=verified_account,
                v2_prob=median_v2,
                gend_prob=median_gend,
                semantic_verdict=(
                    str(semantic_check.get("verdict"))
                    if isinstance(semantic_check, dict) and semantic_check.get("status") == "completed"
                    else None
                ),
                faces_detected=len(all_crops),
                frames_analyzed=len(all_frames),
                sharp_ffpp=len(sharp_indexes),
            )
            _dual_inputs = [visual_mean, ffpp_mean, siglip_fake_med, raiw_med]
            _core_ran_b = sum(
                1 for entry in trace if entry["model"] in {"Wvolf ViT", "FF++ EfficientNet", "SigLIP2"} and entry["status"] == "ran"
            )
            if _core_ran_b == 0 and deepfake_strict() and not any(v is not None for v in _dual_inputs):
                verdict = "ERROR"
                score = 0.0
            elif any(v is not None for v in _dual_inputs):
                verdict = str(dual["verdict"])
                score = float(dual["score"])
                if verdict == "SUSPICIOUS_MANIPULATION" and score >= _ENSEMBLE_DEEPFAKE_THRESHOLD:
                    if "SINGLE MODEL SIGNAL" in dual["tags"]:
                        guardrail_note = "Single-model signal without corroboration; checkpoint withheld."
                    elif verified_account:
                        guardrail_note = "Verified account requires corroboration on one track; checkpoint withheld."
                    else:
                        guardrail_note = "High score without track corroboration; checkpoint withheld."
            elif (
                verdict != "DEEPFAKE_DETECTED"
                and not verified_account
                and raiw_high
                and score >= _ENSEMBLE_DEEPFAKE_THRESHOLD
                and visual_family is not None
                and float(visual_family) >= _CONSENSUS_WVOLF_MIN
            ):
                # RAIW corroborates the face-swap family (third-family rule).
                verdict = "DEEPFAKE_DETECTED"
            logger.info(
                "Window deepfake: url=%s crops=%d sharp_ffpp=%d visual=%s ffpp=%s gend=%s v2=%s fft=%s "
                "lip=%s score=%s verdict=%s",
                url, len(all_crops), len(sharp_crops), visual_mean, ffpp_mean, median_gend, median_v2, fft_mean,
                lip_status, round(score, 4) if score is not None else None, verdict,
            )
            result = _base_analysis(
                "FAILED" if verdict == "ERROR" else "COMPLETED",
                verdict,
                best_window,
                score=score,
                visual=visual_mean,
                fft=fft_mean,
                corr=corr,
                lip_status=lip_status,
                lag_ms=lag_ms,
                frames=len(all_crops),
                windows_analyzed=windows_analyzed,
                trigger_sec=float(best_window[1]),
                roi_applied=roi_applied,
                model_trace=trace, face_detector_used=face_detector_used,
            )
            if dual["tags"]:
                result["extra_tags"] = list(dual["tags"])
            if dual.get("plain_verdict"):
                result["_plain_verdict_override"] = dual["plain_verdict"]
            result["face_swap_track"] = dual["face_swap_track"]
            result["ai_track"] = dual["ai_track"]
            if semantic_check is not None:
                result["semantic_check"] = semantic_check
            if ffpp_mean is not None:
                result["ffpp_score"] = round(_clamp01(float(ffpp_mean)), 4)
                result["face_swap_score"] = round(_clamp01(float(visual_family)), 4)
            if raiw_med is not None:
                result["raiw_score"] = round(_clamp01(float(raiw_med)), 4)
                result["raiw_hits"] = int(raiw_hits)
                result["ai_generated_score"] = round(_clamp01(float(raiw_med)), 4)
            if median_v2 is not None:
                _used_v2 = list(result.get("models_used") or [])
                if _v2_model_id() not in _used_v2:
                    _used_v2.append(_v2_model_id())
                result["models_used"] = _used_v2
            if median_gend is not None:
                _used_gend = list(result.get("models_used") or [])
                if GEND_MODEL_ID not in _used_gend:
                    _used_gend.append(GEND_MODEL_ID)
                result["models_used"] = _used_gend
            if siglip_ai_med is not None:
                _current_ai = result.get("ai_generated_score")
                result["ai_generated_score"] = round(
                    _clamp01(max(float(siglip_ai_med), float(_current_ai) if _current_ai is not None else 0.0)), 4
                )
                _used = list(result.get("models_used") or [])
                _secondary = get_secondary_model()
                if _secondary and _secondary not in _used:
                    _used.append(str(_secondary))
                result["models_used"] = _used
            if verified_account:
                result["verified_account"] = True
            _disclosure = page_metadata.get("platform_ai_disclosure") if isinstance(page_metadata, dict) else None
            if isinstance(_disclosure, dict) and _disclosure.get("detected"):
                result["platform_ai_disclosure"] = _disclosure
            _trace("Audio/Lip-Sync", "ran" if lip_status != "UNKNOWN" else "skipped", corr, time.monotonic(), f"lip_status={lip_status} corr={corr}")
            if guardrail_note:
                result["guardrail_note"] = guardrail_note
                result["reason"] = f"{result['reason']} {guardrail_note}"
            result["model_trace"] = trace
            result = build_forensic_tags_and_summary(result)
            _emit("verdict", "done", f"Verdict: {result.get('plain_verdict') or result.get('verdict')} (Face-Swap Track {int(float(dual['face_swap_track']) * 100) if dual['face_swap_track'] is not None else 'n/a'}% \u00b7 AI-Gen Track {int(float(dual['ai_track']) * 100) if dual['ai_track'] is not None else 'n/a'}%)", {"model": "Verdict", "score": result.get("deepfake_score"), "model_status": str(result.get("verdict") or ""), "latency_ms": None})
            return result
    except Exception as exc:
        logger.warning("Deepfake forensics failed for %s windows %s: %s", url, windows, exc)
        return _base_analysis("FAILED", "UNKNOWN", fallback_window)


def analyze_video(
    url: str,
    triggers: Sequence[dict[str, Any]] | None = None,
    window_sec: float | None = None,
    page_metadata: dict[str, Any] | None = None,
    crop_box: Any = None,
    step_callback: Any = None,
) -> dict[str, Any]:
    """Run claim-guided multimodal forensics (single 4s window).

    Never raises for expected failures (missing deps, no face, download
    errors): those degrade to FAILED/UNKNOWN signals.
    """
    window = choose_sampling_window(triggers, window_sec)
    return _analyze_windows(url, [window], page_metadata=page_metadata, crop_box=crop_box, step_callback=step_callback)


def analyze_video_full(
    url: str,
    window_sec: float | None = None,
    page_metadata: dict[str, Any] | None = None,
    windows: Sequence[Sequence[float]] | None = None,
    crop_box: Any = None,
    step_callback: Any = None,
    video_title: str | None = None,
    transcript_segments: Any = None,
    transcript_source: str | None = None,
    include_factcheck: bool = False,
) -> dict[str, Any]:
    """Standalone deepfake pipeline: sample several windows across the whole video.

    Unlike the claim-guided helper, this does not need a fact-check timeline;
    it probes the video duration and samples up to ``DEEPFAKE_SCAN_WINDOWS``
    evenly spread windows so manipulation anywhere in the video is covered.
    """
    info = _resolve_video_info(url)
    duration = _duration_from_info(info)
    if not windows:
        windows = choose_full_scan_windows(duration, window_sec)
    logger.info(
        "Deepfake full scan for %s: duration=%s windows=%s",
        url, duration, windows,
    )
    _semantic_kwargs: dict[str, Any] = {}
    if video_title is not None:
        _semantic_kwargs["video_title"] = video_title
    if transcript_segments is not None:
        _semantic_kwargs["transcript_segments"] = transcript_segments
    if transcript_source is not None:
        _semantic_kwargs["transcript_source"] = transcript_source
    if include_factcheck:
        _semantic_kwargs["include_factcheck"] = True
    return _analyze_windows(url, windows, resolved_info=info, page_metadata=page_metadata, crop_box=crop_box, step_callback=step_callback, **_semantic_kwargs)


def analyze_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Analyze a standalone image (bytes) for AI-generated / deepfake artifacts.

    Runs BOTH the full-image AI detector (Ateeqq) and, when a face is
    detected, Wvolf + FFT on the face crop. Overall score is max() of the
    two distinct fake-type signals (see score_image_ensemble).
    """
    if os.getenv("DEEPFAKE_ENABLED", "true").strip().lower() in {"0", "false", "no", "off"}:
        return _base_analysis("SKIPPED", "UNKNOWN", (0.0, 0.0))
    if not image_bytes:
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0))
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0))
        result = score_image_ensemble(frame_bgr)
        provenance = inspect_media_provenance(image_bytes)
        if result["verdict"] == "UNKNOWN":
            return _base_analysis(
                "FAILED", "UNKNOWN", (0.0, 0.0),
                visual=result["visual_vit_prob"], fft=result["fft_artifact_score"],
                ai_generated=result["ai_generated_score"], face_swap=result["face_swap_score"],
                models_used=result["models_used"], face_detected=result["face_detected"],
                provenance=provenance,
                model_trace=[{
                    "model": "C2PA/EXIF Provenance", "status": "ran",
                    "score": 0.85 if provenance.get("generative_found") else None,
                    "latency_ms": 0,
                    "detail": "generative markers found" if provenance.get("generative_found") else "no generative markers",
                }],
            )
        verdict = result["verdict"]
        score_value = float(result["deepfake_score"])
        ai_value = result["ai_generated_score"]
        if provenance.get("generative_found"):
            # Explicit generative metadata is strong AI evidence: floor the
            # AI arm at 0.80 (tag + verdict follow the shared thresholds).
            ai_value = max(float(ai_value or 0.0), 0.80)
            if ai_value > score_value:
                score_value = ai_value
                verdict = _ensemble_verdict(score_value)
        return _base_analysis(
            "COMPLETED", verdict, (0.0, 0.0),
            score=score_value,
            visual=result["visual_vit_prob"], fft=result["fft_artifact_score"],
            frames=1, ai_generated=ai_value,
            face_swap=result["face_swap_score"], models_used=result["models_used"],
            face_detected=result["face_detected"], provenance=provenance,
            model_trace=[{
                "model": "C2PA/EXIF Provenance", "status": "ran",
                "score": 0.85 if provenance.get("generative_found") else None,
                "latency_ms": 0,
                "detail": "generative markers found" if provenance.get("generative_found") else "no generative markers",
            }],
        )
    except Exception as exc:
        logger.warning("Image deepfake analysis failed: %s", exc)
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0))


def analyze_image_url(image_url: str) -> dict[str, Any]:
    """Download an image from an HTTP(S) URL and run deepfake analysis."""
    if os.getenv("DEEPFAKE_ENABLED", "true").strip().lower() in {"0", "false", "no", "off"}:
        return _base_analysis("SKIPPED", "UNKNOWN", (0.0, 0.0))
    if not image_url or not image_url.startswith(("http://", "https://")):
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0))

    try:
        req = urllib.request.Request(
            image_url,
            headers={"User-Agent": _YOUTUBE_USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read(15 * 1024 * 1024)  # 15 MB cap
        return analyze_image_bytes(data)
    except Exception as exc:
        logger.warning("Failed to fetch image URL %s: %s", image_url, exc)
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0))


def get_deepfake_runtime_status() -> dict[str, Any]:
    """Report the real forensics mode for GET /health (never assumed)."""
    enabled = deepfake_enabled()
    hf_token_configured = bool(
        (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()
    )
    if not enabled:
        return {
            "status": "DISABLED",
            "enabled": False,
            "hf_token_configured": hf_token_configured,
            "missing_modules": [],
            "landmarker_model_present": _local_landmarker_model_path() is not None,
            "ffpp_enabled": _ffpp_enabled(),
        }
    missing: list[str] = []
    if not _module_available("cv2"):
        missing.append("cv2")
    if hf_token_configured:
        status = "ACTIVE_HF_API" if not missing else "DEGRADED_MISSING_DEPS"
        return {
            "status": status,
            "enabled": True,
            "hf_token_configured": True,
            "missing_modules": missing,
            "landmarker_model_present": _local_landmarker_model_path() is not None,
            "ffpp_enabled": _ffpp_enabled(),
        }
    for module in ("torch", "transformers", "mediapipe"):
        if not _module_available(module):
            missing.append(module)
    return {
        "status": "ACTIVE_LOCAL" if not missing else "DEGRADED_MISSING_DEPS",
        "enabled": True,
        "hf_token_configured": False,
        "missing_modules": missing,
        "landmarker_model_present": _local_landmarker_model_path() is not None,
        "ffpp_enabled": _ffpp_enabled(),
    }
