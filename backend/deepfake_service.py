"""Multimodal deepfake & lip-sync forensics (DoomFilter V2).

Claim-Guided Adaptive Sampling: instead of scanning a whole long video, the
service inspects one targeted 4-second window — the 4s ending at the first
flagged fact-check trigger, or [5s, 9s] when no claim was flagged. Only that
short clip is downloaded (yt-dlp ranged download, <=480p) and analyzed on CPU:

1. Spatial ViT deepfake classifier on face crops (local `transformers`, or the
   Hugging Face Inference API when `HF_TOKEN` is set).
2. Frequency-domain FFT high-energy ratio on 224x224 grayscale face crops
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
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
# Two-model consensus guardrail: a single visual model spike is never enough
# to arm a checkpoint. Require either Wvolf + SigLIP2 agreement or a strong
# visual score corroborated by FFT artifacts.
_CONSENSUS_WVOLF_MIN = 0.70
_CONSENSUS_SIGLIP2_MIN = 0.65
_CONSENSUS_STRONG_VISUAL_MIN = 0.85
_CONSENSUS_FFT_MIN = 0.35
_VERIFIED_WVOLF_MIN = 0.78
_VERIFIED_SIGLIP2_MIN = 0.75
_ISOLATED_WVOLF_MIN = 0.80
_ISOLATED_SIGLIP2_MAX = 0.45
_ISOLATED_FFT_MAX = 0.15
# Video face scoring: Deep-Fake-Detector-v2 is primary, Wvolf corroborates.
_VIDEO_V2_WEIGHT = 0.80
_VIDEO_WVOLF_WEIGHT = 0.20
_VIDEO_FFT_BOOST_WEIGHT = 0.10
_VIDEO_FFT_BOOST_FLOOR = 0.25
_VIDEO_HIGH_FRAME_SCORE = 0.75
_VIDEO_MIN_FACE_FRAMES = 3
_VIDEO_DEEPFAKE_MEDIAN_THRESHOLD = 0.75
_VIDEO_DEEPFAKE_HIGH_RATIO_THRESHOLD = 0.65
_VIDEO_DEEPFAKE_MEDIAN_V2_THRESHOLD = 0.65
_VIDEO_DEEPFAKE_MEDIAN_WVOLF_THRESHOLD = 0.60
_VIDEO_VERIFIED_DEEPFAKE_MEDIAN_THRESHOLD = 0.82
_VIDEO_VERIFIED_DEEPFAKE_HIGH_RATIO_THRESHOLD = 0.75
_VIDEO_VERIFIED_DEEPFAKE_MEDIAN_V2_THRESHOLD = 0.75
_VIDEO_VERIFIED_DEEPFAKE_MEDIAN_WVOLF_THRESHOLD = 0.70
_VIDEO_SUSPICIOUS_MEDIAN_THRESHOLD = 0.65
_VIDEO_SUSPICIOUS_MEDIAN_V2_THRESHOLD = 0.65
_VIDEO_SUSPICIOUS_MEDIAN_WVOLF_THRESHOLD = 0.50
_VIDEO_INSUFFICIENT_SINGLE_FAKE_MIN = 0.85
# Secondary consensus for AI-generated video where Wvolf is near-unanimous
# and v2 is moderately confident but fusion peaks are spread across frames.
_VIDEO_DEEPFAKE_WVOLF_STRONG_MIN = 0.90
_VIDEO_DEEPFAKE_WVOLF_PATH_MEDIAN_V2_MIN = 0.60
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
# ViT-base-patch16-224 native input; also used by FFT so real crops are not
# downscaled to 128 and then upscaled by the model preprocessor.
TARGET_FACE_SIZE = 224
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
_VIT_FAILED_MODELS: set[str] = set()
_IMAGE_MODEL_LOCK = threading.Lock()
_IMAGE_PIPELINES: dict[str, Any] = {}
_IMAGE_FAILED_MODELS: set[str] = set()
_AUDIO_MODEL_LOCK = threading.Lock()
_AUDIO_PIPELINES: dict[str, Any] = {}
_AUDIO_FAILED_MODELS: set[str] = set()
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


def _fmt_prob(value: float | None) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{number:.4f}" if math.isfinite(number) else "n/a"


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


def _bgr_to_pil_image(image_bgr: Any) -> Any:
    """Convert an OpenCV BGR numpy crop to an RGB ``PIL.Image``."""
    import cv2
    from PIL import Image

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if getattr(image_bgr, "ndim", 2) == 3 else image_bgr
    return Image.fromarray(rgb)


def _module_available(name: str) -> bool:
    """True when ``name`` is importable (presence check, no heavy import)."""
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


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
        return "Deepfake check was skipped."
    if status == "FAILED":
        return "Could not analyze this media for deepfakes."
    if verdict == "NO_FACE_DETECTED":
        return "No clear human face was detected in the sampled frames."
    lip_note = ""
    if lip_status == "LIP_SYNC_MISMATCH":
        lip_note = " Lip movement also did not match the audio."
    if verdict == "DEEPFAKE_DETECTED":
        return (
            "Likely FAKE: signs of AI generation or face-swap manipulation were detected in the sampled frames."
            + lip_note
        )
    if verdict == "SUSPICIOUS_MANIPULATION":
        return (
            "UNCERTAIN: some manipulation signals were detected, but not enough to confirm a deepfake."
            + lip_note
        )
    if verdict == "AUTHENTIC":
        return "Likely REAL: no signs of a face-swap or AI-generated manipulation were detected."
    return "Deepfake result is inconclusive."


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
    return analysis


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
    frequencies. We FFT the (Hann-windowed) 224x224 crop and measure the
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
    # Never let one visual model alone trigger DEEPFAKE_DETECTED. Without
    # SigLIP2 in this legacy helper, require FFT corroboration as the second
    # independent signal; newer paths use the full two-model consensus below.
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
    corr = analysis.get("lip_sync_correlation")

    if is_deepfake:
        headline = "Deepfake Detected"
        sticker = "HULK_NO_CAP"
        trigger_verdict = "FALSE"
        claim = "Synthetic face artifacts detected in this clip."
        voice_script = (
            "Hold up! Visual and lip-sync forensics detected synthetic face "
            "artifacts in this clip."
        )
        explanation = (
            f"Signs of AI generation or face-swap were detected around "
            f"{trigger_sec:.1f}s. Treat this clip as fake."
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
            f"Lip movement does not match the audio around {trigger_sec:.1f}s. "
            "Treat this clip with caution."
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


def _crop_face(frame_bgr: Any, box: tuple[int, int, int, int]) -> Any:
    """Return a 224x224 BGR square face crop with a small 15% margin.

    Color-space conversion to RGB happens immediately before every ``PIL``
    conversion so Wvolf, SigLIP2 and Ateeqq all receive RGB, not OpenCV BGR.
    """
    height, width = frame_bgr.shape[:2]
    x, y, w, h = box
    pad_x, pad_y = int(w * 0.15), int(h * 0.15)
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
        crop = frame_bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return crop
    if crop.shape[0] != TARGET_FACE_SIZE or crop.shape[1] != TARGET_FACE_SIZE:
        import cv2

        interpolation = (
            cv2.INTER_AREA
            if max(crop.shape[:2]) > TARGET_FACE_SIZE
            else cv2.INTER_LINEAR
        )
        crop = cv2.resize(crop, (TARGET_FACE_SIZE, TARGET_FACE_SIZE), interpolation=interpolation)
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
        if label.startswith("ai") or any(
            token in label
            for token in (
                "fake", "deepfake", "synthetic", "artificial", "spoof",
                "manipulat", "generated",
            )
        ):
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
        from transformers import pipeline as hf_pipeline
    except Exception as exc:
        logger.debug("transformers/Pillow unavailable for ViT scoring: %s", exc)
        return None

    images = []
    for crop in crops_bgr:
        try:
            images.append(_bgr_to_pil_image(crop))
        except Exception as exc:
            logger.debug("Could not convert ViT face crop to RGB PIL image: %s", exc)
            return None

    for model in get_vit_models():
        with _VIT_LOCK:
            if model in _VIT_FAILED_MODELS:
                continue
            classifier = _VIT_PIPELINES.get(model)
            if classifier is None:
                try:
                    classifier = hf_pipeline("image-classification", model=model, device=-1)
                    _VIT_PIPELINES[model] = classifier
                    logger.info(
                        "Loaded Wvolf ViT model %s id2label=%s",
                        model,
                        _classifier_id2label(classifier),
                    )
                except Exception as exc:
                    logger.warning("Could not load ViT model %s: %s", model, exc)
                    _VIT_FAILED_MODELS.add(model)
                    continue
            try:
                raw = classifier(images)
            except Exception as exc:
                logger.warning("ViT model %s inference failed: %s", model, exc)
                _VIT_FAILED_MODELS.add(model)
                continue
        # Pipeline labels come from model.config.id2label; resolve LABEL_n
        # style fallbacks dynamically instead of assuming index 0/1.
        raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
        if isinstance(raw, dict):
            raw = [raw]
        results = [_fake_prob_from_label_scores(item) for item in raw]
        if len(results) == len(images) and any(value is not None for value in results):
            return results
    return None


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
# Legacy fuse_deepfake_scores above is no longer used by the video pipeline;
# it remains a conservative single-model fallback that requires FFT agreement.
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
        elif "human" in label or "real" in label or "authentic" in label or "genuine" in label:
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
        from transformers import pipeline as hf_pipeline
    except Exception as exc:
        logger.debug("transformers/Pillow unavailable for image ensemble: %s", exc)
        return none_results
    images = []
    for image in images_bgr:
        try:
            images.append(_bgr_to_pil_image(image))
        except Exception:
            return none_results
    with _IMAGE_MODEL_LOCK:
        if model_id in _IMAGE_FAILED_MODELS:
            return none_results
        classifier = _IMAGE_PIPELINES.get(model_id)
        if classifier is None:
            try:
                classifier = hf_pipeline("image-classification", model=model_id, device=-1)
                _IMAGE_PIPELINES[model_id] = classifier
                logger.info(
                    "Loaded image model %s id2label=%s",
                    model_id,
                    _classifier_id2label(classifier),
                )
            except Exception as exc:
                logger.warning("Could not load image model %s: %s", model_id, exc)
                _IMAGE_FAILED_MODELS.add(model_id)
                return none_results
        try:
            raw = classifier(images)
        except Exception as exc:
            logger.warning("Image model %s inference failed: %s", model_id, exc)
            _IMAGE_FAILED_MODELS.add(model_id)
            return none_results
    raw = _relabel_outputs_from_id2label(raw, _classifier_id2label(classifier))
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return none_results
    if len(raw) < len(images_bgr):
        raw = list(raw) + [None] * (len(images_bgr) - len(raw))
    return list(raw)[: len(images_bgr)]


def _v2_face_fake_probabilities(crops_bgr: Sequence[Any]) -> list[float | None]:
    """Per-face fake probability from prithivMLmods/Deep-Fake-Detector-v2-Model."""
    if not crops_bgr or _hf_token_configured():
        return [None] * len(crops_bgr)
    raw = _image_pipeline_raw(DEFAULT_VIT_FALLBACK_MODEL, crops_bgr)
    return [_fake_prob_from_label_scores(item) if item is not None else None for item in raw]


def _secondary_siglip2_probabilities(images_bgr: Sequence[Any]) -> list[dict[str, float] | None]:
    """Per-image {real, deepfake, ai_generated} from SigLIP2 (dynamic id2label)."""
    if not images_bgr:
        return []
    model_id = get_secondary_model()
    if model_id is None or _hf_token_configured():
        # HF-token mode preserves minimal-RAM locals: skip local secondaries.
        return [None] * len(images_bgr)
    raw = _image_pipeline_raw(model_id, images_bgr)
    if raw and raw[0] is not None:
        logger.info("SigLIP2 raw frame 0 output: %s", raw[0])
    return [_siglip2_scores_from_labels(item) if item is not None else None for item in raw]


def _ai_image_probabilities(images_bgr: Sequence[Any]) -> list[float | None]:
    """Per-image AI-generated probability from Ateeqq (dynamic id2label)."""
    if not images_bgr:
        return []
    model_id = get_ai_image_model()
    if model_id is None or _hf_token_configured():
        return [None] * len(images_bgr)
    raw = _image_pipeline_raw(model_id, images_bgr)
    return [_ai_generated_prob_from_labels(item) if item is not None else None for item in raw]


def _diagnostic_ai_image_probabilities(images_bgr: Sequence[Any]) -> list[float | None]:
    """Best-effort Ateeqq diagnostics without launching a fresh model download.

    The video pipeline already loads Wvolf + SigLIP2 for decisions. Ateeqq is
    logged only when its pipeline is already loaded or diagnostics are
    explicitly requested with ``DEEPFAKE_ATEEQQ_DIAGNOSTICS=1``.
    """
    if not images_bgr:
        return []
    model_id = get_ai_image_model()
    if not model_id:
        return [None] * len(images_bgr)
    enabled = model_id in _IMAGE_PIPELINES or os.getenv(
        "DEEPFAKE_ATEEQQ_DIAGNOSTICS", ""
    ).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return [None] * len(images_bgr)
    return _ai_image_probabilities(images_bgr)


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
    wvolf_fake: float | None,
    siglip2_fake: float | None,
    fft_score: float | None,
    *,
    is_verified_account: bool,
) -> bool:
    if is_verified_account:
        return (
            wvolf_fake is not None
            and siglip2_fake is not None
            and float(wvolf_fake) >= _VERIFIED_WVOLF_MIN
            and float(siglip2_fake) >= _VERIFIED_SIGLIP2_MIN
        )
    both_visual_models = (
        wvolf_fake is not None
        and siglip2_fake is not None
        and float(wvolf_fake) >= _CONSENSUS_WVOLF_MIN
        and float(siglip2_fake) >= _CONSENSUS_SIGLIP2_MIN
    )
    visual_plus_fft = (
        fft_score is not None
        and float(fft_score) >= _CONSENSUS_FFT_MIN
        and (
            (wvolf_fake is not None and float(wvolf_fake) >= _CONSENSUS_STRONG_VISUAL_MIN)
            or (
                siglip2_fake is not None
                and float(siglip2_fake) >= _CONSENSUS_STRONG_VISUAL_MIN
            )
        )
    )
    return both_visual_models or visual_plus_fft


def _is_isolated_wvolf_spike(
    wvolf_fake: float | None,
    siglip2_fake: float | None,
    fft_score: float | None,
) -> bool:
    """True when only Wvolf is high and neither SigLIP2 nor FFT corroborates."""
    return (
        wvolf_fake is not None
        and float(wvolf_fake) >= _ISOLATED_WVOLF_MIN
        and (siglip2_fake is None or float(siglip2_fake) < _ISOLATED_SIGLIP2_MAX)
        and (fft_score is None or float(fft_score) < _ISOLATED_FFT_MAX)
    )


def _ensemble_verdict_with_note(
    score: float,
    *,
    wvolf_fake: float | None = None,
    siglip2_fake: float | None = None,
    fft_score: float | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> tuple[str, str | None]:
    """Apply score thresholds plus the two-model consensus guardrail."""
    score = _clamp01(score)
    has_signals = any(v is not None for v in (wvolf_fake, siglip2_fake, fft_score))
    if not has_signals:
        # Backwards-compatible score-only mode for callers that do not have
        # per-model signals (e.g. full-image AI detector-only fallback).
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
        wvolf_fake,
        siglip2_fake,
        fft_score,
        is_verified_account=verified,
    ):
        return "DEEPFAKE_DETECTED", None
    if _is_isolated_wvolf_spike(wvolf_fake, siglip2_fake, fft_score):
        return (
            "AUTHENTIC",
            "Single-model Wvolf spike without SigLIP2/FFT corroboration; checkpoint withheld.",
        )
    if verified:
        note = (
            "Verified account requires both Wvolf >= 0.78 and SigLIP2 >= 0.75; "
            "checkpoint withheld."
        )
    else:
        note = (
            "High fused score without two-model consensus "
            "(Wvolf+SigLIP2 or visual+FFT); checkpoint withheld."
        )
    return "SUSPICIOUS_MANIPULATION", note


def _ensemble_verdict(
    score: float,
    *,
    wvolf_fake: float | None = None,
    siglip2_fake: float | None = None,
    fft_score: float | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> str:
    verdict, _note = _ensemble_verdict_with_note(
        score,
        wvolf_fake=wvolf_fake,
        siglip2_fake=siglip2_fake,
        fft_score=fft_score,
        page_metadata=page_metadata,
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


def _describe_region_box(box: tuple[int, int, int, int], frame_w: int, frame_h: int) -> str:
    x, y, cw, ch = box
    cx = x + cw / 2.0
    if cw >= frame_w * 0.8 and ch >= frame_h * 0.8:
        return "Full Frame"
    if cx < frame_w * 0.4:
        return "Left Panel"
    if cx > frame_w * 0.6:
        return "Right Panel"
    return "Center Panel"


def _top_k_mean(values: Sequence[float], k: int = 3) -> float | None:
    clean = sorted((float(v) for v in values if v is not None and math.isfinite(float(v))), reverse=True)
    if not clean:
        return None
    top = clean[: max(1, k)]
    return sum(top) / len(top)


def _apply_metadata_calibration(
    score: float,
    page_metadata: dict[str, Any] | None,
) -> tuple[float, list[str]]:
    """Record platform authenticity signals without lowering the forensic score."""
    if not isinstance(page_metadata, dict):
        return _clamp01(score), []
    signals: list[str] = []
    if page_metadata.get("is_verified_account"):
        platform = str(page_metadata.get("platform") or "platform")
        author = str(page_metadata.get("author_name") or "").strip()
        label = f"Verified {platform} account" + (f" ({author})" if author else "")
        signals.append(label)
    return _clamp01(float(score)), signals


def score_video_face_frame(
    wvolf_fake: float | None,
    v2_fake: float | None,
    fft_score: float | None,
) -> tuple[float | None, float]:
    """Unified video face-frame fusion shared by Path 1 and Path 2.

    visual = 0.80 * v2_fake + 0.20 * wvolf_fake (sole model if only one is
    available), then add a small FFT boost only above the 0.25 floor so an
    FFT of 0.0 never dilutes the visual score.
    """
    wvolf = None
    if wvolf_fake is not None and math.isfinite(float(wvolf_fake)):
        wvolf = _clamp01(float(wvolf_fake))
    v2 = None
    if v2_fake is not None and math.isfinite(float(v2_fake)):
        v2 = _clamp01(float(v2_fake))
    if wvolf is None and v2 is None:
        return None, 0.0
    if wvolf is not None and v2 is not None:
        visual = _clamp01(_VIDEO_V2_WEIGHT * v2 + _VIDEO_WVOLF_WEIGHT * wvolf)
    else:
        visual = _clamp01(float(v2 if v2 is not None else wvolf))
    fft = _clamp01(float(fft_score)) if fft_score is not None and math.isfinite(float(fft_score)) else 0.0
    frame_score = _clamp01(
        min(1.0, visual + _VIDEO_FFT_BOOST_WEIGHT * max(0.0, fft - _VIDEO_FFT_BOOST_FLOOR))
    )
    return frame_score, visual


def _is_high_risk_video_frame(frame_score: float | None, v2_fake: float | None) -> bool:
    """True when the fused score or primary v2 model marks the face frame high-risk."""
    if frame_score is not None and math.isfinite(float(frame_score)):
        if float(frame_score) >= _VIDEO_HIGH_FRAME_SCORE:
            return True
    return (
        v2_fake is not None
        and math.isfinite(float(v2_fake))
        and _clamp01(float(v2_fake)) >= _VIDEO_HIGH_FRAME_SCORE
    )


def _video_face_verdict(
    *,
    num_face_frames: int,
    median_score: float,
    median_v2: float | None,
    median_wvolf: float | None,
    high_ratio: float,
    page_metadata: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Consensus + minimum-face-frame verdict rules for video face crops."""
    if num_face_frames < _VIDEO_MIN_FACE_FRAMES and not (
        median_v2 is not None
        and median_wvolf is not None
        and median_v2 >= _VIDEO_INSUFFICIENT_SINGLE_FAKE_MIN
        and median_wvolf >= _VIDEO_INSUFFICIENT_SINGLE_FAKE_MIN
    ):
        return "AUTHENTIC", "insufficient_face_frames"

    verified = _is_verified_account(page_metadata)
    deepfake_median = (
        _VIDEO_VERIFIED_DEEPFAKE_MEDIAN_THRESHOLD if verified else _VIDEO_DEEPFAKE_MEDIAN_THRESHOLD
    )
    deepfake_high_ratio = (
        _VIDEO_VERIFIED_DEEPFAKE_HIGH_RATIO_THRESHOLD if verified else _VIDEO_DEEPFAKE_HIGH_RATIO_THRESHOLD
    )
    deepfake_v2 = (
        _VIDEO_VERIFIED_DEEPFAKE_MEDIAN_V2_THRESHOLD if verified else _VIDEO_DEEPFAKE_MEDIAN_V2_THRESHOLD
    )
    deepfake_wvolf = (
        _VIDEO_VERIFIED_DEEPFAKE_MEDIAN_WVOLF_THRESHOLD if verified else _VIDEO_DEEPFAKE_MEDIAN_WVOLF_THRESHOLD
    )

    wvolf_confirmed_deepfake = (
        not verified
        and num_face_frames >= _VIDEO_MIN_FACE_FRAMES
        and median_score >= _VIDEO_SUSPICIOUS_MEDIAN_THRESHOLD
        and median_wvolf is not None
        and median_wvolf >= _VIDEO_DEEPFAKE_WVOLF_STRONG_MIN
        and median_v2 is not None
        and median_v2 >= _VIDEO_DEEPFAKE_WVOLF_PATH_MEDIAN_V2_MIN
    )
    if (
        num_face_frames >= _VIDEO_MIN_FACE_FRAMES
        and median_score >= deepfake_median
        and high_ratio >= deepfake_high_ratio
        and median_v2 is not None
        and median_v2 >= deepfake_v2
        and median_wvolf is not None
        and median_wvolf >= deepfake_wvolf
    ) or wvolf_confirmed_deepfake:
        return "DEEPFAKE_DETECTED", "deepfake_consensus"
    if (
        num_face_frames >= _VIDEO_MIN_FACE_FRAMES
        and median_score >= _VIDEO_SUSPICIOUS_MEDIAN_THRESHOLD
        and median_v2 is not None
        and median_v2 >= _VIDEO_SUSPICIOUS_MEDIAN_V2_THRESHOLD
        and median_wvolf is not None
        and median_wvolf >= _VIDEO_SUSPICIOUS_MEDIAN_WVOLF_THRESHOLD
    ):
        return "SUSPICIOUS_MANIPULATION", "suspicious_consensus"
    return "AUTHENTIC", "below_thresholds"


def _log_video_deepfake_summary(
    *,
    num_face_frames: int,
    median_score: float,
    median_v2: float | None,
    median_wvolf: float | None,
    high_ratio: float,
    verdict: str,
    reason: str,
) -> None:
    logger.info(
        "Deepfake summary: frames=%d median_score=%.4f median_v2=%s median_wvolf=%s "
        "high_ratio=%.2f verdict=%s reason=%s",
        int(num_face_frames),
        float(median_score),
        f"{median_v2:.4f}" if median_v2 is not None else "None",
        f"{median_wvolf:.4f}" if median_wvolf is not None else "None",
        float(high_ratio),
        verdict,
        reason,
    )


def analyze_video_frames_base64(
    video_frames: Sequence[str],
    frame_timestamps_sec: Sequence[float] | None = None,
    capture_source: str | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze browser-captured JPEG frames in memory (zero yt-dlp/ffmpeg).

    Ensemble: Wvolf ViT on face crops + SigLIP2 (real/deepfake/ai) +
    FFT, fused per frame and aggregated by median. Verdict thresholds
    0.50/0.78; SUSPICIOUS never arms a checkpoint (build_deepfake_trigger
    only arms DEEPFAKE_DETECTED).
    """
    if not deepfake_enabled():
        return _base_analysis("SKIPPED", "UNKNOWN", (0.0, 0.0), capture_source=capture_source)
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
    for index, frame_b64 in enumerate(video_frames or []):
        decoded = _decode_base64_frame(frame_b64)
        if decoded is None:
            logger.warning("Dropping undecodable/oversize browser frame %s", index)
            continue
        try:
            arr = np.frombuffer(decoded, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            frame_bgr = None
        if frame_bgr is None:
            logger.warning("Dropping browser frame %s: cv2 could not decode", index)
            continue
        decoded_frames.append(frame_bgr)
        decoded_timestamps.append(timestamps[index] if index < len(timestamps) else 0.0)

    if not decoded_frames:
        return _base_analysis("FAILED", "UNKNOWN", (0.0, 0.0), capture_source=capture_source)

    window: tuple[float, float] = (min(decoded_timestamps), max(decoded_timestamps))
    face_entries: list[dict[str, Any]] = []
    for frame_idx, (frame_bgr, ts) in enumerate(zip(decoded_frames, decoded_timestamps, strict=False)):
        box = _detect_face_box(frame_bgr)
        if box is None:
            continue
        try:
            crop = _crop_face(frame_bgr, box)
        except Exception:
            x, y, w, h = box
            crop = frame_bgr[max(0, y) : y + h, max(0, x) : x + w]
        if crop is None or getattr(crop, "size", 0) == 0:
            continue
        face_entries.append({"crop": crop, "timestamp": float(ts), "frame_index": frame_idx})

    if not face_entries:
        if page_metadata is not None:
            # Full-frame fallback for non-face AI-generated scenes (e.g. Midjourney/Flux/Sora).
            full_resized = [cv2.resize(f, (TARGET_FACE_SIZE, TARGET_FACE_SIZE)) for f in decoded_frames]
            full_fft = [
                float(compute_fft_artifact_score(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr))
                for fr in full_resized
            ]
            try:
                siglip_full = _secondary_siglip2_probabilities(decoded_frames)
            except Exception:
                siglip_full = [None] * len(decoded_frames)
            try:
                ai_img_full = _ai_image_probabilities(decoded_frames)
            except Exception:
                ai_img_full = [None] * len(decoded_frames)
            siglip_labels = _cached_id2label(get_secondary_model(), _IMAGE_PIPELINES)
            ateeqq_labels = _cached_id2label(get_ai_image_model(), _IMAGE_PIPELINES)
            full_scores: list[float] = []
            full_visual_fakes: list[float] = []
            for frame_idx, (sig, ai_p, fft_v) in enumerate(
                zip(siglip_full, ai_img_full, full_fft, strict=False)
            ):
                ai_val = ai_p if ai_p is not None else (sig.get("ai_generated") if sig else None)
                sig_fake = _siglip2_fake_probability(sig)
                visual_fake = next(
                    (float(v) for v in (sig_fake, ai_p) if v is not None),
                    None,
                )
                if visual_fake is not None:
                    full_visual_fakes.append(visual_fake)
                logger.info(
                    "Deepfake full-frame %d/%d: wvolf_fake=n/a siglip2_fake=%s ateeqq_ai=%s fft=%s "
                    "id2label={siglip2:%s, ateeqq:%s}",
                    frame_idx + 1,
                    len(decoded_frames),
                    _fmt_prob(sig_fake),
                    _fmt_prob(ai_p),
                    _fmt_prob(fft_v),
                    siglip_labels,
                    ateeqq_labels,
                )
                if ai_val is not None:
                    full_scores.append(_clamp01(0.80 * float(ai_val) + 0.20 * fft_v))
            if full_scores:
                agg = _top_k_mean(full_scores, 3) if len(full_scores) >= 5 else (_median_or_none(full_scores) or 0.0)
                final_score, meta_signals = _apply_metadata_calibration(agg or 0.0, page_metadata)
                median_full_visual = _median_or_none(full_visual_fakes)
                median_full_fft = _median_or_none(full_fft)
                if median_full_fft is None or median_full_fft < _CONSENSUS_FFT_MIN:
                    # Still-image classifiers saturate on compressed video frames;
                    # without spectral corroboration this path must not escalate.
                    verdict = "AUTHENTIC"
                    verdict_note = (
                        "Full-frame image classifiers lacked FFT corroboration; checkpoint withheld."
                    )
                else:
                    verdict, verdict_note = _ensemble_verdict_with_note(
                        final_score,
                        wvolf_fake=None,
                        siglip2_fake=median_full_visual,
                        fft_score=median_full_fft,
                        page_metadata=page_metadata,
                    )
                res = _base_analysis(
                    "COMPLETED", verdict, window,
                    score=final_score, fft=median_full_fft,
                    frames=len(decoded_frames),
                    windows_analyzed=[[round(window[0], 3), round(window[1], 3)]],
                    trigger_sec=_median_or_none(decoded_timestamps),
                    ai_generated=agg,
                    models_used=["SigLIP2/Ateeqq-FullFrame", "FFT"],
                    capture_source=capture_source,
                    face_detected=False,
                )
                if verdict_note:
                    res["confidence_note"] = verdict_note
                    res["reason"] = f"{res['reason']} [{verdict_note}]"
                if meta_signals:
                    res["metadata_signals"] = meta_signals
                    res["reason"] = f"{res['reason']} [{', '.join(meta_signals)}]"
                return res
        return _base_analysis(
            "COMPLETED", "NO_FACE_DETECTED", window,
            score=0.0, frames=len(decoded_frames),
            capture_source=capture_source, face_detected=False,
        )

    crops = [entry["crop"] for entry in face_entries]
    resized = [cv2.resize(crop, (TARGET_FACE_SIZE, TARGET_FACE_SIZE)) for crop in crops]
    fft_scores: list[float] = []
    for crop_resized in resized:
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY) if crop_resized.ndim == 3 else crop_resized
        fft_scores.append(float(compute_fft_artifact_score(gray)))
    try:
        wvolf_probs = _vit_fake_probabilities(resized)
    except Exception as exc:
        logger.warning("Wvolf scoring failed for browser frames: %s", exc)
        wvolf_probs = [None] * len(resized)

    try:
        v2_probs = _v2_face_fake_probabilities(resized)
    except Exception as exc:
        logger.warning("Deep-Fake-Detector-v2-Model scoring failed for browser frames: %s", exc)
        v2_probs = [None] * len(resized)

    fused_scores: list[float] = []
    face_timestamps: list[float] = []
    wvolf_values: list[float] = []
    v2_values: list[float] = []
    high_risk_frames = 0
    for entry, wvolf, v2_p, fft in zip(face_entries, wvolf_probs, v2_probs, fft_scores, strict=False):
        frame_score, _visual = score_video_face_frame(wvolf, v2_p, fft)
        if frame_score is None:
            continue
        if _is_high_risk_video_frame(frame_score, v2_p):
            high_risk_frames += 1
        logger.info(
            "Deepfake browser frame ts=%.3f: wvolf_fake=%s v2_fake=%s fft=%s frame_score=%.4f",
            float(entry["timestamp"]),
            _fmt_prob(wvolf),
            _fmt_prob(v2_p),
            _fmt_prob(fft),
            frame_score,
        )
        fused_scores.append(frame_score)
        face_timestamps.append(float(entry["timestamp"]))
        if wvolf is not None:
            wvolf_values.append(float(wvolf))
        if v2_p is not None:
            v2_values.append(float(v2_p))
    if not fused_scores:
        return _base_analysis(
            "FAILED", "UNKNOWN", window, frames=len(face_entries),
            capture_source=capture_source, face_detected=True,
        )
    median_score = _median_or_none(fused_scores) or 0.0
    high_ratio = high_risk_frames / len(fused_scores)
    median_v2 = _median_or_none(v2_values)
    median_wvolf = _median_or_none(wvolf_values)
    final_score, meta_signals = _apply_metadata_calibration(median_score, page_metadata)
    verdict, verdict_reason = _video_face_verdict(
        num_face_frames=len(fused_scores),
        median_score=final_score,
        median_v2=median_v2,
        median_wvolf=median_wvolf,
        high_ratio=high_ratio,
        page_metadata=page_metadata,
    )
    _log_video_deepfake_summary(
        num_face_frames=len(fused_scores),
        median_score=final_score,
        median_v2=median_v2,
        median_wvolf=median_wvolf,
        high_ratio=high_ratio,
        verdict=verdict,
        reason=verdict_reason,
    )
    median_fft = _median_or_none(fft_scores)
    trigger_sec = _median_or_none(face_timestamps)
    models_used: list[str] = []
    if wvolf_values:
        models_used.append(get_vit_models()[0])
    if v2_values:
        models_used.append(DEFAULT_VIT_FALLBACK_MODEL)
    if fft_scores:
        models_used.append("FFT")
    res = _base_analysis(
        "COMPLETED", verdict, window,
        score=final_score, visual=median_wvolf, fft=median_fft,
        frames=len(fused_scores),
        windows_analyzed=[[round(window[0], 3), round(window[1], 3)]],
        trigger_sec=trigger_sec,
        ai_generated=median_v2, face_swap=median_wvolf,
        models_used=models_used, capture_source=capture_source,
        face_detected=True,
    )
    res["high_ratio"] = round(high_ratio, 4)
    if verdict_reason == "insufficient_face_frames":
        res["reason"] = f"{res['reason']} [{verdict_reason}]"
    if meta_signals:
        res["metadata_signals"] = meta_signals
        res["reason"] = f"{res['reason']} [{', '.join(meta_signals)}]"
    return res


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
    box = _detect_face_box(arr)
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
    face_swap: float | None = None
    visual_prob: float | None = None
    fft_score: float | None = None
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
        if visual_prob is not None:
            face_swap = _clamp01(0.85 * float(visual_prob) + 0.15 * float(fft_score))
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
            "fft_artifact_score": round(float(fft_score), 4) if fft_score is not None else None,
            "face_detected": face_detected, "models_used": models_used,
        }
    score = max(float(v) for v in present)
    verdict = _ensemble_verdict(
        score,
        wvolf_fake=float(visual_prob) if visual_prob is not None else None,
        siglip2_fake=float(ai_generated) if ai_generated is not None else None,
        fft_score=float(fft_score) if fft_score is not None else None,
    )
    return {
        "deepfake_score": round(_clamp01(score), 4),
        "verdict": verdict,
        "ai_generated_score": round(float(ai_generated), 4) if ai_generated is not None else None,
        "face_swap_score": round(float(face_swap), 4) if face_swap is not None else None,
        "visual_vit_prob": round(float(visual_prob), 4) if visual_prob is not None else None,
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
        if model_id in _AUDIO_FAILED_MODELS:
            return None, None, model_id
        classifier = _AUDIO_PIPELINES.get(model_id)
        if classifier is None:
            try:
                classifier = hf_pipeline("audio-classification", model=model_id, device=-1)
                _AUDIO_PIPELINES[model_id] = classifier
            except Exception as exc:
                logger.warning("Could not load audio model %s: %s", model_id, exc)
                _AUDIO_FAILED_MODELS.add(model_id)
                return None, None, model_id
        try:
            raw = classifier({"raw": samples, "sampling_rate": _AUDIO_SAMPLE_RATE})
        except Exception as exc:
            logger.warning("Audio model %s inference failed: %s", model_id, exc)
            _AUDIO_FAILED_MODELS.add(model_id)
            return None, None, model_id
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
    return {
        "status": "COMPLETED", "verdict": verdict,
        "fake_probability": round(fake_value, 4), "real_probability": round(real_value, 4),
        "model_used": model_used, "duration_sec": duration_sec,
    }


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
        logger.debug("FaceLandmarker model download failed: %s", exc)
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


def _direct_format_urls(info: Any) -> tuple[str | None, str | None, str | None]:
    """Pick (combined, video_only, audio_only) direct URLs at <=480p."""
    combined: tuple[str, int] | None = None
    video_only: tuple[str, int] | None = None
    audio_only: str | None = None
    formats = info.get("formats") if isinstance(info, dict) else None
    for fmt in formats or []:
        if not isinstance(fmt, dict):
            continue
        fmt_url = str(fmt.get("url") or "")
        if not fmt_url:
            continue
        vcodec = str(fmt.get("vcodec") or "none")
        acodec = str(fmt.get("acodec") or "none")
        try:
            height = int(fmt.get("height") or 0)
        except (TypeError, ValueError):
            height = 0
        if vcodec != "none" and acodec != "none" and height <= 480:
            if combined is None or height > combined[1]:
                combined = (fmt_url, height)
        elif vcodec != "none" and acodec == "none" and height <= 480:
            if video_only is None or height > video_only[1]:
                video_only = (fmt_url, height)
        elif acodec != "none" and vcodec == "none" and audio_only is None:
            audio_only = fmt_url
    return (
        combined[0] if combined else None,
        video_only[0] if video_only else None,
        audio_only,
    )


def _build_ffmpeg_direct_commands(info: Any, window: Sequence[float], out_path: Path) -> list[list[str]]:
    """FFmpeg argv builder for direct-URL clip extraction (pure, testable)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    start, end = float(window[0]), float(window[1])
    duration = max(0.5, end - start)
    combined, video_url, audio_url = _direct_format_urls(info)
    base = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    video_filter = ["-vf", "scale=640:-2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    audio_codec = ["-c:a", "aac", "-b:a", "64k"]
    tail = ["-movflags", "+faststart", str(out_path)]
    commands: list[list[str]] = []
    if combined:
        commands.append(
            base + ["-ss", f"{start:.3f}", "-i", combined, "-t", f"{duration:.3f}", *video_filter, *audio_codec, *tail]
        )
    if video_url and audio_url:
        commands.append(
            base
            + ["-ss", f"{start:.3f}", "-i", video_url, "-ss", f"{start:.3f}", "-i", audio_url, "-t", f"{duration:.3f}"]
            + ["-map", "0:v:0", "-map", "1:a:0", *video_filter, *audio_codec, *tail]
        )
    elif video_url:
        commands.append(
            base + ["-ss", f"{start:.3f}", "-i", video_url, "-t", f"{duration:.3f}", *video_filter, *tail]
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
    cookies_path = os.getenv("YTDLP_COOKIES_FILE", "").strip()
    if cookies_path:
        cookie_file = Path(cookies_path).expanduser()
        if cookie_file.is_file():
            options["cookiefile"] = str(cookie_file)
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
    for command in _build_ffmpeg_direct_commands(info, window, out_path):
        try:
            completed = subprocess.run(command, capture_output=True, timeout=45, check=False)
        except Exception as exc:
            logger.debug("Direct ffmpeg clip failed: %s", exc)
            continue
        if completed.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 10_000:
            return out_path
        logger.debug("Direct ffmpeg clip rc=%s; trying next command shape.", completed.returncode)
    return None


def _download_clip(
    url: str,
    window: Sequence[float],
    tmp_dir: str,
    resolved_info: dict[str, Any] | None = None,
) -> tuple[Path, float]:
    """Download only the sampled window. Returns (path, clip_offset_sec).

    ``clip_offset_sec`` is 0.0 when ffmpeg extracted an exact clip, or the
    window start when the ranged download itself is used as-is.
    """
    direct = _download_clip_direct(url, window, tmp_dir, resolved_info)
    if direct is not None:
        return direct, 0.0

    from yt_dlp import YoutubeDL

    start, end = float(window[0]), float(window[1])
    target_height = get_target_height()
    options: dict[str, Any] = {
        "format": f"bv*[height<={target_height}]+ba/best[height<={target_height}]/worst",
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(tmp_dir, "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 2,
        "socket_timeout": 30,
        "restrictfilenames": True,
        "overwrites": True,
        "download_ranges": lambda _info, _ydl: [{"start_time": start, "end_time": end}],
        "force_keyframes_at_cuts": True,
    }
    cookies_path = os.getenv("YTDLP_COOKIES_FILE", "").strip()
    if cookies_path:
        cookie_file = Path(cookies_path).expanduser()
        if not cookie_file.is_file():
            raise RuntimeError("YTDLP_COOKIES_FILE does not exist; check backend/.env.")
        options["cookiefile"] = str(cookie_file)

    try:
        with YoutubeDL(options) as ydl:
            ydl.extract_info(url, download=True)
    except Exception as exc:
        logger.info("Ranged clip download failed (%s); falling back to full <=%dp download.", exc, target_height)
        fallback_options = {
            k: v for k, v in options.items() if k not in {"download_ranges", "force_keyframes_at_cuts"}
        }
        with YoutubeDL(fallback_options) as ydl:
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


def _analyze_windows(
    url: str,
    windows: Sequence[Sequence[float]],
    resolved_info: dict[str, Any] | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run face/Wvolf/SigLIP2/FFT/lip-sync forensics over sampled windows."""
    windows = [list(window) for window in windows] or [choose_sampling_window()]
    fallback_window = windows[0]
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
            all_crops: list[Any] = []
            all_fft: list[float] = []
            window_records: list[dict[str, Any]] = []
            successful_windows = 0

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
                crops: list[Any] = []
                mar_values: list[float] = []
                mar_times: list[float] = []
                try:
                    for rel_time, frame in frames:
                        landmarks = tracker.landmarks(frame, rel_time) if tracker.available else None
                        crop = None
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
                                except Exception:
                                    crop = None
                        if crop is None:
                            box = _detect_face_box(frame)
                            if box is None:
                                continue
                            try:
                                crop = _crop_face(frame, box)
                            except Exception:
                                continue
                        if crop is not None and getattr(crop, "size", 0):
                            crops.append(crop)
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
                lip_sync_enabled = os.getenv("DEEPFAKE_LIP_SYNC_ENABLED", "false").strip().lower() in {
                    "1", "true", "yes", "on",
                }
                if lip_sync_enabled and len(mar_values) >= MIN_LIP_SYNC_SAMPLES:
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
            if successful_windows == 0:
                return _base_analysis("FAILED", "UNKNOWN", fallback_window, windows_analyzed=windows_analyzed)
            if not all_crops:
                return _base_analysis(
                    "COMPLETED", "NO_FACE_DETECTED", fallback_window,
                    windows_analyzed=windows_analyzed,
                )

            visual_probs = _vit_fake_probabilities(all_crops)
            if len(visual_probs) < len(all_crops):
                visual_probs = list(visual_probs) + [None] * (len(all_crops) - len(visual_probs))
            visual_probs = list(visual_probs)[: len(all_crops)]
            try:
                v2_probs = _v2_face_fake_probabilities(all_crops)
            except Exception as exc:
                logger.warning("Deep-Fake-Detector-v2-Model scoring failed for video windows: %s", exc)
                v2_probs = [None] * len(all_crops)
            if len(v2_probs) < len(all_crops):
                v2_probs = list(v2_probs) + [None] * (len(all_crops) - len(v2_probs))
            v2_probs = list(v2_probs)[: len(all_crops)]

            wvolf_labels = _cached_id2label(get_vit_models()[0], _VIT_PIPELINES)
            v2_labels = _cached_id2label(DEFAULT_VIT_FALLBACK_MODEL, _IMAGE_PIPELINES)
            fused_by_crop: list[float | None] = []
            wvolf_values: list[float] = []
            v2_values: list[float] = []
            high_risk_frames = 0
            for frame_idx, (wvolf, v2_p, fft_v) in enumerate(
                zip(visual_probs, v2_probs, all_fft, strict=False)
            ):
                frame_score, _visual = score_video_face_frame(wvolf, v2_p, fft_v)
                fused_by_crop.append(frame_score)
                if frame_score is not None and _is_high_risk_video_frame(frame_score, v2_p):
                    high_risk_frames += 1
                logger.info(
                    "Deepfake frame %d/%d: wvolf_fake=%s v2_fake=%s fft=%s frame_score=%s "
                    "id2label={wvolf:%s, v2:%s}",
                    frame_idx + 1,
                    len(all_crops),
                    _fmt_prob(wvolf),
                    _fmt_prob(v2_p),
                    _fmt_prob(fft_v),
                    _fmt_prob(frame_score),
                    wvolf_labels,
                    v2_labels,
                )
                if frame_score is not None:
                    if wvolf is not None and math.isfinite(float(wvolf)):
                        wvolf_values.append(float(wvolf))
                    if v2_p is not None and math.isfinite(float(v2_p)):
                        v2_values.append(float(v2_p))

            fused_values = [
                float(v) for v in fused_by_crop
                if v is not None and math.isfinite(float(v))
            ]
            if not fused_values:
                return _base_analysis(
                    "COMPLETED", "UNKNOWN", fallback_window,
                    windows_analyzed=windows_analyzed,
                    frames=len(all_crops),
                )
            visual_median = _median_or_none(wvolf_values)
            v2_median = _median_or_none(v2_values)
            fft_median = _median_or_none(all_fft)
            raw_score = _median_or_none(fused_values) or 0.0
            high_ratio = high_risk_frames / len(fused_values)

            # Pick the highest-risk window for the overlay trigger timestamp.
            best_window = fallback_window
            best_window_score = -1.0
            for record in window_records:
                start_idx, end_idx = record["slice"]
                slice_values = [
                    float(v) for v in fused_by_crop[start_idx:end_idx]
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

            final_score, meta_signals = _apply_metadata_calibration(raw_score, page_metadata)
            verdict, verdict_reason = _video_face_verdict(
                num_face_frames=len(fused_values),
                median_score=final_score,
                median_v2=v2_median,
                median_wvolf=visual_median,
                high_ratio=high_ratio,
                page_metadata=page_metadata,
            )
            _log_video_deepfake_summary(
                num_face_frames=len(fused_values),
                median_score=final_score,
                median_v2=v2_median,
                median_wvolf=visual_median,
                high_ratio=high_ratio,
                verdict=verdict,
                reason=verdict_reason,
            )
            models_used: list[str] = []
            if any(v is not None for v in visual_probs):
                models_used.append(get_vit_models()[0])
            if any(v is not None for v in v2_probs):
                models_used.append(DEFAULT_VIT_FALLBACK_MODEL)
            if all_fft:
                models_used.append("FFT")
            res = _base_analysis(
                "COMPLETED",
                verdict,
                best_window,
                score=final_score,
                visual=visual_median,
                fft=fft_median,
                corr=corr,
                lip_status=lip_status,
                lag_ms=lag_ms,
                frames=len(fused_values),
                windows_analyzed=windows_analyzed,
                trigger_sec=float(best_window[1]),
                ai_generated=v2_median,
                face_swap=visual_median,
                models_used=models_used,
                face_detected=True,
            )
            res["high_ratio"] = round(high_ratio, 4)
            if verdict_reason == "insufficient_face_frames":
                res["reason"] = f"{res['reason']} [{verdict_reason}]"
            if meta_signals:
                res["metadata_signals"] = meta_signals
                res["reason"] = f"{res['reason']} [{', '.join(meta_signals)}]"
            return res
    except Exception as exc:
        logger.warning("Deepfake forensics failed for %s windows %s: %s", url, windows, exc)
        return _base_analysis("FAILED", "UNKNOWN", fallback_window)


def analyze_video(
    url: str,
    triggers: Sequence[dict[str, Any]] | None = None,
    window_sec: float | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run claim-guided multimodal forensics (single 4s window).

    Never raises for expected failures (missing deps, no face, download
    errors): those degrade to FAILED/UNKNOWN signals.
    """
    window = choose_sampling_window(triggers, window_sec)
    return _analyze_windows(url, [window], page_metadata=page_metadata)


def analyze_video_full(
    url: str,
    window_sec: float | None = None,
    page_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Standalone deepfake pipeline: sample several windows across the whole video.

    Unlike the claim-guided helper, this does not need a fact-check timeline;
    it probes the video duration and samples up to ``DEEPFAKE_SCAN_WINDOWS``
    evenly spread windows so manipulation anywhere in the video is covered.
    """
    info = _resolve_video_info(url)
    duration = _duration_from_info(info)
    windows = choose_full_scan_windows(duration, window_sec)
    logger.info(
        "Deepfake full scan for %s: duration=%s windows=%s",
        url, duration, windows,
    )
    return _analyze_windows(url, windows, resolved_info=info, page_metadata=page_metadata)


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
        if result["verdict"] == "UNKNOWN":
            return _base_analysis(
                "FAILED", "UNKNOWN", (0.0, 0.0),
                visual=result["visual_vit_prob"], fft=result["fft_artifact_score"],
                ai_generated=result["ai_generated_score"], face_swap=result["face_swap_score"],
                models_used=result["models_used"], face_detected=result["face_detected"],
            )
        return _base_analysis(
            "COMPLETED", result["verdict"], (0.0, 0.0),
            score=float(result["deepfake_score"]),
            visual=result["visual_vit_prob"], fft=result["fft_artifact_score"],
            frames=1, ai_generated=result["ai_generated_score"],
            face_swap=result["face_swap_score"], models_used=result["models_used"],
            face_detected=result["face_detected"],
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
        }
    for module in ("torch", "transformers", "mediapipe"):
        if not _module_available(module):
            missing.append(module)
    return {
        "status": "ACTIVE_LOCAL" if not missing else "DEGRADED_MISSING_DEPS",
        "enabled": True,
        "hf_token_configured": False,
        "missing_modules": missing,
    }
