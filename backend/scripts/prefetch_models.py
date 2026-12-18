#!/usr/bin/env python3
"""Bake every local runtime model into the Docker image.

Run at image build time. It downloads the exact pinned weights used by the
reference laptop setup and writes them to deterministic paths under
``DOOMFILTER_MODEL_ROOT`` (default ``/opt/doomfilter/models``), so the
container runs fully offline with identical models.
"""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import deepfake_service as ds  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

MODEL_ROOT = Path(os.getenv("DOOMFILTER_MODEL_ROOT", "/opt/doomfilter/models"))
FFPP_TARGET = Path(
    os.getenv("DEEPFAKE_FFPP_MODEL_PATH", str(MODEL_ROOT / "ffpp" / ds.FFPP_MODEL_FILE))
).expanduser()
LANDMARKER_TARGET = Path(
    os.getenv(
        "DEEPFAKE_FACELANDMARKER_MODEL_PATH",
        str(MODEL_ROOT / "face_landmarker" / "face_landmarker.task"),
    )
).expanduser()
RAIW_TARGET = Path(
    os.getenv(
        "RAIW_SOURCE_CLASSIFY_WEIGHTS",
        str(MODEL_ROOT / "raiw" / "multi-provider-source-v12.npz"),
    )
).expanduser()

DEEPFAKE_HF_MODELS = (
    ds.DEFAULT_VIT_MODEL,
    ds.DEFAULT_VIT_FALLBACK_MODEL,
    ds.DEFAULT_SECONDARY_MODEL,
    ds.DEFAULT_AI_IMAGE_MODEL,
    ds.DEFAULT_AUDIO_MODEL,
    ds.GEND_MODEL_ID,
)
# GenD's CLIPEncoder initializes its vision tower + processor from the
# upstream CLIP repo before loading GenD weights, so bake that snapshot
# too. (Upstream loads it unpinned; weights are then overwritten by the
# pinned GenD checkpoint.)
GEND_CLIP_BACKBONE = "openai/clip-vit-large-patch14"
WHISPER_REPO = "Systran/faster-whisper-base"
WHISPER_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"


def _copy_atomic(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)


def prefetch_ffpp() -> None:
    print(f"[prefetch] FF++ face-swap model: {ds.FFPP_MODEL_ID}@{ds.model_revision(ds.FFPP_MODEL_ID)}")
    cached = Path(
        hf_hub_download(
            ds.FFPP_MODEL_ID,
            ds.FFPP_MODEL_FILE,
            revision=ds.model_revision(ds.FFPP_MODEL_ID),
        )
    )
    _copy_atomic(cached, FFPP_TARGET)
    print(f"[prefetch]   -> {FFPP_TARGET} ({FFPP_TARGET.stat().st_size} bytes)")


# Only runtime inference files. Training checkpoints / optimizer states in
# some model repos are >1 GB each and are never loaded by transformers.
_MODEL_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.safetensors",
    "*.model",
    "*.py",
    "pytorch_model.bin",
]
_MODEL_IGNORE_PATTERNS = [
    "checkpoint-*",
    "checkpoint-*/*",
    "optimizer*",
    "*.pt",
    "*.pth",
    "*.ipynb",
]


def prefetch_transformers_models() -> None:
    for model_id in DEEPFAKE_HF_MODELS:
        revision = ds.model_revision(model_id)
        print(f"[prefetch] transformers model: {model_id}@{revision}")
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=_MODEL_ALLOW_PATTERNS,
            ignore_patterns=_MODEL_IGNORE_PATTERNS,
        )
        print(f"[prefetch]   -> cached in {os.getenv('HF_HOME', '~/.cache/huggingface')}")


def prefetch_raiw() -> None:
    from raiw_source_classify.source_classify import MODEL_FILE, resolve_weights_path

    print(f"[prefetch] raiw-source-classify weights: {MODEL_FILE}")
    previous = os.environ.pop("RAIW_SOURCE_CLASSIFY_WEIGHTS", None)
    try:
        cached = resolve_weights_path()
    finally:
        if previous is not None:
            os.environ["RAIW_SOURCE_CLASSIFY_WEIGHTS"] = previous
    _copy_atomic(Path(cached), RAIW_TARGET)
    print(f"[prefetch]   -> {RAIW_TARGET} ({RAIW_TARGET.stat().st_size} bytes)")


def prefetch_landmarker() -> None:
    print("[prefetch] MediaPipe FaceLandmarker model")
    LANDMARKER_TARGET.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        ds._FACELANDMARKER_URL, headers={"User-Agent": ds._YOUTUBE_USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=120.0) as response:
        data = response.read()
    if len(data) <= 100_000:
        raise RuntimeError("FaceLandmarker download returned an unexpectedly small file.")
    tmp = LANDMARKER_TARGET.with_name(f".{LANDMARKER_TARGET.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, LANDMARKER_TARGET)
    print(f"[prefetch]   -> {LANDMARKER_TARGET} ({len(data)} bytes)")


def prefetch_whisper() -> None:
    print(f"[prefetch] faster-whisper audio model: {WHISPER_REPO}@{WHISPER_REVISION}")
    snapshot_download(
        repo_id=WHISPER_REPO,
        revision=WHISPER_REVISION,
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.*",
        ],
    )
    print(f"[prefetch]   -> cached in {os.getenv('HF_HOME', '~/.cache/huggingface')}")


def _with_retry(label: str, fn) -> None:
    """Retry a download step: model downloads are several GB over plain HTTPS
    and a single stall should not fail the whole image build."""
    import time

    for attempt in range(1, 4):
        try:
            fn()
            return
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"[prefetch] {label} failed ({exc}); retrying ({attempt}/3)...")
            time.sleep(10 * attempt)


def prefetch_gend_clip_backbone() -> None:
    print(f"[prefetch] GenD CLIP backbone: {GEND_CLIP_BACKBONE}")
    snapshot_download(
        repo_id=GEND_CLIP_BACKBONE,
        allow_patterns=_MODEL_ALLOW_PATTERNS,
        ignore_patterns=_MODEL_IGNORE_PATTERNS,
    )
    print(f"[prefetch]   -> cached in {os.getenv('HF_HOME', '~/.cache/huggingface')}")


def main() -> None:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    _with_retry("FF++ model", prefetch_ffpp)
    _with_retry("transformers models", prefetch_transformers_models)
    _with_retry("GenD CLIP backbone", prefetch_gend_clip_backbone)
    _with_retry("raiw weights", prefetch_raiw)
    _with_retry("FaceLandmarker model", prefetch_landmarker)
    _with_retry("faster-whisper model", prefetch_whisper)
    for path in (FFPP_TARGET, LANDMARKER_TARGET, RAIW_TARGET):
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Model prefetch failed: missing {path}")
    print("[prefetch] All required models are baked into the image.")


if __name__ == "__main__":
    main()
