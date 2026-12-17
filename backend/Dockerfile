FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/doomfilter/models/huggingface \
    XDG_CACHE_HOME=/opt/doomfilter/models/cache \
    DOOMFILTER_MODEL_ROOT=/opt/doomfilter/models \
    DEEPFAKE_FFPP_MODEL_PATH=/opt/doomfilter/models/ffpp/efficientnet_b0_ffpp_c23.pth \
    DEEPFAKE_FACELANDMARKER_MODEL_PATH=/opt/doomfilter/models/face_landmarker/face_landmarker.task \
    RAIW_SOURCE_CLASSIFY_WEIGHTS=/opt/doomfilter/models/raiw/multi-provider-source-v12.npz

WORKDIR /app

# ffmpeg (clip/audio extraction), Node.js for yt-dlp YouTube JS challenges,
# OpenCV/MediaPipe/ONNX runtime libs, and curl for HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        nodejs \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt ./
# CPU-only torch + torchvision so pip does not pull the multi-GB CUDA wheel
# set from PyPI; the ML requirements satisfy against these versions.
# Generous pip timeout/retries: the torch wheel (~200 MB+) regularly stalls
# on slower connections, and a failed first build should be retryable.
RUN PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2,<3" "torchvision>=0.17,<1" \
    && PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 pip install -r requirements-ml.txt

COPY . .

# Download and bake the exact local models (FF++, raiw, MediaPipe landmarker,
# pinned transformers models, and faster-whisper base) into the image.
RUN python scripts/prefetch_models.py

# Fail the build early if any runtime import is broken inside the image.
RUN python -c "import deepfake_service, transcript_service, main; print('[build] import smoke ok')"

# Models are in the image: never phone home for weights at runtime.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
