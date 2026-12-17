#!/usr/bin/env bash
# DoomFilter - one-command Docker start (macOS / Linux).
# Equivalent to running `docker compose up --build -d` from the repo root.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v docker >/dev/null 2>&1; then
    echo "Docker was not found. Install Docker (https://www.docker.com/products/docker-desktop/ or your distro's docker engine + compose plugin), then re-run ./run.sh" >&2
    exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
    echo "Docker Compose v2 was not found. Install/update Docker, then re-run ./run.sh" >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Docker engine is not running. Start Docker, wait until it is ready, then re-run ./run.sh" >&2
    exit 1
fi

if [ ! -f backend/.env ]; then
    cp backend/.env.example backend/.env
    echo "Created backend/.env from backend/.env.example - add your LLM_API_KEY / LLM_BASE_URL / LLM_MODEL there to enable fact-checking. (Deepfake detection works without one.)"
fi

echo "Building the backend image (first run downloads several GB of dependencies + models and can take a while; later runs reuse the cache)..."
docker compose up --build -d

echo "Waiting for http://127.0.0.1:8000/health ..."
healthy=""
for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        healthy=1
        break
    fi
    sleep 3
done
if [ -z "$healthy" ]; then
    echo "Backend did not become healthy. Check the logs: docker compose logs -f backend" >&2
    exit 1
fi

echo
echo "DoomFilter backend is up: http://127.0.0.1:8000  (interactive docs at /docs)"
echo "Next: load the browser extension - chrome://extensions -> Developer mode -> Load unpacked -> select the extension folder in this repo."
echo "Stop the backend with: docker compose down"
