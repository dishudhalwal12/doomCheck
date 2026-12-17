#!/usr/bin/env bash
# Canonical DoomFilter backend launcher.
#
# - Uses backend/.venv (project-local) instead of any ad-hoc /tmp venv.
# - Puts Homebrew on PATH so yt-dlp finds Deno/Node for YouTube JS
#   challenges (required in 2026; missing runtime -> HTTP 403s).
# - Stops any existing listener on 127.0.0.1:8000 first (single-PID
#   guarantee: no overlapping uvicorn processes serving stale code),
#   then starts uvicorn and waits until GET /health answers.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"

export PATH="/opt/homebrew/bin:$PATH"

# Tee all server output to the canonical backend log so deepfake/analyze
# requests are auditable after the fact (override: DOOMFILTER_BACKEND_LOG).
LOG_FILE="${DOOMFILTER_BACKEND_LOG:-/tmp/doomfilter-backend.log}"
echo "[run_backend] logging to $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

if [ -x "$BACKEND_DIR/.venv/bin/python" ]; then
  PY="$BACKEND_DIR/.venv/bin/python"
else
  echo "[run_backend] WARN: backend/.venv not found, falling back to python3" >&2
  PY="$(command -v python3)"
fi

if command -v lsof >/dev/null 2>&1; then
  EXISTING="$(lsof -tiTCP:8000 -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "$EXISTING" ]; then
    echo "[run_backend] stopping existing listener PID(s): $EXISTING"
    # shellcheck disable=SC2086
    kill $EXISTING 2>/dev/null || true
    sleep 2
  fi
fi

cd "$BACKEND_DIR"
echo "[run_backend] python=$PY"
echo "[run_backend] deno=$(command -v deno || echo MISSING) node=$(command -v node || echo MISSING)"
"$PY" -m pip show yt-dlp >/dev/null 2>&1 && "$PY" -c "import yt_dlp; print('[run_backend] yt-dlp', yt_dlp.version.__version__)" || true

"$PY" -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir "$BACKEND_DIR" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 30); do
  if curl -fsS -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[run_backend] healthy at http://127.0.0.1:8000 (pid $SERVER_PID)"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[run_backend] ERROR: server exited before becoming healthy" >&2
    exit 1
  fi
  sleep 1
done

wait "$SERVER_PID"
