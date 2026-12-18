#!/usr/bin/env bash
# DoomCheck backend for PHONE testing: binds 0.0.0.0:8000 so the mobile
# app can reach it over Wi-Fi LAN (USB testing via `adb reverse` also
# works and needs no LAN exposure).
#
# Safety: with no DOOMFILTER_API_KEY configured, anyone on your Wi-Fi
# can call the API. Set DOOMFILTER_API_KEY in backend/.env (or export
# it) before running on an untrusted network; the app's Settings screen
# has a matching API Key field.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
export PATH="/opt/homebrew/bin:$PATH"

LOG_FILE="${DOOMFILTER_BACKEND_LOG:-/tmp/doomfilter-backend.log}"
echo "[run_backend_mobile] logging to $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

if [ -x "$BACKEND_DIR/.venv/bin/python" ]; then
  PY="$BACKEND_DIR/.venv/bin/python"
elif [ -x "$ROOT_DIR/../../../Downloads/DoomCheck/backend/.venv/bin/python" ]; then
  # Orca worktree layout: reuse the main clone's venv read-only.
  PY="$ROOT_DIR/../../../Downloads/DoomCheck/backend/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

if command -v lsof >/dev/null 2>&1; then
  EXISTING="$(lsof -tiTCP:8000 -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "$EXISTING" ]; then
    echo "[run_backend_mobile] stopping existing listener PID(s): $EXISTING"
    # shellcheck disable=SC2086
    kill $EXISTING 2>/dev/null || true
    sleep 2
  fi
fi

API_KEY_SET=0
if [ -n "${DOOMFILTER_API_KEY:-}" ]; then
  API_KEY_SET=1
elif [ -f "$BACKEND_DIR/.env" ] && grep -qE '^DOOMFILTER_API_KEY=.+' "$BACKEND_DIR/.env"; then
  API_KEY_SET=1
fi
if [ "$API_KEY_SET" -ne 1 ]; then
  echo "[run_backend_mobile] WARNING: no DOOMFILTER_API_KEY configured."
  echo "[run_backend_mobile] Anyone on your LAN can call this backend. Set DOOMFILTER_API_KEY in backend/.env for Wi-Fi testing, or prefer USB:"
  echo "  adb reverse tcp:8000 tcp:8000   # then use http://127.0.0.1:8000 in the app"
fi

LAN_IP="$(ipconfig getifaddr en1 2>/dev/null || ipconfig getifaddr en0 2>/dev/null || echo '<mac-lan-ip>')"
echo "[run_backend_mobile] phone on same Wi-Fi: backend URL = http://$LAN_IP:8000"
echo "[run_backend_mobile] USB alternative:       adb reverse tcp:8000 tcp:8000  # then http://127.0.0.1:8000"

cd "$BACKEND_DIR"
echo "[run_backend_mobile] python=$PY (binding 0.0.0.0:8000)"
exec "$PY" -m uvicorn main:app --host 0.0.0.0 --port 8000 --app-dir "$BACKEND_DIR"
