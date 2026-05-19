#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"
STARTER="$REPO/tools/lab_web_server.py"
PORT="${1:-8000}"

if [ -n "${SAM3_PYTHON:-}" ]; then
  PYTHON="$SAM3_PYTHON"
elif [ -x "$REPO/.venv/bin/python" ]; then
  PYTHON="$REPO/.venv/bin/python"
else
  PYTHON="python3"
fi

export SAM3_OUTPUT_ROOT="${SAM3_OUTPUT_ROOT:-$REPO/output}"
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

command -v cloudflared >/dev/null 2>&1 || {
  echo "ERROR: cloudflared not found in PATH."
  exit 1
}

if [ -z "${SAM3_WEB_PASSWORD:-}" ]; then
  read -r -s -p "Set web login password before exposing through Cloudflare: " SAM3_WEB_PASSWORD
  echo ""
  if [ -z "$SAM3_WEB_PASSWORD" ]; then
    echo "ERROR: SAM3_WEB_PASSWORD cannot be empty."
    exit 1
  fi
  export SAM3_WEB_PASSWORD
fi

cleanup() {
  if [ -n "${WEB_PID:-}" ]; then
    kill "$WEB_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "============================================================"
echo " SAM3 Linux Cloudflare Quick Tunnel"
echo "============================================================"
echo "Workspace: $WORKSPACE"
echo "Repo     : $REPO"
echo "Python   : $PYTHON"
echo "Local    : http://127.0.0.1:$PORT"
echo "============================================================"
echo ""

cd "$REPO"
"$PYTHON" "$STARTER" --host 127.0.0.1 --port "$PORT" &
WEB_PID=$!
sleep 2
if ! kill -0 "$WEB_PID" 2>/dev/null; then
  echo "ERROR: web server failed to start."
  exit 1
fi

echo "Server PID: $WEB_PID"
echo "Copy the https://*.trycloudflare.com URL printed below."
echo ""
cloudflared tunnel --url "http://127.0.0.1:$PORT"
