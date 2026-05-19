#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"
STARTER="$REPO/tools/lab_web_server.py"
PORT="${1:-8000}"
BIND_HOST="${SAM3_WEB_HOST:-0.0.0.0}"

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

if [ -z "${SAM3_WEB_PASSWORD:-}" ]; then
  read -r -s -p "Set web login password for this process: " SAM3_WEB_PASSWORD
  echo ""
  if [ -z "$SAM3_WEB_PASSWORD" ]; then
    echo "ERROR: SAM3_WEB_PASSWORD cannot be empty."
    exit 1
  fi
  export SAM3_WEB_PASSWORD
fi

if [ ! -f "$STARTER" ]; then
  echo "ERROR: web server script not found: $STARTER"
  exit 1
fi

LOCAL_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
LOCAL_IP="${LOCAL_IP:-YOUR_IP}"

echo "============================================================"
echo " SAM3 Linux Lab Web Server"
echo "============================================================"
echo "Workspace: $WORKSPACE"
echo "Repo     : $REPO"
echo "Python   : $PYTHON"
echo "Output   : $SAM3_OUTPUT_ROOT"
echo "Local    : http://127.0.0.1:$PORT"
echo "LAN      : http://$LOCAL_IP:$PORT"
echo "============================================================"
echo ""

cd "$REPO"
exec "$PYTHON" "$STARTER" --host "$BIND_HOST" --port "$PORT"
