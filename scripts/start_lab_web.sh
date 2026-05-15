#!/usr/bin/env bash
# Start SAM3 lab web server (LAN access)
# Usage: ./scripts/start_lab_web.sh [port]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PORT="${1:-8000}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"
LOCAL_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || echo "YOUR_IP")

echo "============================================================"
echo " SAM3 Lab Web Server"
echo "============================================================"
echo " Repo : $REPO_ROOT"
echo " Local: http://127.0.0.1:$PORT"
echo " LAN  : http://$LOCAL_IP:$PORT"
echo ""
echo " Password protection: set SAM3_WEB_PASSWORD env var."
echo " Press Ctrl+C to stop."
echo "============================================================"
echo ""

cd "$REPO_ROOT"
exec python tools/lab_web_server.py --host "$BIND_HOST" --port "$PORT"
