#!/usr/bin/env bash
# SAM3 lab web server + Cloudflare Quick Tunnel
# Usage: ./scripts/start_cloudflare_tunnel.sh [port]
# Requires: cloudflared (github.com/cloudflare/cloudflared)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PORT="${1:-8000}"

command -v cloudflared &>/dev/null || {
    echo "ERROR: cloudflared not found. Install: https://github.com/cloudflare/cloudflared/releases"
    exit 1
}

echo "============================================================"
echo " SAM3 Cloudflare Quick Tunnel"
echo "============================================================"
echo " Repo  : $REPO_ROOT"
echo " Local : http://127.0.0.1:$PORT"
echo "============================================================"
echo ""

cleanup() { echo ""; echo "Stopping..."; [ -n "${WEB_PID:-}" ] && kill "$WEB_PID" 2>/dev/null; exit 0; }
trap cleanup INT TERM

cd "$REPO_ROOT"
python tools/lab_web_server.py --host 127.0.0.1 --port "$PORT" &
WEB_PID=$!
sleep 2

kill -0 "$WEB_PID" 2>/dev/null || { echo "ERROR: server failed to start"; exit 1; }
echo "Server PID: $WEB_PID"
echo "Copy the https://*.trycloudflare.com URL below:"
echo ""

cloudflared tunnel --url "http://127.0.0.1:$PORT"
