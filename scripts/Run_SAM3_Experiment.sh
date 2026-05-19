#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"
LAUNCHER="$REPO/tools/run_batch_video_pipeline.py"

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

need_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: command not found: $1"
    exit 1
  fi
}

check_ready() {
  if [ ! -d "$REPO" ]; then
    echo "ERROR: repo directory not found: $REPO"
    exit 1
  fi
  if [ ! -f "$LAUNCHER" ]; then
    echo "ERROR: launcher script not found: $LAUNCHER"
    exit 1
  fi
  if [[ "$PYTHON" == */* ]]; then
    if [ ! -x "$PYTHON" ]; then
      echo "ERROR: python not executable: $PYTHON"
      echo "Set SAM3_PYTHON=/path/to/python if needed."
      exit 1
    fi
  else
    need_command "$PYTHON"
  fi
}

run_pipeline() {
  local source_dir="$1"
  shift || true
  if [ ! -d "$source_dir" ]; then
    echo "ERROR: source directory not found: $source_dir"
    exit 1
  fi
  cd "$REPO"
  "$PYTHON" "$LAUNCHER" "$source_dir" "$@"
}

environment_check() {
  cd "$REPO"
  "$PYTHON" - <<'PY'
import sys
from pathlib import Path
print("python:", sys.executable)
mods = ["_socket", "_ctypes", "torch", "cv2", "openai", "pycocotools", "matplotlib", "iopath", "ftfy", "regex", "einops", "decord", "psutil", "PIL", "sam3"]
for name in mods:
    __import__(name)
    print("import", name, "ok")
import torch
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
ckpt = Path(__file__).resolve().parent / "checkpoints" / "sam3.pt"
print("checkpoint:", ckpt if ckpt.exists() else "missing; set SAM3_CHECKPOINT or copy checkpoints/sam3.pt")
PY
}

check_ready

echo "============================================================"
echo " SAM3 Linux Experiment Launcher"
echo "============================================================"
echo "Workspace: $WORKSPACE"
echo "Repo     : $REPO"
echo "Python   : $PYTHON"
echo "Output   : $SAM3_OUTPUT_ROOT"
echo "============================================================"
echo ""

if [ "$#" -ge 1 ]; then
  run_pipeline "$@"
  exit $?
fi

while true; do
  echo "1. New experiment: run full pipeline from raw videos/images"
  echo "2. Resume experiment: continue from first unfinished stage"
  echo "3. Rerun from a specific stage"
  echo "4. Regenerate combine outputs only"
  echo "5. Environment check"
  echo "6. Print output directory"
  echo "0. Exit"
  echo ""
  read -r -p "Choose [0-6]: " choice
  case "$choice" in
    1)
      read -r -p "Source video/image folder: " source_dir
      [ -z "$source_dir" ] && continue
      read -r -p "Overwrite existing output? [Y/n]: " overwrite
      if [[ "$overwrite" =~ ^[Nn]$ ]]; then
        run_pipeline "$source_dir"
      else
        run_pipeline "$source_dir" --overwrite
      fi
      read -r -p "Press Enter to return to menu..."
      ;;
    2)
      read -r -p "Source video/image folder: " source_dir
      [ -z "$source_dir" ] && continue
      run_pipeline "$source_dir" --resume --accept-existing-api-key
      read -r -p "Press Enter to return to menu..."
      ;;
    3)
      read -r -p "Source video/image folder: " source_dir
      [ -z "$source_dir" ] && continue
      echo "Stages: prepare dryrun stage1 stage2 scan propagate combine"
      read -r -p "Start stage: " stage
      [ -z "$stage" ] && continue
      run_pipeline "$source_dir" --start-stage "$stage" --overwrite --accept-existing-api-key
      read -r -p "Press Enter to return to menu..."
      ;;
    4)
      read -r -p "Source video/image folder: " source_dir
      [ -z "$source_dir" ] && continue
      run_pipeline "$source_dir" --start-stage combine --overwrite --accept-existing-api-key
      read -r -p "Press Enter to return to menu..."
      ;;
    5)
      environment_check
      read -r -p "Press Enter to return to menu..."
      ;;
    6)
      echo "$SAM3_OUTPUT_ROOT"
      ;;
    0)
      exit 0
      ;;
    *)
      echo "Invalid choice."
      ;;
  esac
  echo ""
done
