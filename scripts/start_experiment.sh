#!/usr/bin/env bash
# SAM3 batch experiment launcher
# Usage: ./scripts/start_experiment.sh [source_dir]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PIPELINE="$REPO_ROOT/tools/run_batch_video_pipeline.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/../output}"

echo "============================================================"
echo " SAM3 Batch Experiment Launcher"
echo "============================================================"
echo " Repo   : $REPO_ROOT"
echo " Output : $OUTPUT_ROOT"
echo ""

run_pipeline() {
    local source_dir="$1"
    shift
    [ ! -d "$source_dir" ] && { echo "ERROR: not found: $source_dir"; exit 1; }
    python "$PIPELINE" "$source_dir" "$@"
}

if [ $# -ge 1 ]; then
    run_pipeline "$@"
    exit $?
fi

while true; do
    echo " 1. New experiment (from raw videos/images)"
    echo " 2. Resume experiment"
    echo " 3. Rerun specific stage"
    echo " 4. Regenerate combine outputs only"
    echo " 5. Environment check"
    echo " 6. Open output directory"
    echo " 0. Exit"
    echo ""
    read -r -p "Choose [0-6]: " choice
    case "$choice" in
        1)
            read -r -p "Path to video/image folder: " d
            [ -z "$d" ] && continue
            read -r -p "Overwrite existing? [Y/n]: " ow
            [[ "$ow" =~ ^[Nn] ]] && run_pipeline "$d" || run_pipeline "$d" --overwrite
            read -r -p "Press Enter..."
            ;;
        2)
            read -r -p "Path to video/image folder: " d
            [ -z "$d" ] && continue
            run_pipeline "$d" --resume
            read -r -p "Press Enter..."
            ;;
        3)
            read -r -p "Path to video/image folder: " d
            [ -z "$d" ] && continue
            echo "Stages: prepare dryrun stage1 stage2 scan propagate combine"
            read -r -p "Start stage: " s
            [ -z "$s" ] && continue
            run_pipeline "$d" --start-stage "$s" --overwrite
            read -r -p "Press Enter..."
            ;;
        4)
            read -r -p "Path to video/image folder: " d
            [ -z "$d" ] && continue
            run_pipeline "$d" --start-stage combine --overwrite
            read -r -p "Press Enter..."
            ;;
        5)
            python -c "
import sys; print('python:', sys.executable)
for n in ['torch','cv2','openai','pycocotools','matplotlib','iopath','ftfy','regex','einops','decord','psutil','sam3']:
    __import__(n); print('import',n,'ok')
import torch; print('cuda:', torch.cuda.is_available())
if torch.cuda.is_available(): print('device:', torch.cuda.get_device_name(0))
"
            read -r -p "Press Enter..."
            ;;
        6)
            [ -d "$OUTPUT_ROOT" ] && echo "Output: $OUTPUT_ROOT" || echo "Not yet: $OUTPUT_ROOT"
            ;;
        0) echo "Bye."; exit 0 ;;
        *) echo "Invalid." ;;
    esac
    echo ""
done
