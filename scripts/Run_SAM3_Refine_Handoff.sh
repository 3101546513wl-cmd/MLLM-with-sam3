#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"
TOOL="$REPO/tools/sam3_refine_handoff.py"
SAM3_ROOT="$REPO/sam3_official"
DEFAULT_OUTPUT_ROOT="$REPO/output/refine"

if [ -n "${SAM3_PYTHON:-}" ]; then
  PYTHON="$SAM3_PYTHON"
elif [ -x "$REPO/.venv/bin/python" ]; then
  PYTHON="$REPO/.venv/bin/python"
else
  PYTHON="python3"
fi

if [ -n "${SAM3_CHECKPOINT:-}" ]; then
  CHECKPOINT="$SAM3_CHECKPOINT"
else
  CHECKPOINT="$REPO/checkpoints/sam3.pt"
fi

if [ -d "$REPO/sam3_mask_refinement_2026-05-18" ]; then
  DEFAULT_HANDOFF="$REPO/sam3_mask_refinement_2026-05-18"
else
  DEFAULT_HANDOFF="$WORKSPACE/sam3_mask_refinement_2026-05-18"
fi

export SAM3_OUTPUT_ROOT="${SAM3_OUTPUT_ROOT:-$REPO/output}"
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

has_api_key() {
  [ -n "${QWEN_API_KEY:-}" ] || \
    [ -n "${DASHSCOPE_API_KEY:-}" ] || \
    [ -n "${OPENAI_API_KEY:-}" ] || \
    [ -n "${ARK_API_KEY:-}" ] || \
    [ -n "${SAM3_AGENT_API_KEY:-}" ]
}

ensure_api_key() {
  if has_api_key; then
    return 0
  fi
  echo "API key was not found in environment. The next prompt is hidden and will not write the key to files."
  read -r -s -p "Enter API key for Qwen/OpenAI-compatible endpoint: " api_key
  echo ""
  if [ -z "$api_key" ]; then
    echo "ERROR: API key is required for P0/P1/all refinement."
    return 1
  fi
  export QWEN_API_KEY="$api_key"
  export SAM3_AGENT_API_KEY="$api_key"
}

echo "============================================================"
echo " SAM3 Linux handoff refinement runner"
echo "============================================================"
echo "Workspace       : $WORKSPACE"
echo "Repo            : $REPO"
echo "Python          : $PYTHON"
echo "Default handoff : $DEFAULT_HANDOFF"
echo "Default output  : $DEFAULT_OUTPUT_ROOT"
echo "============================================================"
echo ""

if [ ! -f "$TOOL" ]; then
  echo "ERROR: tool not found: $TOOL"
  exit 1
fi

read -r -p "Handoff package path [default: $DEFAULT_HANDOFF]: " handoff_in
HANDOFF="${handoff_in:-$DEFAULT_HANDOFF}"
if [ ! -d "$HANDOFF" ]; then
  echo "ERROR: handoff package not found: $HANDOFF"
  exit 1
fi

read -r -p "Output root [default: $DEFAULT_OUTPUT_ROOT]: " output_in
OUTPUT_ROOT="${output_in:-$DEFAULT_OUTPUT_ROOT}"

PRIORITY="P0"
read -r -p "Priority [P0/P1/P2/all, default P0]: " priority_in
PRIORITY="${priority_in:-$PRIORITY}"
case "${PRIORITY,,}" in
  p0) PRIORITY="P0" ;;
  p1) PRIORITY="P1" ;;
  p2) PRIORITY="P2" ;;
  all) PRIORITY="all" ;;
  *)
    echo "ERROR: invalid priority: $PRIORITY"
    exit 1
    ;;
esac

OVERWRITE_ARG=(--overwrite)
read -r -p "Overwrite existing output? [Y/n]: " overwrite_in
if [[ "$overwrite_in" =~ ^[Nn]$ ]]; then
  OVERWRITE_ARG=()
fi

REVIEW_ARG=()
read -r -p "Enable post LLM review? [Y/n]: " review_in
if [[ "$review_in" =~ ^[Nn]$ ]]; then
  REVIEW_ARG=(--no-llm-review)
fi

COMBINE_ARG=(--combine)
read -r -p "Generate colored combine overlays? [Y/n]: " combine_in
if [[ "$combine_in" =~ ^[Nn]$ ]]; then
  COMBINE_ARG=()
fi

if [ "${PRIORITY,,}" != "p2" ]; then
  if [ ! -d "$SAM3_ROOT" ]; then
    echo "ERROR: SAM3 official root not found: $SAM3_ROOT"
    exit 1
  fi
  if [ ! -f "$CHECKPOINT" ]; then
    echo "Default SAM3 checkpoint not found: $CHECKPOINT"
    read -r -p "SAM3 checkpoint path: " checkpoint_in
    CHECKPOINT="${checkpoint_in:-$CHECKPOINT}"
    if [ ! -f "$CHECKPOINT" ]; then
      echo "ERROR: SAM3 checkpoint not found: $CHECKPOINT"
      exit 1
    fi
  fi
  ensure_api_key
fi

echo ""
echo "Running:"
printf '  %q' "$PYTHON" "$TOOL" --handoff-root "$HANDOFF" --output-root "$OUTPUT_ROOT" --sam3-official-root "$SAM3_ROOT" --checkpoint "$CHECKPOINT" --priority "$PRIORITY" "${OVERWRITE_ARG[@]}" "${REVIEW_ARG[@]}" "${COMBINE_ARG[@]}"
echo ""
echo ""

cd "$REPO"
"$PYTHON" "$TOOL" \
  --handoff-root "$HANDOFF" \
  --output-root "$OUTPUT_ROOT" \
  --sam3-official-root "$SAM3_ROOT" \
  --checkpoint "$CHECKPOINT" \
  --priority "$PRIORITY" \
  "${OVERWRITE_ARG[@]}" \
  "${REVIEW_ARG[@]}" \
  "${COMBINE_ARG[@]}"
