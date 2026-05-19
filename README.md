# The 1st Winner for 5th PVUW MeViS-Text Challenge: Strong MLLMs Meet SAM3 for Referring Video Object Segmentation

Xusheng He<sup>1</sup>, Canyang Wu<sup>1</sup>, Jinrong Zhang<sup>1</sup>, Weili Guan<sup>1,2</sup>, Jianlong Wu<sup>1,2</sup>, Liqiang Nie<sup>1,2</sup>  
<sup>1</sup>Harbin Institute of Technology, Shenzhen, China  
<sup>2</sup>Shenzhen Loop Area Institute, China

Official code release of our solution to the 5th PVUW MeViSv2-Text challenge (Linux edition).

This `linuxsam` copy is intended to be moved to a Linux workstation or server. It does **not**
include model checkpoints or previous experiment outputs. Put `sam3.pt` in `checkpoints/`, or set
`SAM3_CHECKPOINT=/path/to/sam3.pt`.

## Overview

The pipeline is organized into three stages:

1. **Stage 1 — Event decomposition**  
   Use a multimodal large language model (MLLM) to decompose each target event into instance-level
   grounding targets, select the clearest frame for each target, and generate a discriminative
   description.

2. **Stage 2 — Seed mask generation and propagation**  
   Use SAM3-agent to generate a seed mask on the selected frame, then propagate the mask through
   the video with the SAM3 tracker.

3. **Stage 3 — Refinement and final export**  
   Inspect problematic predictions, regenerate descriptions when needed, verify behavior-level
   consistency, choose the best result, and build the final submission structure.

![Method Overview](assets/mevis_method.png)

## Repository Structure

```
├── sam3_official/        # SAM3 official codebase (model, agent, training, eval)
│   └── sam3/agent/       # SAM3-agent: LLM client, SAM3 client, inference loop
├── stage1/               # Stage 1: MLLM event decomposition & QA
├── stage2/               # Stage 2: SAM3-agent seed mask & propagation
├── stage3/               # Stage 3: badcase scan, refinement, submission export
├── tools/                # Automation pipeline & utilities
│   ├── run_batch_video_pipeline.py       # End-to-end batch pipeline
│   ├── prepare_batch_video_experiment.py # Dataset preparation & prompt bank
│   ├── render_mask_combine.py            # Colored overlay rendering
│   ├── sam3_refine_handoff.py            # Handoff refinement tool
│   ├── lab_web_server.py                 # LAN web UI
│   └── lab_web_index.html                # Web UI frontend
├── scripts/              # Shell launchers
│   ├── setup_linux_env.sh                # Create/check Python venv
│   ├── run_sam3_experiment.sh            # Interactive menu launcher
│   ├── run_lab_web.sh                    # LAN web server
│   ├── run_cloudflare_quick_tunnel.sh    # Web server + Cloudflare tunnel
│   └── run_refine_handoff.sh             # Handoff refinement launcher
└── checkpoints/                          # Put sam3.pt here manually
```

## Linux Setup

Based on the official SAM3 codebase. See [`sam3_official/pyproject.toml`](sam3_official/pyproject.toml).

```bash
cd /path/to/linuxsam
chmod +x scripts/*.sh

# Optional: choose a CUDA wheel index that matches the server.
# Default in the script is cu128.
export TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

./scripts/setup_linux_env.sh
source .venv/bin/activate
```

Sanity check:
```bash
python -c "import torch; import cv2, openai, pycocotools, matplotlib, iopath, ftfy, \
  regex, einops, decord, psutil, sam3; print(torch.cuda.is_available()); \
  print(torch.cuda.get_device_name(0))"
```

Model checkpoint:

```bash
cp /path/to/sam3.pt ./checkpoints/sam3.pt
# or
export SAM3_CHECKPOINT=/path/to/sam3.pt
```

If `ffmpeg` is missing:

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
```

## API Configuration

- **Qwen3.5-Plus** via Alibaba Cloud Bailian (`https://coding.dashscope.aliyuncs.com/v1`)
- **Gemini-3.1-Pro** via third-party relay

API keys via environment variables — **never** write keys into source files.

| Variable | Service |
|---|---|
| `ARK_API_KEY` | Ark / Doubao |
| `QWEN_API_KEY` | Qwen / DashScope |
| `OPENAI_API_KEY` | OpenAI-compatible endpoints |
| `DASHSCOPE_API_KEY` | Alibaba Cloud DashScope |
| `SAM3_AGENT_API_KEY` | SAM3 agent (fallback) |

## Quick Start

### Interactive launcher

```bash
./scripts/run_sam3_experiment.sh
```

Or pass a source directory directly:
```bash
./scripts/run_sam3_experiment.sh /path/to/videos --overwrite
```

### Command line

```bash
python tools/run_batch_video_pipeline.py /path/to/videos --overwrite
```

Auto-detects video (`.mp4/.avi/.mov/.mkv`) or image (`.jpg/.png/.bmp/.webp`) input.

### Pipeline stages

```
raw videos/images → prepare → dryrun → stage1 → stage2 → scan → propagate → combine
```

### Resume / rerun

```bash
python tools/run_batch_video_pipeline.py /path/to/videos --resume
python tools/run_batch_video_pipeline.py /path/to/videos --start-stage stage2 --overwrite
python tools/render_mask_combine.py --run-root output/<batch> --mode both
```

### Image input modes

| Layout | Description |
|---|---|
| `sequence` | Each subfolder = one image sequence |
| `flat-one` | All images = one pseudo-video sequence |
| `flat-each` | Each image independent (`shared` or `per-image` API mode) |

### Prompt modes

1. **Auto** — MLLM selects targets from a representative video; prompts saved to `prompt_bank.json`.
2. **Manual** — Enter targets directly (semicolon-separated), e.g. `穿蓝色衣服的人；黑色斜挎包`.

### Output structure

```
output/<batch_name>/
├── dataset/                        # JPEGImages + meta_expressions
├── outputs/                        # Stage 1 MLLM QA results
├── agent_output_qwen/              # Stage 2 SAM3-agent predictions
├── mask_output/.../merge_mask/*.png # Final binary masks
├── combine/picture/  combine/video/ # Colored overlay visualization
├── pipeline_state.json             # Stage tracking
└── pipeline_summary.json           # Run summary
```

The default output root is `./output`. Override it only when needed:

```bash
export SAM3_OUTPUT_ROOT=/data/sam3_output
```

## LAN Web Interface

```bash
export SAM3_WEB_PASSWORD='change-this-password'
./scripts/run_lab_web.sh [port]
```

LAN users open `http://<this-computer-ip>:8000` to upload and run experiments via browser.
The API key is configured on the server process through environment variables; the webpage does not receive keys.

Cloudflare tunnel:
```bash
export SAM3_WEB_PASSWORD='change-this-password'
./scripts/run_cloudflare_quick_tunnel.sh [port]
```
Requires [`cloudflared`](https://github.com/cloudflare/cloudflared) in PATH.

## Handoff Mask Refinement

Use this when you receive a handoff package with `manifest.json`, `images/`, `draft_masks/`,
`qa_overlays/`, and related QA evidence.

```bash
./scripts/run_refine_handoff.sh /path/to/sam3_mask_refinement_2026-05-18
```

Non-interactive example:

```bash
python tools/sam3_refine_handoff.py \
  --handoff-root /path/to/sam3_mask_refinement_2026-05-18 \
  --priority P0 \
  --overwrite \
  --combine
```

Outputs are written under:

```
output/refine/<handoff_name>/
├── P0/
│   ├── sam3_outputs/
│   ├── review_reports/
│   └── combine/
├── P1/
└── P2/
```

P0/P1 use pre-LLM reasoning and optional post-LLM review. P2 hard-negative samples produce black
masks without consuming LLM calls.

## Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| Connection error | Network can't reach API | Check VPN/proxy; verify base URL |
| 401 invalid API key | Key/URL mismatch | Ensure key and base URL same provider |
| `best_frame out of range` | MLLM timestamp issue | Increase `--stage1-max-selected-frames` |
| Chinese text garbled | Locale/encoding | `export PYTHONUTF8=1` |
| Mask = person not object | Stage 2 prompt ambiguity | Rerun from stage2 (`object_focused` mode) |
| Checkpoint missing | `sam3.pt` is not bundled | Copy it to `checkpoints/sam3.pt` or set `SAM3_CHECKPOINT` |

## Acknowledgement

We sincerely thank the authors of [SAM3](https://github.com/facebookresearch/sam3) for releasing
the official codebase, and the authors of [MeViS](https://github.com/henghuiding/MeViS) for their
valuable contribution to the referring video segmentation community.
