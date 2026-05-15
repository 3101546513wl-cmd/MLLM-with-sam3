# The 1st Winner for 5th PVUW MeViS-Text Challenge: Strong MLLMs Meet SAM3 for Referring Video Object Segmentation

Xusheng He<sup>1</sup>, Canyang Wu<sup>1</sup>, Jinrong Zhang<sup>1</sup>, Weili Guan<sup>1,2</sup>, Jianlong Wu<sup>1,2</sup>, Liqiang Nie<sup>1,2</sup>  
<sup>1</sup>Harbin Institute of Technology, Shenzhen, China  
<sup>2</sup>Shenzhen Loop Area Institute, China

Official code release of our solution to the 5th PVUW MeViSv2-Text challenge (Linux edition).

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
│   ├── lab_web_server.py                 # LAN web UI
│   └── lab_web_index.html                # Web UI frontend
├── scripts/              # Shell launchers
│   ├── start_experiment.sh               # Interactive menu launcher
│   ├── start_lab_web.sh                  # LAN web server
│   └── start_cloudflare_tunnel.sh        # Web server + Cloudflare tunnel
└── checkpoints/                          # Model weights (sam3.pt)
```

## Dependencies

Based on the official SAM3 codebase. See [`sam3_official/pyproject.toml`](sam3_official/pyproject.toml).

```bash
cd CVPRW26-MeViSv2TrackSolution
pip install --upgrade "numpy>=1.26,<2" iopath "ftfy==6.1.1" regex matplotlib einops decord \
  psutil triton openai pycocotools
pip install -e ./sam3_official
```

Sanity check:
```bash
python -c "import torch; import cv2, openai, pycocotools, matplotlib, iopath, ftfy, \
  regex, einops, decord, psutil, sam3; print(torch.cuda.is_available()); \
  print(torch.cuda.get_device_name(0))"
```

Model checkpoint: `checkpoints/sam3.pt`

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
./scripts/start_experiment.sh
```

Or pass a source directory directly:
```bash
./scripts/start_experiment.sh /path/to/videos --overwrite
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

## LAN Web Interface

```bash
./scripts/start_lab_web.sh [port]
```

LAN users open `http://<this-computer-ip>:8000` to upload and run experiments via browser.
Password protection: set `SAM3_WEB_PASSWORD` env var.

Cloudflare tunnel:
```bash
./scripts/start_cloudflare_tunnel.sh [port]
```
Requires [`cloudflared`](https://github.com/cloudflare/cloudflared) in PATH.

## Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| Connection error | Network can't reach API | Check VPN/proxy; verify base URL |
| 401 invalid API key | Key/URL mismatch | Ensure key and base URL same provider |
| `best_frame out of range` | MLLM timestamp issue | Increase `--stage1-max-selected-frames` |
| Chinese text garbled | Locale/encoding | `export PYTHONUTF8=1` |
| Mask = person not object | Stage 2 prompt ambiguity | Rerun from stage2 (`object_focused` mode) |

## Acknowledgement

We sincerely thank the authors of [SAM3](https://github.com/facebookresearch/sam3) for releasing
the official codebase, and the authors of [MeViS](https://github.com/henghuiding/MeViS) for their
valuable contribution to the referring video segmentation community.
