# The 1st Winner for 5th PVUW MeViS-Text Challenge: Strong MLLMs Meet SAM3 for Referring Video Object Segmentation

Xusheng He<sup>1</sup>, Canyang Wu<sup>1</sup>, Jinrong Zhang<sup>1</sup>, Weili Guan<sup>1,2</sup>, Jianlong Wu<sup>1,2</sup>, Liqiang Nie<sup>1,2</sup>  
<sup>1</sup>Harbin Institute of Technology, Shenzhen, China  
<sup>2</sup>Shenzhen Loop Area Institute, China

This repository is the official code release of our solution to the 5th PVUW MeViSv2-Text challenge.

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

Our method combines MLLM-based event decomposition, SAM3-agent seed-mask generation, SAM3 video
propagation, and a refinement stage for ambiguous or semantically inconsistent predictions.

## Repository Structure

```
├── sam3_official/        # SAM3 official codebase (model, agent, training, eval)
│   └── sam3/agent/       # SAM3-agent: LLM client, SAM3 client, inference loop
├── stage1/               # Stage 1: MLLM event decomposition & QA
├── stage2/               # Stage 2: SAM3-agent seed mask & propagation
├── stage3/               # Stage 3: badcase scan, refinement, submission export
├── tools/                # Custom experiment pipeline & utilities
│   ├── run_batch_video_pipeline.py       # End-to-end batch pipeline (prepare → combine)
│   ├── prepare_batch_video_experiment.py # Dataset preparation & prompt bank
│   ├── prepare_single_video_test.py      # Single-video quick test
│   ├── render_mask_combine.py            # Colored overlay rendering (picture/video)
│   ├── sam3_refine_handoff.py            # Handoff mask refinement tool
│   ├── lab_web_server.py                 # LAN web UI for remote experiment submission
│   ├── lab_web_index.html                # Web UI frontend
│   ├── sam3_experiment_launcher.ps1      # Windows PowerShell interactive menu
│   ├── start_lab_web_server.ps1          # Launch web server (LAN access)
│   └── start_lab_web_cloudflare.ps1      # Launch web server + Cloudflare tunnel
├── script/               # Double-click Windows launchers
│   ├── 启动SAM3实验.bat
│   ├── Run_SAM3_Experiment.bat
│   ├── Run_SAM3_Lab_Web.bat
│   ├── Run_SAM3_Cloudflare_Quick_Tunnel.bat
│   └── Run_SAM3_Refine_Handoff.bat
├── output/               # Default experiment output root, portable with the repo
├── SAM3自定义实验完整使用流程.md           # Detailed Chinese usage guide
├── SAM3模型流程可视化说明.html             # Visual workflow diagram (Chinese)
└── checkpoints/                          # Model weights (sam3.pt)
```

## Dependencies

For environment setup and package installation, refer to
[`sam3_official/pyproject.toml`](sam3_official/pyproject.toml). Our codebase is built around the
official SAM3 code and its dependency definitions.

### Install

```bash
cd CVPRW26-MeViSv2TrackSolution
pip install --upgrade "numpy>=1.26,<2" iopath "ftfy==6.1.1" regex matplotlib einops decord \
  psutil triton-windows openai pycocotools
pip install -e ./sam3_official
```

### Sanity check

```bash
python -c "import torch; import cv2, openai, pycocotools, matplotlib, iopath, ftfy, \
  regex, einops, decord, psutil, sam3; print(torch.cuda.is_available()); \
  print(torch.cuda.get_device_name(0))"
```

On Windows, import `torch` before `decord` in smoke tests — importing `decord` first can cause
PyTorch to fail while loading `c10.dll`.

Make sure the model checkpoint exists at `checkpoints/sam3.pt`.

## API Configuration

- **Qwen3.5-Plus** is used through the official Alibaba Cloud Bailian service
  (`https://coding.dashscope.aliyuncs.com/v1`).
- **Gemini-3.1-Pro** is used through a third-party relay endpoint.

API keys must be supplied through environment variables or interactive input — **never** write keys
into source files, README, prompts, or experiment logs. The pipeline scripts automatically redact
keys from log output.

Supported environment variables (any one is sufficient):

| Variable | Purpose |
|---|---|
| `ARK_API_KEY` | Ark/Doubao API key |
| `QWEN_API_KEY` | Qwen/DashScope API key |
| `OPENAI_API_KEY` | OpenAI-compatible API key |
| `DASHSCOPE_API_KEY` | Alibaba Cloud DashScope key |
| `SAM3_AGENT_API_KEY` | SAM3 agent-specific key |

## Quick Start — Custom Batch Experiment

### Double-click (Windows)

Run `script/启动SAM3实验.bat` and follow the Chinese interactive menu:

```
1. 新建实验    — New experiment from raw videos/images
2. 继续实验    — Resume from first incomplete stage
3. 指定阶段重跑 — Rerun a specific stage
4. 重新生成combine — Regenerate colored overlay outputs
5. 环境检查     — Environment check
6. 打开输出目录  — Open output folder
7. 打开使用文档  — Open detailed usage guide
0. 退出        — Exit
```

### Command line

Put your raw videos (`.mp4/.avi/.mov/.mkv`) or images (`.jpg/.jpeg/.png/.bmp/.webp`) in a folder, then:

```bash
cd CVPRW26-MeViSv2TrackSolution
python tools/run_batch_video_pipeline.py /path/to/your/videos --overwrite
```

The script auto-detects whether the source folder contains videos or images and guides you through
all parameters interactively.

By default, experiment outputs are written inside this repository:

```text
CVPRW26-MeViSv2TrackSolution/output/<batch_name>
```

This keeps the project portable when the repository is moved to another machine. Override the
default with `SAM3_OUTPUT_ROOT` or `--run-root` when needed.

### Image input modes

Image folders support three layouts:

| Layout | Description |
|---|---|
| `sequence` | Each subfolder is one image sequence |
| `flat-one` | All images in the folder form one pseudo-video sequence |
| `flat-each` | Each image is independent (supports `shared` or `per-image` API mode) |

### Pipeline stages

```
raw videos/images  →  prepare  →  dryrun  →  stage1  →  stage2  →  scan  →  propagate  →  combine
                     (dataset)   (validate)  (MLLM QA)  (SAM3)    (QC)     (mask track)   (visualize)
```

### Output structure

```
output/<batch_name>/
├── dataset/                          # JPEGImages + meta_expressions
├── dryrun/                           # Stage 1 dry-run validation
├── outputs/                          # Stage 1 MLLM QA results
├── agent_output_qwen/                # Stage 2 SAM3-agent output (pred.json, pred.png)
├── mask_output/                      # Propagated binary masks
│   └── exp_qwen_initial/<video_id>/<expr_id>/merge_mask/*.png
├── combine/                          # Colored overlay visualization
│   ├── picture/separate/  picture/merged/
│   └── video/separate/    video/merged/
├── reports/                          # Badcase scan & summary reports
├── logs/                             # Per-stage run logs
├── pipeline_state.json               # Stage completion tracking
└── pipeline_summary.json             # Input/output paths & task statistics
```

## Handoff Mask Refinement

The repository also includes an independent handoff refinement workflow for a prepared mask package.
This is separate from the video/image Stage 1→2→3 pipeline: it reads a package containing
`manifest.json`, `images/`, `draft_json/`, `draft_masks/`, `qa_overlays/`, and `qa_crops/`, then
writes only new refinement outputs.

Run it with the double-click launcher:

```text
script/Run_SAM3_Refine_Handoff.bat
```

or from the command line:

```bash
python tools/sam3_refine_handoff.py --handoff-root /path/to/handoff --priority P0 --overwrite --combine
```

Default output:

```text
output/refine/<handoff_name>/
├── _run_summary.json
├── P0/
│   ├── sam3_outputs/
│   ├── review_reports/
│   └── combine/
├── P1/
└── P2/
```

`P0/P1` run pre-LLM understanding, SAM3 single-image segmentation, heuristic checks, and optional
post-LLM review. `P2` hard negatives skip LLM/SAM3 by default and generate all-black masks.

Portable path controls:

| Variable | Purpose |
|---|---|
| `SAM3_OUTPUT_ROOT` | Override the default repository-local `output/` root |
| `SAM3_REFINE_OUTPUT_ROOT` | Override only the refine output root |
| `SAM3_HANDOFF_ROOT` | Default handoff package path |
| `SAM3_OFFICIAL_ROOT` | SAM3 official source path |
| `SAM3_CHECKPOINT` | SAM3 checkpoint path |

### Resume or rerun

```bash
# Resume from first incomplete stage
python tools/run_batch_video_pipeline.py /path/to/videos --resume

# Rerun from a specific stage
python tools/run_batch_video_pipeline.py /path/to/videos --start-stage stage2 --overwrite

# Regenerate combine visualizations only
python tools/render_mask_combine.py --run-root output/<batch> --mode both --strategy separate_merged
```

### Prompt modes

1. **Auto** — MLLM selects targets from a representative video; prompts are written to `prompt_bank.json` and shared across the batch.
2. **Manual** — Enter target descriptions directly (multiple targets separated by semicolons), e.g. `穿蓝色衣服的人；黑色斜挎包`.

Stage 2 defaults to `--prompt-source object_focused`: the Stage 1 discriminative description is
kept as a location reference, but the SAM3-agent prompt explicitly tells the model to segment
the named target object itself. This reduces false positives where "a person carrying a black
crossbody bag" returns the whole person instead of the bag.

## LAN Web Interface

For shared lab use, start the web server:

```bash
python tools/lab_web_server.py --host 0.0.0.0 --port 8000
```

Or double-click `script/Run_SAM3_Lab_Web.bat`. LAN users can then open `http://<this-computer-ip>:8000`
to upload videos/images and run experiments through a browser.

For external access, use `script/Run_SAM3_Cloudflare_Quick_Tunnel.bat` which starts the server and
creates a Cloudflare Quick Tunnel (requires `cloudflared` in PATH).

The web UI supports optional password protection via `SAM3_WEB_PASSWORD` environment variable.
API keys are only stored in the server process memory and are never sent to the browser.

## Stage 3 — Refinement

After Stage 2 mask propagation, Stage 3 provides:

| Script | Purpose |
|---|---|
| `scan_agent_badcases.py` | Scan for low-quality or suspicious predictions |
| `review_keyword_prompt_behavior.py` | Check prompt-behavior consistency |
| `rerun_refined_qa_for_badcases.py` | Regenerate descriptions for problematic cases |
| `propagate_best_agent_outputs.py` | Select and propagate the best agent outputs |
| `build_submission_text_from_final_masks.py` | Build final submission structure |

## API Notes

- Qwen3.5-Plus is used through the official Alibaba Cloud Bailian service
- Gemini-3.1-Pro is used through `api.vectorengine.ai`

We suspect the third-party relay may mix different backends; however, the final results are
satisfactory.

## Troubleshooting

| Problem | Likely cause | Solution |
|---|---|---|
| Connection error | Network/VPN required | Check network; verify base URL matches the key provider |
| 401 invalid API key | Key/URL mismatch | Ensure key and base URL are from the same provider |
| `best_frame out of range` | MLLM returned invalid timestamp | Increase `--stage1-max-selected-frames`; use `flat-each per-image` for images |
| Chinese text garbled | Windows encoding | Script sets `PYTHONUTF8=1`; check `logs/stage2.log` |
| CUDA warning from triton | Non-critical | If `torch.cuda.is_available()` is True, ignore this warning |
| Mask covers person instead of object | Stage 2 prompt ambiguity | Current `object_focused` mode fixes this; rerun from stage2 if needed |

## Detailed Guide

For a step-by-step Chinese guide covering all parameters, directory conventions, and
troubleshooting, see [SAM3自定义实验完整使用流程.md](SAM3自定义实验完整使用流程.md).

For a visual overview of the SAM3 pipeline, open [SAM3模型流程可视化说明.html](SAM3模型流程可视化说明.html).

## Cleanup

Safe to delete when an experiment is no longer needed:
- `output/<batch_name>/` — custom pipeline outputs
- `output/refine/<handoff_name>/` — handoff refinement outputs
- Legacy `logs/<batch>/` or old workspace-level `D:\work_autel\segmentation\output\...` directories after confirming migration

Keep:
- `envs/sam3/` — Python environment
- `checkpoints/sam3.pt` — model weights
- `sam3_official/`, `stage1/`, `stage2/`, `stage3/`, `tools/` — source code

## Acknowledgement

We sincerely thank the authors of [SAM3](https://github.com/facebookresearch/sam3) for releasing
the official codebase, which provides the foundation for our Stage 2 grounding and propagation
pipeline. We also thank the authors of [MeViS](https://github.com/henghuiding/MeViS) for their
valuable contribution to the referring video segmentation community and for making the related
resources publicly available.
