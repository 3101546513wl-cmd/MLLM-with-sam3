# Linux Migration Notes

This directory is the Linux-oriented working copy of the SAM3 experiment project.

## What Was Preserved

- Project source code: `stage1/`, `stage2/`, `stage3/`, `tools/`, `sam3_official/`.
- Web UI frontend and server code.
- Linux shell launchers in `scripts/`.
- Documentation and visual explanation files.

## What Is Intentionally Not Included

- SAM3 checkpoint weights such as `sam3.pt`.
- Previous experiment outputs under `output/`, `logs/`, `dataset/`, `outputs/`, or `mask_output/`.
- Python cache files such as `__pycache__/` and `*.pyc`.
- Windows virtual environments.

## Required Runtime Files

Before running a real Stage 2 / propagation task, provide the SAM3 checkpoint:

```bash
cp /path/to/sam3.pt ./checkpoints/sam3.pt
```

or:

```bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
```

API keys are not stored in files. Set them in the shell that starts the job:

```bash
export QWEN_API_KEY='...'
export SAM3_AGENT_API_KEY="$QWEN_API_KEY"
```

For the web server:

```bash
export SAM3_WEB_PASSWORD='change-this-password'
```

## Default Linux Paths

- Repository root: the directory containing this file.
- Output root: `./output`.
- Checkpoint default: `./checkpoints/sam3.pt`.
- Python default: `python3`, or override with `SAM3_PYTHON=/path/to/python`.

## Common Commands

```bash
chmod +x scripts/*.sh
./scripts/setup_linux_env.sh
source .venv/bin/activate
./scripts/run_sam3_experiment.sh /path/to/source --overwrite
```

Start the LAN web UI:

```bash
export SAM3_WEB_PASSWORD='change-this-password'
./scripts/run_lab_web.sh 8000
```

Run handoff refinement:

```bash
./scripts/run_refine_handoff.sh /path/to/handoff_package
```
