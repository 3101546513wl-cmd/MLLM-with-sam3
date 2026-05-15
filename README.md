# The 1st Winner for 5th PVUW MeViS-Text Challenge: Strong MLLMs Meet SAM3 for Referring Video Object Segmentation

Xusheng He<sup>1</sup>, Canyang Wu<sup>1</sup>, Jinrong Zhang<sup>1</sup>, Weili Guan<sup>1,2</sup>, Jianlong Wu<sup>1,2</sup>, Liqiang Nie<sup>1,2</sup>  
<sup>1</sup>Harbin Institute of Technology, Shenzhen, China  
<sup>2</sup>Shenzhen Loop Area Institute, China

This repository is a code release of our solution to the 5th PVUW MeViSv2-Text challenge.

## Overview

The pipeline is organized into three stages:

1. **Stage 1: Event decomposition**  
   Use a multimodal large language model to decompose each target event into instance-level
   grounding targets, select the clearest frame for each target, and generate a discriminative
   description.
2. **Stage 2: Seed mask generation and propagation**  
   Use SAM3-agent to generate a seed mask on the selected frame, then propagate the mask through
   the video with the SAM3 tracker.
3. **Stage 3: Refinement and final export**  
   Inspect problematic predictions, regenerate descriptions when needed, verify behavior-level
   consistency, choose the best result, and build the final submission structure.

## Method Overview

![Method Overview](assets/mevis_method.png)

Our method combines MLLM-based event decomposition, SAM3-agent seed-mask generation, SAM3 video
propagation, and a refinement stage for ambiguous or semantically inconsistent predictions.

## Dependencies

For environment setup and package installation, please refer to
`sam3_official/pyproject.toml` first. Our codebase is built around the official SAM3 code and
its dependency definitions.

### Local Environment Setup

This workspace uses the local Python environment:

```powershell
D:\work_autel\segmentation\envs\sam3\python.exe
```

Install the runtime dependencies into that environment, not into `logs/`:

```powershell
cd D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution

& D:\work_autel\segmentation\envs\sam3\python.exe -m pip install --upgrade `
  "numpy>=1.26,<2" iopath "ftfy==6.1.1" regex matplotlib einops decord psutil `
  triton-windows openai pycocotools

& D:\work_autel\segmentation\envs\sam3\python.exe -m pip install -e .\sam3_official
```

If the machine cannot access PyPI, install the same wheels manually into `envs\sam3`.
The pipeline no longer depends on `logs\user_test_pipeline\python_site`.

Expected sanity checks:

```powershell
& D:\work_autel\segmentation\envs\sam3\python.exe -c "import torch; import cv2, openai, pycocotools, matplotlib, iopath, ftfy, regex, einops, decord, psutil, sam3; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

On Windows, import `torch` before `decord` in quick smoke tests. Importing `decord`
first can make PyTorch fail while loading `c10.dll`.

## API Notes

- Qwen3.5-Plus is used through the official Alibaba Cloud Bailian service.
- Gemini-3.1-Pro is used through the third-party relay endpoint `api.vectorengine.ai`
  (in practice, we strongly suspect that this endpoint may mix different backends, but the final
  results are still satisfactory).

API keys must be supplied through environment variables or interactive input. Do not write keys
into source files, README files, prompts, or experiment logs.

## Custom Batch Video Pipeline

For Windows users who prefer a double-click entrypoint, run:

```text
启动SAM3实验.bat
```

It opens a Chinese menu for new runs, resume, stage-specific reruns, environment
checks, output-folder opening, and combine regeneration.

For custom experiments, put the raw videos in one folder and run the end-to-end helper:

```powershell
cd D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution

& D:\work_autel\segmentation\envs\sam3\python.exe `
  tools\run_batch_video_pipeline.py `
  --video-dir D:\work_autel\segmentation\manwkisay `
  --overwrite
```

Image folders are also supported:

```powershell
& D:\work_autel\segmentation\envs\sam3\python.exe `
  tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\my_images `
  --overwrite
```

Image layouts:

- `sequence`: each subfolder is one image sequence.
- `flat-one`: all images in the folder are one pseudo-video sequence.
- `flat-each`: image frames are independent. Use `shared` to save API calls, or
  `per-image` to call Stage 1/2 once per image while still aggregating final masks
  and combine pictures back into one display folder.

The helper auto-detects whether the source folder contains videos or images. For image
folders, it asks for the image layout and the `flat-each` API mode interactively.

By default, the output root is named after the source folder:

```text
D:\work_autel\segmentation\output\<source-folder-name>\
```

The script performs these steps:

1. Check Python imports, CUDA, and `checkpoints\sam3.pt`.
2. Collect stage parameters and API key before prompt discovery, so auto prompt mode
   does not fail after the representative video has already been selected.
3. Convert raw videos or images into `dataset\JPEGImages\<video_id>\*.jpg`.
4. For video input, ask for the longest-video frame cap and the minimum frame cap for shorter videos.
5. Ask whether prompts should be generated by an MLLM or entered manually.
6. Run Stage 1 dry-run into `D:\work_autel\segmentation\output\<batch>\dryrun\`, clearing that folder first.
7. Print `dryrun success` when dry-run validation succeeds.
8. Ask once before real Stage 1; after real Stage 1 succeeds, Stage 2, badcase scan,
   and mask propagation continue automatically.
9. Ask only for optional colored combine rendering.

Default stage parameters use a medium-quality profile: Stage 1 samples up to 12 frames,
resizes images to a 960px max side, uses JPEG quality 80, and sends `image_detail=auto`.
Stage 2 uses `--prompt-source object_focused` by default: the Stage 1 discriminative
description is kept as a location reference, but the SAM3-agent prompt explicitly tells the
model to segment the named target object itself. This reduces cases where a prompt such as
“a person carrying a black crossbody bag” incorrectly returns the whole person when the
actual target is the bag.

Final merged masks are written to:

```text
D:\work_autel\segmentation\output\<batch>\mask_output\exp_qwen_initial\<video_id>\<expression_id>\merge_mask\*.png
```

Colored overlays, when enabled, are written to:

```text
D:\work_autel\segmentation\output\<batch>\combine\picture\
D:\work_autel\segmentation\output\<batch>\combine\video\
```

For image input, combine output is picture-only; `combine\video` is skipped.

Single-object expressions are rendered under `separate`. Multi-object expressions can be
rendered as `separate` only, or as `separate` plus `merged` overlays with different colors
for each target. If several prompts produce separate one-object expressions for the same
video/image group, `merged\...\all_targets` combines those targets as well. Each target is
also labeled near its mask with a shortened feature name of at most 10 characters.

Stage state and summary are written to:

```text
D:\work_autel\segmentation\output\<batch>\pipeline_state.json
D:\work_autel\segmentation\output\<batch>\pipeline_summary.json
```

## Workspace Cleanup Policy

Keep:

- `D:\work_autel\segmentation\envs\sam3`
- raw video folders such as `D:\work_autel\segmentation\manwkisay`
- experiment outputs under `D:\work_autel\segmentation\output`
- `checkpoints\sam3.pt`
- `sam3_official`, `stage1`, `stage2`, `stage3`, and `tools`

Safe to delete when an experiment is no longer needed:

- `D:\work_autel\segmentation\output\<batch>`
- legacy repo-local `logs\<batch>`
- `outputs`
- `dataset`
- `reports`
- `repro_env`
- `repro_sanity`
- smoke-test folders and `__pycache__`

`D:\work_autel\segmentation\output\*` is experiment output only. Legacy repo-local
`logs\*` can be deleted after confirming the batch has been migrated.

## Acknowledgement

We sincerely thank the authors of [SAM3](https://github.com/facebookresearch/sam3) for releasing
the official codebase, which provides the foundation for our Stage 2 grounding and propagation
pipeline.
We also thank the authors of [MeViS](https://github.com/henghuiding/MeViS) for their valuable
contribution to the referring video segmentation community and for making the related resources
publicly available.
