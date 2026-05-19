# SAM3 自定义视频/图片分割实验完整使用流程

本文档面向第一次使用该实验链路的人，目标是从一批原始视频或图片出发，得到黑白 mask、彩色 overlay 图片/视频，以及可追踪的实验记录。

当前流程基于：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution
```

默认输出到：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\<批次名>
```

不要把 API key 写进源码、Markdown、JSON 或日志。key 只通过终端环境变量或脚本交互输入。

## 1. 目录结构约定

推荐保持四类内容分离：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution   源码仓库
D:\work_autel\segmentation\envs\sam3                     Python 环境
D:\work_autel\segmentation\<素材文件夹>                   原始视频或图片
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\<素材文件夹名> 实验输出
```

示例：

```text
D:\work_autel\segmentation\exp3
  1-1.mp4
  2-1.mp4
  3-1.mp4

D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp3
  dataset
  dryrun
  outputs
  agent_output_qwen
  mask_output
  combine
  reports
  logs
  pipeline_state.json
  pipeline_summary.json
```

## 2. 环境准备

进入源码目录：

```powershell
cd D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution
$PY="D:\work_autel\segmentation\envs\sam3\python.exe"
```

依赖应正式安装到 `envs\sam3`，不要再依赖旧的 `logs\user_test_pipeline\python_site`：

```powershell
& $PY -m pip install --upgrade `
  "numpy>=1.26,<2" iopath "ftfy==6.1.1" regex matplotlib einops decord psutil `
  triton-windows openai pycocotools

& $PY -m pip install -e .\sam3_official
```

如果当前电脑不能访问 PyPI，可以在能联网的电脑下载对应 wheel，再手动安装到 `envs\sam3`。

环境检查：

```powershell
& $PY -c "import torch; import cv2, openai, pycocotools, matplotlib, iopath, ftfy, regex, einops, decord, psutil, sam3; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

期望结果：

```text
True
NVIDIA GeForce RTX 4080 Laptop GPU
```

还需要确认权重存在：

```powershell
Test-Path D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\checkpoints\sam3.pt
```

应输出：

```text
True
```

## 3. API 设置

默认使用 Qwen/OpenAI-compatible 接口：

```text
Base URL: https://coding.dashscope.aliyuncs.com/v1
Model: qwen3.5-plus
```

脚本会在需要时提示：

```text
Enter API key for Qwen/OpenAI-compatible endpoint:
```

输入 key 时终端不显示明文，这是正常现象。

也可以提前在当前 PowerShell 窗口设置环境变量：

```powershell
$env:QWEN_BASE_URL="https://coding.dashscope.aliyuncs.com/v1"
$env:QWEN_MODEL="qwen3.5-plus"
$env:QWEN_API_KEY="你的 key"
```

注意：

- 不要把 key 写入仓库文件。
- 不要把 key 截图发给别人。
- 脚本打印命令时会隐藏敏感值。

## 4. 准备输入素材

### 4.1 视频输入

把同一批实验视频放进一个文件夹：

```text
D:\work_autel\segmentation\exp3
  1-1.mp4
  2-1.mp4
  3-1.mp4
```

规则：

- 支持 `.mp4/.avi/.mov/.mkv`。
- 视频文件名 stem 会作为 `video_id`。
- `1-1.mp4` 会生成 `dataset\JPEGImages\1-1\*.jpg`。
- 如果两个文件名规范化后冲突，脚本会报错，要求用户手动改名，不会自动加后缀。

### 4.2 图片输入

也可以输入图片文件夹。支持 `.jpg/.jpeg/.png/.bmp/.webp`。

图片有三种布局：

```text
sequence   每个子文件夹是一组图片序列
flat-one   当前文件夹所有图片作为一个伪视频序列
flat-each  当前文件夹每张图片作为独立图片处理
```

`flat-each` 还会继续询问 API 模式：

```text
shared     所有图片共用一套 Stage 1/2 任务，省 API
per-image  每张图片单独调用 Stage 1/2，结果更独立，API 更多
```

图片输入不会生成 combine 视频，只生成图片结果。

## 5. 脚本运行

### 5.0 双击启动器

如果不想每次打开终端输入命令，可以直接双击：

```text
D:\work_autel\segmentation\启动SAM3实验.bat
```

双击后会出现中文菜单：

```text
1. 新建实验：从原始视频/图片开始跑完整流程
2. 继续实验：从第一个未完成阶段继续
3. 指定阶段重跑：prepare/dryrun/stage1/stage2/scan/propagate/combine
4. 只重新生成彩色 combine 输出
5. 环境检查
6. 打开 output 输出目录
7. 打开完整使用流程文档
0. 退出
```

最常用的是：

```text
1. 新建实验
```

然后按提示输入或拖入原始视频/图片文件夹路径即可。后续 key、抽帧数、prompt 模式、dry-run
确认、combine 输出类型等交互仍然由一条龙脚本负责。

也可以把素材文件夹直接拖到 `启动SAM3实验.bat` 上，脚本会询问是否按新实验直接运行。

如果中文文件名双击异常，可以改用同目录下的英文入口：

```text
D:\work_autel\segmentation\Run_SAM3_Experiment.bat
```

双击启动器本质上仍然调用：

```text
tools\run_batch_video_pipeline.py
```

所以输出目录、参数含义和错误处理与命令行方式完全一致。

### 5.1 视频批次

最常用命令：

```powershell
cd D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution
$PY="D:\work_autel\segmentation\envs\sam3\python.exe"

& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp3 `
  --overwrite
```

或者显式写成：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  --video-dir D:\work_autel\segmentation\exp3 `
  --overwrite
```

默认输出：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp3
```

### 5.2 图片批次

如果素材是图片，仍然可以用短命令：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\picture `
  --overwrite
```

脚本会自动识别图片输入，并询问图片布局。

如果要强制指定图片输入：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  --image-dir D:\work_autel\segmentation\picture `
  --input-type image `
  --overwrite
```

## 6. 运行时交互说明

### 6.1 Stage 参数

脚本会询问：

```text
Use medium-quality default stage parameters? [Y/n]:
```

推荐直接回车，使用中等质量默认值：

```text
base_url: https://coding.dashscope.aliyuncs.com/v1
model: qwen3.5-plus
stage1_parallel: 1
stage1_max_selected_frames: 12
stage1_image_max_side: 960
stage1_image_quality: 80
stage1_image_detail: auto
stage2_parallel: 1
stage2_devices: cuda:0
propagate_device: cuda:0
```

参数含义：

```text
stage1_parallel              Stage 1 多模态模型并发数
stage1_max_selected_frames   每个视频最多送给多模态模型的抽样帧数
stage1_image_max_side        送入模型前图片最长边缩放上限
stage1_image_quality         送入模型前 JPEG 压缩质量
stage1_image_detail          OpenAI-compatible 图片细节参数，low/high/auto
stage2_parallel              SAM3-agent 并发任务数
stage2_devices               Stage 2 使用的 GPU，例如 cuda:0
propagate_device             mask propagation 使用的 GPU
```

如果显存只有 12GB 左右，建议保持：

```text
stage2_parallel: 1
stage2_devices: cuda:0
```

### 6.2 视频抽帧数量

视频输入时，脚本会先探测每个视频时长，再询问最长视频保留多少帧，以及短视频最少保留多少帧。

示例：

```text
Video duration probe:
  1. 1.mp4 duration=13.9s
  2. 2.mp4 duration=44.9s
  3. 3.mp4 duration=2m08.1s
Max frames for the longest video [recommended 120; enter 0 for no cap]:
Minimum frames for shorter videos:
```

逻辑：

- 最长视频使用用户输入的最大帧数。
- 其他视频按时长比例缩放。
- 短视频不会低于用户设置的最小帧数。
- 输入 `0` 表示不限制最大帧数。

### 6.3 Prompt 模式

抽帧或整理图片后，脚本会询问 prompt 生成模式：

```text
1. 模型自动选目标
2. 用户手动输入目标
```

模式 1：模型自动选目标。

- 用户输入目标个数。
- 用户选择代表视频，或输入 `random`。
- 多模态模型从代表视频中选出指定数量的分割目标。
- 这些 prompt 会写入 `prompt_bank.json`，并应用到同批所有视频/图片。

模式 2：用户手动输入目标。

- 支持输入一个或多个目标。
- 多个目标可用中文分号、英文分号或换行分隔。
- 例如：

```text
穿蓝色衣服的人；黑色斜挎包
```

### 6.4 Dry-run

脚本会先执行 Stage 1 dry-run。

dry-run 输出固定写入：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\<batch>\dryrun
```

每次 dry-run 前会清空旧 dry-run 数据。成功时会打印：

```text
dryrun成功
```

dry-run 只验证任务规划，不真正调用 Stage 1 生成结果。重点看：

```text
planned_tasks = 视频数 × prompt数
```

图片 `flat-each per-image` 时：

```text
planned_tasks = 图片数 × prompt数
```

### 6.5 真实 Stage 1 及后续自动阶段

dry-run 成功后，脚本会询问一次：

```text
Continue to real Stage 1? [Y/n]:
```

选择 `y` 后：

```text
Stage 1 -> Stage 2 -> scan -> propagation
```

会自动继续执行。Stage 1 成功后，后面阶段没有需要用户再次确认的必要参数。

### 6.6 Combine 可视化

mask propagation 成功后，脚本会询问：

```text
Generate colored combine outputs? [Y/n]:
```

选择 `y` 后，视频输入可选：

```text
1. picture
2. video
3. both
```

图片输入固定只生成 picture。

如果同一组里有多个目标，会继续询问：

```text
1. separate
2. separate + merged
```

推荐选 `2`。

含义：

```text
separate  每个目标单独叠加，方便检查单目标
merged    多个目标叠加到同一张图/同一个视频，不同目标不同颜色
```

默认 overlay 参数：

```text
原图权重: 1.0
彩色 mask 权重: 0.3
轮廓线: 开启
目标短标签: 开启，不超过 10 个字
```

## 7. 各阶段产物说明

以 `exp3` 为例：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp3
```

核心目录：

```text
dataset
```

由原始视频/图片整理出的数据集：

```text
dataset\JPEGImages\<video_id>\00000.jpg
dataset\meta_expressions_text_release.json
```

```text
dryrun
```

Stage 1 dry-run 结果，只用于验证任务规划。

```text
outputs
```

Stage 1 输出。每个 `<video_id>/<expression_id>.json` 里包含：

```text
target_event
object_name
best_frame
discriminative_description
actual_frame_filename
actual_frame_index
```

```text
agent_output_qwen
```

Stage 2 SAM3-agent 输出。重点看：

```text
pred.json
pred.png
history.json
input_meta.json
```

如果 seed mask 错了，应优先检查这里。

```text
mask_output
```

传播后的黑白 mask 输出。最终机器可读结果主要在：

```text
mask_output\exp_qwen_initial\<video_id>\<expression_id>\merge_mask\*.png
```

其中 PNG 是黑白 mask，不是彩色图。

```text
combine
```

原图/视频和 mask 叠加后的可视化结果：

```text
combine\picture\separate\...
combine\picture\merged\...
combine\video\separate\...
combine\video\merged\...
```

如果多个 prompt 各自产生一个目标，合并总览通常在：

```text
combine\picture\merged\exp_qwen_initial\<video_id>\all_targets
combine\video\merged\exp_qwen_initial\<video_id>\all_targets.mp4
```

```text
reports
```

坏例扫描和汇总报告。

```text
logs
```

每个阶段的运行日志。

```text
pipeline_state.json
pipeline_summary.json
```

记录各阶段是否成功、输入输出路径和任务统计。

## 8. 如何判断实验是否成功

至少检查以下内容：

1. 环境检查通过。

```text
torch.cuda.is_available() == True
sam3.pt 存在
sam3 可导入
```

2. dry-run 成功。

```text
dryrun成功
planned_tasks 数量符合预期
```

3. Stage 1 成功。

```text
outputs\batch_qa_qwen\run_summary.json
success_count > 0
error_count == 0
```

4. Stage 2 成功。

```text
agent_output_qwen\sam3_agent\qwen3.5-plus\...\pred.json
```

5. mask propagation 成功。

```text
mask_output\exp_qwen_initial\...\merge_mask\*.png
```

6. combine 可视化正确。

```text
combine\picture 或 combine\video 中目标颜色、轮廓和标签正常
```

## 9. 继续、重跑和局部修复

### 9.1 继续未完成批次

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp3 `
  --resume
```

脚本会从第一个未成功阶段继续。

### 9.2 从指定阶段重跑

从 Stage 2 开始重跑：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp3 `
  --start-stage stage2 `
  --overwrite
```

从 combine 开始重跑：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp3 `
  --start-stage combine `
  --overwrite
```

### 9.3 什么时候要从 Stage 2 重跑

如果 combine 里 label 是对的，但 mask 分错了，例如：

```text
label: 黑色斜挎包
mask: 整个人
```

说明错误已经发生在 Stage 2 seed mask。只重跑 combine 没用，应从 Stage 2 开始覆盖重跑。

当前 Stage 2 默认使用：

```text
--prompt-source object_focused
```

这个模式会把描述中的人、衣服、背景作为定位参考，而不是分割目标，能减少“包、瓶子、帽子、手机”等附属物被分割成人的错误。

## 10. 单独运行 combine

如果已经有 `mask_output`，只想重新生成彩色叠加图/视频：

```powershell
$RUN="D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp3"

& $PY tools\render_mask_combine.py `
  --run-root $RUN `
  --exp-name exp_qwen_initial `
  --mode both `
  --strategy separate_merged `
  --overwrite
```

只生成图片：

```powershell
& $PY tools\render_mask_combine.py `
  --run-root $RUN `
  --mode picture `
  --strategy separate_merged `
  --overwrite
```

关闭轮廓线：

```powershell
& $PY tools\render_mask_combine.py `
  --run-root $RUN `
  --mode picture `
  --no-outline `
  --overwrite
```

## 11. 常见问题

### 11.1 Connection error

可能原因：

- 当前网络不能访问模型服务。
- 需要连接公司内网。
- base URL 写错。
- 证书或代理问题。

处理：

- 先用最小 API 请求测试 key 和 endpoint。
- 确认 `base_url` 和 key 来自同一个服务商。
- 如果公司接口要求内网，需在内网电脑运行，或打包素材和仓库到内网电脑。

### 11.2 401 invalid api key

说明 key 和当前 base URL 不匹配，或 key 本身无效。

典型情况：

- Google Gemini 官方 key 不能直接用于第三方 OpenAI-compatible relay。
- DashScope key 要配 DashScope/Bailian 对应 base URL。

处理：

- 核对公司给的“验证命令参考”中的 URL。
- 不要混用不同服务商的 key 和 base URL。

### 11.3 `best_frame out of range`

图片输入或抽样帧很少时，模型可能返回超出抽样帧范围的秒数。当前 Stage 1 已加入容错，会映射到最接近的合法帧。

如果仍出现问题：

- 降低 prompt 歧义。
- 增加 `stage1_max_selected_frames`。
- 对图片输入优先使用 `flat-each per-image`。

### 11.4 Stage 2 里中文乱码或 `Generated text is None`

Windows PowerShell 默认编码可能导致子进程输出异常。当前脚本已经设置：

```text
PYTHONUTF8=1
PYTHONIOENCODING=utf-8
```

并且 Stage 2 日志输出已经改为 UTF-8。若仍遇到问题，优先查看：

```text
output\<batch>\logs\stage2.log
```

### 11.5 `Failed to find CUDA`

如果只是 `triton-windows` 的 warning，而 `torch.cuda.is_available()` 为 `True`，且实际 Stage 2 能继续运行，通常不是阻塞问题。

真正需要关注的是：

```powershell
& $PY -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 11.6 mask 是人，但目标是包/瓶子/帽子

原因通常是 Stage 2 seed prompt 把参照人物写成了句子主语。

当前默认 `object_focused` 已经修正该类问题。旧批次需要从 Stage 2 重新跑：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp3 `
  --start-stage stage2 `
  --overwrite
```

## 12. 推荐给新使用者的最短流程

1. 把素材放进一个文件夹：

```text
D:\work_autel\segmentation\exp_new
```

2. 打开 PowerShell：

```powershell
cd D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution
$PY="D:\work_autel\segmentation\envs\sam3\python.exe"
```

3. 运行：

```powershell
& $PY tools\run_batch_video_pipeline.py `
  D:\work_autel\segmentation\exp_new `
  --overwrite
```

4. 交互中推荐选择：

```text
Use medium-quality default stage parameters? 直接回车
Prompt 模式: 第一次建议手动输入目标
dryrun 成功后 Continue to real Stage 1: y
Generate colored combine outputs: y
Combine mode: both
Combine strategy: separate + merged
```

5. 查看最终结果：

黑白 mask：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp_new\mask_output\exp_qwen_initial
```

彩色叠加图/视频：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp_new\combine
```

实验汇总：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\exp_new\pipeline_summary.json
```

## 13. 删除和归档

实验输出可以按批次删除：

```text
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\output\<batch>
```

不要删除：

```text
D:\work_autel\segmentation\envs\sam3
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\checkpoints\sam3.pt
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\sam3_official
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\stage1
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\stage2
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\stage3
D:\work_autel\segmentation\CVPRW26-MeViSv2TrackSolution\tools
```

原始素材文件夹是否删除取决于是否还需要复现实验。建议至少保留原始素材和 `pipeline_summary.json`。
