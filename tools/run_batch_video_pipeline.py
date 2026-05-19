from __future__ import annotations

import argparse
import codecs
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage_common import iter_batch_json_tasks  # noqa: E402

DEFAULT_OUTPUT_ROOT = Path(os.environ.get("SAM3_OUTPUT_ROOT", REPO_ROOT / "output"))
DEFAULT_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"
DEFAULT_MODEL = "qwen3.5-plus"
STAGES = ("prepare", "dryrun", "stage1", "stage2", "scan", "propagate", "combine")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CANCEL_EXIT_CODE = 10
API_KEY_ENV_NAMES = (
    "ARK_API_KEY",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWEN_API_KEY",
    "SAM3_AGENT_API_KEY",
)
SECRET_PATTERNS = (
    re.compile(r"(?i)(Authorization:\s*Bearer\s+)[^\s\"']+"),
    re.compile(r"(?i)(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+"),
    re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9._-]+"),
)


class UserCancelled(RuntimeError):
    pass


def is_cancel_input(text: str | None) -> bool:
    return (text or "").strip().lower() in {"0", "b", "back", "q", "quit", "cancel"}


def cancel_hint(prompt: str) -> str:
    return f"{prompt}，输入 0 返回上一级"


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the custom SAM3 pipeline from raw videos/images to propagated masks."
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        help="Folder containing raw videos or images. The script auto-detects the source type.",
    )
    parser.add_argument("--video-dir", help="Folder containing raw video files")
    parser.add_argument("--image-dir", help="Folder containing raw image files or image-sequence folders")
    parser.add_argument(
        "--input-type",
        choices=("auto", "video", "image"),
        default="auto",
        help="Input source type. Defaults to auto based on --video-dir/--image-dir.",
    )
    parser.add_argument(
        "--image-layout",
        choices=("sequence", "flat-one", "flat-each"),
        help="How to group image inputs. If omitted for --image-dir, the prepare script asks.",
    )
    parser.add_argument(
        "--flat-each-api-mode",
        choices=("shared", "per-image"),
        help="For flat-each only: share one API task set or run one API task set per image.",
    )
    parser.add_argument("--prepare-max-frames", type=int, help="Longest-video frame cap for prepare")
    parser.add_argument("--prepare-min-frames", type=int, help="Shorter-video minimum frame cap for prepare")
    parser.add_argument("--prepare-no-frame-cap", action="store_true", help="Disable prepare frame cap")
    parser.add_argument(
        "--prompt-mode",
        choices=("auto", "manual"),
        help="Prepare prompt mode",
    )
    parser.add_argument("--manual-prompts", help="Manual prompts separated by semicolon or newline")
    parser.add_argument("--auto-target-count", type=int, help="Auto prompt target count")
    parser.add_argument("--auto-representative", help="Auto prompt representative selector")
    parser.add_argument(
        "--auto-continue-after-dryrun",
        action="store_true",
        help="Continue to real Stage 1 automatically after a successful dry-run.",
    )
    parser.add_argument(
        "--combine-decision",
        choices=("yes", "no"),
        help="Non-interactive combine decision. Omit to ask interactively.",
    )
    parser.add_argument(
        "--combine-mode",
        choices=("picture", "video", "both"),
        help="Non-interactive combine output mode for video inputs.",
    )
    parser.add_argument(
        "--combine-strategy",
        choices=("separate", "separate_merged"),
        help="Non-interactive combine strategy for multi-object groups.",
    )
    parser.add_argument(
        "--run-root",
        help=(
            "Experiment output root. Defaults to "
            r"<repo>\output\<source-folder-name>. Override with SAM3_OUTPUT_ROOT or --run-root."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite outputs when each stage supports it")
    parser.add_argument(
        "--start-stage",
        choices=STAGES,
        default="prepare",
        help="Start from a specific stage; earlier stage outputs must already exist",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from the first unfinished stage")
    parser.add_argument(
        "--default-stage-params",
        action="store_true",
        help="Use medium-quality default stage parameters without asking.",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible base URL")
    parser.add_argument("--model", help="OpenAI-compatible model name")
    parser.add_argument("--stage1-parallel", type=int, help="Stage 1 parallel request count")
    parser.add_argument("--stage1-max-selected-frames", type=int, help="Stage 1 max sampled frames per task")
    parser.add_argument("--stage1-image-max-side", type=int, help="Stage 1 max image side")
    parser.add_argument("--stage1-image-quality", type=int, help="Stage 1 JPEG image quality")
    parser.add_argument(
        "--stage1-image-detail",
        choices=("low", "high", "auto"),
        help="Stage 1 image detail hint",
    )
    parser.add_argument("--stage2-parallel", type=int, help="Stage 2 SAM3-agent parallel count")
    parser.add_argument("--stage2-devices", help="Stage 2 devices, e.g. cuda:0")
    parser.add_argument("--propagate-device", help="Mask propagation device")
    parser.add_argument(
        "--accept-existing-api-key",
        action="store_true",
        help="Use an API key already present in the environment without asking again.",
    )
    return parser.parse_args()


def safe_name(text: str) -> str:
    keep = []
    for ch in text.strip():
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    out = "".join(keep).strip("._")
    return out or "batch_video_experiment"


def resolve_run_root(video_dir: Path, run_root_arg: str | None) -> Path:
    if run_root_arg:
        return Path(run_root_arg).resolve()
    return (DEFAULT_OUTPUT_ROOT / safe_name(video_dir.name)).resolve()


def dir_has_direct_ext(path: Path, exts: set[str]) -> bool:
    return path.is_dir() and any(item.is_file() and item.suffix.lower() in exts for item in path.iterdir())


def dir_has_image_input(path: Path) -> bool:
    if dir_has_direct_ext(path, IMAGE_EXTS):
        return True
    if not path.is_dir():
        return False
    return any(
        child.is_dir() and dir_has_direct_ext(child, IMAGE_EXTS)
        for child in path.iterdir()
    )


def resolve_source(args: argparse.Namespace) -> tuple[str, Path]:
    source_dir = Path(args.source_dir).expanduser().resolve() if args.source_dir else None
    video_dir = Path(args.video_dir).expanduser().resolve() if args.video_dir else None
    image_dir = Path(args.image_dir).expanduser().resolve() if args.image_dir else None
    provided = [item for item in (source_dir, video_dir, image_dir) if item is not None]
    if len(provided) > 1:
        raise ValueError("Use only one source argument: positional source_dir, --video-dir, or --image-dir")

    if args.input_type == "video":
        if image_dir is not None:
            raise ValueError("--input-type video cannot be used with --image-dir")
        chosen = video_dir or source_dir
        if chosen is None:
            raise ValueError("A source folder is required for --input-type video")
        return "video", chosen
    if args.input_type == "image":
        if video_dir is not None:
            raise ValueError("--input-type image cannot be used with --video-dir")
        chosen = image_dir or source_dir
        if chosen is None:
            raise ValueError("A source folder is required for --input-type image")
        return "image", chosen

    if source_dir is not None:
        if dir_has_direct_ext(source_dir, VIDEO_EXTS):
            return "video", source_dir
        if dir_has_image_input(source_dir):
            return "image", source_dir
        return "video", source_dir
    if video_dir is not None:
        if dir_has_image_input(video_dir) and not dir_has_direct_ext(video_dir, VIDEO_EXTS):
            print("No video files found, but image files were detected; treating --video-dir as image input.")
            return "image", video_dir
        return "video", video_dir
    if image_dir is not None:
        return "image", image_dir
    raise ValueError("One of --video-dir or --image-dir is required")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_rmtree(path: Path, allowed_root: Path | None = None) -> None:
    target = path.resolve()
    allowed_root = (allowed_root or DEFAULT_OUTPUT_ROOT).resolve()
    if target == allowed_root or allowed_root not in target.parents:
        raise RuntimeError(f"Refusing to delete outside output root: {target}")
    if len(target.parts) <= len(allowed_root.parts):
        raise RuntimeError(f"Refusing to delete unsafe path: {target}")
    shutil.rmtree(target)


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def state_path(run_root: Path) -> Path:
    return run_root / "pipeline_state.json"


def summary_path(run_root: Path) -> Path:
    return run_root / "pipeline_summary.json"


def load_state(run_root: Path) -> dict[str, Any]:
    path = state_path(run_root)
    if not path.exists():
        return {"stages": {}}
    return read_json(path)


def update_state(run_root: Path, stage: str, status: str, details: dict[str, Any] | None = None) -> None:
    state = load_state(run_root)
    state.setdefault("stages", {})[stage] = {
        "status": status,
        "updated_at": timestamp(),
        "details": details or {},
    }
    write_json(state_path(run_root), state)


def first_unfinished_stage(run_root: Path) -> str:
    state = load_state(run_root)
    for stage in STAGES:
        if state.get("stages", {}).get(stage, {}).get("status") != "success":
            return stage
    return STAGES[-1]


def all_stages_success(run_root: Path) -> bool:
    state = load_state(run_root)
    return all(state.get("stages", {}).get(stage, {}).get("status") == "success" for stage in STAGES)


def stage_index(stage: str) -> int:
    return STAGES.index(stage)


def should_run(stage: str, start_stage: str) -> bool:
    return stage_index(stage) >= stage_index(start_stage)


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{cancel_hint(prompt)} {suffix}: ").strip().lower()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please enter y or n.")


def ask_text(prompt: str, default: str) -> str:
    raw = input(f"{cancel_hint(prompt)} [{default}]: ").strip()
    if is_cancel_input(raw):
        raise UserCancelled()
    return raw or default


def ask_int(prompt: str, default: int) -> int:
    while True:
        raw = input(f"{cancel_hint(prompt)} [{default}]: ").strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            print("Please enter an integer.")


def ask_choice(prompt: str, choices: dict[str, str], default: str) -> str:
    while True:
        print(prompt)
        for key, label in choices.items():
            print(f"{key}. {label}")
        print("0. 返回上一级")
        raw = input(f"Choose [{default}]: ").strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw:
            return choices[default]
        if raw in choices:
            return choices[raw]
        if raw in choices.values():
            return raw
        print(f"Please choose one of: {', '.join(choices)}")


def configure_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    extra_paths = [
        REPO_ROOT / "sam3_official",
    ]
    current = env.get("PYTHONPATH", "")
    parts = [str(path) for path in extra_paths if path.exists()]
    if current:
        parts.append(current)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    for path in reversed(parts):
        if path and path not in sys.path:
            sys.path.insert(0, path)
    return env


def redact_command(cmd: list[str]) -> str:
    redacted: list[str] = []
    hide_next = False
    for part in cmd:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        redacted.append(part)
        if part in {"--api-key", "--key", "--token"}:
            hide_next = True
    return redact_text(" ".join(redacted))


def redact_text(text: str) -> str:
    redacted = text
    redacted = SECRET_PATTERNS[0].sub(r"\1<redacted>", redacted)
    redacted = SECRET_PATTERNS[1].sub(r"\1<redacted>", redacted)
    redacted = SECRET_PATTERNS[2].sub("sk-<redacted>", redacted)
    return redacted


def check_environment(env: dict[str, str]) -> None:
    print("Checking environment...")
    print(f"  python: {sys.executable}")
    print(f"  PYTHONPATH: {env.get('PYTHONPATH', '')}")

    missing = []
    required_modules = (
        "_socket",
        "_ctypes",
        "torch",
        "cv2",
        "openai",
        "pycocotools",
        "matplotlib",
        "iopath",
        "ftfy",
        "regex",
        "einops",
        "decord",
        "psutil",
        "PIL",
        "sam3",
    )
    for module_name in required_modules:
        try:
            __import__(module_name)
            print(f"  import {module_name}: ok")
        except Exception as exc:
            missing.append(f"{module_name}: {type(exc).__name__}: {exc}")

    checkpoint = REPO_ROOT / "checkpoints" / "sam3.pt"
    if checkpoint.exists():
        print(f"  checkpoint: {checkpoint}")
    else:
        missing.append(f"missing checkpoint: {checkpoint}")

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"  torch cuda available: {cuda_available}")
        if cuda_available:
            print(f"  cuda device 0: {torch.cuda.get_device_name(0)}")
    except Exception:
        pass

    if missing:
        raise RuntimeError("Environment check failed:\n" + "\n".join(f"  {item}" for item in missing))


def find_existing_api_key(env: dict[str, str]) -> tuple[str, str] | None:
    for env_name in API_KEY_ENV_NAMES:
        value = env.get(env_name)
        if value:
            return value, env_name
    return None


def set_api_key_env(env: dict[str, str], key: str) -> None:
    env["ARK_API_KEY"] = key
    env["QWEN_API_KEY"] = key
    env["SAM3_AGENT_API_KEY"] = key
    env["DASHSCOPE_API_KEY"] = env.get("DASHSCOPE_API_KEY") or key


def child_env(env: dict[str, str], api_env_names: tuple[str, ...] = ()) -> dict[str, str]:
    child = env.copy()
    existing = find_existing_api_key(env)
    key = existing[0] if existing else ""
    for name in API_KEY_ENV_NAMES:
        child.pop(name, None)
    for name in api_env_names:
        if key:
            child[name] = key
    return child


def ensure_api_key(env: dict[str, str], accept_existing: bool = False) -> None:
    existing = find_existing_api_key(env)
    if existing:
        key, env_name = existing
        if accept_existing or env.get("SAM3_ACCEPT_EXISTING_API_KEY") == "1":
            set_api_key_env(env, key)
            print(f"Using existing API key from {env_name}.", flush=True)
            return
        if ask_yes_no(f"Use existing {env_name} for auto prompt discovery and later stages?", default=True):
            set_api_key_env(env, key)
            env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY") or key
            return

    key = getpass.getpass("请输入 Qwen/OpenAI-compatible API key（输入 0 返回上一级；输入内容会隐藏）: ").strip()
    if is_cancel_input(key):
        raise UserCancelled()
    if not key:
        raise RuntimeError("API key is empty")
    set_api_key_env(env, key)
    print("API key 已接收，继续执行。", flush=True)


def default_stage_params() -> dict[str, Any]:
    return {
        "base_url": DEFAULT_BASE_URL,
        "model": DEFAULT_MODEL,
        "stage1_parallel": 1,
        "stage1_max_selected_frames": 12,
        "stage1_image_max_side": 960,
        "stage1_image_quality": 80,
        "stage1_image_detail": "auto",
        "stage2_parallel": 1,
        "stage2_devices": "cuda:0",
        "propagate_device": "cuda:0",
    }


def stage_param_overrides(args: argparse.Namespace) -> dict[str, Any]:
    mapping = {
        "base_url": "base_url",
        "model": "model",
        "stage1_parallel": "stage1_parallel",
        "stage1_max_selected_frames": "stage1_max_selected_frames",
        "stage1_image_max_side": "stage1_image_max_side",
        "stage1_image_quality": "stage1_image_quality",
        "stage1_image_detail": "stage1_image_detail",
        "stage2_parallel": "stage2_parallel",
        "stage2_devices": "stage2_devices",
        "propagate_device": "propagate_device",
    }
    return {
        target: value
        for attr, target in mapping.items()
        if (value := getattr(args, attr, None)) is not None
    }


def collect_params(use_defaults: bool = False, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    params = default_stage_params()
    overrides = overrides or {}
    params.update(overrides)
    if overrides:
        return params
    if use_defaults:
        return params
    if ask_yes_no("是否使用中等质量默认 stage 参数?", default=True):
        return params

    params["base_url"] = ask_text("Base URL", params["base_url"])
    params["model"] = ask_text("模型", params["model"])
    params["stage1_parallel"] = ask_int("Stage 1 并发数", params["stage1_parallel"])
    params["stage1_max_selected_frames"] = ask_int(
        "Stage 1 每个视频最多送入模型的抽样帧数",
        params["stage1_max_selected_frames"],
    )
    params["stage1_image_max_side"] = ask_int("Stage 1 图片最长边", params["stage1_image_max_side"])
    params["stage1_image_quality"] = ask_int("Stage 1 JPEG 图片质量", params["stage1_image_quality"])
    params["stage1_image_detail"] = ask_text("Stage 1 图片细节等级 low/high/auto", params["stage1_image_detail"])
    params["stage2_parallel"] = ask_int("Stage 2 SAM3-agent 并发数", params["stage2_parallel"])
    params["stage2_devices"] = ask_text("Stage 2 使用设备", params["stage2_devices"])
    params["propagate_device"] = ask_text("Mask propagation 使用设备", params["propagate_device"])
    return params


def run_interactive_command(cmd: list[str], env: dict[str, str]) -> int:
    print("Running:")
    print("  " + redact_command(cmd))
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode


def run_streamed_command(cmd: list[str], env: dict[str, str], log_path: Path) -> int:
    print("Running:")
    print("  " + redact_command(cmd))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        current_line = ""
        last_was_carriage = False

        def emit(text: str) -> None:
            nonlocal current_line, last_was_carriage
            text = redact_text(text)
            for ch in text:
                log.write(ch)
                if ch == "\r":
                    sys.stdout.write("\r" + current_line + "\x1b[K")
                    sys.stdout.flush()
                    current_line = ""
                    last_was_carriage = True
                elif ch == "\n":
                    if last_was_carriage:
                        sys.stdout.write("\n")
                    else:
                        sys.stdout.write(current_line + "\n")
                    sys.stdout.flush()
                    current_line = ""
                    last_was_carriage = False
                else:
                    current_line += ch
                    last_was_carriage = False

        read_chunk = proc.stdout.read1 if hasattr(proc.stdout, "read1") else proc.stdout.read
        for chunk in iter(lambda: read_chunk(4096), b""):
            emit(decoder.decode(chunk))
            log.flush()
        tail = decoder.decode(b"", final=True)
        if tail:
            emit(tail)
        if current_line:
            sys.stdout.write(current_line)
            sys.stdout.flush()
        return proc.wait()


def prepare_paths(run_root: Path) -> dict[str, Path]:
    return {
        "dataset": run_root / "dataset",
        "meta": run_root / "dataset" / "meta_expressions_text_release.json",
        "dryrun": run_root / "dryrun",
        "dryrun_batch": run_root / "dryrun" / "stage1_batch_qa_qwen",
        "batch": run_root / "outputs" / "batch_qa_qwen",
        "agent": run_root / "agent_output_qwen",
        "report": run_root / "reports" / "qwen_initial_scan.json",
        "mask": run_root / "mask_output",
        "combine": run_root / "combine",
        "logs": run_root / "logs",
    }


def load_prepare_summary(run_root: Path) -> dict[str, Any]:
    path = run_root / "prepare_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Prepare summary not found: {path}")
    return read_json(path)


def stage_prepare(
    source_type: str,
    source_dir: Path,
    run_root: Path,
    env: dict[str, str],
    overwrite: bool,
    params: dict[str, Any],
    image_layout: str | None,
    flat_each_api_mode: str | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "prepare_batch_video_experiment.py"),
        "--run-root",
        str(run_root),
        "--base-url",
        params["base_url"],
        "--model",
        params["model"],
    ]
    if source_type == "image":
        cmd.extend(["--image-dir", str(source_dir), "--input-type", "image"])
        if image_layout:
            cmd.extend(["--image-layout", image_layout])
        if flat_each_api_mode:
            cmd.extend(["--flat-each-api-mode", flat_each_api_mode])
    else:
        cmd.extend(["--video-dir", str(source_dir), "--input-type", "video"])
        if args.prepare_no_frame_cap:
            cmd.append("--no-frame-cap")
        elif args.prepare_max_frames is not None:
            cmd.extend(["--max-frames", str(args.prepare_max_frames)])
            if args.prepare_min_frames is not None:
                cmd.extend(["--min-frames", str(args.prepare_min_frames)])
    if args.prompt_mode:
        cmd.extend(["--prompt-mode", args.prompt_mode])
    if args.manual_prompts:
        cmd.extend(["--manual-prompts", args.manual_prompts])
    if args.auto_target_count is not None:
        cmd.extend(["--auto-target-count", str(args.auto_target_count)])
    if args.auto_representative:
        cmd.extend(["--auto-representative", args.auto_representative])
    if overwrite:
        cmd.append("--overwrite")
    rc = run_interactive_command(cmd, env)
    if rc == CANCEL_EXIT_CODE:
        raise UserCancelled()
    if rc != 0:
        raise RuntimeError(f"prepare failed with exit code {rc}")
    summary = load_prepare_summary(run_root)
    update_state(run_root, "prepare", "success", summary)
    return summary


def build_stage1_command(paths: dict[str, Path], params: dict[str, Any], output_dir: Path, dry_run: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "stage1.batch_ark_video_qa",
        "--meta-json",
        str(paths["meta"]),
        "--dataset-root",
        str(paths["dataset"]),
        "--output-dir",
        str(output_dir),
        "--error-dir",
        str(output_dir / "_errors"),
        "--base-url",
        params["base_url"],
        "--model",
        params["model"],
        "--parallel",
        str(params["stage1_parallel"]),
        "--max-selected-frames",
        str(params["stage1_max_selected_frames"]),
        "--image-max-side",
        str(params["stage1_image_max_side"]),
        "--image-quality",
        str(params["stage1_image_quality"]),
        "--image-detail",
        params["stage1_image_detail"],
    ]
    if dry_run:
        cmd.append("--dry-run")
    else:
        cmd.append("--overwrite")
    return cmd


def validate_stage1_summary(path: Path, expected_tasks: int, *, dry_run: bool) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    summary = read_json(path)
    if summary.get("dry_run") is not dry_run:
        raise RuntimeError(f"Unexpected dry_run value in {path}: {summary.get('dry_run')}")
    if int(summary.get("total_tasks", -1)) != expected_tasks:
        raise RuntimeError(
            f"Unexpected total_tasks in {path}: {summary.get('total_tasks')} != {expected_tasks}"
        )
    if not dry_run:
        success_count = int(summary.get("success_count", 0))
        skip_count = int(summary.get("skip_count", 0))
        error_count = int(summary.get("error_count", 0))
        if error_count != 0 or success_count + skip_count != expected_tasks:
            raise RuntimeError(
                f"Stage 1 incomplete: success={success_count}, skip={skip_count}, "
                f"error={error_count}, expected={expected_tasks}"
            )
    return summary


def stage_dryrun(run_root: Path, paths: dict[str, Path], env: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    prepare_summary = load_prepare_summary(run_root)
    expected_tasks = int(prepare_summary["planned_stage1_tasks"])
    if paths["dryrun"].exists():
        safe_rmtree(paths["dryrun"], paths["run_root"])
    paths["dryrun"].mkdir(parents=True, exist_ok=True)
    cmd = build_stage1_command(paths, params, paths["dryrun_batch"], dry_run=True)
    rc = run_streamed_command(cmd, env, paths["logs"] / "stage1_dryrun.log")
    if rc != 0:
        print("dryrun失败")
        raise RuntimeError(f"stage1 dry-run failed with exit code {rc}")
    summary = validate_stage1_summary(paths["dryrun_batch"] / "run_summary.json", expected_tasks, dry_run=True)
    print("dryrun成功")
    update_state(run_root, "dryrun", "success", summary)
    return summary


def stage_stage1(run_root: Path, paths: dict[str, Path], env: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    prepare_summary = load_prepare_summary(run_root)
    expected_tasks = int(prepare_summary["planned_stage1_tasks"])
    cmd = build_stage1_command(paths, params, paths["batch"], dry_run=False)
    rc = run_streamed_command(cmd, env, paths["logs"] / "stage1.log")
    if rc != 0:
        raise RuntimeError(f"Stage 1 failed with exit code {rc}; see {paths['batch'] / '_errors'}")
    summary = validate_stage1_summary(paths["batch"] / "run_summary.json", expected_tasks, dry_run=False)
    print("Stage 1 成功")
    update_state(run_root, "stage1", "success", summary)
    return summary


def stage_stage2(
    run_root: Path,
    paths: dict[str, Path],
    env: dict[str, str],
    params: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "stage2.batch_run_sam3_agent_from_outputs",
        "--batch-root",
        str(paths["batch"]),
        "--dataset-root",
        str(paths["dataset"]),
        "--output-root",
        str(paths["agent"]),
        "--sam3-official-root",
        "sam3_official",
        "--checkpoint",
        "checkpoints/sam3.pt",
        "--base-url",
        params["base_url"],
        "--model",
        params["model"],
        "--parallel",
        str(params["stage2_parallel"]),
        "--devices",
        params["stage2_devices"],
        "--prompt-source",
        "object_focused",
    ]
    if overwrite:
        cmd.append("--overwrite")
    rc = run_streamed_command(cmd, env, paths["logs"] / "stage2.log")
    if rc != 0:
        raise RuntimeError(f"Stage 2 failed with exit code {rc}")
    pred_count = len(list(paths["agent"].glob(f"sam3_agent/{params['model']}/*/*/*_obj_*/pred.json")))
    details = {"pred_json_count": pred_count, "agent_root": str(paths["agent"])}
    print(f"Stage 2 成功，pred.json 数量: {pred_count}")
    update_state(run_root, "stage2", "success", details)
    return details


def stage_scan(run_root: Path, paths: dict[str, Path], env: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "stage3.scan_agent_badcases",
        "--batch-root",
        str(paths["batch"]),
        "--agent-root",
        str(paths["agent"] / "sam3_agent" / params["model"]),
        "--output-json",
        str(paths["report"]),
    ]
    rc = run_streamed_command(cmd, env, paths["logs"] / "scan.log")
    if rc != 0:
        raise RuntimeError(f"badcase scan failed with exit code {rc}")
    report = read_json(paths["report"])
    print(
        "Scan 完成: "
        f"bad_group_count={report.get('bad_group_count')}, "
        f"object_badcase_count={report.get('object_badcase_count')}, "
        f"overlap_badcase_count={report.get('overlap_badcase_count')}"
    )
    update_state(run_root, "scan", "success", report)
    return report


def stage_propagate(run_root: Path, paths: dict[str, Path], env: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "stage2.generate_sam3_masks_from_agent",
        "--agent-root",
        str(paths["agent"] / "sam3_agent" / params["model"]),
        "--dataset-root",
        str(paths["dataset"]),
        "--mask-root",
        str(paths["mask"]),
        "--exp-name",
        "exp_qwen_initial",
        "--sam3-official-root",
        "sam3_official",
        "--checkpoint",
        "checkpoints/sam3.pt",
        "--device",
        params["propagate_device"],
        "--overwrite",
    ]
    rc = run_streamed_command(cmd, env, paths["logs"] / "propagate.log")
    if rc != 0:
        raise RuntimeError(f"mask propagation failed with exit code {rc}")
    validation = validate_masks(paths["dataset"], paths["batch"], paths["mask"] / "exp_qwen_initial")
    if validation["issue_count"]:
        raise RuntimeError(f"Mask validation failed: {validation['issues']}")
    validation["flat_each_aggregation"] = aggregate_flat_each_per_image_masks(
        run_root,
        paths,
        "exp_qwen_initial",
        overwrite=True,
    )
    print("Mask propagation 成功")
    update_state(run_root, "propagate", "success", validation)
    return validation


def load_manifest(run_root: Path) -> dict[str, Any]:
    path = run_root / "video_manifest.json"
    if not path.exists():
        return {}
    return read_json(path)


def is_image_source(run_root: Path) -> bool:
    return load_manifest(run_root).get("source_type") == "image"


def is_flat_each_per_image(run_root: Path) -> bool:
    manifest = load_manifest(run_root)
    return (
        manifest.get("source_type") == "image"
        and manifest.get("image_layout") == "flat-each"
        and manifest.get("flat_each_api_mode") == "per-image"
    )


def aggregate_flat_each_per_image_masks(
    run_root: Path,
    paths: dict[str, Path],
    exp_name: str,
    *,
    overwrite: bool,
) -> dict[str, Any]:
    if not is_flat_each_per_image(run_root):
        return {"enabled": False}

    manifest = load_manifest(run_root)
    display_groups = manifest.get("display_groups") or []
    final_root = paths["mask"] / exp_name
    copied_object_masks = 0
    copied_merge_masks = 0
    aggregate_groups = []

    for group in display_groups:
        display_group = group["display_group"]
        target_group_root = final_root / display_group
        if target_group_root.exists() and overwrite:
            safe_rmtree(target_group_root, final_root)
        target_group_root.mkdir(parents=True, exist_ok=True)

        for member in group.get("members", []):
            source_video_id = member["video_id"]
            display_frame_name = member["display_frame_name"]
            display_stem = Path(display_frame_name).stem
            internal_stem = Path(member.get("internal_frame_name") or "00000.jpg").stem
            source_video_root = final_root / source_video_id
            if not source_video_root.exists():
                continue

            for expression_dir in sorted([p for p in source_video_root.iterdir() if p.is_dir()], key=lambda p: p.name):
                json_id = expression_dir.name
                target_expr_dir = target_group_root / json_id

                source_merge = expression_dir / "merge_mask" / f"{internal_stem}.png"
                if source_merge.exists():
                    target_merge = target_expr_dir / "merge_mask" / f"{display_stem}.png"
                    target_merge.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_merge, target_merge)
                    copied_merge_masks += 1

                for object_dir in sorted(expression_dir.iterdir(), key=lambda p: p.name):
                    if not object_dir.is_dir() or object_dir.name == "merge_mask" or "_obj_" not in object_dir.name:
                        continue
                    source_mask = object_dir / f"{internal_stem}.png"
                    if not source_mask.exists():
                        continue
                    target_obj_dir = target_expr_dir / object_dir.name
                    target_obj_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_mask, target_obj_dir / f"{display_stem}.png")
                    copied_object_masks += 1

                    source_meta = object_dir / "propagation_meta.json"
                    target_meta = target_obj_dir / "propagation_meta.json"
                    if source_meta.exists() and not target_meta.exists():
                        try:
                            meta = read_json(source_meta)
                        except Exception:
                            meta = {}
                        meta.update(
                            {
                                "video_id": display_group,
                                "aggregated_from_video_id": source_video_id,
                                "display_frame_name": display_frame_name,
                                "source_image": member.get("source_image"),
                                "source_path": member.get("source_path"),
                            }
                        )
                        write_json(target_meta, meta)

        aggregate_groups.append(display_group)

    details = {
        "enabled": True,
        "display_groups": aggregate_groups,
        "copied_object_masks": copied_object_masks,
        "copied_merge_masks": copied_merge_masks,
    }
    write_json(run_root / "flat_each_aggregation_summary.json", details)
    return details


def combine_object_counts(final_root: Path) -> list[int]:
    counts = []
    if not final_root.exists():
        return counts
    for video_dir in sorted(final_root.iterdir()):
        if not video_dir.is_dir():
            continue
        video_object_count = 0
        for expression_dir in sorted(video_dir.iterdir()):
            if not expression_dir.is_dir():
                continue
            object_count = len(
                [
                    path
                    for path in expression_dir.iterdir()
                    if path.is_dir() and path.name != "merge_mask" and "_obj_" in path.name
                ]
            )
            if object_count:
                counts.append(object_count)
                video_object_count += object_count
        if video_object_count:
            counts.append(video_object_count)
    return counts


def stage_combine(
    run_root: Path,
    paths: dict[str, Path],
    env: dict[str, str],
    overwrite: bool,
    *,
    combine_decision: str | None,
    combine_mode: str | None,
    combine_strategy: str | None,
) -> dict[str, Any]:
    exp_name = "exp_qwen_initial"
    aggregation = aggregate_flat_each_per_image_masks(run_root, paths, exp_name, overwrite=True)
    should_combine = combine_decision == "yes" if combine_decision else ask_yes_no(
        "Generate colored combine outputs?",
        default=True,
    )
    if not should_combine:
        details = {"skipped": True, "combine_root": str(paths["combine"]), "flat_each_aggregation": aggregation}
        update_state(run_root, "combine", "success", details)
        return details

    if is_image_source(run_root):
        mode = "picture"
        print("Image input detected; combine output mode is picture only.")
    elif combine_mode:
        mode = combine_mode
    else:
        mode = ask_choice(
            "Combine output mode:",
            {"1": "picture", "2": "video", "3": "both"},
            default="3",
        )
    object_counts = combine_object_counts(paths["mask"] / exp_name)
    if any(count >= 2 for count in object_counts):
        if combine_strategy:
            strategy = combine_strategy
        else:
            strategy = ask_choice(
                "Multiple objects detected. Combine strategy:",
                {"1": "separate", "2": "separate + merged"},
                default="2",
            )
            strategy = "separate_merged" if strategy == "separate + merged" else "separate"
    else:
        strategy = "separate"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "render_mask_combine.py"),
        "--run-root",
        str(run_root),
        "--exp-name",
        exp_name,
        "--mode",
        mode,
        "--strategy",
        strategy,
        "--image-weight",
        "1.0",
        "--mask-weight",
        "0.3",
    ]
    if overwrite:
        cmd.append("--overwrite")
    rc = run_streamed_command(cmd, env, paths["logs"] / "combine.log")
    if rc != 0:
        raise RuntimeError(f"combine rendering failed with exit code {rc}")

    summary_file = paths["combine"] / "combine_summary.json"
    summary = read_json(summary_file) if summary_file.exists() else {"combine_root": str(paths["combine"])}
    summary["flat_each_aggregation"] = aggregation
    print(f"Combine 输出完成: {paths['combine']}")
    update_state(run_root, "combine", "success", summary)
    return summary


def validate_masks(dataset_root: Path, batch_root: Path, final_root: Path) -> dict[str, Any]:
    issues = []
    checked_groups = 0
    skipped_empty_groups = 0
    frame_count_cache: dict[str, int] = {}
    for task in iter_batch_json_tasks(batch_root):
        batch_json = task.path
        batch_data = read_json(batch_json)
        if not batch_data.get("results"):
            skipped_empty_groups += 1
            continue
        video_id = task.video_id
        json_id = task.json_id
        if video_id not in frame_count_cache:
            frame_count_cache[video_id] = len(list((dataset_root / "JPEGImages" / video_id).glob("*.jpg")))
        frame_count = frame_count_cache[video_id]
        merge_dir = final_root / video_id / json_id / "merge_mask"
        png_count = len(list(merge_dir.glob("*.png"))) if merge_dir.exists() else 0
        checked_groups += 1
        if not merge_dir.exists():
            issues.append({"video_id": video_id, "json_id": json_id, "reason": "missing_merge_mask"})
        elif png_count != frame_count:
            issues.append(
                {
                    "video_id": video_id,
                    "json_id": json_id,
                    "reason": "frame_count_mismatch",
                    "expected": frame_count,
                    "actual": png_count,
                }
            )
    return {
        "checked_groups": checked_groups,
        "skipped_empty_groups": skipped_empty_groups,
        "issue_count": len(issues),
        "issues": issues,
    }


def write_pipeline_summary(run_root: Path, paths: dict[str, Path]) -> None:
    state = load_state(run_root)
    summary = {
        "run_root": str(run_root),
        "dataset_root": str(paths["dataset"]),
        "batch_root": str(paths["batch"]),
        "agent_root": str(paths["agent"]),
        "mask_root": str(paths["mask"]),
        "combine_root": str(paths["combine"]),
        "report_json": str(paths["report"]),
        "state": state,
    }
    write_json(summary_path(run_root), summary)


def try_write_pipeline_summary(run_root: Path, paths: dict[str, Path]) -> None:
    try:
        write_pipeline_summary(run_root, paths)
    except OSError as exc:
        print(f"Warning: could not write pipeline summary: {exc}")


def main() -> int:
    configure_stdio()
    args = parse_args()
    source_type, source_dir = resolve_source(args)
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)

    run_root = resolve_run_root(source_dir, args.run_root)
    paths = prepare_paths(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    paths["logs"].mkdir(parents=True, exist_ok=True)

    env = configure_env()
    check_environment(env)

    if args.resume and all_stages_success(run_root):
        print("All pipeline stages already succeeded. Use --start-stage combine to regenerate combine outputs.")
        write_pipeline_summary(run_root, paths)
        return 0

    start_stage = first_unfinished_stage(run_root) if args.resume else args.start_stage
    print(f"run_root: {run_root}")
    print(f"source_type: {source_type}")
    print(f"source_dir: {source_dir}")
    print(f"start_stage: {start_stage}")

    try:
        needs_stage_params = any(
            should_run(stage, start_stage)
            for stage in ("prepare", "dryrun", "stage1", "stage2", "scan", "propagate")
        )
        params = (
            collect_params(
                use_defaults=args.default_stage_params,
                overrides=stage_param_overrides(args),
            )
            if needs_stage_params
            else {}
        )
        if (
            should_run("prepare", start_stage)
            or should_run("stage1", start_stage)
            or should_run("stage2", start_stage)
        ):
            ensure_api_key(env, accept_existing=args.accept_existing_api_key)

        if should_run("prepare", start_stage):
            prepare_api_env = ("ARK_API_KEY",) if args.prompt_mode != "manual" else ()
            stage_prepare(
                source_type,
                source_dir,
                run_root,
                child_env(env, prepare_api_env),
                args.overwrite,
                params,
                args.image_layout,
                args.flat_each_api_mode,
                args,
            )

        if should_run("dryrun", start_stage):
            stage_dryrun(run_root, paths, child_env(env), params)
            if not args.auto_continue_after_dryrun and not ask_yes_no("Continue to real Stage 1?", default=True):
                write_pipeline_summary(run_root, paths)
                return 0

        if should_run("stage1", start_stage):
            stage_stage1(run_root, paths, child_env(env, ("ARK_API_KEY",)), params)

        if should_run("stage2", start_stage):
            stage_stage2(run_root, paths, child_env(env, ("SAM3_AGENT_API_KEY",)), params, args.overwrite)

        if should_run("scan", start_stage):
            stage_scan(run_root, paths, child_env(env), params)

        if should_run("propagate", start_stage):
            stage_propagate(run_root, paths, child_env(env), params)

        if should_run("combine", start_stage):
            stage_combine(
                run_root,
                paths,
                child_env(env),
                args.overwrite,
                combine_decision=args.combine_decision,
                combine_mode=args.combine_mode,
                combine_strategy=args.combine_strategy,
            )

        write_pipeline_summary(run_root, paths)
        print(f"Pipeline 完成: {summary_path(run_root)}")
        return 0
    except UserCancelled:
        print("已取消当前流程，返回启动器菜单。")
        try_write_pipeline_summary(run_root, paths)
        return CANCEL_EXIT_CODE
    except Exception as exc:
        failed_stage = next(
            (
                stage
                for stage in STAGES
                if should_run(stage, start_stage)
                and load_state(run_root).get("stages", {}).get(stage, {}).get("status") != "success"
            ),
            start_stage,
        )
        update_state(run_root, failed_stage, "failed", {"error": type(exc).__name__, "message": str(exc)})
        try_write_pipeline_summary(run_root, paths)
        print(f"Pipeline failed at {failed_stage}: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
