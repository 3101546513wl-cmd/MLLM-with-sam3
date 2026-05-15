from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "output"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1.run_ark_video_qa import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    extract_answer,
    extract_json_block,
    image_to_data_url,
)


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
API_KEY_ENV_CANDIDATES = (
    "ARK_API_KEY",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWEN_API_KEY",
    "SAM3_AGENT_API_KEY",
)
CANCEL_EXIT_CODE = 10


class UserCancelled(RuntimeError):
    pass


def is_cancel_input(text: str | None) -> bool:
    return (text or "").strip().lower() in {"0", "b", "back", "q", "quit", "cancel"}


def cancel_hint(prompt: str) -> str:
    return f"{prompt}，输入 0 返回上一级"


AUTO_DISCOVERY_PROMPT = """你是一个视频目标分割实验助手。下面给你同一个视频的若干抽样帧。

任务：
1. 从视频中选择恰好 {target_count} 个适合后续分割的目标或目标类别。
2. 目标应该在画面中清晰、可见，尽量具有明确外观或行为描述。
3. prompt 应该是中文短语，能直接作为“需要分割什么目标”的输入。
4. 不要选择过于抽象、不可见或无法分割的概念。

只输出合法 JSON，不要 Markdown，不要额外解释。格式如下：
{{
  "prompts": [
    {{"prompt": "正在走路的人", "reason": "目标清晰且贯穿多帧"}}
  ]
}}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a batch of videos or images for the MeViSv2/SAM3 pipeline. It writes "
            "output/<run>/dataset/JPEGImages/<video_id>/*.jpg and "
            "output/<run>/dataset/meta_expressions_text_release.json."
        )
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
        help="How to group image inputs. If omitted for --image-dir, the script asks interactively.",
    )
    parser.add_argument(
        "--flat-each-api-mode",
        choices=("shared", "per-image"),
        help="For flat-each only: share one API task set or run one API task set per image.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("auto", "manual"),
        help="Prompt generation mode. If omitted, the script asks interactively.",
    )
    parser.add_argument(
        "--manual-prompts",
        help="Manual target prompts separated by semicolons or newlines.",
    )
    parser.add_argument("--auto-target-count", type=int, help="Auto mode target count")
    parser.add_argument(
        "--auto-representative",
        help="Auto mode representative video: 1-based index, video_id, source filename, or random.",
    )
    parser.add_argument(
        "--no-frame-cap",
        action="store_true",
        help="Do not cap extracted frames for video inputs.",
    )
    parser.add_argument(
        "--run-root",
        help=(
            r"Experiment output root, e.g. D:\work_autel\segmentation\output\my_batch_experiment. "
            r"Defaults to D:\work_autel\segmentation\output\<source-folder-name>."
        ),
    )
    parser.add_argument("--fps", type=float, default=6.0, help="Frame extraction FPS")
    parser.add_argument(
        "--max-frames",
        type=int,
        help=(
            "Maximum frames to keep for the longest video. If omitted, the script asks before "
            "extracting frames and scales shorter videos proportionally by duration."
        ),
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        help=(
            "Minimum per-video frame cap used when proportional scaling is enabled. "
            "If omitted, the script asks after the longest-video frame cap."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prepared outputs")
    parser.add_argument(
        "--model",
        default=os.environ.get("QWEN_MODEL") or DEFAULT_MODEL,
        help="OpenAI-compatible MLLM model used by auto prompt mode",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("QWEN_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL used by auto prompt mode",
    )
    parser.add_argument(
        "--auto-sample-frames",
        type=int,
        default=8,
        help="Number of representative frames sent to the MLLM in auto mode",
    )
    parser.add_argument(
        "--image-max-side",
        type=int,
        default=640,
        help="Resize auto-mode sampled images so the longest side is at most this many pixels",
    )
    parser.add_argument(
        "--image-quality",
        type=int,
        default=70,
        help="JPEG quality for auto-mode sampled images",
    )
    parser.add_argument(
        "--image-detail",
        choices=("low", "high", "auto"),
        default="low",
        help="OpenAI-compatible image detail hint for auto mode",
    )
    return parser.parse_args()


def numeric_key(text: str):
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def natural_key(text: str) -> list[Any]:
    parts = re.split(r"(\d+)", text.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def safe_video_id(stem: str) -> str:
    raw = stem.strip()
    keep = []
    for ch in raw:
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    video_id = "".join(keep).strip("._")
    if not video_id:
        raise ValueError(f"Could not derive a usable video id from file stem {stem!r}")
    return video_id


def scan_videos(video_dir: Path) -> list[dict[str, Any]]:
    videos = [p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    videos.sort(key=lambda p: p.name.lower())
    if not videos:
        raise FileNotFoundError(f"No video files found in {video_dir} with extensions {sorted(VIDEO_EXTS)}")

    records: list[dict[str, Any]] = []
    seen: dict[str, Path] = {}
    for video_path in videos:
        video_id = safe_video_id(video_path.stem)
        conflict_key = video_id.lower()
        if conflict_key in seen:
            raise ValueError(
                "Video id conflict after filename normalization:\n"
                f"  {seen[conflict_key]}\n"
                f"  {video_path}\n"
                f"Both map to video_id={video_id!r}. Rename one source video."
            )
        seen[conflict_key] = video_path
        records.append(
            {
                "video_id": video_id,
                "source_path": video_path.resolve(),
                "source_filename": video_path.name,
                "source_stem": video_path.stem,
            }
        )
    return records


def default_run_root_for_video_dir(video_dir: Path) -> Path:
    return DEFAULT_OUTPUT_ROOT / safe_video_id(video_dir.name)


def default_run_root_for_source_dir(source_dir: Path) -> Path:
    return DEFAULT_OUTPUT_ROOT / safe_video_id(source_dir.name)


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


def ffmpeg_exists() -> bool:
    return shutil.which("ffmpeg") is not None


def probe_video_duration_seconds(video_path: Path) -> float | None:
    try:
        import cv2  # type: ignore
    except ImportError:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if fps <= 0 or frame_count <= 0:
        return None
    return float(frame_count / fps)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    if minutes:
        return f"{minutes}m{secs:04.1f}s"
    return f"{secs:.1f}s"


def recommended_longest_frame_cap(max_duration: float | None) -> int:
    if max_duration is None:
        return 60
    return min(120, max(24, int(round(max_duration * 3))))


def ask_longest_frame_cap(recommended: int) -> int | None:
    while True:
        raw = input(
            "Max frames for the longest video "
            f"[recommended {recommended}; enter none for no cap; 0 to return]: "
        ).strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw:
            return recommended
        if raw.lower() in {"none", "no", "n", "unlimited"}:
            return None
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a positive integer, none, or 0 to return.")
            continue
        if value > 0:
            return value
        print("Please enter a positive integer, none, or 0 to return.")


def recommended_min_frame_cap(longest_cap: int) -> int:
    return max(1, min(12, longest_cap // 4 or 1))


def ask_min_frame_cap(recommended: int, longest_cap: int) -> int:
    while True:
        raw = input(
            "Minimum frames for shorter videos "
            f"[recommended {recommended}; must be <= {longest_cap}; 0 to return]: "
        ).strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw:
            return recommended
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a positive integer.")
            continue
        if 1 <= value <= longest_cap:
            return value
        print(f"Please enter a value between 1 and {longest_cap}.")


def assign_frame_caps(videos: list[dict[str, Any]], max_frames: int | None, min_frames: int) -> dict[str, Any]:
    durations = []
    for item in videos:
        duration = probe_video_duration_seconds(item["source_path"])
        item["duration_seconds"] = duration
        durations.append(duration)

    known_durations = [duration for duration in durations if duration is not None and duration > 0]
    max_duration = max(known_durations) if known_durations else None

    print("Video duration probe:")
    for idx, item in enumerate(videos, start=1):
        print(f"  {idx}. {item['source_filename']} duration={format_duration(item['duration_seconds'])}")

    source = "argument"
    longest_cap = max_frames
    if longest_cap == 0:
        longest_cap = None
    if longest_cap is None:
        if max_frames == 0:
            source = "argument_no_cap"
        else:
            source = "interactive"
            longest_cap = ask_longest_frame_cap(recommended_longest_frame_cap(max_duration))

    if longest_cap is None:
        for item in videos:
            item["max_frames"] = None
        return {
            "mode": "no_cap",
            "source": source,
            "longest_video_frame_cap": None,
            "min_frames": None,
        }

    if longest_cap <= 0:
        raise ValueError("--max-frames must be positive, or use 0 interactively for no cap")

    if min_frames is None:
        min_frames = ask_min_frame_cap(recommended_min_frame_cap(longest_cap), longest_cap)
    if min_frames <= 0 or min_frames > longest_cap:
        raise ValueError("--min-frames must be positive and no larger than the longest-video frame cap")

    for item in videos:
        duration = item["duration_seconds"]
        if max_duration and duration and duration > 0:
            cap = int(round(longest_cap * duration / max_duration))
            cap = max(min_frames, cap)
            cap = min(longest_cap, cap)
        else:
            cap = longest_cap
        item["max_frames"] = cap

    print("Frame cap plan:")
    for item in videos:
        print(f"  {item['video_id']}: max_frames={item['max_frames']}")
    return {
        "mode": "duration_proportional",
        "source": source,
        "longest_video_frame_cap": longest_cap,
        "min_frames": min_frames,
    }


def ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def renumber_frames(out_dir: Path) -> None:
    frames = sorted(out_dir.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
    tmp_paths = []
    for idx, frame in enumerate(frames):
        tmp = out_dir / f"tmp_{idx:05d}.jpg"
        frame.rename(tmp)
        tmp_paths.append(tmp)
    for idx, tmp in enumerate(tmp_paths):
        tmp.rename(out_dir / f"{idx:05d}.jpg")


def extract_with_ffmpeg(video: Path, out_dir: Path, fps: float, max_frames: int | None) -> int:
    vf = f"fps={fps}"
    pattern = str(out_dir / "%05d.jpg")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vf", vf, pattern]
    subprocess.run(cmd, check=True)
    frames = sorted(out_dir.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
    if max_frames is not None and len(frames) > max_frames:
        for frame in frames[max_frames:]:
            frame.unlink()
        frames = frames[:max_frames]
    renumber_frames(out_dir)
    return len(frames)


def extract_with_cv2(video: Path, out_dir: Path, fps: float, max_frames: int | None) -> int:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Neither ffmpeg nor opencv-python is available. Install ffmpeg or opencv-python, then retry."
        ) from exc

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    step = max(1, int(round(src_fps / fps))) if fps > 0 else 1
    written = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb).save(out_dir / f"{written:05d}.jpg", quality=95)
            written += 1
            if max_frames is not None and written >= max_frames:
                break
        frame_idx += 1
    cap.release()
    return written


def extract_video_frames(video_path: Path, out_dir: Path, fps: float, max_frames: int | None) -> tuple[int, str]:
    if ffmpeg_exists():
        return extract_with_ffmpeg(video_path, out_dir, fps, max_frames), "ffmpeg"
    return extract_with_cv2(video_path, out_dir, fps, max_frames), "opencv-python"


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def sorted_image_files(path: Path) -> list[Path]:
    return sorted([item for item in path.iterdir() if is_image_file(item)], key=lambda item: natural_key(item.name))


def ask_image_layout() -> str:
    while True:
        print("How should images be grouped?")
        print("1. sequence: each subfolder is one image sequence")
        print("2. flat-one: all images are one sequence")
        print("3. flat-each: image frames are independent")
        print("0. return")
        raw = input("Choose [1/2/3/0]: ").strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if raw == "1":
            return "sequence"
        if raw == "2":
            return "flat-one"
        if raw == "3":
            return "flat-each"
        print("Please enter 1, 2, or 3.")


def ask_flat_each_api_mode() -> str:
    while True:
        print("flat-each API mode:")
        print("1. shared: all images share one Stage 1/2 task set, fewer API calls")
        print("2. per-image: each image calls Stage 1/2 independently, more API calls")
        print("0. return")
        raw = input("Choose [1]: ").strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if not raw or raw == "1":
            return "shared"
        if raw == "2":
            return "per-image"
        print("Please enter 1 or 2.")


def convert_image_to_jpg(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.open(source).convert("RGB").save(target, quality=95)


def write_image_sequence(
    images: list[Path],
    out_dir: Path,
    overwrite: bool,
    *,
    start_index: int = 0,
) -> list[dict[str, str]]:
    ensure_empty_dir(out_dir, overwrite)
    mappings = []
    for offset, image_path in enumerate(images):
        frame_name = f"{start_index + offset:05d}.jpg"
        convert_image_to_jpg(image_path, out_dir / frame_name)
        mappings.append(
            {
                "frame": frame_name,
                "source_image": image_path.name,
                "source_path": str(image_path.resolve()),
            }
        )
    return mappings


def check_video_id_conflicts(records: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for item in records:
        key = item["video_id"].lower()
        if key in seen:
            raise ValueError(
                "Video id conflict after filename normalization:\n"
                f"  {seen[key]}\n"
                f"  {item['source_path']}\n"
                f"Both map to video_id={item['video_id']!r}. Rename one source item."
            )
        seen[key] = str(item["source_path"])


def prepare_image_group(
    *,
    video_id: str,
    source_name: str,
    source_path: Path,
    images: list[Path],
    frames_root: Path,
    overwrite: bool,
    source_type: str = "image",
    image_layout: str,
    flat_each_api_mode: str | None,
    display_group: str | None = None,
    display_frame_name: str | None = None,
) -> dict[str, Any]:
    if not images:
        raise FileNotFoundError(f"No image files found for {source_path}")
    frame_out = frames_root / video_id
    frame_mappings = write_image_sequence(images, frame_out, overwrite)
    record = {
        "video_id": video_id,
        "source_path": source_path.resolve(),
        "source_filename": source_name,
        "source_stem": Path(source_name).stem,
        "frames_dir": str(frame_out),
        "frame_count": len(frame_mappings),
        "duration_seconds": None,
        "max_frames": len(frame_mappings),
        "extractor": "image-copy",
        "source_type": source_type,
        "image_layout": image_layout,
        "flat_each_api_mode": flat_each_api_mode,
        "frame_mappings": frame_mappings,
    }
    if display_group:
        record["display_group"] = display_group
    if display_frame_name:
        record["display_frame_name"] = display_frame_name
    print(f"Prepared {video_id}: {len(frame_mappings)} image frame(s)")
    return record


def prepare_image_inputs(
    image_dir: Path,
    frames_root: Path,
    overwrite: bool,
    image_layout: str | None,
    flat_each_api_mode: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int], list[dict[str, Any]], str, str | None]:
    layout = image_layout or ask_image_layout()
    api_mode = flat_each_api_mode
    if layout == "flat-each":
        api_mode = api_mode or ask_flat_each_api_mode()

    records: list[dict[str, Any]] = []
    display_groups: list[dict[str, Any]] = []
    group_id = safe_video_id(image_dir.name)

    if layout == "sequence":
        child_dirs = sorted([item for item in image_dir.iterdir() if item.is_dir()], key=lambda item: natural_key(item.name))
        sequences = [(child, sorted_image_files(child)) for child in child_dirs]
        sequences = [(child, images) for child, images in sequences if images]
        if not sequences:
            raise FileNotFoundError(f"No image sequence subfolders found under {image_dir}")
        for child, images in sequences:
            video_id = safe_video_id(child.name)
            records.append(
                prepare_image_group(
                    video_id=video_id,
                    source_name=child.name,
                    source_path=child,
                    images=images,
                    frames_root=frames_root,
                    overwrite=overwrite,
                    image_layout=layout,
                    flat_each_api_mode=None,
                    display_group=video_id,
                )
            )
            display_groups.append(
                {
                    "display_group": video_id,
                    "video_ids": [video_id],
                    "frames_dir": str(frames_root / video_id),
                    "frame_count": len(images),
                    "members": [
                        {
                            "video_id": video_id,
                            "source_image": mapping["source_image"],
                            "source_path": mapping["source_path"],
                            "display_frame_name": mapping["frame"],
                            "internal_frame_name": mapping["frame"],
                        }
                        for mapping in records[-1]["frame_mappings"]
                    ],
                }
            )
    else:
        images = sorted_image_files(image_dir)
        if not images:
            raise FileNotFoundError(f"No image files found in {image_dir}")

        if layout == "flat-one" or api_mode == "shared":
            record = prepare_image_group(
                video_id=group_id,
                source_name=image_dir.name,
                source_path=image_dir,
                images=images,
                frames_root=frames_root,
                overwrite=overwrite,
                image_layout=layout,
                flat_each_api_mode=api_mode,
                display_group=group_id,
            )
            records.append(record)
            display_groups.append(
                {
                    "display_group": group_id,
                    "video_ids": [group_id],
                    "frames_dir": str(frames_root / group_id),
                    "frame_count": len(images),
                    "members": [
                        {
                            "video_id": group_id,
                            "source_image": mapping["source_image"],
                            "source_path": mapping["source_path"],
                            "display_frame_name": mapping["frame"],
                            "internal_frame_name": mapping["frame"],
                        }
                        for mapping in record["frame_mappings"]
                    ],
                }
            )
        elif api_mode == "per-image":
            display_dir = frames_root / group_id
            display_mappings = write_image_sequence(images, display_dir, overwrite)
            members = []
            for idx, (image_path, display_mapping) in enumerate(zip(images, display_mappings), start=1):
                internal_video_id = f"{group_id}__{idx:06d}"
                record = prepare_image_group(
                    video_id=internal_video_id,
                    source_name=image_path.name,
                    source_path=image_path,
                    images=[image_path],
                    frames_root=frames_root,
                    overwrite=overwrite,
                    image_layout=layout,
                    flat_each_api_mode=api_mode,
                    display_group=group_id,
                    display_frame_name=display_mapping["frame"],
                )
                records.append(record)
                members.append(
                    {
                        "video_id": internal_video_id,
                        "source_image": image_path.name,
                        "source_path": str(image_path.resolve()),
                        "display_frame_name": display_mapping["frame"],
                        "internal_frame_name": "00000.jpg",
                    }
                )
            display_groups.append(
                {
                    "display_group": group_id,
                    "video_ids": [item["video_id"] for item in records],
                    "frames_dir": str(display_dir),
                    "frame_count": len(images),
                    "members": members,
                }
            )
        else:
            raise ValueError(f"Unsupported flat-each API mode: {api_mode}")

    check_video_id_conflicts(records)
    frame_plan = {
        "mode": "image_layout",
        "source": "argument" if image_layout else "interactive",
        "image_layout": layout,
        "flat_each_api_mode": api_mode,
    }
    return records, frame_plan, {"image-copy": len(records)}, display_groups, layout, api_mode


def check_output_paths(run_root: Path, dataset_root: Path, overwrite: bool) -> None:
    planned_files = [
        dataset_root / "meta_expressions_text_release.json",
        run_root / "video_manifest.json",
        run_root / "prompt_bank.json",
        run_root / "prepare_summary.json",
    ]
    existing = [path for path in planned_files if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  {path}" for path in existing)
        raise FileExistsError(f"Prepared output files already exist; pass --overwrite to replace them:\n{formatted}")


def evenly_sample_frames(frames_dir: Path, count: int) -> list[Path]:
    frames = sorted(frames_dir.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
    if not frames:
        raise FileNotFoundError(f"No frames found under {frames_dir}")
    if count <= 0 or len(frames) <= count:
        return frames
    if count == 1:
        return [frames[len(frames) // 2]]
    indices = [round(i * (len(frames) - 1) / (count - 1)) for i in range(count)]
    return [frames[idx] for idx in indices]


def ask_mode() -> str:
    while True:
        choice = input("Select prompt mode: 1=auto MLLM target discovery, 2=manual prompts, 0=return: ").strip()
        if is_cancel_input(choice):
            raise UserCancelled()
        if choice == "1":
            return "auto"
        if choice == "2":
            return "manual"
        print("Please enter 1 or 2.")


def ask_positive_int(prompt: str) -> int:
    while True:
        raw = input(cancel_hint(prompt)).strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a positive integer.")
            continue
        if value > 0:
            return value
        print("Please enter a positive integer.")


def ask_representative_video(videos: list[dict[str, Any]]) -> dict[str, Any]:
    print("Available videos:")
    for idx, item in enumerate(videos, start=1):
        print(f"  {idx}. {item['source_filename']} -> {item['video_id']}")
    while True:
        raw = input("Choose representative video index, type random, or 0 to return: ").strip()
        if is_cancel_input(raw):
            raise UserCancelled()
        if raw.lower() == "random":
            return random.choice(videos)
        try:
            index = int(raw)
        except ValueError:
            print("Please enter a valid 1-based index or random.")
            continue
        if 1 <= index <= len(videos):
            return videos[index - 1]
        print(f"Index must be between 1 and {len(videos)}.")


def select_representative_video(videos: list[dict[str, Any]], selector: str) -> dict[str, Any]:
    raw = selector.strip()
    if not raw:
        raise ValueError("--auto-representative cannot be empty")
    if raw.lower() == "random":
        return random.choice(videos)
    try:
        index = int(raw)
    except ValueError:
        index = None
    if index is not None:
        if 1 <= index <= len(videos):
            return videos[index - 1]
        raise ValueError(f"--auto-representative index must be between 1 and {len(videos)}")
    lowered = raw.lower()
    for item in videos:
        if lowered in {
            str(item.get("video_id", "")).lower(),
            str(item.get("source_filename", "")).lower(),
            str(item.get("source_stem", "")).lower(),
        }:
            return item
    raise ValueError(f"Could not find representative video/image for selector: {selector}")


def split_manual_prompts(text: str) -> list[str]:
    normalized = text.replace("；", ";").replace("\n", ";")
    prompts = [item.strip() for item in normalized.split(";")]
    return [item for item in prompts if item]


def collect_manual_prompts() -> list[str]:
    while True:
        print("Enter target prompts. Use semicolons or multiple lines. Submit an empty line to finish. Enter 0 to return.")
        lines = []
        while True:
            line = input("> ")
            stripped = line.strip()
            if not stripped:
                break
            if is_cancel_input(stripped) and not lines:
                raise UserCancelled()
            lines.append(line)
        prompts = split_manual_prompts("\n".join(lines))
        if prompts:
            return prompts
        print("No prompt was entered.")


def get_api_key(prompt_if_missing: bool = False) -> tuple[str, str]:
    for env_name in API_KEY_ENV_CANDIDATES:
        value = os.environ.get(env_name)
        if value:
            return value, env_name
    if prompt_if_missing:
        key = input("请输入 auto prompt discovery API key（输入 0 返回上一级；此处会显示输入内容）: ").strip()
        if is_cancel_input(key):
            raise UserCancelled()
        if not key:
            raise RuntimeError("API key is empty")
        os.environ["ARK_API_KEY"] = key
        os.environ["SAM3_AGENT_API_KEY"] = key
        return key, "ARK_API_KEY"
    raise RuntimeError(
        "Auto mode needs an API key in one of these environment variables: "
        + ", ".join(API_KEY_ENV_CANDIDATES)
    )


def build_auto_prompt_payload(
    *,
    frames: list[Path],
    target_count: int,
    model: str,
    image_max_side: int,
    image_quality: int,
    image_detail: str | None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": AUTO_DISCOVERY_PROMPT.format(target_count=target_count)}
    ]
    for idx, frame_path in enumerate(frames, start=1):
        image_url: dict[str, Any] = {
            "url": image_to_data_url(
                frame_path,
                image_max_side=image_max_side,
                image_quality=image_quality,
            )
        }
        if image_detail:
            image_url["detail"] = image_detail
        content.append({"type": "text", "text": f"sample_frame_{idx}: {frame_path.name}"})
        content.append({"type": "image_url", "image_url": image_url})
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def call_openai_compatible(payload: dict[str, Any], base_url: str, api_key: str) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for auto prompt mode") from exc

    client_kwargs: dict[str, Any] = {"base_url": base_url, "api_key": api_key}
    insecure = os.environ.get("OPENAI_INSECURE_SKIP_VERIFY", "").lower() in {"1", "true", "yes"}
    if insecure:
        import httpx

        client_kwargs["http_client"] = httpx.Client(verify=False)
    client = OpenAI(**client_kwargs)
    return client.chat.completions.create(**payload)


def normalize_auto_prompts(parsed: Any, expected_count: int) -> list[dict[str, str]]:
    if isinstance(parsed, dict):
        items = parsed.get("prompts")
    else:
        items = parsed
    if not isinstance(items, list):
        raise ValueError("Auto prompt response must contain a prompts list")

    prompts: list[dict[str, str]] = []
    seen = set()
    for item in items:
        if isinstance(item, str):
            prompt = item.strip()
            reason = ""
        elif isinstance(item, dict):
            prompt = str(item.get("prompt") or item.get("target") or "").strip()
            reason = str(item.get("reason") or "").strip()
        else:
            continue
        if not prompt:
            continue
        if prompt in seen:
            raise ValueError(f"Duplicate auto prompt: {prompt}")
        seen.add(prompt)
        prompts.append({"prompt": prompt, "reason": reason})

    if len(prompts) != expected_count:
        raise ValueError(f"Expected {expected_count} prompts, got {len(prompts)}")
    return prompts


def discover_prompts_with_model(
    *,
    representative: dict[str, Any],
    target_count: int,
    args: argparse.Namespace,
    api_key: str,
    api_key_env: str,
) -> tuple[list[str], list[dict[str, str]], str]:
    frames_dir = Path(representative["frames_dir"])
    frames = evenly_sample_frames(frames_dir, args.auto_sample_frames)
    payload = build_auto_prompt_payload(
        frames=frames,
        target_count=target_count,
        model=args.model,
        image_max_side=args.image_max_side,
        image_quality=args.image_quality,
        image_detail=args.image_detail,
    )
    response = call_openai_compatible(payload, args.base_url, api_key)
    answer = extract_answer(response)
    parsed = extract_json_block(answer)
    prompt_items = normalize_auto_prompts(parsed, target_count)
    return [item["prompt"] for item in prompt_items], prompt_items, api_key_env


def collect_auto_prompts(videos: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    api_key, api_key_env = get_api_key(prompt_if_missing=True)
    while True:
        if args.auto_target_count is not None:
            if args.auto_target_count <= 0:
                raise ValueError("--auto-target-count must be positive")
            target_count = args.auto_target_count
        else:
            target_count = ask_positive_int("How many targets should the model select? ")

        if args.auto_representative:
            representative = select_representative_video(videos, args.auto_representative)
        else:
            representative = ask_representative_video(videos)
        try:
            prompts, prompt_items, api_key_env = discover_prompts_with_model(
                representative=representative,
                target_count=target_count,
                args=args,
                api_key=api_key,
                api_key_env=api_key_env,
            )
            return {
                "mode": "auto",
                "prompts": prompts,
                "prompt_items": prompt_items,
                "target_count": target_count,
                "representative_video_id": representative["video_id"],
                "representative_source_filename": representative["source_filename"],
                "model": args.model,
                "base_url": args.base_url,
                "api_key_env": api_key_env,
            }
        except Exception as exc:
            print(f"Auto prompt discovery failed: {type(exc).__name__}: {exc}")
            change_key = input("Enter a different API key before retry? [y/N], or 0 to return: ").strip().lower()
            if is_cancel_input(change_key):
                raise UserCancelled()
            if change_key in {"y", "yes"}:
                api_key = input("请输入新的 API key（输入 0 返回上一级；此处会显示输入内容）: ").strip()
                if is_cancel_input(api_key):
                    raise UserCancelled()
                if not api_key:
                    raise RuntimeError("API key is empty")
                os.environ["ARK_API_KEY"] = api_key
                os.environ["SAM3_AGENT_API_KEY"] = api_key
                api_key_env = "ARK_API_KEY"
            retry = input("Retry from target/video selection? [Y/n], or 0 to return: ").strip().lower()
            if is_cancel_input(retry):
                raise UserCancelled()
            if retry in {"n", "no"}:
                raise


def build_meta(video_ids: list[str], prompts: list[str]) -> dict[str, Any]:
    expressions = {str(idx): {"exp": prompt} for idx, prompt in enumerate(prompts)}
    return {
        "videos": {
            video_id: {
                "vid_id": video_id,
                "expressions": expressions,
            }
            for video_id in video_ids
        }
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_prompt_bank(prompt_info: dict[str, Any]) -> dict[str, Any]:
    prompts = prompt_info["prompts"]
    prompt_items = prompt_info.get("prompt_items") or [{"prompt": prompt, "reason": ""} for prompt in prompts]
    entries = []
    for idx, item in enumerate(prompt_items):
        entries.append(
            {
                "expression_id": str(idx),
                "prompt": item["prompt"],
                "reason": item.get("reason", ""),
            }
        )

    bank = {
        "mode": prompt_info["mode"],
        "prompt_count": len(prompts),
        "prompts": entries,
    }
    if prompt_info["mode"] == "auto":
        bank.update(
            {
                "target_count": prompt_info["target_count"],
                "representative_video_id": prompt_info["representative_video_id"],
                "representative_source_filename": prompt_info["representative_source_filename"],
                "model": prompt_info["model"],
                "base_url": prompt_info["base_url"],
                "api_key_env": prompt_info["api_key_env"],
            }
        )
    return bank


def main() -> int:
    args = parse_args()
    source_type, source_dir = resolve_source(args)
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)

    run_root = Path(args.run_root or default_run_root_for_source_dir(source_dir)).resolve()
    dataset_root = run_root / "dataset"
    frames_root = dataset_root / "JPEGImages"
    check_output_paths(run_root, dataset_root, args.overwrite)

    run_root.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    display_groups: list[dict[str, Any]] = []
    image_layout = None
    flat_each_api_mode = None
    if source_type == "video":
        videos = scan_videos(source_dir)
        print(f"Found {len(videos)} video(s):")
        for idx, item in enumerate(videos, start=1):
            print(f"  {idx}. {item['source_filename']} -> {item['video_id']}")
        max_frames = 0 if args.no_frame_cap else args.max_frames
        frame_plan = assign_frame_caps(videos, max_frames, args.min_frames)

        extractor_counts: dict[str, int] = {}
        for item in videos:
            frame_out = frames_root / item["video_id"]
            ensure_empty_dir(frame_out, args.overwrite)
            frame_count, extractor = extract_video_frames(item["source_path"], frame_out, args.fps, item["max_frames"])
            if frame_count == 0:
                raise RuntimeError(f"No frames were written for {item['source_path']}")
            item["frames_dir"] = str(frame_out)
            item["frame_count"] = frame_count
            item["extractor"] = extractor
            item["source_type"] = "video"
            item["display_group"] = item["video_id"]
            item["frame_mappings"] = [
                {"frame": frame.name, "source_image": None, "source_path": None}
                for frame in sorted(frame_out.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
            ]
            extractor_counts[extractor] = extractor_counts.get(extractor, 0) + 1
            display_groups.append(
                {
                    "display_group": item["video_id"],
                    "video_ids": [item["video_id"]],
                    "frames_dir": str(frame_out),
                    "frame_count": frame_count,
                    "members": [
                        {
                            "video_id": item["video_id"],
                            "source_image": None,
                            "source_path": str(item["source_path"]),
                            "display_frame_name": mapping["frame"],
                            "internal_frame_name": mapping["frame"],
                        }
                        for mapping in item["frame_mappings"]
                    ],
                }
            )
            print(f"Prepared {item['video_id']}: {frame_count} frame(s) via {extractor}")
    else:
        videos, frame_plan, extractor_counts, display_groups, image_layout, flat_each_api_mode = prepare_image_inputs(
            source_dir,
            frames_root,
            args.overwrite,
            args.image_layout,
            args.flat_each_api_mode,
        )

    mode = args.prompt_mode or ask_mode()
    if mode == "auto":
        prompt_info = collect_auto_prompts(videos, args)
    else:
        prompts = split_manual_prompts(args.manual_prompts) if args.manual_prompts else collect_manual_prompts()
        if not prompts:
            raise ValueError("--manual-prompts did not contain any prompt")
        prompt_info = {
            "mode": "manual",
            "prompts": prompts,
            "prompt_items": [{"prompt": prompt, "reason": "manual input"} for prompt in prompts],
        }

    prompts = prompt_info["prompts"]
    video_ids = [item["video_id"] for item in videos]
    meta = build_meta(video_ids, prompts)

    meta_path = dataset_root / "meta_expressions_text_release.json"
    manifest_path = run_root / "video_manifest.json"
    prompt_bank_path = run_root / "prompt_bank.json"
    summary_path = run_root / "prepare_summary.json"

    write_json(meta_path, meta)
    write_json(
        manifest_path,
        {
            "source_type": source_type,
            "source_dir": str(source_dir),
            "source_video_dir": str(source_dir) if source_type == "video" else None,
            "source_image_dir": str(source_dir) if source_type == "image" else None,
            "run_root": str(run_root),
            "dataset_root": str(dataset_root),
            "fps": args.fps,
            "frame_plan": frame_plan,
            "image_layout": image_layout,
            "flat_each_api_mode": flat_each_api_mode,
            "display_groups": display_groups,
            "videos": [
                {
                    "video_id": item["video_id"],
                    "source_filename": item["source_filename"],
                    "source_stem": item["source_stem"],
                    "source_path": str(item["source_path"]),
                    "frames_dir": item["frames_dir"],
                    "frame_count": item["frame_count"],
                    "duration_seconds": item.get("duration_seconds"),
                    "max_frames": item.get("max_frames"),
                    "extractor": item["extractor"],
                    "source_type": item.get("source_type", source_type),
                    "image_layout": item.get("image_layout"),
                    "flat_each_api_mode": item.get("flat_each_api_mode"),
                    "display_group": item.get("display_group"),
                    "display_frame_name": item.get("display_frame_name"),
                    "frame_mappings": item.get("frame_mappings", []),
                }
                for item in videos
            ],
        },
    )
    write_json(prompt_bank_path, build_prompt_bank(prompt_info))

    planned_stage1_tasks = len(videos) * len(prompts)
    next_stage1_dry_run = (
        f"python -m stage1.batch_ark_video_qa --meta-json {meta_path} "
        f"--dataset-root {dataset_root} --output-dir {run_root / 'outputs' / 'batch_ark_video_qa'} --dry-run"
    )
    summary = {
        "run_root": str(run_root),
        "dataset_root": str(dataset_root),
        "meta_json": str(meta_path),
        "video_manifest": str(manifest_path),
        "prompt_bank": str(prompt_bank_path),
        "source_type": source_type,
        "source_dir": str(source_dir),
        "image_layout": image_layout,
        "flat_each_api_mode": flat_each_api_mode,
        "video_count": len(videos),
        "display_group_count": len(display_groups),
        "prompt_count": len(prompts),
        "planned_stage1_tasks": planned_stage1_tasks,
        "extractor_counts": extractor_counts,
        "frame_plan": frame_plan,
        "next_stage1_dry_run": next_stage1_dry_run,
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except UserCancelled:
        print("已取消准备阶段，返回上一级。")
        raise SystemExit(CANCEL_EXIT_CODE)
