from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools._common_prepare import (
    ensure_empty_dir,
    extract_video_frames,
    normalize_frame_folder,
    safe_video_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare one user video or frame folder for the MeViSv2/SAM3 pipeline. "
            "It writes dataset/JPEGImages/<video_id>/*.jpg and "
            "dataset/meta_expressions_text_release.json."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Path to a video file, e.g. sample.mp4")
    source.add_argument("--frames-dir", help="Path to an existing image frame folder")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-event", help="Text prompt for the target")
    target.add_argument("--target-event-file", help="UTF-8 text file containing the target prompt")
    parser.add_argument("--video-id", help="Output video id; defaults to input stem/folder name")
    parser.add_argument("--dataset-root", default="dataset", help="Output dataset root")
    parser.add_argument("--fps", type=float, default=6.0, help="Frame extraction FPS for video input")
    parser.add_argument("--max-frames", type=int, default=180, help="Maximum frames to keep")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output video/meta")
    return parser.parse_args()


def write_meta(dataset_root: Path, video_id: str, target_event: str) -> Path:
    meta = {
        "videos": {
            video_id: {
                "vid_id": video_id,
                "expressions": {
                    "0": {
                        "exp": target_event,
                    }
                },
            }
        }
    }
    meta_path = dataset_root / "meta_expressions_text_release.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def load_target_event(args: argparse.Namespace) -> str:
    if args.target_event is not None:
        text = args.target_event
    else:
        text = Path(args.target_event_file).read_text(encoding="utf-8")
    text = text.strip()
    if not text:
        raise ValueError("target event is empty")
    return text


def main() -> int:
    args = parse_args()
    target_event = load_target_event(args)
    source_path = Path(args.video or args.frames_dir).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    video_id = safe_video_id(
        args.video_id or source_path.stem,
        allow_dot=False,
        default="single_video",
        raise_on_empty=False,
    )
    dataset_root = Path(args.dataset_root).resolve()
    frame_out = dataset_root / "JPEGImages" / video_id

    repo_root = Path(__file__).resolve().parents[1].resolve()
    output_root = repo_root.parent / "output"
    legacy_logs = repo_root / "logs"
    ensure_empty_dir(frame_out, args.overwrite, allowed_roots=(output_root, legacy_logs))
    dataset_root.mkdir(parents=True, exist_ok=True)

    if args.video:
        frame_count, extractor = extract_video_frames(source_path, frame_out, args.fps, args.max_frames)
    else:
        frame_count = normalize_frame_folder(source_path, frame_out, args.max_frames)
        extractor = "frame-folder"

    if frame_count == 0:
        raise RuntimeError(f"No frames were written to {frame_out}")

    meta_path = write_meta(dataset_root, video_id, target_event)
    summary = {
        "video_id": video_id,
        "target_event": target_event,
        "dataset_root": str(dataset_root),
        "frames_dir": str(frame_out),
        "frame_count": frame_count,
        "meta_json": str(meta_path),
        "extractor": extractor,
        "next_stage1_dry_run": (
            f"python -m stage1.batch_ark_video_qa --meta-json {meta_path} "
            f"--dataset-root {dataset_root} --output-dir outputs/batch_ark_video_qa --dry-run"
        ),
    }
    summary_path = dataset_root / f"{video_id}_prepare_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
