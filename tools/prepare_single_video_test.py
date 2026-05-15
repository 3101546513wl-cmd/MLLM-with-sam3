from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def safe_video_id(text: str) -> str:
    keep = []
    for ch in text.strip():
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    out = "".join(keep).strip("_")
    return out or "single_video"


def ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ffmpeg_exists() -> bool:
    return shutil.which("ffmpeg") is not None


def extract_with_ffmpeg(video: Path, out_dir: Path, fps: float, max_frames: int) -> int:
    vf = f"fps={fps}"
    pattern = str(out_dir / "%05d.jpg")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vf", vf, pattern]
    subprocess.run(cmd, check=True)
    frames = sorted(out_dir.glob("*.jpg"))
    if max_frames > 0 and len(frames) > max_frames:
        for frame in frames[max_frames:]:
            frame.unlink()
        frames = frames[:max_frames]
    renumber_frames(out_dir)
    return len(frames)


def extract_with_cv2(video: Path, out_dir: Path, fps: float, max_frames: int) -> int:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Neither ffmpeg nor opencv-python is available. Install ffmpeg or run "
            "`pip install opencv-python`, then retry."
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
            if max_frames > 0 and written >= max_frames:
                break
        frame_idx += 1
    cap.release()
    return written


def normalize_frame_folder(frames_dir: Path, out_dir: Path, max_frames: int) -> int:
    images = [p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    images.sort(key=lambda p: numeric_key(p.stem))
    if max_frames > 0:
        images = images[:max_frames]
    for idx, src in enumerate(images):
        dst = out_dir / f"{idx:05d}.jpg"
        with Image.open(src) as img:
            img.convert("RGB").save(dst, quality=95)
    return len(images)


def numeric_key(text: str):
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def renumber_frames(out_dir: Path) -> None:
    frames = sorted(out_dir.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
    tmp_paths = []
    for idx, frame in enumerate(frames):
        tmp = out_dir / f"tmp_{idx:05d}.jpg"
        frame.rename(tmp)
        tmp_paths.append(tmp)
    for idx, tmp in enumerate(tmp_paths):
        tmp.rename(out_dir / f"{idx:05d}.jpg")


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

    video_id = safe_video_id(args.video_id or source_path.stem)
    dataset_root = Path(args.dataset_root).resolve()
    frame_out = dataset_root / "JPEGImages" / video_id

    ensure_empty_dir(frame_out, args.overwrite)
    dataset_root.mkdir(parents=True, exist_ok=True)

    if args.video:
        if ffmpeg_exists():
            frame_count = extract_with_ffmpeg(source_path, frame_out, args.fps, args.max_frames)
            extractor = "ffmpeg"
        else:
            frame_count = extract_with_cv2(source_path, frame_out, args.fps, args.max_frames)
            extractor = "opencv-python"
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
