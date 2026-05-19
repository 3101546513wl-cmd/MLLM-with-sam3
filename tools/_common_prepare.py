from __future__ import annotations

import functools
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def numeric_key(text: str) -> tuple[int, int | str]:
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def natural_key(text: str) -> list[Any]:
    parts = re.split(r"(\d+)", text.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def safe_video_id(
    stem: str,
    *,
    allow_dot: bool = True,
    default: str | None = None,
    raise_on_empty: bool = True,
) -> str:
    raw = stem.strip()
    allowed_punctuation = {"-", "_"} | ({"."} if allow_dot else set())
    keep = []
    for ch in raw:
        if ch.isalnum() or ch in allowed_punctuation:
            keep.append(ch)
        else:
            keep.append("_")
    video_id = "".join(keep).strip("._")
    if video_id:
        return video_id
    if default is not None:
        return default
    if raise_on_empty:
        raise ValueError(f"Could not derive a usable video id from file stem {stem!r}")
    return "video"


def safe_rmtree(path: Path, *, allowed_roots: tuple[Path, ...]) -> None:
    target = path.resolve()
    roots = tuple(root.resolve() for root in allowed_roots)
    if target in roots:
        raise RuntimeError(f"Refusing to delete unsafe path: {target}")
    if not any(root in target.parents for root in roots):
        raise RuntimeError(f"Refusing to delete outside allowed output roots: {target}")
    shutil.rmtree(target)


def ensure_empty_dir(path: Path, overwrite: bool, *, allowed_roots: tuple[Path, ...]) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
        safe_rmtree(path, allowed_roots=allowed_roots)
    path.mkdir(parents=True, exist_ok=True)


@functools.lru_cache(maxsize=1)
def ffmpeg_exists() -> bool:
    return shutil.which("ffmpeg") is not None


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
    pattern = str(out_dir / "%05d.jpg")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vf", f"fps={fps}"]
    if max_frames is not None and max_frames > 0:
        cmd.extend(["-frames:v", str(max_frames)])
    cmd.append(pattern)
    subprocess.run(cmd, check=True)

    frames = sorted(out_dir.glob("*.jpg"), key=lambda p: numeric_key(p.stem))
    if max_frames is not None and max_frames > 0 and len(frames) > max_frames:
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
            if max_frames is not None and max_frames > 0 and written >= max_frames:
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


def normalize_frame_folder(frames_dir: Path, out_dir: Path, max_frames: int | None) -> int:
    images = sorted_image_files(frames_dir)
    if max_frames is not None and max_frames > 0:
        images = images[:max_frames]
    for idx, src in enumerate(images):
        dst = out_dir / f"{idx:05d}.jpg"
        with Image.open(src) as img:
            img.convert("RGB").save(dst, quality=95)
    return len(images)


def convert_image_to_jpg(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as img:
        img.convert("RGB").save(target, quality=95)


def dir_has_direct_ext(path: Path, exts: set[str]) -> bool:
    return path.is_dir() and any(item.is_file() and item.suffix.lower() in exts for item in path.iterdir())
