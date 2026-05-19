from __future__ import annotations

import argparse
import functools
import json
import re
import warnings
from hashlib import sha1
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 60, 60),
    (60, 200, 80),
    (70, 130, 255),
    (255, 210, 60),
    (220, 90, 255),
    (255, 140, 50),
    (40, 220, 220),
    (255, 105, 160),
)
OUTLINE_KERNEL = np.ones((3, 3), dtype=np.uint8)

LABEL_MAX_CHARS = 10
LABEL_FONT_EXTRA_SIZE = 4
FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
    Path(r"C:\Windows\Fonts\ARIALUNI.ttf"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render original frames overlaid with colored per-object masks."
    )
    parser.add_argument("--run-root", required=True, help="Batch output root, e.g. D:\\work_autel\\segmentation\\output\\exp2")
    parser.add_argument("--exp-name", default="exp_qwen_initial", help="Mask experiment name under mask_output")
    parser.add_argument("--mode", choices=("picture", "video", "both"), default="both")
    parser.add_argument(
        "--strategy",
        choices=("separate", "separate_merged"),
        default="separate_merged",
        help="For multi-object groups, render separate objects only or separate plus merged overlays.",
    )
    parser.add_argument("--image-weight", type=float, default=1.0)
    parser.add_argument("--mask-weight", type=float, default=0.3)
    parser.add_argument("--fps", type=float, help="Output video FPS. Defaults to video_manifest.json fps or 6.")
    parser.add_argument("--no-outline", action="store_false", dest="outline", help="Disable colored mask outlines")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-video-id", action="append")
    parser.add_argument("--only-json-id", action="append")
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sorted_frame_files(video_dir: Path) -> list[Path]:
    return sorted(video_dir.glob("*.jpg"))


def resolve_fps(run_root: Path, explicit_fps: float | None) -> float:
    if explicit_fps and explicit_fps > 0:
        return explicit_fps
    manifest_path = run_root / "video_manifest.json"
    if manifest_path.exists():
        try:
            fps = float(read_json(manifest_path).get("fps", 0))
            if fps > 0:
                return fps
        except Exception as exc:
            warnings.warn(f"Could not read FPS from {manifest_path}: {exc}", RuntimeWarning)
    return 6.0


def list_groups(
    run_root: Path,
    exp_name: str,
    only_video_ids: set[str] | None,
    only_json_ids: set[str] | None,
) -> list[dict[str, Any]]:
    mask_root = run_root / "mask_output" / exp_name
    dataset_root = run_root / "dataset" / "JPEGImages"
    skip_video_ids: set[str] = set()
    manifest_path = run_root / "video_manifest.json"
    if manifest_path.exists() and only_video_ids is None:
        try:
            manifest = read_json(manifest_path)
        except Exception as exc:
            warnings.warn(f"Could not read image-layout manifest {manifest_path}: {exc}", RuntimeWarning)
            manifest = {}
        if (
            manifest.get("source_type") == "image"
            and manifest.get("image_layout") == "flat-each"
            and manifest.get("flat_each_api_mode") == "per-image"
        ):
            for group in manifest.get("display_groups") or []:
                for member in group.get("members", []):
                    video_id = member.get("video_id")
                    if video_id:
                        skip_video_ids.add(str(video_id))
    groups: list[dict[str, Any]] = []
    if not mask_root.exists():
        return groups

    for video_dir in sorted(mask_root.iterdir()):
        if not video_dir.is_dir():
            continue
        video_id = video_dir.name
        if video_id in skip_video_ids:
            continue
        if only_video_ids and video_id not in only_video_ids:
            continue
        for expression_dir in sorted(video_dir.iterdir(), key=lambda p: p.name):
            if not expression_dir.is_dir():
                continue
            json_id = expression_dir.name
            if only_json_ids and json_id not in only_json_ids:
                continue
            object_dirs = [
                path
                for path in sorted(expression_dir.iterdir(), key=lambda p: p.name)
                if path.is_dir() and path.name != "merge_mask" and "_obj_" in path.name
            ]
            frame_dir = dataset_root / video_id
            groups.append(
                {
                    "video_id": video_id,
                    "json_id": json_id,
                    "group_dir": expression_dir,
                    "frame_dir": frame_dir,
                    "object_dirs": object_dirs,
                    "frame_files": sorted_frame_files(frame_dir),
                }
            )
    return groups


def read_object_prompt(object_dir: Path) -> str | None:
    meta_path = object_dir / "propagation_meta.json"
    if not meta_path.exists():
        return None
    try:
        return read_json(meta_path).get("prompt")
    except Exception as exc:
        warnings.warn(f"Could not read object prompt metadata {meta_path}: {exc}", RuntimeWarning)
        return None


def read_object_meta(object_dir: Path) -> dict[str, Any]:
    meta_path = object_dir / "propagation_meta.json"
    if not meta_path.exists():
        return {}
    try:
        return read_json(meta_path)
    except Exception as exc:
        warnings.warn(f"Could not read object metadata {meta_path}: {exc}", RuntimeWarning)
        return {}


def contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def trim_label(text: str) -> str:
    text = re.sub(r"\s+", "", text.strip())
    return text[:LABEL_MAX_CHARS] or "target"


def clean_object_name(object_dir: Path, meta: dict[str, Any]) -> str:
    name = str(meta.get("object_name") or object_dir.name)
    name = re.sub(r"_obj_\d+$", "", name)
    return name.strip("_ ")


def cjk_label_from_text(text: str) -> str:
    text = re.sub(r"_obj_\d+$", "", text)
    text = re.sub(r"[，。、“”\"'：:；;,.!?！？()\[\]{}<>/\\|*_ \-]+", "", text)
    for prefix in ("一个", "一名", "位于", "画面中", "画面中央", "正在"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return trim_label(text)


def english_label_from_name(name: str) -> str:
    tokens = [token for token in re.split(r"[_\W]+", name.lower()) if token]
    token_set = set(tokens)
    color = ""
    if {"blue", "navy", "darkblue"} & token_set:
        color = "蓝"
    elif {"grey", "gray"} & token_set:
        color = "灰"
    elif "black" in token_set:
        color = "黑"
    elif "brown" in token_set:
        color = "棕"
    elif "red" in token_set:
        color = "红"
    elif "white" in token_set:
        color = "白"
    elif "yellow" in token_set:
        color = "黄"
    elif "dark" in token_set:
        color = "深"

    plaid = bool({"plaid", "checkered", "checked"} & token_set)
    is_man = bool({"man", "person", "people", "male"} & token_set)
    is_bag = bool({"bag", "crossbody", "shoulder", "waist"} & token_set)
    is_bottle = "bottle" in token_set

    if is_bag:
        if {"crossbody", "shoulder", "waist"} & token_set:
            bag_name = "斜挎包"
        elif "hand" in token_set:
            bag_name = "手提包"
        else:
            bag_name = "包"
        return trim_label(f"{color}色{bag_name}" if color else bag_name)
    if is_bottle:
        return trim_label(f"{color}色水瓶" if color else "水瓶")
    if is_man:
        if "tank" in token_set:
            return trim_label(f"{color}背心男子" if color else "背心男子")
        if plaid and ({"shirt", "jacket", "coat"} & token_set):
            return trim_label(f"{color}格衬衫男" if color else "格衬衫男")
        if plaid:
            return trim_label(f"{color}格衣男" if color else "格衣男")
        if color:
            return trim_label(f"{color}衣男子")
        return "男子"
    if color:
        return trim_label(f"{color}色目标")
    return trim_label(name.replace("_", " "))


def object_label(object_dir: Path) -> str:
    meta = read_object_meta(object_dir)
    name = clean_object_name(object_dir, meta)
    if contains_cjk(name):
        return cjk_label_from_text(name)
    label = english_label_from_name(name)
    if label != "target":
        return label
    prompt = str(meta.get("prompt") or "")
    if contains_cjk(prompt):
        return cjk_label_from_text(prompt)
    return trim_label(name.replace("_", " "))


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.zeros(shape, dtype=bool)
    image = Image.open(path).convert("L")
    if image.size != (shape[1], shape[0]):
        image = image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return np.array(image, dtype=np.uint8) > 0


def outline_mask(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, OUTLINE_KERNEL, iterations=1)
    eroded = cv2.erode(binary, OUTLINE_KERNEL, iterations=1)
    return (dilated - eroded) > 0


@functools.lru_cache(maxsize=16)
def label_font(image_width: int) -> ImageFont.ImageFont:
    size = max(14, min(24, image_width // 45)) + LABEL_FONT_EXTRA_SIZE
    for font_path in FONT_CANDIDATES:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def draw_target_labels(
    image: np.ndarray,
    masks_with_colors: list[tuple[np.ndarray, tuple[int, int, int], str]],
) -> np.ndarray:
    pil_image = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(pil_image, "RGBA")
    font = label_font(image.shape[1])
    height, width = image.shape[:2]

    for mask, color, label in masks_with_colors:
        bbox = mask_bbox(mask)
        if bbox is None:
            continue
        x1, y1, _x2, y2 = bbox
        label = trim_label(label)
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        box_w = text_w + 14
        box_h = text_h + 10
        x = max(0, min(x1, width - box_w - 1))
        y = y1 - box_h - 4
        if y < 0:
            y = min(y2 + 4, height - box_h - 1)
        y = max(0, y)
        rect = (x, y, x + box_w, y + box_h)
        draw.rectangle(rect, fill=(0, 0, 0, 170), outline=(*color, 255), width=2)
        draw.text((x + 7, y + 5), label, font=font, fill=(255, 255, 255, 255))

    return np.array(pil_image.convert("RGB"), dtype=np.uint8)


def apply_overlay(
    image: np.ndarray,
    masks_with_colors: list[tuple[np.ndarray, tuple[int, int, int], str]],
    *,
    image_weight: float,
    mask_weight: float,
    outline: bool,
) -> np.ndarray:
    if image_weight == 1.0:
        output = image.copy()
    else:
        output = np.clip(image.astype(np.float32) * image_weight, 0, 255).astype(np.uint8)
    for mask, color, _label in masks_with_colors:
        if not mask.any():
            continue
        boosted = output[mask].astype(np.float32) + np.array(color, dtype=np.float32) * mask_weight
        output[mask] = np.clip(boosted, 0, 255).astype(np.uint8)
    if outline:
        for mask, color, _label in masks_with_colors:
            border = outline_mask(mask)
            if border.any():
                output[border] = np.array(color, dtype=np.uint8)
    return draw_target_labels(output, masks_with_colors)


def save_jpg(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path, quality=92)


def open_video_writer(path: Path, frame_size: tuple[int, int], fps: float, temp_root: Path) -> tuple[cv2.VideoWriter, Path]:
    temp_root.mkdir(parents=True, exist_ok=True)
    temp_name = sha1(str(path).encode("utf-8")).hexdigest() + ".mp4"
    temp_path = temp_root / temp_name
    if temp_path.exists():
        temp_path.unlink()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {temp_path}")
    return writer, temp_path


def finalize_video(writer: cv2.VideoWriter, temp_path: Path, final_path: Path) -> None:
    writer.release()
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if final_path.exists():
        final_path.unlink()
    temp_path.replace(final_path)


def build_legend(group: dict[str, Any]) -> list[dict[str, Any]]:
    legend = []
    for idx, object_dir in enumerate(group["object_dirs"]):
        legend.append(
            {
                "object_dir": object_dir.name,
                "json_id": group.get("object_json_ids", {}).get(str(object_dir)),
                "color": list(PALETTE[idx % len(PALETTE)]),
                "label": object_label(object_dir),
                "prompt": read_object_prompt(object_dir),
            }
        )
    return legend


def build_cross_expression_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_video: dict[str, list[dict[str, Any]]] = {}
    for group in groups:
        by_video.setdefault(group["video_id"], []).append(group)

    merged_groups = []
    for video_id, video_groups in sorted(by_video.items()):
        if len(video_groups) < 2:
            continue
        object_dirs = []
        object_json_ids = {}
        for group in sorted(video_groups, key=lambda item: item["json_id"]):
            for object_dir in group["object_dirs"]:
                object_dirs.append(object_dir)
                object_json_ids[str(object_dir)] = group["json_id"]
        if len(object_dirs) < 2:
            continue
        base_group = video_groups[0]
        merged_groups.append(
            {
                "video_id": video_id,
                "json_id": "all_targets",
                "group_dir": base_group["group_dir"].parent,
                "frame_dir": base_group["frame_dir"],
                "object_dirs": object_dirs,
                "object_json_ids": object_json_ids,
                "frame_files": base_group["frame_files"],
                "cross_expression": True,
            }
        )
    return merged_groups


def render_group_frame_centric(
    group: dict[str, Any],
    *,
    output_root: Path,
    exp_name: str,
    mode: str,
    fps: float,
    image_weight: float,
    mask_weight: float,
    outline: bool,
    overwrite: bool,
    render_separate: bool = True,
    render_merged: bool = False,
) -> dict[str, int]:
    counts = {
        "separate_picture_dirs": 0,
        "separate_videos": 0,
        "merged_picture_dirs": 0,
        "merged_videos": 0,
        "frames": 0,
        "skipped_outputs": 0,
    }
    frame_files: list[Path] = group["frame_files"]
    object_dirs: list[Path] = group["object_dirs"]
    if not frame_files or not object_dirs:
        return counts

    do_picture = mode in {"picture", "both"}
    do_video_mode = mode in {"video", "both"}
    first_image = load_rgb(frame_files[0]) if do_video_mode else None
    frame_size = (first_image.shape[1], first_image.shape[0]) if first_image is not None else None
    temp_root = output_root / "_tmp_video"

    object_infos: list[dict[str, Any]] = []
    writers: list[tuple[cv2.VideoWriter, Path]] = []
    try:
        for object_idx, object_dir in enumerate(object_dirs):
            color = PALETTE[object_idx % len(PALETTE)]
            label = object_label(object_dir)
            picture_dir = (
                output_root
                / "picture"
                / "separate"
                / exp_name
                / group["video_id"]
                / group["json_id"]
                / object_dir.name
            )
            video_path = (
                output_root
                / "video"
                / "separate"
                / exp_name
                / group["video_id"]
                / group["json_id"]
                / f"{object_dir.name}.mp4"
            )
            writer = None
            temp_path = None
            if render_separate and do_video_mode:
                if overwrite or not video_path.exists():
                    assert frame_size is not None
                    writer, temp_path = open_video_writer(video_path, frame_size, fps, temp_root)
                    writers.append((writer, temp_path))
                else:
                    counts["skipped_outputs"] += 1
            object_infos.append(
                {
                    "object_dir": object_dir,
                    "color": color,
                    "label": label,
                    "picture_dir": picture_dir,
                    "video_path": video_path,
                    "writer": writer,
                    "temp_path": temp_path,
                }
            )

        merged_picture_dir = output_root / "picture" / "merged" / exp_name / group["video_id"] / group["json_id"]
        merged_video_path = output_root / "video" / "merged" / exp_name / group["video_id"] / f"{group['json_id']}.mp4"
        merged_writer = None
        merged_temp_path = None
        if render_merged and do_video_mode:
            if overwrite or not merged_video_path.exists():
                assert frame_size is not None
                merged_writer, merged_temp_path = open_video_writer(merged_video_path, frame_size, fps, temp_root)
                writers.append((merged_writer, merged_temp_path))
            else:
                counts["skipped_outputs"] += 1

        for frame_path in frame_files:
            image = load_rgb(frame_path)
            masks_with_info = []
            for info in object_infos:
                mask = load_mask(info["object_dir"] / f"{frame_path.stem}.png", image.shape[:2])
                masks_with_info.append((mask, info["color"], info["label"], info))

            for mask, color, label, info in masks_with_info:
                if not render_separate or (not do_picture and info["writer"] is None):
                    continue
                rendered = apply_overlay(
                    image,
                    [(mask, color, label)],
                    image_weight=image_weight,
                    mask_weight=mask_weight,
                    outline=outline,
                )
                if do_picture:
                    out_path = info["picture_dir"] / f"{frame_path.stem}.jpg"
                    if overwrite or not out_path.exists():
                        save_jpg(out_path, rendered)
                        counts["frames"] += 1
                    else:
                        counts["skipped_outputs"] += 1
                if info["writer"] is not None:
                    info["writer"].write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

            if render_merged:
                merged_masks = [(mask, color, label) for mask, color, label, _info in masks_with_info]
                rendered = apply_overlay(
                    image,
                    merged_masks,
                    image_weight=image_weight,
                    mask_weight=mask_weight,
                    outline=outline,
                )
                if do_picture:
                    out_path = merged_picture_dir / f"{frame_path.stem}.jpg"
                    if overwrite or not out_path.exists():
                        save_jpg(out_path, rendered)
                        counts["frames"] += 1
                    else:
                        counts["skipped_outputs"] += 1
                if merged_writer is not None:
                    merged_writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

        for info in object_infos:
            if render_separate and do_picture:
                write_json(
                    info["picture_dir"] / "legend.json",
                    {
                        "type": "separate",
                        "video_id": group["video_id"],
                        "json_id": group["json_id"],
                        "objects": [
                            {
                                "object_dir": info["object_dir"].name,
                                "color": list(info["color"]),
                                "label": info["label"],
                                "prompt": read_object_prompt(info["object_dir"]),
                            }
                        ],
                    },
                )
                counts["separate_picture_dirs"] += 1
            if render_separate and info["writer"] is not None and info["temp_path"] is not None:
                finalize_video(info["writer"], info["temp_path"], info["video_path"])
                info["writer"] = None
                write_json(
                    info["video_path"].with_suffix(".legend.json"),
                    {
                        "type": "separate",
                        "video_id": group["video_id"],
                        "json_id": group["json_id"],
                        "objects": [
                            {
                                "object_dir": info["object_dir"].name,
                                "color": list(info["color"]),
                                "label": info["label"],
                                "prompt": read_object_prompt(info["object_dir"]),
                            }
                        ],
                    },
                )
                counts["separate_videos"] += 1

        if render_merged:
            if do_picture:
                write_json(
                    merged_picture_dir / "legend.json",
                    {
                        "type": "merged",
                        "video_id": group["video_id"],
                        "json_id": group["json_id"],
                        "objects": build_legend(group),
                    },
                )
                counts["merged_picture_dirs"] += 1
            if merged_writer is not None and merged_temp_path is not None:
                finalize_video(merged_writer, merged_temp_path, merged_video_path)
                merged_writer = None
                write_json(
                    merged_video_path.with_suffix(".legend.json"),
                    {
                        "type": "merged",
                        "video_id": group["video_id"],
                        "json_id": group["json_id"],
                        "objects": build_legend(group),
                    },
                )
                counts["merged_videos"] += 1
    finally:
        for writer, temp_path in writers:
            writer.release()
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError as exc:
                    warnings.warn(f"Could not remove temporary video {temp_path}: {exc}", RuntimeWarning)
    return counts


def main() -> int:
    args = parse_args()
    run_root = Path(args.run_root).resolve()
    exp_name = args.exp_name
    if not re.fullmatch(r"[A-Za-z0-9_-]+", exp_name):
        raise ValueError("--exp-name may only contain letters, numbers, underscore, and hyphen")
    output_root = run_root / "combine"
    fps = resolve_fps(run_root, args.fps)
    groups = list_groups(
        run_root,
        exp_name,
        set(args.only_video_id or []) or None,
        set(args.only_json_id or []) or None,
    )
    if args.limit_groups is not None:
        groups = groups[: args.limit_groups]

    groups_with_objects = [group for group in groups if group["object_dirs"] and group["frame_files"]]
    multi_object_groups = [group for group in groups_with_objects if len(group["object_dirs"]) >= 2]
    cross_expression_groups = build_cross_expression_groups(groups_with_objects)
    print(f"planned_groups: {len(groups)}")
    print(f"groups_with_objects: {len(groups_with_objects)}")
    print(f"multi_object_groups: {len(multi_object_groups)}")
    print(f"cross_expression_merged_groups: {len(cross_expression_groups)}")
    print(f"output_root: {output_root}")
    print(f"mode: {args.mode}")
    print(f"strategy: {args.strategy}")

    summary: dict[str, Any] = {
        "run_root": str(run_root),
        "exp_name": exp_name,
        "output_root": str(output_root),
        "mode": args.mode,
        "strategy": args.strategy,
        "fps": fps,
        "image_weight": args.image_weight,
        "mask_weight": args.mask_weight,
        "outline": args.outline,
        "planned_groups": len(groups),
        "groups_with_objects": len(groups_with_objects),
        "multi_object_groups": len(multi_object_groups),
        "cross_expression_merged_groups": len(cross_expression_groups),
        "skipped_no_objects_or_frames": len(groups) - len(groups_with_objects),
        "separate_picture_dirs": 0,
        "separate_videos": 0,
        "merged_picture_dirs": 0,
        "merged_videos": 0,
        "written_frames": 0,
        "skipped_outputs": 0,
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    for group in groups_with_objects:
        render_counts = render_group_frame_centric(
            group,
            output_root=output_root,
            exp_name=exp_name,
            mode=args.mode,
            fps=fps,
            image_weight=args.image_weight,
            mask_weight=args.mask_weight,
            outline=args.outline,
            overwrite=args.overwrite,
            render_separate=True,
            render_merged=len(group["object_dirs"]) >= 2 and args.strategy == "separate_merged",
        )
        summary["separate_picture_dirs"] += render_counts["separate_picture_dirs"]
        summary["separate_videos"] += render_counts["separate_videos"]
        summary["merged_picture_dirs"] += render_counts["merged_picture_dirs"]
        summary["merged_videos"] += render_counts["merged_videos"]
        summary["written_frames"] += render_counts["frames"]
        summary["skipped_outputs"] += render_counts["skipped_outputs"]

    if args.strategy == "separate_merged":
        for group in cross_expression_groups:
            render_counts = render_group_frame_centric(
                group,
                output_root=output_root,
                exp_name=exp_name,
                mode=args.mode,
                fps=fps,
                image_weight=args.image_weight,
                mask_weight=args.mask_weight,
                outline=args.outline,
                overwrite=args.overwrite,
                render_separate=False,
                render_merged=True,
            )
            summary["merged_picture_dirs"] += render_counts["merged_picture_dirs"]
            summary["merged_videos"] += render_counts["merged_videos"]
            summary["written_frames"] += render_counts["frames"]
            summary["skipped_outputs"] += render_counts["skipped_outputs"]

    write_json(output_root / "combine_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
