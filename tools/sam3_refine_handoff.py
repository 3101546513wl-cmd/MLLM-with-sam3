#!/usr/bin/env python3
"""Refine a SAM3 mask handoff package without modifying the input package.

The expected handoff package contains a manifest plus image/draft/QA evidence.
This tool writes only the return contract:

    <output-root>/<handoff-name>/<priority>/sam3_outputs/
    <output-root>/<handoff-name>/<priority>/review_reports/
    <output-root>/<handoff-name>/<priority>/combine/        (optional)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_HANDOFF_ROOT = Path(os.environ.get("SAM3_HANDOFF_ROOT", WORKSPACE_ROOT / "sam3_mask_refinement_2026-05-18"))
DEFAULT_OUTPUT_BASE = Path(os.environ.get("SAM3_OUTPUT_ROOT", REPO_ROOT / "output"))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("SAM3_REFINE_OUTPUT_ROOT", DEFAULT_OUTPUT_BASE / "refine"))
DEFAULT_SAM3_OFFICIAL_ROOT = Path(os.environ.get("SAM3_OFFICIAL_ROOT", REPO_ROOT / "sam3_official"))
DEFAULT_CHECKPOINT = Path(os.environ.get("SAM3_CHECKPOINT", REPO_ROOT / "checkpoints" / "sam3.pt"))
DEFAULT_BASE_URL = (
    os.environ.get("QWEN_BASE_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or "https://coding.dashscope.aliyuncs.com/v1"
)
DEFAULT_MODEL = os.environ.get("SAM3_REFINE_MODEL") or os.environ.get("QWEN_MODEL") or "qwen3.5-plus"
DEFAULT_KEY_ENVS = "QWEN_API_KEY,DASHSCOPE_API_KEY,OPENAI_API_KEY,ARK_API_KEY,SAM3_AGENT_API_KEY"
STATUS_RANK = {"pass": 0, "needs_manual_fix": 1, "reject": 2}
OBJECT_TYPES = {"person", "disabled_vehicle", "lost_tire", "none"}


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM3 refinement for a handoff package and write return files "
            "to output/refine/<handoff-name>."
        )
    )
    parser.add_argument("--handoff-root", default=str(DEFAULT_HANDOFF_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--priority", choices=("P0", "P1", "P2", "all"), default="P0")
    parser.add_argument("--only-sample-id", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sam3-official-root", default=str(DEFAULT_SAM3_OFFICIAL_ROOT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--low-conf-fallback", type=float, default=0.2)
    parser.add_argument("--llm-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--llm-model", default=DEFAULT_MODEL)
    parser.add_argument("--llm-api-key-env", default=DEFAULT_KEY_ENVS)
    parser.add_argument("--llm-max-image-side", type=int, default=1024)
    parser.add_argument("--llm-image-quality", type=int, default=85)
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Generate colored image overlays beside masks and review JSON files.",
    )
    parser.add_argument("--combine-mask-alpha", type=float, default=0.3)
    parser.add_argument(
        "--no-combine-outline",
        dest="combine_outline",
        action="store_false",
        help="Disable combine overlay outline.",
    )
    parser.add_argument(
        "--no-llm-review",
        dest="llm_review",
        action="store_false",
        help="Disable the optional post-SAM3 LLM review. Pre-LLM remains mandatory for P0/P1.",
    )
    parser.set_defaults(llm_review=True, combine_outline=True)
    return parser.parse_args()


def resolve_handoff_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "manifest.json").exists():
        return path
    nested = path / path.name
    if (nested / "manifest.json").exists():
        return nested.resolve()
    candidates = [child for child in path.iterdir() if child.is_dir() and (child / "manifest.json").exists()] if path.exists() else []
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise FileNotFoundError(f"Cannot find manifest.json under {path}")


def load_manifest(handoff_root: Path) -> dict[str, Any]:
    manifest_path = handoff_root / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "items" not in manifest or not isinstance(manifest["items"], list):
        raise ValueError(f"Invalid manifest format: {manifest_path}")
    return manifest


def select_samples(manifest: dict[str, Any], priority: str, only_sample_ids: list[str]) -> list[dict[str, Any]]:
    only = set(only_sample_ids or [])
    samples: list[dict[str, Any]] = []
    for item in manifest["items"]:
        if priority != "all" and item.get("priority") != priority:
            continue
        if only and item.get("sample_id") not in only:
            continue
        samples.append(item)
    return samples


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel_path(item: dict[str, Any], key: str, fallback: str) -> str:
    return item.get(key) or fallback.format(sample_id=item["sample_id"])


def item_path(handoff_root: Path, item: dict[str, Any], key: str, fallback: str) -> Path:
    return handoff_root / rel_path(item, key, fallback)


def normalize_object_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in OBJECT_TYPES:
        return text
    if text in {"pedestrian", "pedestrian_intrusion", "human", "man", "woman", "person"}:
        return "person"
    if text in {"vehicle", "car", "sedan", "truck", "bus", "disabled_vehicle", "abnormal_stop"}:
        return "disabled_vehicle"
    if text in {"tire", "tyre", "road_debris", "lost_tire"}:
        return "lost_tire"
    return "none" if not text else text


def infer_object_type(annotation: dict[str, Any] | None, draft_json: dict[str, Any] | None) -> str:
    if not annotation:
        return "none"
    candidates = [
        annotation.get("base_object_type"),
        annotation.get("category_name"),
        annotation.get("event_type"),
        annotation.get("base_vehicle_type"),
    ]
    for category in draft_json.get("categories", []) if draft_json else []:
        candidates.append(category.get("name"))
    for value in candidates:
        normalized = normalize_object_type(value)
        if normalized in OBJECT_TYPES and normalized != "none":
            return normalized
    return "none"


def extract_draft_info(item: dict[str, Any], handoff_root: Path) -> dict[str, Any]:
    sample_id = item["sample_id"]
    draft_path = item_path(handoff_root, item, "input_json", "draft_json/{sample_id}__input.json")
    draft_json = read_json(draft_path)
    if draft_json is None:
        return {
            "draft_path": draft_path,
            "draft_json": None,
            "hard_negative": item.get("priority") == "P2",
            "object_type": "none",
            "bbox_xywh": None,
            "draft_area": 0,
            "annotation": None,
            "missing_draft_json": True,
        }

    annotations = draft_json.get("annotations") or []
    annotation = annotations[0] if annotations else None
    hard_negative = bool(draft_json.get("hard_negative")) or len(annotations) == 0 or item.get("action") == "verify_empty_mask_only"
    bbox = annotation.get("bbox") if annotation else None
    bbox_xywh = [int(round(float(v))) for v in bbox[:4]] if isinstance(bbox, list) and len(bbox) >= 4 else None
    draft_area = 0
    if annotation:
        draft_area = int(round(float(annotation.get("area_px") or 0)))
    if draft_area <= 0 and bbox_xywh:
        draft_area = max(0, bbox_xywh[2]) * max(0, bbox_xywh[3])
    return {
        "draft_path": draft_path,
        "draft_json": draft_json,
        "hard_negative": hard_negative,
        "object_type": "none" if hard_negative else infer_object_type(annotation, draft_json),
        "bbox_xywh": bbox_xywh,
        "draft_area": draft_area,
        "annotation": annotation,
        "missing_draft_json": False,
    }


def default_prompt_for_object(object_type: str) -> str:
    prompts = {
        "person": "visible pedestrian person",
        "disabled_vehicle": "disabled stopped vehicle",
        "lost_tire": "lost tire road debris",
        "none": "",
    }
    return prompts.get(object_type, object_type)


def sanitize_pre_llm_result(result: dict[str, Any], draft_info: dict[str, Any]) -> dict[str, Any]:
    object_type = normalize_object_type(result.get("object_type"))
    if object_type not in OBJECT_TYPES:
        object_type = draft_info["object_type"]
    prompt = str(result.get("sam3_text_prompt") or "").strip()
    if not prompt and object_type != "none":
        prompt = default_prompt_for_object(object_type)
    return {
        "object_type": object_type,
        "sam3_text_prompt": prompt,
        "use_box_prompt": bool(result.get("use_box_prompt", True)),
        "reason": str(result.get("reason") or "").strip(),
        "raw": result,
    }


def encode_pil_image(image: Image.Image, max_side: int, quality: int) -> str:
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def encode_image_path(path: Path, max_side: int, quality: int) -> str | None:
    if not path.exists():
        return None
    with Image.open(path) as image:
        return encode_pil_image(image, max_side, quality)


def image_content(label: str, data_url: str | None) -> list[dict[str, Any]]:
    if not data_url:
        return [{"type": "text", "text": f"{label}: missing"}]
    return [
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]


def extract_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("LLM returned empty text")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in LLM response: {text[:200]}")
    depth = 0
    in_string = False
    escaped = False
    for pos in range(start, len(text)):
        char = text[pos]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : pos + 1])
    raise ValueError(f"Unclosed JSON object in LLM response: {text[:200]}")


def get_api_key(env_csv: str) -> tuple[str, str]:
    for name in [part.strip() for part in env_csv.split(",") if part.strip()]:
        value = os.environ.get(name)
        if value:
            return value, name
    raise RuntimeError(f"Missing API key; set one of: {env_csv}")


def create_openai_client(args: argparse.Namespace):
    from openai import OpenAI

    api_key, api_key_env = get_api_key(args.llm_api_key_env)
    client = OpenAI(api_key=api_key, base_url=args.llm_base_url)
    return client, api_key_env


def call_llm_json(client: Any, model: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    messages = [{"role": "user", "content": content}]
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:
        if "response_format" not in str(exc):
            raise
        kwargs.pop("response_format", None)
        response = client.chat.completions.create(**kwargs)
    text = response.choices[0].message.content
    if isinstance(text, list):
        text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
    return extract_json_object(str(text))


def draft_summary(draft_info: dict[str, Any]) -> dict[str, Any]:
    draft_json = draft_info.get("draft_json") or {}
    annotation = draft_info.get("annotation") or {}
    return {
        "hard_negative": draft_info.get("hard_negative"),
        "draft_object_type": draft_info.get("object_type"),
        "bbox_xywh": draft_info.get("bbox_xywh"),
        "draft_area": draft_info.get("draft_area"),
        "category_name": annotation.get("category_name"),
        "base_object_type": annotation.get("base_object_type"),
        "base_vehicle_type": annotation.get("base_vehicle_type"),
        "categories": [cat.get("name") for cat in draft_json.get("categories", [])],
    }


def pre_llm_understand(
    *,
    item: dict[str, Any],
    handoff_root: Path,
    draft_info: dict[str, Any],
    client: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    image_path = item_path(handoff_root, item, "image", "images/{sample_id}.png")
    draft_mask_path = item_path(handoff_root, item, "input_mask", "draft_masks/{sample_id}__input_mask.png")
    qa_overlay_path = item_path(handoff_root, item, "qa_overlay", "qa_overlays/{sample_id}__overlay.png")
    qa_crop_path = item_path(handoff_root, item, "qa_crop", "qa_crops/{sample_id}__crop.png")
    summary = draft_summary(draft_info)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are a SAM3 mask-refinement planning assistant. "
                "Read the original image, draft JSON summary, draft mask, QA overlay and QA crop. "
                "Choose exactly one target object type from person, disabled_vehicle, lost_tire, none. "
                "Return strict JSON only with keys: object_type, sam3_text_prompt, use_box_prompt, reason. "
                "The SAM3 text prompt must describe only the target object body, not context or background. "
                "If the item is a hard negative, use object_type none and empty sam3_text_prompt.\n\n"
                f"sample_id={item['sample_id']}\n"
                f"priority={item.get('priority')}\n"
                f"action={item.get('action')}\n"
                f"draft_summary={json.dumps(summary, ensure_ascii=False)}"
            ),
        }
    ]
    content.extend(image_content("original image", encode_image_path(image_path, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("draft binary mask", encode_image_path(draft_mask_path, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("QA overlay", encode_image_path(qa_overlay_path, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("QA crop", encode_image_path(qa_crop_path, args.llm_max_image_side, args.llm_image_quality)))
    result = call_llm_json(client, args.llm_model, content)
    return sanitize_pre_llm_result(result, draft_info)


def import_sam3_modules(sam3_official_root: Path):
    resolved_root = sam3_official_root.resolve()
    trusted_root = DEFAULT_SAM3_OFFICIAL_ROOT.resolve()
    if resolved_root != trusted_root and os.environ.get("SAM3_ALLOW_UNTRUSTED_SAM3_ROOT") != "1":
        raise ValueError(
            f"Refusing to import SAM3 code from untrusted path: {resolved_root}. "
            "Set SAM3_ALLOW_UNTRUSTED_SAM3_ROOT=1 only if you trust that local code."
        )
    root_str = str(resolved_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    return build_sam3_image_model, Sam3Processor


def build_processor(
    *,
    sam3_official_root: Path,
    checkpoint: Path,
    device: str,
    confidence_threshold: float,
):
    build_sam3_image_model, Sam3Processor = import_sam3_modules(sam3_official_root)
    bpe_path = sam3_official_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    model = build_sam3_image_model(
        bpe_path=str(bpe_path),
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=device,
        eval_mode=True,
    )
    return Sam3Processor(model, device=device, confidence_threshold=confidence_threshold)


def normalized_cxcywh(bbox_xywh: list[int], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x, y, w, h = bbox_xywh
    cx = (x + w / 2.0) / max(width, 1)
    cy = (y + h / 2.0) / max(height, 1)
    bw = w / max(width, 1)
    bh = h / max(height, 1)
    return [float(max(0.0, min(1.0, v))) for v in (cx, cy, bw, bh)]


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def choose_mask_from_state(state: dict[str, Any], image_size: tuple[int, int]) -> tuple[np.ndarray, float | None, bool]:
    masks = state.get("masks")
    if masks is None:
        return np.zeros((image_size[1], image_size[0]), dtype=np.uint8), None, True
    arr = tensor_to_numpy(masks)
    if arr.size == 0 or arr.shape[0] == 0:
        return np.zeros((image_size[1], image_size[0]), dtype=np.uint8), None, True
    scores = state.get("scores")
    score_value: float | None = None
    index = 0
    if scores is not None:
        score_arr = tensor_to_numpy(scores).reshape(-1)
        if score_arr.size:
            index = int(np.argmax(score_arr))
            score_value = float(score_arr[index])
    mask = np.squeeze(arr[index])
    mask_uint8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    expected = (image_size[1], image_size[0])
    if mask_uint8.shape != expected:
        mask_uint8 = np.asarray(Image.fromarray(mask_uint8).resize(image_size, Image.Resampling.NEAREST))
        mask_uint8 = np.where(mask_uint8 > 0, 255, 0).astype(np.uint8)
    return mask_uint8, score_value, False


def run_sam3_inference(
    *,
    processor: Any,
    image: Image.Image,
    text_prompt: str,
    bbox_xywh: list[int] | None,
    use_box_prompt: bool,
    confidence_threshold: float,
    low_conf_fallback: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    processor.set_confidence_threshold(confidence_threshold)
    state = processor.set_image(image)
    state = processor.set_text_prompt(text_prompt, state)
    if use_box_prompt and bbox_xywh:
        state = processor.add_geometric_prompt(
            box=normalized_cxcywh(bbox_xywh, image.size),
            label=True,
            state=state,
        )
    mask, score, empty = choose_mask_from_state(state, image.size)
    used_fallback = False
    if empty and low_conf_fallback < confidence_threshold:
        used_fallback = True
        state = processor.set_confidence_threshold(low_conf_fallback, state)
        mask, score, empty = choose_mask_from_state(state, image.size)
    return mask, {
        "score": score,
        "mask_empty": empty or int(np.count_nonzero(mask)) == 0,
        "used_low_conf_fallback": used_fallback,
    }


def save_mask_png(path: Path, mask: np.ndarray, image_size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if mask.shape != (image_size[1], image_size[0]):
        mask = np.asarray(Image.fromarray(mask).resize(image_size, Image.Resampling.NEAREST))
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    Image.fromarray(mask, mode="L").save(path)


def tight_bbox_xywh(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def bbox_iou_xywh(a: list[int] | None, b: list[int] | None) -> float | None:
    if not a or not b:
        return None
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else None


def heuristic_verdict(mask: np.ndarray, draft_info: dict[str, Any], image_size: tuple[int, int]) -> dict[str, Any]:
    if mask.shape != (image_size[1], image_size[0]):
        return {"status": "reject", "reason": "size_mismatch", "mask_bbox": None, "iou": None, "area_ratio": None}
    mask_area = int(np.count_nonzero(mask))
    if draft_info.get("hard_negative"):
        status = "pass" if mask_area == 0 else "needs_manual_fix"
        reason = "hard_negative_empty" if mask_area == 0 else "neg_should_be_empty"
        return {"status": status, "reason": reason, "mask_bbox": tight_bbox_xywh(mask), "iou": None, "area_ratio": None}
    if draft_info.get("missing_draft_json"):
        return {"status": "reject", "reason": "missing_draft_json", "mask_bbox": tight_bbox_xywh(mask), "iou": None, "area_ratio": None}
    if mask_area == 0:
        return {"status": "reject", "reason": "empty_mask", "mask_bbox": None, "iou": 0.0, "area_ratio": 0.0}
    mask_bbox = tight_bbox_xywh(mask)
    iou = bbox_iou_xywh(mask_bbox, draft_info.get("bbox_xywh"))
    draft_area = int(draft_info.get("draft_area") or 0)
    area_ratio = float(mask_area / draft_area) if draft_area > 0 else None
    status = "pass"
    reason = "ok"
    if iou is not None and iou < 0.10:
        status, reason = "needs_manual_fix", "off_target"
    elif area_ratio is not None and area_ratio > 6.0:
        status, reason = "needs_manual_fix", "overflow"
    elif (iou is not None and iou < 0.30) or (area_ratio is not None and area_ratio > 3.0):
        status, reason = "needs_manual_fix", "borderline"
    return {"status": status, "reason": reason, "mask_bbox": mask_bbox, "iou": iou, "area_ratio": area_ratio}


def render_overlay(
    image: Image.Image,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 64, 64),
    alpha: float = 0.45,
    outline: bool = True,
) -> Image.Image:
    base = image.convert("RGBA")
    mask_bool = mask > 0
    overlay_arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay_arr[mask_bool, :3] = color
    overlay_arr[mask_bool, 3] = int(round(255 * alpha))
    overlay = Image.fromarray(overlay_arr, mode="RGBA")
    merged = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(merged)
    bbox = tight_bbox_xywh(mask)
    if outline and bbox:
        x, y, w, h = bbox
        draw.rectangle([x, y, x + w, y + h], outline=(255, 255, 0, 255), width=3)
    return merged.convert("RGB")


def short_label(object_type: str, sample_id: str) -> str:
    labels = {
        "person": "person",
        "disabled_vehicle": "disabled vehicle",
        "lost_tire": "lost tire",
        "none": "none",
    }
    return labels.get(object_type) or sample_id[:24]


def render_combine_overlay(
    *,
    image: Image.Image,
    mask: np.ndarray,
    object_type: str,
    sample_id: str,
    alpha: float,
    outline: bool,
) -> Image.Image:
    output = render_overlay(image, mask, color=(0, 188, 212), alpha=alpha, outline=False)
    draw = ImageDraw.Draw(output)
    label = short_label(object_type, sample_id)
    bbox = tight_bbox_xywh(mask)
    if bbox:
        x, y, w, _h = bbox
        label_x = max(4, x)
        label_y = max(4, y - 26)
    else:
        label_x, label_y = 8, 8
    try:
        text_bbox = draw.textbbox((label_x, label_y), label)
        pad = 5
        rect = [text_bbox[0] - pad, text_bbox[1] - pad, text_bbox[2] + pad, text_bbox[3] + pad]
    except Exception:
        rect = [label_x - 5, label_y - 5, label_x + 180, label_y + 24]
    draw.rectangle(rect, fill=(0, 0, 0))
    draw.text((label_x, label_y), label, fill=(255, 255, 255))
    if outline and bbox:
        x, y, w, h = bbox
        draw.rectangle([x, y, x + w, y + h], outline=(255, 230, 0), width=3)
    return output


def save_combine_overlay(
    *,
    path: Path,
    image: Image.Image,
    mask: np.ndarray,
    object_type: str,
    sample_id: str,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = render_combine_overlay(
        image=image,
        mask=mask,
        object_type=object_type,
        sample_id=sample_id,
        alpha=args.combine_mask_alpha,
        outline=args.combine_outline,
    )
    overlay.save(path, quality=95)


def post_llm_review(
    *,
    item: dict[str, Any],
    handoff_root: Path,
    image: Image.Image,
    sam3_mask: np.ndarray,
    draft_info: dict[str, Any],
    heuristic: dict[str, Any],
    client: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    qa_overlay_path = item_path(handoff_root, item, "qa_overlay", "qa_overlays/{sample_id}__overlay.png")
    qa_crop_path = item_path(handoff_root, item, "qa_crop", "qa_crops/{sample_id}__crop.png")
    sam3_overlay = render_overlay(image, sam3_mask)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are a strict QA reviewer for a SAM3 refinement output. "
                "Compare the original image, draft QA overlay, SAM3 overlay and QA crop. "
                "Return strict JSON only: {\"verdict\":\"pass|needs_manual_fix|reject\",\"reason\":\"...\"}. "
                "Reject if the mask targets the wrong object. Use needs_manual_fix for boundary problems, "
                "leakage, missing visible parts, or mask overflow.\n\n"
                f"sample_id={item['sample_id']}\n"
                f"target_object_type={draft_info.get('object_type')}\n"
                f"draft_bbox_xywh={draft_info.get('bbox_xywh')}\n"
                f"heuristic={json.dumps(heuristic, ensure_ascii=False)}"
            ),
        }
    ]
    content.extend(image_content("original image", encode_pil_image(image, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("draft QA overlay", encode_image_path(qa_overlay_path, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("SAM3 overlay", encode_pil_image(sam3_overlay, args.llm_max_image_side, args.llm_image_quality)))
    content.extend(image_content("QA crop", encode_image_path(qa_crop_path, args.llm_max_image_side, args.llm_image_quality)))
    result = call_llm_json(client, args.llm_model, content)
    verdict = str(result.get("verdict") or "needs_manual_fix").strip()
    if verdict not in STATUS_RANK:
        verdict = "needs_manual_fix"
    return {"verdict": verdict, "reason": str(result.get("reason") or "").strip(), "raw": result}


def stricter_status(heuristic_status: str, llm_status: str | None) -> str:
    if llm_status is None:
        return heuristic_status
    return heuristic_status if STATUS_RANK[heuristic_status] >= STATUS_RANK[llm_status] else llm_status


def notes_text(
    *,
    heuristic: dict[str, Any],
    pre_llm: dict[str, Any] | None,
    llm_review: dict[str, Any] | None,
    llm_error: str | None,
    sam3_meta: dict[str, Any] | None = None,
) -> str:
    iou = heuristic.get("iou")
    ratio = heuristic.get("area_ratio")
    parts = [
        f"heuristic={heuristic.get('status')}:{heuristic.get('reason')}",
        f"IoU={iou:.3f}" if isinstance(iou, (float, int)) else "IoU=n/a",
        f"area_ratio={ratio:.3f}" if isinstance(ratio, (float, int)) else "area_ratio=n/a",
    ]
    if pre_llm:
        parts.append(f"pre_llm={pre_llm.get('object_type')}:{pre_llm.get('reason')}")
    else:
        parts.append("pre_llm=skipped")
    if sam3_meta:
        score = sam3_meta.get("score")
        parts.append(f"sam3_score={score:.4f}" if isinstance(score, (float, int)) else "sam3_score=n/a")
    if llm_review:
        parts.append(f"llm={llm_review.get('verdict')}:{llm_review.get('reason')}")
    elif llm_error:
        parts.append(f"llm=error:{llm_error}")
    else:
        parts.append("llm=skipped")
    return "; ".join(parts)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process_one(
    *,
    item: dict[str, Any],
    handoff_root: Path,
    batch_root: Path,
    processor: Any | None,
    client: Any | None,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sample_id = item["sample_id"]
    started = time.perf_counter()
    image_rel = rel_path(item, "image", "images/{sample_id}.png")
    image_path = handoff_root / image_rel
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found for {sample_id}: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image_size = image.size
    draft_info = extract_draft_info(item, handoff_root)
    priority = str(item.get("priority") or "unknown")
    priority_root = batch_root / priority
    mask_rel = f"{priority}/sam3_outputs/{sample_id}__sam3_mask.png"
    review_rel = f"{priority}/review_reports/{sample_id}__sam3_review.json"
    combine_rel = f"{priority}/combine/{sample_id}__combine.png"
    mask_path = batch_root / mask_rel
    review_path = batch_root / review_rel
    combine_path = batch_root / combine_rel
    if (mask_path.exists() or review_path.exists()) and not args.overwrite:
        review = read_json(review_path) or {
            "sample_id": sample_id,
            "sam3_status": "pass",
            "mask_file": mask_rel,
            "object_type": draft_info.get("object_type", "none"),
            "visible_bbox_xywh": None,
            "source_image": image_rel,
            "notes": "skipped_existing",
        }
        summary = {
            "sample_id": sample_id,
            "priority": item.get("priority"),
            "action": item.get("action"),
            "status": "skipped_existing",
            "sam3_status": review.get("sam3_status"),
            "mask_file": mask_rel,
            "review_file": review_rel,
            "run_time_seconds": round(time.perf_counter() - started, 3),
        }
        return review, summary

    pre_llm: dict[str, Any] | None = None
    llm_review: dict[str, Any] | None = None
    llm_error: str | None = None
    sam3_meta: dict[str, Any] | None = None

    if draft_info.get("hard_negative"):
        mask = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
        heuristic = heuristic_verdict(mask, draft_info, image_size)
        final_status = "pass"
        object_type = "none"
    else:
        if client is None:
            raise RuntimeError("P0/P1 refinement requires an LLM client for pre-LLM understanding")
        pre_llm = pre_llm_understand(
            item=item,
            handoff_root=handoff_root,
            draft_info=draft_info,
            client=client,
            args=args,
        )
        if processor is None:
            raise RuntimeError("P0/P1 refinement requires a SAM3 processor")
        object_type = pre_llm["object_type"]
        if object_type == "none":
            mask = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
            sam3_meta = {"score": None, "mask_empty": True, "used_low_conf_fallback": False}
        else:
            mask, sam3_meta = run_sam3_inference(
                processor=processor,
                image=image,
                text_prompt=pre_llm["sam3_text_prompt"],
                bbox_xywh=draft_info.get("bbox_xywh"),
                use_box_prompt=pre_llm.get("use_box_prompt", True),
                confidence_threshold=args.confidence_threshold,
                low_conf_fallback=args.low_conf_fallback,
            )
        heuristic = heuristic_verdict(mask, draft_info, image_size)
        if args.llm_review and client is not None:
            try:
                llm_review = post_llm_review(
                    item=item,
                    handoff_root=handoff_root,
                    image=image,
                    sam3_mask=mask,
                    draft_info=draft_info,
                    heuristic=heuristic,
                    client=client,
                    args=args,
                )
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {exc}"
        final_status = stricter_status(heuristic["status"], llm_review.get("verdict") if llm_review else None)

    save_mask_png(mask_path, mask, image_size)
    visible_bbox = tight_bbox_xywh(mask)
    review = {
        "sample_id": sample_id,
        "sam3_status": final_status,
        "mask_file": mask_rel,
        "object_type": object_type,
        "visible_bbox_xywh": visible_bbox,
        "source_image": image_rel,
        "notes": notes_text(
            heuristic=heuristic,
            pre_llm=pre_llm,
            llm_review=llm_review,
            llm_error=llm_error,
            sam3_meta=sam3_meta,
        ),
    }
    write_json(review_path, review)
    if args.combine:
        save_combine_overlay(
            path=combine_path,
            image=image,
            mask=mask,
            object_type=object_type,
            sample_id=sample_id,
            args=args,
        )
        review["combine_file"] = combine_rel
        write_json(review_path, review)
    summary = {
        "sample_id": sample_id,
        "priority": item.get("priority"),
        "action": item.get("action"),
        "sam3_status": final_status,
        "heuristic_status": heuristic.get("status"),
        "heuristic_reason": heuristic.get("reason"),
        "heuristic_iou": heuristic.get("iou"),
        "heuristic_area_ratio": heuristic.get("area_ratio"),
        "llm_verdict": llm_review.get("verdict") if llm_review else None,
        "llm_reason": llm_review.get("reason") if llm_review else None,
        "llm_error": llm_error,
        "pre_llm_object_type": pre_llm.get("object_type") if pre_llm else None,
        "pre_llm_disagreement": bool(pre_llm and pre_llm.get("object_type") != draft_info.get("object_type")),
        "sam3_text_prompt": pre_llm.get("sam3_text_prompt") if pre_llm else None,
        "use_box_prompt": pre_llm.get("use_box_prompt") if pre_llm else None,
        "mask_present": bool(np.count_nonzero(mask) > 0),
        "mask_file": mask_rel,
        "review_file": review_rel,
        "combine_file": combine_rel if args.combine else None,
        "source_image": image_rel,
        "run_time_seconds": round(time.perf_counter() - started, 3),
    }
    return review, summary


def ensure_preflight(
    *,
    samples: list[dict[str, Any]],
    args: argparse.Namespace,
    sam3_official_root: Path,
    checkpoint: Path,
) -> None:
    if args.dry_run:
        return
    needs_positive_pipeline = any(item.get("priority") != "P2" and item.get("action") != "verify_empty_mask_only" for item in samples)
    if not needs_positive_pipeline:
        return
    if not sam3_official_root.exists():
        raise FileNotFoundError(f"SAM3 official root not found: {sam3_official_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint}")
    get_api_key(args.llm_api_key_env)


def count_by_key(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key))
        counts[value] = counts.get(value, 0) + 1
    return counts


def priority_values(samples: list[dict[str, Any]]) -> list[str]:
    values = sorted({str(item.get("priority") or "unknown") for item in samples})
    order = {"P0": 0, "P1": 1, "P2": 2}
    return sorted(values, key=lambda value: (order.get(value, 99), value))


def write_priority_summaries(batch_root: Path, summary_rows: list[dict[str, Any]]) -> None:
    by_priority: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        priority = str(row.get("priority") or "unknown")
        by_priority.setdefault(priority, []).append(row)
    for priority, rows in by_priority.items():
        summary = {
            "priority": priority,
            "planned_samples": len(rows),
            "success_count": sum(1 for row in rows if row.get("sam3_status") != "error"),
            "error_count": sum(1 for row in rows if row.get("sam3_status") == "error"),
            "status_counts": count_by_key(rows, "sam3_status"),
            "items": rows,
        }
        write_json(batch_root / priority / "review_reports" / "_run_summary.json", summary)


def main() -> int:
    configure_stdio()
    args = parse_args()
    handoff_root = resolve_handoff_root(Path(args.handoff_root))
    output_root = Path(args.output_root).expanduser().resolve()
    batch_root = output_root / handoff_root.name
    sam3_official_root = Path(args.sam3_official_root).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    manifest = load_manifest(handoff_root)
    samples = select_samples(manifest, args.priority, args.only_sample_id)

    print(f"handoff_root: {handoff_root}")
    print(f"output_root: {batch_root}")
    print(f"priority: {args.priority}")
    print(f"planned_samples: {len(samples)}")
    print(f"output_priority_dirs: {', '.join(priority_values(samples)) if samples else 'none'}")
    if samples:
        print(f"first_sample: {samples[0].get('sample_id')} priority={samples[0].get('priority')} action={samples[0].get('action')}")
    if args.dry_run:
        print("dry_run: no output files will be written")
        for item in samples:
            print(f"  {item.get('sample_id')} [{item.get('priority')}] {item.get('action')}")
        return 0
    if not samples:
        raise RuntimeError("No matching samples")

    ensure_preflight(samples=samples, args=args, sam3_official_root=sam3_official_root, checkpoint=checkpoint)
    batch_root.mkdir(parents=True, exist_ok=True)
    for priority in priority_values(samples):
        (batch_root / priority / "sam3_outputs").mkdir(parents=True, exist_ok=True)
        (batch_root / priority / "review_reports").mkdir(parents=True, exist_ok=True)
        if args.combine:
            (batch_root / priority / "combine").mkdir(parents=True, exist_ok=True)

    needs_positive_pipeline = any(item.get("priority") != "P2" and item.get("action") != "verify_empty_mask_only" for item in samples)
    client = None
    api_key_env = None
    processor = None
    if needs_positive_pipeline:
        client, api_key_env = create_openai_client(args)
        print(f"Using API key from {api_key_env}")
        processor = build_processor(
            sam3_official_root=sam3_official_root,
            checkpoint=checkpoint,
            device=args.device,
            confidence_threshold=args.confidence_threshold,
        )

    summary_rows: list[dict[str, Any]] = []
    success_count = 0
    error_count = 0
    started = time.perf_counter()
    for index, item in enumerate(samples, start=1):
        sample_id = item.get("sample_id")
        try:
            review, row = process_one(
                item=item,
                handoff_root=handoff_root,
                batch_root=batch_root,
                processor=processor,
                client=client,
                args=args,
            )
            summary_rows.append(row)
            success_count += 1
            print(f"[{index}/{len(samples)}] {review['sam3_status']} {sample_id} -> {review['mask_file']}")
        except Exception as exc:
            error_count += 1
            row = {
                "sample_id": sample_id,
                "priority": item.get("priority"),
                "action": item.get("action"),
                "sam3_status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            summary_rows.append(row)
            print(f"[{index}/{len(samples)}] error {sample_id}: {type(exc).__name__}: {exc}")

    summary = {
        "handoff_root": str(handoff_root),
        "output_root": str(batch_root),
        "priority": args.priority,
        "only_sample_id": args.only_sample_id,
        "priority_dirs": priority_values(samples),
        "planned_samples": len(samples),
        "success_count": success_count,
        "error_count": error_count,
        "status_counts": count_by_key(summary_rows, "sam3_status"),
        "api_key_env": api_key_env,
        "llm_model": args.llm_model,
        "llm_base_url": args.llm_base_url,
        "llm_review": args.llm_review,
        "combine": args.combine,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "items": summary_rows,
    }
    write_priority_summaries(batch_root, summary_rows)
    write_json(batch_root / "_run_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("planned_samples", "success_count", "error_count", "status_counts", "output_root", "priority_dirs")}, ensure_ascii=False, indent=2))
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
