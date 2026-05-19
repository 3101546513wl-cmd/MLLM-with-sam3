from __future__ import annotations

import re
from typing import Any


def safe_name(text: str) -> str:
    text = re.sub(r"[^\w\-\.]+", "_", text.strip(), flags=re.UNICODE)
    return text.strip("._") or "item"


def select_result_items(
    result_json: dict[str, Any],
    selected_indices: set[int] | None,
) -> list[tuple[int, dict[str, Any]]]:
    selected: list[tuple[int, dict[str, Any]]] = []
    for idx, item in enumerate(result_json.get("results", []), start=1):
        if selected_indices and idx not in selected_indices:
            continue
        selected.append((idx, item))
    return selected


def looks_like_person_target(text: str | None) -> bool:
    text = (text or "").lower()
    return any(
        token in text
        for token in (
            "人",
            "男子",
            "女人",
            "女孩",
            "男孩",
            "行人",
            "person",
            "people",
            "man",
            "woman",
            "boy",
            "girl",
        )
    )


def is_generic_object_name(text: str | None) -> bool:
    text = (text or "").strip().lower()
    return text in {"", "object", "target", "item", "thing", "目标", "物体", "对象"}


def english_hint_for_object(object_name: str) -> str | None:
    lower = object_name.lower()
    hints = [
        (("斜挎包", "挎包", "crossbody"), "crossbody bag"),
        (("背包", "书包", "双肩包", "backpack"), "backpack"),
        (("手提包", "提包", "包裹", "包", "bag"), "bag"),
        (("摩托车", "motorcycle", "motorbike"), "motorcycle"),
        (("自行车", "bike", "bicycle"), "bicycle"),
        (("瓶", "bottle"), "bottle"),
        (("伞", "umbrella"), "umbrella"),
        (("帽", "hat", "cap"), "hat"),
        (("手机", "phone"), "phone"),
        (("车", "car"), "car"),
    ]
    for keys, hint in hints:
        if any(key in lower or key in object_name for key in keys):
            return hint
    return None


def build_object_focused_prompt(
    *,
    object_name: str,
    discriminative_description: str | None,
    target_event: str | None,
) -> str:
    object_hint = english_hint_for_object(object_name)
    object_title = (
        f"{object_name} ({object_hint})"
        if object_hint and object_hint not in object_name.lower()
        else object_name
    )
    description = discriminative_description or target_event or object_name
    person_target = looks_like_person_target(object_name) or (
        is_generic_object_name(object_name) and looks_like_person_target(target_event)
    )
    if person_target:
        return (
            f"只分割目标人物本体：{object_title}。\n"
            f"定位参考：{description}\n"
            "请让 segment_phrase 使用表示该人物整体的简单名词短语，并选择完整人物 mask。"
        )

    phrase_hint = object_hint or object_name
    return (
        f"只分割目标物体本体：{object_title}。\n"
        f"定位参考：{description}\n"
        "重要：描述中的人、身体、衣服、背景只用于定位，不是分割目标；不要选择整个人的 mask。\n"
        f"调用 segment_phrase 时优先使用表示目标物体本体的简单名词短语，例如“{phrase_hint}”。"
        "如果这个词不理想，只能换成同一目标物体的同义词或更通用物体类别，不要改成 person/man/人物。"
    )


def prompt_for_item(item: dict[str, Any], result_json: dict[str, Any], prompt_source: str) -> str | None:
    object_name = item.get("object_name")
    if prompt_source == "object_name":
        return object_name
    if prompt_source == "target_event":
        return result_json.get("target_event")
    if prompt_source == "object_focused":
        return build_object_focused_prompt(
            object_name=object_name or "object",
            discriminative_description=item.get("discriminative_description"),
            target_event=result_json.get("target_event"),
        )
    return item.get("discriminative_description")
