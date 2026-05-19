from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BatchJsonTask:
    video_id: str
    json_id: str
    path: Path


def iter_batch_json_tasks(
    batch_root: Path,
    *,
    only_video_ids: set[str] | None = None,
    only_json_ids: set[str] | None = None,
    skip_video_ids: set[str] | None = None,
) -> list[BatchJsonTask]:
    skip_video_ids = skip_video_ids or {"_errors"}
    tasks: list[BatchJsonTask] = []
    for path in sorted(batch_root.glob("*/*.json")):
        video_id = path.parent.name
        json_id = path.stem
        if video_id in skip_video_ids:
            continue
        if only_video_ids and video_id not in only_video_ids:
            continue
        if only_json_ids and json_id not in only_json_ids:
            continue
        tasks.append(BatchJsonTask(video_id=video_id, json_id=json_id, path=path))
    return tasks
