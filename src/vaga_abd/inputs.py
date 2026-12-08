"""Video paths and portable episode metadata."""

import json
from pathlib import Path
import numpy as np
from .video import VIEWS, frame_index, index_video


def read_manifest(path):
    """Read one episode per line; camera paths are relative to the metadata file."""
    path = Path(path).expanduser().resolve()
    records = []
    seen = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sid = record["id"]
        if sid in seen or Path(sid).name != sid or sid in (".", ".."):
            raise ValueError(f"Invalid or duplicate ID: {sid}")
        seen.add(sid)
        views = {}
        for view in VIEWS:
            entry = record["views"].get(view)
            if not entry:
                views[view] = None
                continue
            video = Path(entry["path"]).expanduser()
            views[view] = str(video if video.is_absolute() else path.parent / video)
        if not views["main"]:
            raise ValueError(f"Main view is missing: {sid}")
        records.append({**record, "views": views})
    if not records:
        raise ValueError("Manifest is empty")
    return records


def prepare_record(record, output):
    """Build temporary frame indices for a selected episode."""
    paths = record["views"]
    sample = prepare_videos(
        paths["main"], paths.get("left_wrist"), paths.get("right_wrist"),
        output, record["id"],
    )
    if "frame_count" in record and record["frame_count"] != sample["n_frames"]:
        raise ValueError(f"Video frame count differs from metadata: {record['id']}")
    for field in ("fps", "duration_sec"):
        if field in record:
            sample[field] = record[field]
    return sample


def prepare_videos(main, left_wrist, right_wrist, output, sid="video"):
    """Index episode videos in their own PTS timelines, then align nearest frames."""
    if Path(sid).name != sid or sid in (".", ".."):
        raise ValueError("ID must be a filename stem")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    children = []
    for view, video in zip(VIEWS, [main, left_wrist, right_wrist]):
        if not video:
            children.append({"view": view, "missing": True})
            continue
        video = Path(video).expanduser().resolve()
        index = (output / f"{sid}.{view}.npz").resolve()
        n, duration = index_video(video, index)
        children.append(
            {
                "id": f"{sid}_{view}",
                "view": view,
                "video": str(video),
                "index": str(index),
                "n_frames": n,
                "fps": n / duration,
            }
        )
    main_index = frame_index(children[0])
    timeline = main_index["timestamps"]
    arrays = dict(main_index)
    for view, child in zip(VIEWS, children):
        if child.get("missing"):
            continue
        times = frame_index(child)["timestamps"]
        right = np.searchsorted(times, timeline).clip(0, len(times) - 1)
        left = (right - 1).clip(0, len(times) - 1)
        arrays[view + "_indices"] = np.where(
            abs(times[left] - timeline) <= abs(times[right] - timeline), left, right
        ).astype(np.int64)
    index = (output / f"{sid}.npz").resolve()
    np.savez_compressed(index, **arrays)
    return {
        "id": sid,
        "identity": sid,
        "group": "multiview",
        "view": "multiview",
        "view_order": list(VIEWS),
        "views": children,
        "video": children[0]["video"],
        "index": str(index),
        "n_frames": len(timeline),
        "fps": children[0]["fps"],
        "duration_sec": float(timeline[-1] + 1 / children[0]["fps"]),
    }
