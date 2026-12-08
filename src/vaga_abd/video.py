"""PTS-aligned bounded-memory video reads. No main-project imports."""

from pathlib import Path

import av
import numpy as np
import torch


def frame_index(record):
    with np.load(record["index"]) as data:
        return {k: data[k].copy() for k in data.files}


def iter_rgb(record, start=0, stop=None, resolution=224):
    index = frame_index(record)
    times = index["source_pts"]
    stop = len(times) if stop is None else stop
    if not 0 <= start < stop <= len(times):
        raise ValueError(f"Invalid frame interval {start}:{stop}")
    tolerance = min(float(np.min(np.diff(times))) * 0.35, 0.01)
    with av.open(record["video"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        # Seek to previous keyframe, discard until exact requested original PTS.
        container.seek(
            int(times[start] / stream.time_base), stream=stream, backward=True
        )
        wanted = start
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * frame.time_base)
            if timestamp < times[wanted] - tolerance:
                continue
            if abs(timestamp - times[wanted]) > tolerance:
                raise ValueError(
                    f"PTS mismatch {record['id']} frame {wanted}: {timestamp} != {times[wanted]}"
                )
            rgb = frame.reformat(
                width=resolution, height=resolution, format="rgb24"
            ).to_ndarray()
            yield rgb
            wanted += 1
            if wanted == stop:
                return
        raise ValueError(f"Video ended at {wanted}, expected {stop}: {record['video']}")


def to_tensor(frames):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


VIEWS = ("main", "left_wrist", "right_wrist")


def iter_aligned_rgb(record, mapping, start, stop, resolution):
    chosen = mapping[start:stop]
    source = iter_rgb(record, int(chosen[0]), int(chosen[-1]) + 1, resolution)
    cursor, current = int(chosen[0]) - 1, None
    try:
        for wanted in chosen:
            while cursor < wanted:
                current = next(source)
                cursor += 1
            yield current
    finally:
        source.close()


def iter_record_rgb(record, start=0, stop=None, resolution=224):
    if record.get("group") != "multiview":
        yield from iter_rgb(record, start, stop, resolution)
        return
    if (
        record["view_order"] != list(VIEWS)
        or tuple(r["view"] for r in record["views"]) != VIEWS
    ):
        raise ValueError("Three-view order must be main, left_wrist, right_wrist")
    stop = record["n_frames"] if stop is None else stop
    index = frame_index(record)
    available = [
        (v, child)
        for v, child in zip(VIEWS, record["views"])
        if not child.get("missing")
    ]
    streams = [
        iter_aligned_rgb(child, index[v + "_indices"], start, stop, resolution)
        for v, child in available
    ]
    try:
        for frames in zip(*streams, strict=True):
            by_view = dict(zip([v for v, _ in available], frames))
            yield tuple(by_view.get(v) for v in VIEWS)
    finally:
        for stream in streams:
            stream.close()


def view_presence(record):
    return [not child.get("missing", False) for child in record.get("views", [])]


def record_tensor(record, frames):
    if record.get("group") == "multiview":
        main = to_tensor([f[0] for f in frames])
        return torch.stack(
            [main]
            + [
                (
                    to_tensor([f[v] for f in frames])
                    if frames[0][v] is not None
                    else torch.zeros_like(main)
                )
                for v in (1, 2)
            ]
        )
    return to_tensor(frames)


def iter_chunks(record, core_frames, halo, resolution):
    """Decode once, retain only core+two halos; true endpoints use network padding."""
    if core_frames < 1:
        raise ValueError("core_frames must be positive")
    source = iter(iter_record_rgb(record, resolution=resolution))
    buffer, base, decoded = [], 0, 0
    n = record["n_frames"]
    for start in range(0, n, core_frames):
        end = min(n, start + core_frames)
        lo, hi = max(0, start - halo), min(n, end + halo)
        while decoded < hi:
            buffer.append(next(source))
            decoded += 1
        if lo > base:
            del buffer[: lo - base]
            base = lo
        yield start, end, start - lo, record_tensor(record, buffer).unsqueeze(0)
    source.close()


def index_video(video, output, start_sec=0.0, end_sec=None):
    """Build a PTS index for exact frame access during episode inference."""
    points, indices = [], []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate or 30)
        for i, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError("Video frame has no PTS")
            t = float(frame.pts * frame.time_base)
            if end_sec is not None and t >= end_sec:
                break
            if t >= start_sec:
                points.append(t)
                indices.append(i)
    if len(points) < 2:
        raise ValueError("Selected video has fewer than two frames")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pts = np.array(points, dtype=np.float64)
    np.savez_compressed(
        output,
        source_pts=pts,
        timestamps=pts - start_sec,
        source_frames=np.array(indices, dtype=np.int64),
    )
    return len(points), float(pts[-1] - pts[0] + 1 / fps)
