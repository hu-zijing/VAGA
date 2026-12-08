"""Temporal segmentation metrics for VAGA-Bench."""

from __future__ import annotations
import math
from pathlib import Path
from typing import Any

THRESHOLDS = (0.3, 0.5, 0.7)
EPSILON = 1e-12
Interval = tuple[float, float]
Pair = tuple[int, int, float]


def finite_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a timestamp")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamps and fps must be finite")
    return number


def parse_intervals(payload: dict[str, Any], fps: float) -> tuple[Interval, ...]:
    """Keep original time spans; only require finite, positive-duration intervals.

    Frame fields take precedence over seconds. end_frame is inclusive, while
    end_frame_exclusive and second-valued ends are exclusive. No rounding,
    clipping, deduplication, gap filling or overlap rejection is performed.
    """
    fps = finite_number(fps)
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not isinstance(payload, dict):
        raise ValueError("annotation must be an object")
    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must be a non-empty list")
    intervals = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"segment {index} must be an object")
        if segment.get("start_frame") is not None:
            start = finite_number(segment["start_frame"]) / fps
        else:
            start = finite_number(
                next(
                    (
                        segment[key]
                        for key in ("start_time_seconds", "start_sec")
                        if segment.get(key) is not None
                    ),
                    None,
                )
            )
        if segment.get("end_frame_exclusive") is not None:
            end = finite_number(segment["end_frame_exclusive"]) / fps
        elif segment.get("end_frame") is not None:
            end = (finite_number(segment["end_frame"]) + 1) / fps
        else:
            end = finite_number(
                next(
                    (
                        segment[key]
                        for key in ("end_time_seconds", "end_sec")
                        if segment.get(key) is not None
                    ),
                    None,
                )
            )
        if end <= start:
            raise ValueError(f"segment {index} has non-positive duration")
        intervals.append((start, end))
    return tuple(sorted(intervals))


def interval_iou(left: Interval, right: Interval) -> float:
    intersection = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return intersection / union


def match_intervals(
    gt: tuple[Interval, ...],
    pred: tuple[Interval, ...],
    threshold: float | None,
) -> tuple[Pair, ...]:
    """Ordered one-to-one matching, including when intervals overlap.

    F1 maximizes match count, then summed IoU. mIoU (threshold=None)
    maximizes summed IoU, then count. Each interval is used at most once.
    Inputs are sorted chronologically by parse_intervals.
    """
    empty = (0, 0.0, ())
    previous = [empty] * (len(pred) + 1)

    def key(state: tuple) -> tuple:
        return (state[1], state[0]) if threshold is None else (state[0], state[1])

    for i, gold in enumerate(gt):
        current = [empty]
        for j, prediction in enumerate(pred):
            best = max(previous[j + 1], current[j], key=key)
            iou = interval_iou(gold, prediction)
            eligible = (
                iou > EPSILON if threshold is None else iou + EPSILON >= threshold
            )
            if eligible:
                count, total, pairs = previous[j]
                candidate = (count + 1, total + iou, pairs + ((i, j, iou),))
                best = max(best, candidate, key=key)
            current.append(best)
        previous = current
    return previous[-1][2]


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def score_episode(
    gt: tuple[Interval, ...], pred: tuple[Interval, ...]
) -> dict[str, Any]:
    f1 = {}
    for threshold in THRESHOLDS:
        pairs = match_intervals(gt, pred, threshold)
        tp, fp, fn = len(pairs), len(pred) - len(pairs), len(gt) - len(pairs)
        f1[str(threshold)] = {
            "f1": f1_from_counts(tp, fp, fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pairs": pairs,
        }
    pairs = match_intervals(gt, pred, None)
    total = sum(pair[2] for pair in pairs)
    return {
        "gt_segment_count": len(gt),
        "pred_segment_count": len(pred),
        "temporal_f1": f1,
        "miou": total / len(gt) if gt else 0.0,
        "aligned_iou_sum": total,
        "miou_pairs": pairs,
    }


def summarize_run(records: list[dict[str, Any]], run_root: Path) -> dict[str, Any]:
    valid = [record for record in records if record["status"] == "valid"]
    invalid = [record for record in records if record["status"] != "valid"]
    counts = {
        str(threshold): {
            name: sum(record["temporal_f1"][str(threshold)][name] for record in valid)
            for name in ("tp", "fp", "fn")
        }
        for threshold in THRESHOLDS
    }
    gt_count = sum(record["gt_segment_count"] for record in valid)
    iou_sum = sum(record["aligned_iou_sum"] for record in valid)
    return {
        "prediction_run": str(run_root),
        "gt_annotation_count": len(records),
        "valid_annotation_count": len(valid),
        "invalid_annotation_count": len(invalid),
        "invalid_annotations": invalid,
        "temporal_f1": {
            threshold: f1_from_counts(**value) if valid else None
            for threshold, value in counts.items()
        },
        "temporal_counts": counts,
        "miou": iou_sum / gt_count if gt_count else None,
        "aligned_iou_sum": iou_sum,
        "gt_segment_count": gt_count,
        "pred_segment_count": sum(record["pred_segment_count"] for record in valid),
    }
