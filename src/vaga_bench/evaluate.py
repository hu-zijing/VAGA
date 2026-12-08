"""Evaluate subtask intervals with the four temporal metrics used in VAGA."""

import argparse
import json
from pathlib import Path
from . import metrics as M


def prediction_intervals(value, fps):
    rows = value.get("segments")
    if not isinstance(rows, list) or not rows:
        raise ValueError("segments must be a non-empty list")
    segments = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("segment must be an object")
        if "start_s" in row and "end_s" in row:
            segments.append({"start_sec": row["start_s"], "end_sec": row["end_s"]})
        elif "start_sec" in row and "end_sec" in row:
            segments.append({"start_sec": row["start_sec"], "end_sec": row["end_sec"]})
        else:
            segments.append(row)
    return M.parse_intervals({"segments": segments}, fps)


def evaluate(benchmark, predictions):
    benchmark = Path(benchmark)
    predictions = Path(predictions)
    episodes = [
        json.loads(line)
        for line in (benchmark / "metadata.jsonl").read_text().splitlines()
        if line.strip()
    ]
    records = []
    seen = set()
    for ep in episodes:
        sid = ep["id"]
        if sid in seen:
            raise ValueError(f"Duplicate episode: {sid}")
        seen.add(sid)
        gt = json.loads((benchmark / ep["annotation_file"]).read_text())
        if (gt["id"], gt["fps"], gt["frame_count"]) != (
            sid,
            ep["fps"],
            ep["frame_count"],
        ):
            raise ValueError(f"Ground-truth metadata mismatch: {sid}")
        gold = M.parse_intervals(gt, ep["fps"])
        record = {"id": sid, "identity": sid}
        try:
            payload = json.loads((predictions / f"{sid}.json").read_text())
            if not isinstance(payload, dict):
                raise ValueError("Prediction must be an object")
            if payload.get("id", sid) != sid:
                raise ValueError("Prediction ID mismatch")
            if payload.get("fps", ep["fps"]) != ep["fps"]:
                raise ValueError("Prediction FPS mismatch")
            if payload.get("frame_count", ep["frame_count"]) != ep["frame_count"]:
                raise ValueError("Prediction frame count mismatch")
            pred = prediction_intervals(payload, ep["fps"])
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            records.append(
                {**record, "status": "invalid", "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        records.append(
            {
                **record,
                "status": "valid",
                "gt_intervals_sec": gold,
                "pred_intervals_sec": pred,
                **M.score_episode(gold, pred),
            }
        )
    summary = M.summarize_run(records, predictions)
    summary["protocol"] = {
        "metrics": ["F1@0.3", "F1@0.5", "F1@0.7", "mIoU"],
        "score_range": [0, 1],
        "f1_matching": "ordered_one_to_one_max_count_then_iou",
        "f1_aggregation": "micro_tp_fp_fn",
        "miou_matching": "ordered_one_to_one_max_total_iou",
        "miou_aggregation": "sum_matched_iou_over_valid_gt_count",
        "missing_or_invalid_predictions": "exclude_episode_and_report",
        "intervals": "native_seconds_preferred; half_open; gaps_and_overlaps_retained",
    }
    return summary, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary, records = evaluate(args.benchmark, args.predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "per_episode.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "valid_annotation_count",
                    "invalid_annotation_count",
                    "temporal_f1",
                    "miou",
                ]
            },
            indent=2,
        )
    )
    if not summary["valid_annotation_count"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
