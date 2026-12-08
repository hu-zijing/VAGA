"""Predict action-event boundaries from an episode or a multiview manifest."""

import argparse, json, time
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from .inputs import read_manifest, prepare_record
from .inference import load_model, predict_record, save_prediction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--main", type=Path)
    inputs.add_argument("--manifest", type=Path)
    p.add_argument("--left-wrist", type=Path)
    p.add_argument("--right-wrist", type=Path)
    p.add_argument("--id", default="video")
    p.add_argument("--ids", nargs="+")
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument("--model", type=Path)
    models.add_argument("--repo-id")
    p.add_argument("--revision")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--core-frames", type=int)
    p.add_argument("--threshold", type=float)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.threads < 1 or (args.core_frames is not None and args.core_frames < 1):
        p.error("Threads and core frames must be positive")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        p.error("Threshold must be in [0,1]")
    if args.manifest and (args.left_wrist or args.right_wrist):
        p.error("Wrist flags are only used with --main")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model, cfg = load_model(args.model, args.repo_id, args.revision, args.device)
    records = (
        read_manifest(args.manifest)
        if args.manifest
        else [{"id": args.id, "views": {
            "main": args.main,
            "left_wrist": args.left_wrist,
            "right_wrist": args.right_wrist,
        }}]
    )
    if args.ids:
        wanted = set(args.ids)
        available = {r["id"] for r in records}
        if wanted - available:
            p.error(f"Unknown IDs: {sorted(wanted-available)}")
        records = [r for r in records if r["id"] in wanted]
    if args.limit is not None:
        if args.limit < 1:
            p.error("Limit must be positive")
        records = records[: args.limit]
    reports = []
    for record in records:
        start = time.perf_counter()
        try:
            with TemporaryDirectory(prefix=".frames-", dir=args.output) as index_dir:
                record = prepare_record(record, index_dir)
                scores = predict_record(
                    model,
                    record,
                    args.core_frames or cfg["core_frames"],
                    cfg["resolution"],
                    args.device,
                )
                result = save_prediction(
                    record,
                    scores,
                    args.output,
                    args.threshold if args.threshold is not None else cfg["threshold"],
                )
            report = {
                "id": record["id"],
                "status": "success",
                "frames": len(scores),
                "boundaries": len(result["boundaries"]),
            }
        except Exception as exc:
            report = {
                "id": record["id"],
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        report["elapsed_sec"] = time.perf_counter() - start
        reports.append(report)
        print(json.dumps(report), flush=True)
        (args.output / "summary.json").write_text(
            json.dumps({"episodes": len(records), "results": reports}, indent=2) + "\n"
        )
    if any(r["status"] == "failed" for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
