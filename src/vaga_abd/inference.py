"""Bounded-memory VAGA-ABD inference with original local-peak postprocessing."""

import json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from .model import BoundaryModel
from .video import frame_index, iter_chunks, view_presence
from .postprocess import boundaries_from_scores


def load_model(model_dir=None, repo_id=None, revision=None, device="cuda:0"):
    if model_dir is None:
        if not repo_id:
            raise ValueError("Provide model_dir or repo_id")
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architecture") != "VAGA-ABD" or not config.get("multiview"):
        raise ValueError("Expected a VAGA-ABD multiview export")
    model = BoundaryModel(multiview=True)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    return model.to(device).eval(), config


@torch.inference_mode()
def predict_record(model, record, core_frames=100, resolution=224, device="cuda:0"):
    scores = np.empty(record["n_frames"], dtype=np.float32)
    for start, end, offset, frames in iter_chunks(
        record, core_frames, model.halo, resolution
    ):
        values = model(frames.to(device), view_present=[view_presence(record)])[
            0, offset : offset + end - start
        ]
        scores[start:end] = values.float().cpu().numpy()
    return scores


def save_prediction(record, scores, output, threshold=0.2):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = frame_index(record)
    times = index["timestamps"]
    n = len(scores)
    boundaries = boundaries_from_scores(scores, threshold)
    edges = [0, *boundaries, n]
    duration = record.get("duration_sec", float(times[-1] + 1 / record["fps"]))

    def seconds(frame):
        return duration if frame == n else float(times[frame])

    segments = [
        {
            "start_frame": a,
            "end_frame_exclusive": b,
            "start_sec": seconds(a),
            "end_sec": seconds(b),
        }
        for a, b in zip(edges, edges[1:])
    ]
    result = {
        "schema_version": "vaga_abd.v1",
        "annotation_type": "action_events",
        "id": record["id"],
        "fps": record["fps"],
        "frame_count": n,
        "duration_sec": duration,
        "threshold": threshold,
        "view_order": record["view_order"],
        "view_present": view_presence(record),
        "boundaries": boundaries,
        "boundary_seconds": times[boundaries].tolist(),
        "segments": segments,
    }
    np.savez_compressed(
        output / f"{record['id']}.npz",
        scores=scores,
        timestamps=times,
        source_pts=index["source_pts"],
    )
    (output / f"{record['id']}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
