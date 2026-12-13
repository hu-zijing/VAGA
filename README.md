# VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.13611-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.13611)
[![Code](https://img.shields.io/badge/Code-VAGA-181717?logo=github&logoColor=white)](https://github.com/hu-zijing/VAGA)
[![Project page](https://img.shields.io/badge/Project_Page-VAGA-16735d)](https://hu-zijing.github.io/VAGA/)
[![Model](https://img.shields.io/badge/Model-VAGA--ABD-ffbd45?logo=huggingface)](https://huggingface.co/zj-hu/VAGA-ABD)
[![Benchmark](https://img.shields.io/badge/Benchmark-VAGA--Bench-ffbd45?logo=huggingface)](https://huggingface.co/datasets/zj-hu/VAGA-Bench)

<p align="center">
  <img src="docs/assets/figures/cover_v2.webp" alt="Overview of VAGA" width="90%">
</p>

## Introduction

Most existing robot datasets provide only episode-level instructions, lacking the temporally aligned subtask annotations needed to supervise high-level planning and subtask-conditioned action generation. We propose **Visual Action-Grounded subtask Annotation (VAGA)**: a two-stage process that extracts action events from robot videos and then aggregates them into higher-level subtasks. Our key insight is that visual observations around changes in the motion patterns of individual robot body parts provide key evidence of task progress. VAGA detects visual signal changes to localize action event boundaries, then uses visual evidence from boundary frames to guide a VLM in aggregating action events into subtasks.

This repository provides the inference code for VAGA-ABD and the temporal evaluation code used in the paper. The pretrained [model weights](https://huggingface.co/zj-hu/VAGA-ABD) and [VAGA-Bench](https://huggingface.co/datasets/zj-hu/VAGA-Bench) are available on Hugging Face.

## Installation

For boundary inference:

```bash
python -m pip install '.[abd]'
```

For temporal evaluation only:

```bash
python -m pip install .
```

## VAGA-Bench

The [benchmark](https://huggingface.co/datasets/zj-hu/VAGA-Bench) contains 150 episodes, 407 camera videos, and 712 human-annotated subtasks. Public episode IDs run from `episode_001` to `episode_150`.

```text
VAGA-Bench/
  README.md
  metadata.jsonl
  annotations/episode_001.json
  videos/episode_001.main.mp4
  videos/episode_001.left_wrist.mp4
  videos/episode_001.right_wrist.mp4
  ...
```

`metadata.jsonl` is the single episode manifest used by both inference and evaluation. Each row records `id`, `fps`, `frame_count`, `duration_sec`, `instruction`, `refined_instruction`, `annotation_file`, `source`, and `views`.

## Temporal evaluation

Put one prediction JSON per episode in a directory, named with the public ID:

```json
{
  "id": "episode_013",
  "segments": [
    {"start_sec": 0.0, "end_sec": 3.9},
    {"start_sec": 3.9, "end_sec": 29.8}
  ]
}
```

Run:

```bash
vaga-evaluate --benchmark /path/to/VAGA-Bench \
  --predictions /path/to/subtask_predictions --output outputs/scores
```

The evaluator writes aggregate scores to `summary.json` and individual results to `per_episode.jsonl`. Scores are in [0, 1]; multiply by 100 for percentages.

- **Intervals:** seconds take precedence over frame indices. `start_sec/end_sec` and `start_s/end_s` are accepted. `end_frame_exclusive` is exclusive; `end_frame` is inclusive and is converted by adding one. Intervals are sorted chronologically.
- **F1@0.3/0.5/0.7:** an order-preserving, one-to-one matching first maximizes the number of pairs above the IoU threshold, then their summed IoU. Matched pairs count as TP; unmatched predictions and GT intervals count as FP and FN. Dataset F1 is micro-averaged from summed TP/FP/FN, not averaged over episode scores.
- **mIoU:** a separate order-preserving matching maximizes total IoU without a threshold. Unmatched GT intervals contribute zero. The dataset score is summed matched IoU divided by the total GT interval count across valid episodes.

To check the released annotations, score GT against itself:

```bash
vaga-evaluate --benchmark /path/to/VAGA-Bench \
  --predictions /path/to/VAGA-Bench/annotations --output outputs/gt_check
```

Expected: 150 valid episodes, 712 GT intervals, and all four metrics equal to 1.0.

## Boundary inference

Download the [model bundle](https://huggingface.co/zj-hu/VAGA-ABD), containing `config.json` and `model.safetensors`. For a synchronized episode:

```bash
vaga-abd --model /path/to/VAGA-ABD \
  --main /path/to/main.mp4 \
  --left-wrist /path/to/left.mp4 \
  --right-wrist /path/to/right.mp4 \
  --id example_episode --device cuda:0 --output outputs/example
```

To process VAGA-Bench:

```bash
vaga-abd --model /path/to/VAGA-ABD \
  --manifest /path/to/VAGA-Bench/metadata.jsonl \
  --device cuda:0 --output outputs/vaga_bench_abd
```

Use `--limit 5` or `--ids episode_013 episode_025` to select a subset. `--repo-id` and optional `--revision` can load weights directly from Hugging Face.

## Roadmap

- [x] VAGA-ABD inference and pretrained weights
- [x] VAGA-Bench and temporal evaluation
- [ ] Visual action extraction
- [ ] Event-guided subtask aggregation

## Acknowledgments

The visual and temporal backbones in `src/vaga_abd/_vendor/efficientgebd/` derive from [EfficientGEBD](https://github.com/Ziwei-Zheng/EfficientGEBD).

## Citation

```bibtex
@article{hu2026vaga,
  title={VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models},
  author={Hu, Zijing and Zhang, Fengda and Zhao, Kesen and Pan, Jiachun and Zhou, Mingze and Wu, Weijia and Kuang, Kun},
  journal={arXiv preprint arXiv:2612.13611},
  year={2026}
}
```
