"""Local maxima above a strict threshold; one midpoint per flat peak, no NMS."""

import numpy as np

DEFAULT_THRESHOLD = 0.2


def boundaries_from_scores(scores, threshold=DEFAULT_THRESHOLD):
    """Keep interior peaks with score > threshold.

    A flat peak must be higher than both neighboring frames. Its middle frame
    is selected (the earlier middle frame for an even-length plateau).
    Video endpoints are not peaks. No smoothing or minimum-distance filter.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1]")
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Need finite 1D scores")
    if len(scores) < 3:
        return []

    changes = np.flatnonzero(scores[1:] != scores[:-1]) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(scores)]
    interior = (starts > 0) & (ends < len(scores))
    starts, ends = starts[interior], ends[interior]
    heights = scores[starts]
    peaks = (
        (heights > threshold)
        & (heights > scores[starts - 1])
        & (heights > scores[ends])
    )
    return ((starts[peaks] + ends[peaks] - 1) // 2).tolist()
