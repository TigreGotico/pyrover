"""Weights of sampled language model outputs for `WeightedSumSelect` and `WeightedAverageSelect` (wang2022, Eq. 1)."""
from __future__ import annotations

import math
import sys
from collections.abc import Iterable

from pyrover.tokens import _is_number

__all__ = ["sample_weights"]

FLOOR = sys.float_info.min  # the smallest normal float: `Hypothesis` refuses 0.0, and a product with a smaller float loses its digits


def sample_weights(logprobs: Iterable[Iterable[float]], normalize: bool = True) -> list[float]:
    """One weight for each sample: exp(score - best score), so the best sample has weight 1.0.

    The score of a sample is the mean of its token log probabilities (`normalize=True`, Eq. 1) or their sum.
    A weight below the smallest normal float (about 2.2e-308) is raised to it: the sample takes part with almost no weight.
    The shift by the best score only raises weights. It changes no choice of `WeightedSumSelect`. It changes
    none of `WeightedAverageSelect` while the weights are not below about 1e-12, the absolute tolerance of a tie."""
    if not isinstance(normalize, bool):
        raise ValueError(f"normalize must be True or False, got {normalize!r}")
    samples = [list(sample) for sample in logprobs]
    if not samples:
        raise ValueError("no sample")
    scores = []
    for i, sample in enumerate(samples):
        if not sample:
            raise ValueError(f"sample {i} has no tokens")
        for x in sample:
            if not _is_number(x) or x > 0:
                raise ValueError(f"sample {i} has a log probability that is not a finite number of 0 or less: {x!r}")
        try:
            total = math.fsum(sample)
        except OverflowError:
            raise ValueError(f"the sum of the log probabilities of sample {i} is too large for a float") from None
        scores.append(total / len(sample) if normalize else total)
    best = max(scores)
    return [max(math.exp(s - best), FLOOR) for s in scores]
