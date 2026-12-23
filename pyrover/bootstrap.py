"""Bootstrap confidence intervals for the word error rate (Bisani and Ney 2004)."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.metrics import edit_counts
from pyrover.tokens import _source_list

__all__ = [
    "PairedInterval",
    "WERInterval",
    "bootstrap_wer",
    "interval",
    "mean_and_se",
    "paired_bootstrap",
    "segment_counts",
]

Counts = Sequence[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class WERInterval:
    wer: float
    wer_boot: float
    se_boot: float
    low: float
    high: float
    B: int
    alpha: float
    segments: int
    redrawn: int


@dataclass(frozen=True, slots=True)
class PairedInterval:
    delta: float
    delta_boot: float
    se_boot: float
    low: float
    high: float
    poi: float
    B: int
    alpha: float
    segments: int
    redrawn: int


def segment_counts(
    references: Sequence, hypotheses: Sequence, **kwargs: Any
) -> list[tuple[int, int]]:
    """(n_i, e_i) for each pair: reference length and edit distance."""
    references, hypotheses = _source_list(references, "references"), _source_list(hypotheses, "hypotheses")
    if len(references) != len(hypotheses):
        raise ValueError(
            f"references and hypotheses differ in length: references: {len(references)}, hypotheses: {len(hypotheses)}"
        )
    out = []
    for ref, hyp in zip(references, hypotheses):
        c = edit_counts(ref, hyp, **kwargs)
        out.append((c.reference_length, c.errors))
    return out


def interval(replications: Sequence[float], alpha: float) -> tuple[float, float]:
    """Eq. 7: the k-th smallest and the k-th largest value, k = max(1, floor(alpha * B)).

    `alpha` is cut from each tail, so the interval holds with probability 1 - 2 * alpha."""
    B = len(replications)
    _check_arguments(B, alpha)
    k = max(1, math.floor(round(alpha * B, 9)))  # in floats, 0.29 * 100 is below 29
    ordered = sorted(replications)
    return ordered[k - 1], ordered[B - k]


def mean_and_se(replications: Sequence[float]) -> tuple[float, float]:
    """Eq. 5 and eq. 6: the mean and the standard deviation with divisor B - 1."""
    B = len(replications)
    if B < 2:
        raise ValueError("mean_and_se needs at least 2 replications")
    mean = math.fsum(replications) / B
    return mean, math.sqrt(math.fsum((w - mean) ** 2 for w in replications) / (B - 1))


def bootstrap_wer(
    counts: Counts, *, B: int = 1000, alpha: float = 0.025, seed: int = 0
) -> WERInterval:
    """The WER and its interval. The interval holds with probability 1 - 2 * alpha: 95 % by default."""
    n, e = _split(counts)
    _check_arguments(B, alpha)
    total_n = sum(n)
    if total_n == 0:
        raise ValueError("the reference length of all segments is 0")
    reps, redrawn = _replications(n, e, B, seed)
    w_boot, se = mean_and_se([d / m for m, d in reps])
    low, high = interval([d / m for m, d in reps], alpha)
    return WERInterval(sum(e) / total_n, w_boot, se, low, high, B, alpha, len(n), redrawn)


def paired_bootstrap(
    counts_a: Counts, counts_b: Counts, *, B: int = 1000, alpha: float = 0.025, seed: int = 0
) -> PairedInterval:
    """Delta W = W_A - W_B on identical bootstrap samples (eq. 8); poi is the share with Delta W* < 0 (eq. 9).

    The interval holds with probability 1 - 2 * alpha: 95 % by default."""
    if len(counts_a) != len(counts_b):
        raise ValueError("the two systems have different numbers of segments")
    n, ea = _split(counts_a)
    nb, eb = _split(counts_b)
    if n != nb:
        raise ValueError("the two systems differ in the reference length of a segment")
    _check_arguments(B, alpha)
    total_n = sum(n)
    if total_n == 0:
        raise ValueError("the reference length of all segments is 0")
    diff = [x - y for x, y in zip(ea, eb)]
    reps, redrawn = _replications(n, diff, B, seed)
    deltas = [d / m for m, d in reps]
    delta_boot, se = mean_and_se(deltas)
    low, high = interval(deltas, alpha)
    poi = sum(1 for d in deltas if d < 0) / B
    return PairedInterval(sum(diff) / total_n, delta_boot, se, low, high, poi, B, alpha, len(n), redrawn)


def _replications(n: list[int], d: list[int], B: int, seed: int) -> tuple[list[tuple[int, int]], int]:
    """B pairs (sum n*, sum d*) from samples drawn with replacement.

    Each segment is one integer n * M + d. M exceeds twice the largest possible sum of |d| in one sample, so a
    sum of drawn integers splits back into the two sums with one division.
    """
    s = len(d)
    half = s * max(abs(x) for x in d)
    M = 2 * half + 1
    packed = [m * M + x for m, x in zip(n, d)]
    choices = random.Random(seed).choices
    reps: list[tuple[int, int]] = []
    redrawn = 0
    while len(reps) < B:
        total = sum(choices(packed, k=s))
        sum_n = (total + half) // M
        if sum_n == 0:
            redrawn += 1
            continue
        reps.append((sum_n, total - sum_n * M))
    return reps, redrawn


def _split(counts: Counts) -> tuple[list[int], list[int]]:
    if not counts:
        raise ValueError("counts is empty")
    for pair in counts:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"each count must be a pair (n, e), got {pair!r}")
        for x in pair:
            if type(x) is not int or x < 0:
                raise ValueError(f"counts must be non-negative integers, got {pair!r}")
    return [p[0] for p in counts], [p[1] for p in counts]


def _check_arguments(B: int, alpha: float) -> None:
    if type(B) is not int or B < 2:
        raise ValueError("B must be an integer of at least 2")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be greater than 0 and less than 0.5")
