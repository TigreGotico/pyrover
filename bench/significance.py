"""The statistics of the planned benchmark runs: the paired interval, the sign-flip test and the Holm correction.

A count is (reference units, errors) of one group, such as the words and errors of one speaker.
"""
from __future__ import annotations

import random
from collections import Counter

from pyrover.bootstrap import bootstrap_wer, paired_bootstrap

B, ALPHA, SEED = 10000, 0.025, 0  # ALPHA is cut from each tail: a two-sided 95 % interval
EXACT, FLIPS = 20, 100_000  # up to EXACT groups the test takes every choice of signs, above it FLIPS random ones
LEVEL = 0.05
SLACK = 1e-9  # two sums of the same numbers in another order can differ by a rounding

# the main comparisons of the approved runs, fixed before the first of them: the family of the Holm correction
MAIN = (
    "LMROVER", "LMNetworkROVER", "LMSearchROVER",
    "MBRDecoding", "WeightedWordVote",
    "CharVote", "WeightedCharVote", "IntervalVote", "SCTKROVER", "ConfidenceSelect", "MaxPosteriorCombination",
    "MemoryBasedROVER", "WPDVWordROVER", "WPDVContextROVER",
    "DawidSkeneROVER",
    "MultiAnchorDOVER", "GlobalMappingDOVER",
    "NBestROVER",
)


def sign_flip(differences, flips: int = FLIPS, seed: int = SEED) -> float:
    """The two-sided p-value of the sum of the differences of the groups: the share of the choices of their signs
    with a sum at least as far from 0. With random choices the data counts as one more choice."""
    differences = list(differences)
    far = abs(sum(differences)) - SLACK
    if len(differences) <= EXACT:
        sums = Counter({0: 1})  # sum -> number of choices of signs that give it
        for d in differences:
            step = Counter()
            for total, n in sums.items():
                step[total + d] += n
                step[total - d] += n
            sums = step
        return sum(n for total, n in sums.items() if abs(total) >= far) / 2 ** len(differences)
    # m groups of one size have a signed sum of size * (2 * heads - m): one draw of m bits for each size
    sizes = sorted(Counter(abs(d) for d in differences if d).items())
    bits = random.Random(seed).getrandbits
    hits = sum(
        abs(sum(size * (2 * bits(m).bit_count() - m) for size, m in sizes)) >= far for _ in range(flips)
    )
    return (hits + 1) / (flips + 1)


def holm(p_values: dict[str, float], family: int, level: float = LEVEL) -> dict[str, tuple[float, bool]]:
    """Holm's step-down correction: {name: (adjusted p-value, rejected)}. A member of the family with no p-value
    counts as 1, so a rejection does not depend on it."""
    if len(p_values) > family:
        raise ValueError(f"{len(p_values)} p-values for a family of {family}")
    out, running = {}, 0.0
    for i, name in enumerate(sorted(p_values, key=lambda n: (p_values[n], n))):
        running = max(running, min(1.0, (family - i) * p_values[name]))
        out[name] = (running, running <= level)
    return out


def interval(counts, base) -> dict:
    """The rate of `counts` minus the rate of `base` with the paired bootstrap interval of B samples."""
    pair = paired_bootstrap(counts, base, B=B, alpha=ALPHA, seed=SEED)
    return {"delta": pair.delta, "low": pair.low, "high": pair.high}


def comparison(against: str, counts, base) -> dict:
    """The record of a main comparison: `counts` minus `base` in percent points, both a list of the counts of the
    same groups in the same order."""
    points = {k: 100 * v for k, v in interval(counts, base).items()}
    p = sign_flip(e - f for (_, e), (_, f) in zip(counts, base, strict=True))
    return {"against": against, "groups": len(counts), **points, "p": p}


def rows(counts: dict, base: str, single: str, main: tuple) -> tuple[dict, dict]:
    """The record of each system of {name: counts of the groups}, with its differences to `base` and to `single`, and
    the records of the main comparisons of `main` against `base`. Rates are in percent."""
    classes = {}
    for name, c in counts.items():
        rate = bootstrap_wer(c, B=B, alpha=ALPHA, seed=SEED)
        classes[name] = {"error": 100 * rate.wer, "low": 100 * rate.low, "high": 100 * rate.high}
        for key, other in (("against_base", base), ("against_single", single)):
            classes[name][key] = {k: 100 * v for k, v in interval(c, counts[other]).items()}
    return classes, {name: comparison(f"{base}()", counts[name], counts[base]) for name in main}
