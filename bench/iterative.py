"""How `IterativeAligner` changes the sum of pairs of the network of `ProgressiveAligner`. Run: python bench/iterative.py"""
from __future__ import annotations

import random

from pyrover import Hypothesis, IterativeAligner, ProgressiveAligner, sum_of_pairs
from aligners import SEEDS, CHANNEL, simulate

CASES = 500


def random_sources(rng: random.Random) -> list[Hypothesis]:
    """1 to 6 sources of 0 to 8 tokens from 3 or 6 letters; the same generator as `tests/test_iterative.py`."""
    vocab = "abc" if rng.random() < 0.5 else "abcdef"
    return [Hypothesis.of([rng.choice(vocab) for _ in range(rng.randint(0, 8))], weight=rng.choice([1, 1, 2]))
            for _ in range(rng.randint(1, 6))]


def simulated() -> list[list[Hypothesis]]:
    return [[Hypothesis.of(s) for s in item] for seed in SEEDS for item in simulate(seed, CHANNEL)[1]]


def count(cases: list[list[Hypothesis]]) -> None:
    print(f"{len(cases)} cases; rows: sum of pairs after the refinement against the start network")
    for label, aligner in (("always, 2 rounds", IterativeAligner()), ("better, 2 rounds", IterativeAligner(keep="better")),
                           ("always, 10 rounds, stable", IterativeAligner(rounds=10, until="stable"))):
        lower = higher = equal = 0
        for hyps in cases:
            start = sum_of_pairs(ProgressiveAligner().build(hyps))
            end = sum_of_pairs(aligner.build(hyps))
            lower += end < start
            higher += end > start
            equal += end == start
        print(f"  {label:<26} lower {lower:4d}  equal {equal:4d}  higher {higher:4d}")


if __name__ == "__main__":
    rng = random.Random(23)
    print("random sources")
    count([random_sources(rng) for _ in range(CASES)])
    print("simulated sources of bench/aligners.py")
    count(simulated())
