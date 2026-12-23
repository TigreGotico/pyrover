"""How `IterativeAligner` changes the sum of pairs of the network of `ProgressiveAligner`.

Run: python bench/iterative.py
The script writes docs/data/iterative.json and prints the table of docs/algorithms/IterativeROVER.md.
"""
from __future__ import annotations

import argparse
import random

from pyrover import Hypothesis, IterativeAligner, ProgressiveAligner
from pyrover.metrics import sum_of_pairs
from aligners import SEEDS, CHANNEL, simulate
from results import load, report, save, table

CASES = 500
SETTINGS = {
    '`keep="always"`, 2 rounds': IterativeAligner(),
    '`keep="better"`, 2 rounds': IterativeAligner(keep="better"),
    '`keep="always"`, 10 rounds, `until="stable"`': IterativeAligner(rounds=10, until="stable"),
}


def random_sources(rng: random.Random) -> list[Hypothesis]:
    """1 to 6 sources of 0 to 8 tokens from 3 or 6 letters; the same generator as `tests/test_iterative.py`."""
    vocab = "abc" if rng.random() < 0.5 else "abcdef"
    return [Hypothesis.of([rng.choice(vocab) for _ in range(rng.randint(0, 8))], weight=rng.choice([1, 1, 2]))
            for _ in range(rng.randint(1, 6))]


def simulated() -> list[list[Hypothesis]]:
    return [[Hypothesis.of(s) for s in item] for seed in SEEDS for item in simulate(seed, CHANNEL)[1]]


def changes(hyps: list[Hypothesis]) -> list[int]:
    """For each setting, the sum of pairs after the refinement minus that of the start network."""
    start = sum_of_pairs(ProgressiveAligner().build(hyps))
    return [sum_of_pairs(aligner.build(hyps)) - start for aligner in SETTINGS.values()]


def cases() -> dict[str, list[list[Hypothesis]]]:
    rng = random.Random(23)
    return {"random": [random_sources(rng) for _ in range(CASES)], "simulated": simulated()}


def tables(data: dict) -> dict[str, str]:
    return {"changes": table(["Cases", "Setting", "Lower", "Equal", "Higher"], "llrrr", [
        [f"{len(xs):,} {kind}", setting, sum(x < 0 for x in xs), xs.count(0), sum(x > 0 for x in xs)]
        for kind, row in data.items() for setting, xs in row.items()])}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("iterative", {kind: dict(zip(SETTINGS, zip(*map(changes, items)))) for kind, items in cases().items()})
    report(tables(load("iterative")))
