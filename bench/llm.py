"""Accuracy of 6 ways to choose an answer among m sampled language model outputs, in 3 settings.

Run: python bench/llm.py
The script writes docs/data/llm.json and prints the table of docs/domains/llm.md.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from pyrover import Hypothesis, MajoritySelect, WeightedAverageSelect, WeightedSumSelect
from pyrover.llm import sample_weights
from pyrover.bootstrap import paired_bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import load, report, save, table  # noqa: E402

B, ALPHA, SEEDS = 2000, 0.025, range(5)
QUESTIONS, SAMPLES = 400, (5, 10, 20)
P_LOW, P_HIGH = 0.25, 0.85  # the chance that a sample is correct, drawn for each question from this range
DISTRACTORS = (0.5, 0.25, 0.15, 0.10)  # the shares of the 4 wrong answers: wrong samples often agree
# Three settings, each a choice of this script: (tokens of a correct sample, tokens of a wrong sample, mean of
# -log probability of a token for a correct sample, for a wrong sample). The length is uniform in the range.
SETTINGS = {
    "flat": ((20, 40), (20, 40), 0.30, 0.30),  # the weights carry no information
    "informative": ((20, 40), (20, 40), 0.30, 0.36),  # correct samples are a little more probable per token
    "long-correct": ((30, 60), (20, 40), 0.30, 0.36),  # as informative, and correct samples are longer
}
CORRECT = 0

METHODS = ("first", "majority", "sum normalized", "sum unnormalized", "mean normalized", "mean unnormalized")
VARIANTS = {
    "sum normalized": (WeightedSumSelect, True),
    "sum unnormalized": (WeightedSumSelect, False),
    "mean normalized": (WeightedAverageSelect, True),
    "mean unnormalized": (WeightedAverageSelect, False),
}


def sample(rng: random.Random, p: float, setting: str) -> tuple[int, list[float]]:
    """An answer and the log probabilities of its tokens. Each log probability is minus an exponential draw."""
    length_correct, length_wrong, mean_correct, mean_wrong = SETTINGS[setting]
    if rng.random() < p:
        answer, (low, high), mean = CORRECT, length_correct, mean_correct
    else:
        answer, (low, high), mean = rng.choices(range(1, 5), DISTRACTORS)[0], length_wrong, mean_wrong
    return answer, [-rng.expovariate(1 / mean) for _ in range(rng.randint(low, high))]


def simulate(seed: int, m: int, setting: str) -> list[list[tuple[int, list[float]]]]:
    rng = random.Random(seed * 100 + m)
    out = []
    for _ in range(QUESTIONS):
        p = rng.uniform(P_LOW, P_HIGH)
        out.append([sample(rng, p, setting) for _ in range(m)])
    return out


def errors(seed: int, m: int, setting: str) -> dict[str, list[int]]:
    """For each method, 1 for each question that it answers wrong, else 0."""
    out = {name: [] for name in METHODS}
    for samples in simulate(seed, m, setting):
        hyps = [Hypothesis.of([answer]) for answer, _ in samples]
        logprobs = [lp for _, lp in samples]
        picks = {"first": samples[0][0], "majority": MajoritySelect().combine(hyps).values[0]}
        for name, (make, normalize) in VARIANTS.items():
            weights = sample_weights(logprobs, normalize)
            picks[name] = make().combine(hyps, weights).values[0]
        for name in METHODS:
            out[name].append(int(picks[name] != CORRECT))
    return out


def rows(seed: int, m: int, setting: str) -> dict:
    """Accuracy of each method, and its accuracy minus that of the majority vote with the paired bootstrap."""
    errs = errors(seed, m, setting)
    counts = {name: [(1, e) for e in v] for name, v in errs.items()}
    out = {}
    for name, c in counts.items():
        pair = paired_bootstrap(c, counts["majority"], B=B, alpha=ALPHA, seed=seed)
        out[name] = {"acc": 1 - sum(errs[name]) / QUESTIONS, "delta": 0.0 - pair.delta, "low": 0.0 - pair.high, "high": 0.0 - pair.low}
    return out


def decimals(count: int, total: int) -> str:
    """`count / total` with 3 decimals. A half goes away from 0. `format` rounds the binary float, so its halves go both ways."""
    thousandths = (2000 * abs(count) + total) // (2 * total)
    return f"{'-' if count < 0 else ''}{thousandths // 1000}.{thousandths % 1000:03}"


def cell(name: str, runs: list[dict]) -> str:
    """The mean accuracy, and for a method other than the vote the mean difference and the seeds above and below 0."""
    def right(method: str) -> int:
        return sum(round(QUESTIONS * r[method]["acc"]) for r in runs)

    total = QUESTIONS * len(runs)
    accuracy = decimals(right(name), total)
    if name == "majority":
        return accuracy
    gain = right(name) - right("majority")
    delta = "+" * (gain > 0) + decimals(gain, total)
    return f"{accuracy} ({delta}, {sum(r[name]['low'] > 0 for r in runs)}/{sum(r[name]['high'] < 0 for r in runs)})"


def tables(data: dict) -> dict[str, str]:
    header = ["Setting", "m", "first", "majority", "sum norm.", "sum unnorm.", "mean norm.", "mean unnorm."]
    return {"accuracy": table(header, "llllllll", [
        [f"`{setting}`", m, *(cell(name, runs) for name in METHODS)] for setting, row in data.items() for m, runs in row.items()])}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("llm", {setting: {m: [rows(seed, m, setting) for seed in SEEDS] for m in SAMPLES} for setting in SETTINGS})
    report(tables(load("llm")))
