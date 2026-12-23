"""Votes on the tags of three taggers.

Run: python bench/labels.py
The script writes docs/data/labels.json and prints the tables of docs/algorithms/LabelROVER.md, TagPairROVER.md and WPDVROVER.md.
"""
from __future__ import annotations

import argparse
import functools
import random

from pyrover import LabelROVER, PrecisionRecallROVER, TagPairROVER, TagPrecisionROVER, TotPrecisionROVER, WPDVROVER

import generators
from generators import counts
from results import against, difference, load, mean, report, save, table

SEEDS = range(5)
CLASSES = (LabelROVER, TotPrecisionROVER, TagPrecisionROVER, PrecisionRecallROVER)
TAGS = "ABCDE"
STRONG = ({"A", "B"}, {"C", "D"}, {"E"})  # tags where tagger i is right in 0.95; elsewhere 0.6


def tag_sequence(rng, n):
    return [rng.choice(TAGS) for _ in range(n)]


def tagger(rng, truth, strong, good=0.95, bad=0.6):
    out = []
    for t in truth:
        if rng.random() < (good if t in strong else bad):
            out.append(t)
        else:
            out.append(rng.choice([x for x in TAGS if x != t]))
    return out


def sample(rng, n, strong=STRONG, good=0.95, bad=0.6):
    truth = tag_sequence(rng, n)
    return truth, [tagger(rng, truth, s, good, bad) for s in strong]


@functools.lru_cache(maxsize=None)
def simulate_weights(seed, strong=STRONG, good=0.95, bad=0.6, fit_size=2000, test_size=5000):
    rng = random.Random(seed)
    fit_truth, fit_hyps = sample(rng, fit_size, strong, good, bad)
    test_truth, test_hyps = sample(rng, test_size, strong, good, bad)
    out = {f"tagger {i}": counts(test_truth, h) for i, h in enumerate(test_hyps)}
    for cls in CLASSES:
        rover = cls().fit([fit_hyps], [fit_truth])
        out[cls.__name__] = counts(test_truth, rover.combine(test_hyps).values)
    return out


@functools.lru_cache(maxsize=None)
def simulate_stacked(seed, fit_size=2000, test_size=5000):
    rng = random.Random(seed)
    fit_truth, fit_hyps = generators.sample(rng, fit_size)
    test_truth, test_hyps = generators.sample(rng, test_size)
    out = {f"tagger {i}": counts(test_truth, h) for i, h in enumerate(test_hyps)}
    out["LabelROVER"] = counts(test_truth, LabelROVER().fit([fit_hyps], [fit_truth]).combine(test_hyps).values)
    out["PrecisionRecallROVER"] = counts(test_truth, PrecisionRecallROVER().fit([fit_hyps], [fit_truth]).combine(test_hyps).values)
    out["TagPairROVER"] = counts(test_truth, TagPairROVER().fit([fit_hyps], [fit_truth]).combine(test_hyps).values)
    out["WPDVROVER"] = counts(test_truth, WPDVROVER().fit([fit_hyps], [fit_truth]).combine(test_hyps).values)
    return out


STUDIES = {  # generator, base of the differences, classes with a difference
    "weights": (simulate_weights, "LabelROVER", ("TagPrecisionROVER", "PrecisionRecallROVER")),
    "stacked": (simulate_stacked, "PrecisionRecallROVER", ("TagPairROVER", "WPDVROVER")),
}


def run(study: str, seed: int) -> dict:
    """The error rate of each system, and the paired intervals against the base."""
    simulate, base, compared = STUDIES[study]
    counts = simulate(seed)
    return {"rate": {name: sum(e for _, e in c) / sum(n for n, _ in c) for name, c in counts.items()},
            "against": {name: against(counts[name], counts[base], seed=seed) for name in compared}}


def label(name: str) -> str:
    return name.capitalize() if name.startswith("tagger") else f"`{name}`"


def tables(data: dict) -> dict[str, str]:
    out = {}
    for study, (_, base, compared) in STUDIES.items():
        runs = data[study]
        names = list(runs[0]["rate"])
        out[f"{study}, error rates"] = table(["Seed", *map(label, names)], "r" * (len(names) + 1), [
            *([seed, *(f"{100 * r['rate'][n]:.2f}" for n in names)] for seed, r in enumerate(runs)),
            ["Mean", *(f"{100 * mean(r['rate'][n] for r in runs):.2f}" for n in names)]])
        out[f"{study}, differences"] = table(["Seed", *(f"`{n}` minus `{base}`" for n in compared)], "rrr", [
            [seed, *(difference(r["against"][n]) for n in compared)] for seed, r in enumerate(runs)])
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("labels", {study: [run(study, seed) for seed in SEEDS] for study in STUDIES})
    report(tables(load("labels")))
