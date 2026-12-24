"""The tie rule `prefer="most_equal"` of the alignment against the default, on the simulated sources of the bench scripts.

Run: python bench/tie_rule.py
The script writes docs/data/tie-rule.json and prints the tables of docs/order.md.
"""
from __future__ import annotations

import argparse
import random
import time

from aligners import CHANNEL, SEEDS, SUBSTITUTIONS, simulate
from costs import LENGTH, SOURCES, close_sources, words
from results import against, difference, load, report, save, table
from speed import sources as speed_sources

from pyrover import ROVER, CrowdKitROVER, ProgressiveAligner, edit_counts
from pyrover.align import PREFER
from pyrover.sim import Channel
from pyrover.sim import simulate as copies

RULES = {"default": PREFER, "most_equal": "most_equal"}
CASES = 300
ROVERS = {
    "ROVER": lambda rule: ROVER(aligner=ProgressiveAligner(prefer=rule)),
    "CrowdKitROVER": lambda rule: CrowdKitROVER(mbr=0.5, null_penalty=0.8, prefer=rule),
}


def small_vocabulary(channel, cases):
    """The items of `bench/aligners.py`: 5 copies of sentences of 10 to 20 words, from 50 words."""
    return [item for seed in SEEDS for item in list(zip(*simulate(seed, channel)))[:cases]]


def large_vocabulary(variant, rate, cases):
    """The cases of `bench/costs.py`: 5 copies of a sentence of 30 words, from 500 words."""
    for seed in range(cases):
        rng = random.Random(f"{variant}:{rate}:{seed}")
        vocabulary = words(rng)
        reference = rng.choices(vocabulary, k=LENGTH)
        if variant == "simulator":
            channels = [Channel(rate, 0.05, 0.05, "none")] * SOURCES
            yield reference, [items for items, _ in copies(reference, channels, vocabulary, seed=seed)]
        else:
            yield reference, close_sources(reference, rate, rng)


DATASETS = {
    "50 words, mixed errors": lambda cases: small_vocabulary(CHANNEL, cases),
    "50 words, substitutions only": lambda cases: small_vocabulary(SUBSTITUTIONS, cases),
    "500 words, 10 % substitutions": lambda cases: large_vocabulary("simulator", 0.10, cases),
    "500 words, 25 % substitutions": lambda cases: large_vocabulary("simulator", 0.25, cases),
    "one-letter changes, 10 %": lambda cases: large_vocabulary("close spellings", 0.10, cases),
    "one-letter changes, 25 %": lambda cases: large_vocabulary("close spellings", 0.25, cases),
}


def measure(items, count, make):
    """Word counts and errors of each rule for the first `count` sources of each item, and the outputs that differ."""
    items = [(reference, [" ".join(s) for s in given[:count]]) for reference, given in items]
    texts = {name: [make(rule)(given).split() for _, given in items] for name, rule in RULES.items()}
    return {
        "words": [len(reference) for reference, _ in items],
        "errors": {name: [edit_counts(r, t).errors for (r, _), t in zip(items, out)] for name, out in texts.items()},
        "changed": [int(a != b) for a, b in zip(*texts.values())],
    }


def run(cases=CASES):
    """One row for each data set, class and number of sources; a data set with 5 seeds has `cases` items of each, 200 at most."""
    return [
        {"data": name, "rover": rover, "sources": count, **measure(items, count, make)}
        for name, build in DATASETS.items()
        for items in [list(build(cases))]
        for rover, make in ROVERS.items()
        for count in (3, 5)
    ]


def tables(rows):
    lines = []
    for row in rows:
        counts = {name: list(zip(row["words"], errors)) for name, errors in row["errors"].items()}
        total = sum(row["words"])
        lines.append([
            row["data"], f"`{row['rover']}`", row["sources"], f"{sum(row['changed'])} of {len(row['changed'])}",
            *(f"{sum(row['errors'][name]) / total:.4f}" for name in RULES),
            difference(against(counts["most_equal"], counts["default"], seed=0), 4, 1),
        ])
    return {"WER": table(
        ["Sources from", "Class", "Sources", "Outputs that change", "WER, default", 'WER, `"most_equal"`', "Difference, 95 % interval"],
        "llrrrrr", lines)}


def seconds(rule, length, runs):
    given = [" ".join(s) for s in speed_sources(5, length, 300, 0.1, 2)]
    aligner = ROVER(aligner=ProgressiveAligner(prefer=rule))
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        aligner.align(given)
        times.append(time.perf_counter() - start)
    return min(times)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("tie-rule", run())
    report(tables(load("tie-rule")))
    for name, rule in RULES.items():
        print(f"{name}: {seconds(rule, 30, 50) * 1000:.2f} ms (5 x 30), {seconds(rule, 2000, 3):.2f} s (5 x 2,000)", flush=True)
