"""ConsensusMT and MultiSkeletonMT against ROVER on systems that move blocks of words.

Run: python bench/consensus_mt.py
The script writes docs/data/consensus-mt.json and prints the tables of docs/algorithms/ConsensusMT.md.
"""
from __future__ import annotations

import argparse
import functools
import random

from pyrover import ROVER, ConsensusMT, MultiSkeletonMT
from pyrover.bootstrap import paired_bootstrap, segment_counts
from pyrover.metrics import edit_counts
from pyrover.mt import ter

from results import load, mean, report, save, table

SEEDS, METRICS = range(5), ("WER", "TER")
LABELS = ("ROVER", "ConsensusMT", "MultiSkeletonMT", "best single")
VOCABULARY = [f"w{i}" for i in range(300)]
SETTINGS = {"moderate": (0.3, 1, 3), "hard": (0.8, 2, 4)}  # probability of a move, shortest and longest block


def translate(reference, rng, setting):
    """A system: each word is replaced with probability 0.1, then a block moves with the probability of the setting."""
    move, shortest, longest = SETTINGS[setting]
    out = [w if rng.random() >= 0.1 else rng.choice([v for v in VOCABULARY if v != w]) for w in reference]
    if rng.random() < move:
        length = rng.randint(shortest, longest)
        start = rng.randrange(len(out) - length + 1)
        block, rest = out[start : start + length], out[:start] + out[start + length :]
        at = rng.choice([p for p in range(len(rest) + 1) if p != start])
        out = rest[:at] + block + rest[at:]
    return out


def simulate_mt(seed, setting, sentences=150, systems=5):
    rng = random.Random(seed)
    references = [rng.sample(VOCABULARY, rng.randint(8, 14)) for _ in range(sentences)]
    outputs = {name: [] for name in ("ROVER", "ConsensusMT", "MultiSkeletonMT")}
    singles = [[] for _ in range(systems)]
    one, every = ConsensusMT(), MultiSkeletonMT()
    for reference in references:
        hyps = [" ".join(translate(reference, rng, setting)) for _ in range(systems)]
        outputs["ROVER"].append(ROVER()(hyps))
        outputs["ConsensusMT"].append(one(hyps))
        outputs["MultiSkeletonMT"].append(every(hyps))
        for s, h in enumerate(hyps):
            singles[s].append(h)
    refs = [" ".join(r) for r in references]
    single_wer = [sum(edit_counts(r, h).errors for r, h in zip(refs, hs)) for hs in singles]
    outputs["best single"] = singles[min(range(systems), key=single_wer.__getitem__)]
    return refs, outputs


def counts(refs, hyps, metric):
    if metric == "WER":
        return segment_counts(refs, hyps)
    return [(len(r.split()), ter(h, r).edits) for r, h in zip(refs, hyps)]


@functools.lru_cache(maxsize=None)
def mt_table(seed, setting="moderate"):
    """Per system: WER, TER and the paired interval of the difference to ROVER (system minus ROVER), in per cent."""
    refs, outputs = simulate_mt(seed, setting)
    rows = {}
    for name, hyps in outputs.items():
        row = {}
        for metric in ("WER", "TER"):
            mine, base = counts(refs, hyps, metric), counts(refs, outputs["ROVER"], metric)
            interval = paired_bootstrap(mine, base, B=2000, alpha=0.025, seed=seed)
            row[metric] = (100 * sum(e for _, e in mine) / sum(n for n, _ in mine), 100 * interval.low, 100 * interval.high)
        rows[name] = row
    return rows


def run(seed: int, setting: str) -> dict:
    """For each system and metric: the rate, and the ends of the paired interval against `ROVER`, in per cent."""
    return {name: {metric: list(x) for metric, x in row.items()} for name, row in mt_table(seed, setting).items()}


def cell(name: str, x: list[float]) -> str:
    return f"{x[0]:.2f}" if name == "ROVER" else f"{x[0]:.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


def tables(data: dict) -> dict[str, str]:
    return {f"{setting}, {metric}": table(["Seed", *LABELS], "lrrrr", [
        *([seed, *(cell(n, r[n][metric]) for n in LABELS)] for seed, r in enumerate(data[setting])),
        ["mean", *(f"{mean(r[n][metric][0] for r in data[setting]):.2f}" for n in LABELS)]])
        for setting in SETTINGS for metric in METRICS}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("consensus-mt", {setting: [run(seed, setting) for seed in SEEDS] for setting in SETTINGS})
    report(tables(load("consensus-mt")))
