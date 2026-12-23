"""ConsensusMT against ROVER on systems that move blocks of words. The generator is in tests/test_mt.py.

Run: python bench/consensus_mt.py
The script writes docs/data/consensus-mt.json and prints the tables of docs/algorithms/ConsensusMT.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from results import load, mean, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_mt import SETTINGS, mt_table  # noqa: E402

SEEDS, METRICS = range(5), ("WER", "TER")
LABELS = {"ROVER": "ROVER", "mbr": 'ConsensusMT("mbr")', "all": 'ConsensusMT("all")', "best single": "best single"}


def run(seed: int, setting: str) -> dict:
    """For each system and metric: the rate, and the ends of the paired interval against `ROVER`, in per cent."""
    return {name: {metric: list(x) for metric, x in row.items()} for name, row in mt_table(seed, setting).items()}


def cell(name: str, x: list[float]) -> str:
    return f"{x[0]:.2f}" if name == "ROVER" else f"{x[0]:.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


def tables(data: dict) -> dict[str, str]:
    return {f"{setting}, {metric}": table(["Seed", *LABELS.values()], "lrrrr", [
        *([seed, *(cell(n, r[n][metric]) for n in LABELS)] for seed, r in enumerate(data[setting])),
        ["mean", *(f"{mean(r[n][metric][0] for r in data[setting]):.2f}" for n in LABELS)]])
        for setting in SETTINGS for metric in METRICS}


if __name__ == "__main__":
    save("consensus-mt", {setting: [run(seed, setting) for seed in SEEDS] for setting in SETTINGS})
    report(tables(load("consensus-mt")))
