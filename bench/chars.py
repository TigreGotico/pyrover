"""Character votes on independent and on shared character errors. The generator is in tests/test_chars.py.

Run: python bench/chars.py
The script writes docs/data/chars.json and prints the tables of docs/algorithms/CharROVER.md and docs/algorithms/TwoLevelROVER.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from results import load, mean, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_chars import SOURCES, simulate  # noqa: E402

REGIMES, SEEDS = ("independent", "shared"), range(5)
PAGES = {
    "CharROVER": {"best source": "The best source", "ROVER": "`ROVER`", "CharROVER aligned": "`CharROVER` aligned",
                  "CharROVER left": "`CharROVER` left"},
    "TwoLevelROVER": {"ROVER": "`ROVER`", "TwoLevelROVER tie": '`TwoLevelROVER`, `contested="tie"`',
                      "TwoLevelROVER no_majority": '`TwoLevelROVER`, `contested="no_majority"`'},
}


def run(regime: str, seed: int) -> dict:
    """The word and the character error rate of each system, with the paired intervals against `ROVER`."""
    out = {}
    for name, row in simulate(regime, seed).items():
        out[name] = {unit: row[unit] for unit in ("word", "char")}
        for unit in ("word", "char"):
            if f"{unit}_vs_rover" in row:
                x = row[f"{unit}_vs_rover"]
                out[name][f"{unit}_vs_rover"] = {"delta": x.delta, "low": x.low, "high": x.high}
    return out


def mean_rate(runs: list[dict], name: str, unit: str) -> float:
    """The mean rate over the seeds. The best source is the one with the lowest mean rate."""
    if name == "best source":
        return min(mean_rate(runs, f"source {i}", unit) for i in range(SOURCES))
    return mean(r[name][unit] for r in runs)


def tables(data: dict) -> dict[str, str]:
    header = ["System", "Independent: word", "Independent: char", "Shared: word", "Shared: char"]
    return {page: table(header, "lrrrr", [
        [label, *(f"{100 * mean_rate(data[regime], name, unit):.2f}" for regime in REGIMES for unit in ("word", "char"))]
        for name, label in rows.items()]) for page, rows in PAGES.items()}


if __name__ == "__main__":
    save("chars", {regime: [run(regime, seed) for seed in SEEDS] for regime in REGIMES})
    report(tables(load("chars")))
