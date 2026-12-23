"""Votes on the tags of three taggers. The generators are in tests/test_label_rover.py and tests/test_stacked.py.

Run: python bench/labels.py
The script writes docs/data/labels.json and prints the tables of docs/algorithms/LabelROVER.md, TagPairROVER.md and WPDVROVER.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from results import against, difference, load, mean, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import test_label_rover  # noqa: E402
import test_stacked  # noqa: E402

SEEDS = range(5)
STUDIES = {  # generator, base of the differences, classes with a difference
    "weights": (test_label_rover.simulate, "LabelROVER", ("TagPrecisionROVER", "PrecisionRecallROVER")),
    "stacked": (test_stacked.simulate, "PrecisionRecallROVER", ("TagPairROVER", "WPDVROVER")),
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
    save("labels", {study: [run(study, seed) for seed in SEEDS] for study in STUDIES})
    report(tables(load("labels")))
