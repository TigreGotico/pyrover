"""DOVER and DOVERLap on simulated speaker labels. The studies are in tests/test_intervals.py and tests/test_doverlap.py.

Run: python bench/dover.py
The script writes docs/data/dover.json and prints the tables of docs/algorithms/DOVER.md and docs/algorithms/DOVERLap.md.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from results import against, difference, load, mean, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

SEEDS = range(5)
STUDIES = {  # the test file of the generator, the systems after the sources, and the pairs of the intervals
    "DOVER": ("test_intervals", ("DOVER",), (("DOVER", "best"),)),
    "DOVERLap": ("test_doverlap", ("DOVER", "DOVERLap", "DOVERLap, centroid"),
                 (("DOVERLap", "best"), ("DOVERLap", "DOVER"), ("DOVERLap", "DOVERLap, centroid"))),
}


def rate(run: dict, name: str) -> float:
    return sum(run["errors"][name]) / sum(run["time"])


def sources(run: dict) -> list[str]:
    return [name for name in run["errors"] if name.startswith("source")]


def best_source(run: dict) -> str:
    return min(sources(run), key=lambda name: rate(run, name))


def intervals(study: str, run: dict, seed: int) -> dict[str, dict]:
    def counts(name):
        return list(zip(run["time"], run["errors"][best_source(run) if name == "best" else name]))
    return {f"{a} minus {b}": against(counts(a), counts(b), seed=seed, samples=1000) for a, b in STUDIES[study][2]}


def run(study: str, seed: int) -> dict:
    """The reference time of each item, its errors for each system, and the paired intervals."""
    module, systems, _ = STUDIES[study]
    rows = importlib.import_module(module).study(seed)
    names = [*(f"source {i}" for i in range(len(rows[0][0]))), *systems]
    items = [[*each, *rest] for each, *rest in rows]
    out = {"time": [item[0][0] for item in items], "errors": {name: [item[i][1] for item in items] for i, name in enumerate(names)}}
    return {**out, "against": intervals(study, out, seed)}


def tables(data: dict) -> dict[str, str]:
    out = {}
    for study, (_, systems, pairs) in STUDIES.items():
        shown = [f"{a} minus {b}" for a, b in pairs if b in ("best", "DOVER")]
        out[study] = table(["Seed", "Mean source", "Best source", *systems, *(f"{pair}, 95% interval" for pair in shown)], "l" * (3 + len(systems) + len(shown)), [
            [seed, f"{mean(rate(r, n) for n in sources(r)):.4f}", f"{rate(r, best_source(r)):.4f}", *(f"{rate(r, n):.4f}" for n in systems),
             *(difference(r["against"][pair], 4, 1) for pair in shown)] for seed, r in enumerate(data[study])])
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("dover", {study: [run(study, seed) for seed in SEEDS] for study in STUDIES})
    report(tables(load("dover")))
