"""DOVER and DOVERLap on simulated speaker labels.

Run: python bench/dover.py
The script writes docs/data/dover.json and prints the tables of docs/algorithms/DOVER.md and docs/algorithms/DOVERLap.md.
"""
from __future__ import annotations

import argparse
import functools

from pyrover.intervals import DOVER, DOVERLap, IntervalErrors, Labelling, interval_error

from generators import overlap_item, simulate_item
from results import against, difference, load, mean, report, save, table
from speakers import drop_overlap

SEEDS = range(5)
ITEMS = 20  # in each seed of a study


def whole_counts(e: IntervalErrors):
    return (e.reference_time, e.missed + e.false_alarm + e.confusion)



@functools.lru_cache(maxsize=None)
def study_dover(seed):
    """Per item: the (reference time, errors) of each source and of DOVER."""
    rows = []
    for item in range(ITEMS):
        ref, sources = simulate_item(seed * 1000 + item)
        out = DOVER().combine(sources)
        rows.append(([whole_counts(interval_error(ref, s)) for s in sources], whole_counts(interval_error(ref, Labelling.of(out.intervals)))))
    return rows


def overlap_counts(e):
    """Integer counts for the bootstrap, in units of 0.01 (the split of a region can give fractions of a unit)."""
    return (round(100 * e.reference_time), round(100 * (e.missed + e.false_alarm + e.confusion)))


@functools.lru_cache(maxsize=None)
def study_doverlap(seed):
    """Per item: the counts of each source, of DOVER on the sources without overlap, and of DOVER-Lap with both ranks."""
    rows = []
    for item in range(ITEMS):
        _, reference, sources = overlap_item(seed * 1000 + item)
        dover = DOVER().combine([drop_overlap(s) for s in sources])
        paper = DOVERLap().combine(sources)
        centroid = DOVERLap(rank="centroid").combine(sources)
        score = lambda out: overlap_counts(interval_error(reference, Labelling.of(out.intervals, overlap=True)))
        rows.append(([overlap_counts(interval_error(reference, s)) for s in sources], score(dover), score(paper), score(centroid)))
    return rows


STUDIES = {  # the study, the systems after the sources, and the pairs of the intervals
    "DOVER": (study_dover, ("DOVER",), (("DOVER", "best"),)),
    "DOVERLap": (study_doverlap, ("DOVER", "DOVERLap", "DOVERLap, centroid"),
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
    make, systems, _ = STUDIES[study]
    rows = make(seed)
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
