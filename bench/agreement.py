"""AgreementROVER on independent and on shared errors.

Run: python bench/agreement.py
The script writes docs/data/agreement.json and prints the tables of docs/algorithms/AgreementROVER.md.
"""
from __future__ import annotations

import argparse
import functools

from pyrover import ROVER, AgreementROVER, OneCoinROVER, edit_counts

from generators import make_items
from report_public import NAMES, delta, load as load_public
from results import against, difference, load, report, save, table

WORDS = 20  # in each reference
CASES = {  # the correlation of the five sources
    "independent": (0.0,) * 5,
    "the four weak sources share errors, correlation 0.3": (0.0, 0.3, 0.3, 0.3, 0.3),
    "the same, correlation 0.5": (0.0, 0.5, 0.5, 0.5, 0.5),
}
ACCURACIES = (0.95, 0.85, 0.7, 0.7, 0.6)


@functools.lru_cache(maxsize=None)
def pooled(correlation, seeds=range(5)):
    """Dev part fits, test part scores; one (words, errors) pair per test item, pooled over the seeds."""
    counts = {"ROVER": [], "AgreementROVER": [], "OneCoinROVER": []}
    fitted = []
    for seed in seeds:
        data = make_items(ACCURACIES, seed, items=200, correlation=correlation)
        dev, test = data[:100], data[100:]
        engines = {
            "ROVER": ROVER(),
            "AgreementROVER": AgreementROVER().fit([s for _, s in dev]),
            "OneCoinROVER": OneCoinROVER().fit([s for _, s in dev]),
        }
        fitted.append(engines["AgreementROVER"].accuracies)
        for name, engine in engines.items():
            counts[name] += [(len(ref), edit_counts(ref, engine.combine(s).text.split()).errors) for ref, s in test]
    return counts, fitted


def intervals(errors: dict[str, list[int]]) -> dict[str, dict]:
    counts = {name: [(WORDS, e) for e in row] for name, row in errors.items()}
    pairs = (("AgreementROVER", "ROVER"), ("OneCoinROVER", "ROVER"), ("AgreementROVER", "OneCoinROVER"))
    return {f"{a} minus {b}": against(counts[a], counts[b], seed=0) for a, b in pairs}


def study(correlation: tuple) -> dict:
    """The errors of each test item for each class, and the paired intervals."""
    errors = {name: [e for _, e in row] for name, row in pooled(correlation)[0].items()}
    return {"errors": errors, "against": intervals(errors)}


def rate(errors: list[int]) -> str:
    return f"{100 * sum(errors) / (WORDS * len(errors)):.2f}"


def tables(data: dict) -> dict[str, str]:
    benchmark = []
    for key, name in NAMES.items():
        x = load_public()[key]["classes"]["AgreementROVER"]
        benchmark.append([name, x["k"], x["labels"], delta(x["against_rover"])])
    learned = ("AgreementROVER", "OneCoinROVER")
    return {
        "simulation": table(["Errors", "`ROVER()`", *(c for name in learned for c in (f"`{name}`", "Difference"))], "lrrrrr", [
            [case, rate(x["errors"]["ROVER"]),
             *(c for name in learned for c in (rate(x["errors"][name]), difference(x["against"][f"{name} minus ROVER"])))]
            for case, x in data.items()]),
        "public sets": table(["Set", "Sources", "`labels`", "Difference to `ROVER()`"], "lrrr", benchmark),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("agreement", {case: study(correlation) for case, correlation in CASES.items()})
    report(tables(load("agreement")))
