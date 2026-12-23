"""AgreementROVER on independent and on shared errors. The generator is in tests/test_agreement.py.

Run: python bench/agreement.py
The script writes docs/data/agreement.json and prints the tables of docs/algorithms/AgreementROVER.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from report_public import NAMES, delta, load as load_public
from results import against, difference, load, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_agreement import pooled  # noqa: E402

WORDS = 20  # in each reference
CASES = {  # the correlation of the five sources
    "independent": (0.0,) * 5,
    "the four weak sources share errors, correlation 0.3": (0.0, 0.3, 0.3, 0.3, 0.3),
    "the same, correlation 0.5": (0.0, 0.5, 0.5, 0.5, 0.5),
}


def intervals(errors: dict[str, list[int]]) -> dict[str, dict]:
    counts = {name: [(WORDS, e) for e in row] for name, row in errors.items()}
    pairs = (("AgreementROVER", "ROVER"), ("DawidSkeneROVER", "ROVER"), ("AgreementROVER", "DawidSkeneROVER"))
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
    learned = ("AgreementROVER", "DawidSkeneROVER")
    return {
        "simulation": table(["Errors", "`ROVER()`", *(c for name in learned for c in (f"`{name}`", "Difference"))], "lrrrrr", [
            [case, rate(x["errors"]["ROVER"]),
             *(c for name in learned for c in (rate(x["errors"][name]), difference(x["against"][f"{name} minus ROVER"])))]
            for case, x in data.items()]),
        "public sets": table(["Set", "Sources", "`labels`", "Difference to `ROVER()`"], "lrrr", benchmark),
    }


if __name__ == "__main__":
    save("agreement", {case: study(correlation) for case, correlation in CASES.items()})
    report(tables(load("agreement")))
