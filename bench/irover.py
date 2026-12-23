"""IROVER against votes that need no classifier. The generator is in tests/test_irover.py.

Run: python bench/irover.py
The script writes docs/data/irover.json and prints the tables of docs/algorithms/IROVER.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from results import against, difference, load, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

WORDS = 15  # in each reference
PENALTY_ROWS = {"equal noise": "Equal, noise confidence", "unequal": "Unequal, no confidence"}


def run(name: str, seed: int) -> dict:
    """The errors of each test item for each system, the chosen settings, and `IROVER` minus each other system."""
    from test_irover import study

    errors, chosen = study(name, seed)
    counts = {system: [(WORDS, e) for e in row] for system, row in errors.items()}
    return {"errors": errors, "chosen": chosen, "against": {
        system: against(counts["IROVER"], c, seed=0, samples=1000) for system, c in counts.items() if system != "IROVER"}}


def wer(x: dict, system: str) -> float:
    return 100 * sum(x["errors"][system]) / (WORDS * len(x["errors"][system]))


def tables(data: dict) -> dict[str, str]:
    def rates(x, *systems):
        return [f"{wer(x, s):.2f}" for s in systems]

    def minus(x, *systems):
        return [difference(x["against"][s]) for s in systems]

    (informative,), equal, unequal = (data[k].values() for k in ("informative", "equal noise", "unequal"))
    alpha, null_conf = (informative["chosen"][k] for k in ("alpha", "null_conf"))
    rule = {"MaxConfidenceROVER": "defaults, `alpha=0.7`, `null_conf=0.6`",
            "MaxConfidenceROVER, chosen": f"chosen on the training part, `alpha={alpha}`, `null_conf={null_conf}`"}
    slots = [["tie" if tie else "no tie", f"{a} against {b}", "null" if null else "a word", "another word" if not null else "a word", n]
             for (tie, null, a, b, n) in data["changed slots"]]
    interval = "95 % interval"
    return {
        "informative": table(["System", "WER (%)"], "ll", [["`ROVER()`", *rates(informative, "ROVER")], ["`IROVER`", *rates(informative, "IROVER")]]),
        "rule": table(["`MaxConfidenceROVER`", "WER (%)", f"`IROVER` minus it, points, {interval}"], "lrl", [
            [label, *rates(informative, s), *minus(informative, s)] for s, label in rule.items()]),
        "equal noise": table(["Seed", "`ROVER()`", "`IROVER`", "`IROVER`, no confidence", f"`IROVER` minus `ROVER()`, {interval}"], "lllll", [
            [seed, *rates(x, "ROVER", "IROVER", "IROVER, no confidence"), *minus(x, "ROVER")] for seed, x in zip(data["equal noise"], equal)]),
        "changed slots": table(["Slot in `ROVER()`", "Votes", "`ROVER()` gives", "`IROVER` gives", "Decisions"], "llllr", slots),
        "unequal": table(["Seed", "`IROVER`", "`ROVER()`", "`BayesROVER`", f"`IROVER` minus `ROVER()`, {interval}", f"`IROVER` minus `BayesROVER`, {interval}"], "llllll", [
            [seed, *rates(x, "IROVER", "ROVER", "BayesROVER"), *minus(x, "ROVER", "BayesROVER")] for seed, x in zip(data["unequal"], unequal)]),
        "penalty": table(["Sources", "Seed", "Chosen `p`", "`ROVER`, null penalty `p`", "`IROVER`", f"`IROVER` minus the penalty, {interval}"], "lrrrrl", [
            [label, seed, x["chosen"]["null_penalty"], *rates(x, "ROVER, null penalty", "IROVER"), *minus(x, "ROVER, null penalty")]
            for name, label in PENALTY_ROWS.items() for seed, x in data[name].items()]),
    }


if __name__ == "__main__":
    from test_irover import SEEDS, changed_slots

    save("irover", {**{name: {seed: run(name, seed) for seed in seeds} for name, seeds in SEEDS.items()}, "changed slots": changed_slots()})
    report(tables(load("irover")))
