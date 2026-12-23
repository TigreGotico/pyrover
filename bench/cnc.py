"""ConfusionNetworkCombination against ROVER on 1-best input.

Run: python bench/cnc.py
The script writes docs/data/cnc.json and prints the tables of docs/algorithms/ConfusionNetworkCombination.md.
"""
from __future__ import annotations

import argparse
import random

from pyrover import ROVER, ConfusionNetworkCombination, WeightedROVER, edit_counts
from pyrover.sim import Channel, simulate
from results import against, difference, load, report, save, table

RATES, SEEDS, WORDS = (0.1, 0.2, 0.3), 150, 30


def layout(network):
    return tuple(tuple(sorted(s.cells.items())) for s in network.slots)


def random_cases(n: int = 2000, seed: int = 0):
    """Letters a to d, 2 to 5 sources of 0 to 12 tokens. For each case, 1 for another layout, text and weighted text."""
    rng = random.Random(seed)
    for _ in range(n):
        texts = [" ".join(rng.choice("abcd") for _ in range(rng.randint(0, 12))) for _ in range(rng.randint(2, 5))]
        weights = [rng.choice([1, 2, 3]) for _ in texts]
        cnc, rover = ConfusionNetworkCombination().combine(texts), ROVER().combine(texts)
        weighted = ConfusionNetworkCombination(weights=weights)(texts) != WeightedROVER(weights)(texts)
        yield int(layout(cnc.network) != layout(rover.network)), int(cnc.text != rover.text), int(weighted)


def simulated(rate: float, seeds=range(SEEDS)):
    """Word errors of `ROVER` and of the class: 5 sources of a 30-word reference from 200 words."""
    vocabulary = [f"w{i}" for i in range(200)]
    channels = [Channel(rate * 0.6, rate * 0.2, rate * 0.2, "none")] * 5
    for seed in seeds:
        reference = [random.Random(f"{seed}:{i}").choice(vocabulary) for i in range(WORDS)]
        texts = [" ".join(items) for items, _ in simulate(reference, channels, vocabulary, seed=seed + 1000 * round(rate * 10))]
        yield tuple(edit_counts(" ".join(reference), c(texts)).errors for c in (ROVER(), ConfusionNetworkCombination()))


def intervals(errors: dict[str, list]) -> dict[str, dict]:
    """The WER of the class minus the WER of `ROVER`, for each error rate of the sources and for all cases."""
    rover, cnc = ([[(WORDS, e) for e in row] for row in rows] for rows in errors.values())
    out = {str(rate): against(b, a, seed=0) for rate, a, b in zip(RATES, rover, cnc)}
    return {**out, "all": against(sum(cnc, []), sum(rover, []), seed=0)}


def tables(data: dict) -> dict[str, str]:
    cases, errors = data["random"], data["errors"]
    rows = [[*(sum(e) for e in pair), WORDS * SEEDS] for pair in zip(*errors.values())]
    rows.append([sum(column) for column in zip(*rows)])
    return {
        "random cases": table(["Comparison", "Cases with a different text", "Cases with a different slot layout"], "lll", [
            ["`ROVER`", sum(cases["text"]), sum(cases["layout"])],
            ["`WeightedROVER`, weights 1 to 3", sum(cases["weighted_text"]), "(not counted)"]]),
        "simulated sources": table(["Source errors", *(f"`{name}`" for name in errors), "Difference, points"], "lrrr", [
            ["all" if key == "all" else f"{100 * float(key):.0f} %", *(f"{100 * e / words:.2f}" for e in (rover, cnc)), difference(x)]
            for (key, x), (rover, cnc, words) in zip(data["against"].items(), rows)]),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    columns = [list(zip(*simulated(rate))) for rate in RATES]
    errors = {name: [c[i] for c in columns] for i, name in enumerate(("ROVER", "ConfusionNetworkCombination"))}
    save("cnc", {
        "random": dict(zip(("layout", "text", "weighted_text"), zip(*random_cases()))),
        "errors": errors, "against": intervals(errors),
    })
    report(tables(load("cnc")))
