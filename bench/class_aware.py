"""ClassAwareROVER on sources whose accuracy depends on the class of the word.

Run: python bench/class_aware.py
The script writes docs/data/class-aware.json and prints the tables of docs/algorithms/ClassAwareROVER.md.
"""
from __future__ import annotations

import argparse
import functools

from pyrover import ROVER, BayesROVER, ClassAwareROVER, edit_counts
from pyrover.bootstrap import bootstrap_wer

from generators import class_items
from report_public import NAMES, delta, load as load_public
from results import ALPHA, B, against, difference, load, report, save, table

DIGIT = {"digit": lambda v: str(v).isdigit()}
SPECIALISTS = ((0.95, 0.55), (0.55, 0.95), (0.75, 0.75))  # source on digits, on letters
FLAT = ((0.9, 0.9), (0.8, 0.8), (0.7, 0.7))


@functools.lru_cache(maxsize=None)
def pooled(accuracies, k=10.0, seeds=range(5)):
    counts = {"ROVER": [], "BayesROVER": [], "ClassAwareROVER": []}
    for seed in seeds:
        data = class_items(accuracies, seed, items=200)
        dev, test = data[:100], data[100:]
        hyps = [t for _, t in dev]
        refs = [" ".join(r) for r, _ in dev]
        engines = {
            "ROVER": ROVER(),
            "BayesROVER": BayesROVER().fit(hyps, refs),
            "ClassAwareROVER": ClassAwareROVER(DIGIT, k=k).fit(hyps, refs),
        }
        for name, engine in engines.items():
            counts[name] += [(len(r), edit_counts(r, engine.combine(t).text.split()).errors) for r, t in test]
    return counts


SETTINGS = {"specialists": SPECIALISTS, "flat": FLAT}


def study(accuracies) -> dict:
    """The errors of every test item, the WER with its interval, and the paired intervals against each earlier class."""
    counts, out = pooled(accuracies), {}
    for name, c in counts.items():
        x = bootstrap_wer(c, B=B, alpha=ALPHA, seed=0)
        out[name] = {"words": sum(n for n, _ in c), "errors": [e for _, e in c], "wer": x.wer, "low": x.low, "high": x.high,
                     "against": {base: against(c, counts[base], seed=0) for base in out}}
    return out


def tables(data: dict) -> dict[str, str]:
    simulation = []
    for name, x in data["specialists"].items():
        wer, low, high = (f"{100 * x[k]:.2f}" for k in ("wer", "low", "high"))
        differences = [difference(x["against"][base]) if base in x["against"] else "" for base in ("ROVER", "BayesROVER")]
        simulation.append(["`ROVER()`" if name == "ROVER" else f"`{name}`", f"{wer} [{low}, {high}]", *differences])
    benchmark = []
    for key, name in NAMES.items():
        x = load_public()[key]["classes"]["ClassAwareROVER"]
        benchmark.append([name, x["k"], x["shrinkage"], delta(x["against_rover"])])
    return {
        "simulation": table(["Class", "WER", "Difference to `ROVER()`", "Difference to `BayesROVER`"], "lrrr", simulation),
        "public sets": table(["Set", "Sources", "`k`", "Difference to `ROVER()`"], "lrrr", benchmark),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("class-aware", {name: study(accuracies) for name, accuracies in SETTINGS.items()})
    report(tables(load("class-aware")))
