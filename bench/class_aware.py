"""ClassAwareROVER on sources whose accuracy depends on the class of the word. The generator is in tests/test_class_aware.py.

Run: python bench/class_aware.py
The script writes docs/data/class-aware.json and prints the tables of docs/algorithms/ClassAwareROVER.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from pyrover.bootstrap import bootstrap_wer
from report_public import NAMES, delta, load as load_public
from results import ALPHA, B, against, difference, load, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_class_aware import FLAT, SPECIALISTS, pooled  # noqa: E402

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
    save("class-aware", {name: study(accuracies) for name, accuracies in SETTINGS.items()})
    report(tables(load("class-aware")))
