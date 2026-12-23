"""Shared by the bench scripts: the result files in docs/data and the tables of the docs pages."""
from __future__ import annotations

import json
import re
from pathlib import Path

from pyrover.bootstrap import paired_bootstrap

DATA = Path(__file__).resolve().parent.parent / "docs" / "data"
B, ALPHA = 2000, 0.025  # ALPHA is cut from each tail, so the interval is a two-sided 95 % interval


def load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def save(name: str, data) -> None:
    """Write docs/data/<name>.json with each list of numbers on one line."""
    text = re.sub(r"\[[^][{}]*\]", lambda m: " ".join(m.group().split()), json.dumps(data, indent=1))
    (DATA / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def against(counts, base, seed: int, samples: int = B) -> dict:
    """The rate of `counts` minus the rate of `base`, with the paired 95 % interval. A count is (units, errors)."""
    pair = paired_bootstrap(counts, base, B=samples, alpha=ALPHA, seed=seed)
    return {"delta": pair.delta, "low": pair.low, "high": pair.high}


def difference(d: dict, digits: int = 2, scale: float = 100) -> str:
    delta, low, high = (f"{scale * d[k]:+.{digits}f}" for k in ("delta", "low", "high"))
    return f"{delta} [{low}, {high}]"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def table(header: list[str], align: str, rows) -> str:
    """A markdown table. `align` has one letter for each column: l or r."""
    marks = [{"l": ":---", "r": "---:"}[a] for a in align]
    return "\n".join("|" + "|".join(f" {cell} " if cell != "" else " " for cell in row) + "|" for row in [header, marks, *rows])


def report(tables: dict[str, str]) -> None:
    for name, text in tables.items():
        print(f"## {name}\n\n{text}\n")
