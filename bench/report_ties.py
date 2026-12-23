"""Tables of the section "Ties" of docs/order.md from docs/data/ties.json.

Run: python bench/report_ties.py            prints the tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
NAMES = {
    "commonvoice": "Common Voice 17",
    "fleurs": "FLEURS",
    "minds14": "MINDS-14",
    "mls": "MLS",
    "mtedx": "mTEDx",
    "voxpopuli": "VoxPopuli",
}


def load() -> dict:
    return json.loads((DOCS / "data" / "ties.json").read_text())["sets"]


def table(header: list[str], rows: list[list[str]]) -> str:
    align = [":---", "---:"] + ["---:"] * (len(header) - 2)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def difference(d: dict) -> str:
    """The difference in points with its interval; bold when the interval does not contain 0."""
    text = f"{d['delta']:+.2f} [{d['delta_low']:+.2f}, {d['delta_high']:+.2f}]"
    return f"**{text}**" if d["delta_low"] > 0 or d["delta_high"] < 0 else text


def cells(sets: dict):
    """(set name, k, cell) for each set and each k, in the order of the table."""
    for s, name in NAMES.items():
        for k in sorted(sets[s]["by_k"], key=int):
            yield name, k, sets[s]["by_k"][k]


def tables(sets: dict) -> dict[str, str]:
    ties, wer, diff = [], [], []
    for name, k, c in cells(sets):
        b, w = c["best_first"], c["centroid_weighted"]
        ties.append([name, k, f"{b['slots']:,}", f"{b['ties']:,}", f"{100 * b['ties'] / b['slots']:.1f}", f"{w['ties']:,}"])
        wer.append([name, k, *(f"{c[v]['wer']:.2f}" for v in ("best_first", "worst_first", "centroid", "centroid_weighted"))])
        diff.append([name, k, *(difference(c[v]["against_best_first"]) for v in ("worst_first", "centroid", "centroid_weighted"))])
    return {
        "ties": table(["Set", "Sources", "Slots with 2 or more candidates", "Tied slots", "Tied, %", "Tied slots with rank weights"], ties),
        "wer": table(["Set", "Sources", "Best first", "Worst first", "`centroid`", "`centroid` with rank weights"], wer),
        "difference": table(["Set", "Sources", "Worst first", "`centroid`", "`centroid` with rank weights"], diff),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for title, text in tables(load()).items():
        print(f"## {title}\n\n{text}\n")
