"""Progressive, iterative, star and POA alignment on simulated sources.

Run: python bench/alignment_compared.py
The script writes the counts of every item to docs/data/alignment-compared.json. The output is the same on each run.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from pyrover import IterativeROVER, POAligner, POAROVER, ROVER, StarROVER, edit_counts
from pyrover.metrics import sum_of_pairs
from pyrover.sim import Channel, corrupt

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "alignment-compared.json"
ITEMS, SOURCES, LENGTH = 300, 5, (10, 30)
VOCABULARY = [f"w{i}" for i in range(200)]
CHANNELS = {  # the rates are choices of this script
    "substitutions": Channel(0.15, 0.0, 0.0, "none"),
    "deletions": Channel(0.05, 0.15, 0.0, "none"),
    "insertions": Channel(0.05, 0.0, 0.15, "none"),
    "mixed": Channel(0.10, 0.05, 0.05, "none"),
}
ENGINES = {
    "progressive": ROVER(),
    "iterative": IterativeROVER(),
    "star": StarROVER(),
    "poa": POAROVER(),
    "poa_vote": ROVER(aligner=POAligner()),
}


def items(channel: str):
    """(reference, sources, one random order of the sources) for each item."""
    rng = random.Random(f"alignment-compared:{channel}")
    for _ in range(ITEMS):
        reference = [rng.choice(VOCABULARY) for _ in range(rng.randint(*LENGTH))]
        sources = [corrupt(reference, CHANNELS[channel], VOCABULARY, rng)[0] for _ in range(SOURCES)]
        order = list(range(SOURCES))
        while order == list(range(SOURCES)):
            rng.shuffle(order)
        yield reference, sources, order


def measure(engine, reference, sources, order=None) -> tuple[int, int, int]:
    """Word errors, sum of pairs, and 1 when the other source order changes the output (0 with no other order)."""
    result = engine.combine(sources)
    changed = order is not None and engine.combine([sources[i] for i in order]).values != result.values
    return edit_counts(reference, result.values).errors, sum_of_pairs(result.network), int(changed)


def main() -> None:
    data = {}
    for channel in CHANNELS:
        cases = list(items(channel))
        rows = {name: [measure(engine, *case) for case in cases] for name, engine in ENGINES.items()}
        data[channel] = {"words": [len(reference) for reference, _, _ in cases]} | {
            name: dict(zip(("errors", "sum_of_pairs", "changed"), map(list, zip(*values)))) for name, values in rows.items()
        }
        print(channel, {name: sum(e for e, _, _ in values) for name, values in rows.items()}, flush=True)
    lines = [f' "{channel}": {{\n' + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in row.items()) + "\n }"
             for channel, row in data.items()]
    OUT.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
