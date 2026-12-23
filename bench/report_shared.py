"""Tables of docs/shared-errors.md from docs/data/shared.json.

Run: python bench/report_shared.py            prints the tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
CLASSES = ("ROVER", "WeightedROVER", "AvgConfidenceROVER", "MaxConfidenceROVER", "BayesROVER", "OneCoinROVER")
MAIN = "one good/weak"


def load() -> dict:
    return json.loads((DOCS / "data" / "shared.json").read_text())


def table(header: list[str], rows: list[list[str]]) -> str:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def interval_text(d: dict) -> str:
    return f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"


def starred(d: dict) -> str:
    """The difference, with a star when the 95 % interval does not contain 0."""
    return f"{d['delta']:+.2f}" + ("*" if d["low"] > 0 or d["high"] < 0 else "")


def tables(data: dict) -> dict[str, str]:
    main, wer, best, rover, order = [], [], [], [], []
    for scenario, cells in data["scenarios"].items():
        for c, cell in cells.items():
            row = [scenario, c]
            classes = cell["classes"]
            measured = [f"{cell['joint_error_ratio']:.1f}", f"{100 * cell['same_output_share']:.0f}"]
            if scenario == MAIN:
                main.append([c, f"{cell['best_single']['wer']:.2f}", f"{classes['ROVER']['wer']:.2f}",
                             interval_text(classes["ROVER"]["vs_best"]), *measured])
            wer.append([*row, f"{cell['best_single']['wer']:.2f}",
                        *(f"{classes[n]['wer']:.2f}" for n in ("ROVER", "BayesROVER", "OneCoinROVER")), *measured])
            best.append([*row, *(starred(classes[n]["vs_best"]) for n in CLASSES)])
            rover.append([*row, *(starred(classes[n]["vs_rover"]) for n in CLASSES[1:])])
            order.append([*row, f"{classes['ROVER']['wer']:.2f}", f"{cell['order']['lowest']:.2f} to {cell['order']['highest']:.2f}"])
    lead = ["Scenario", "Correlation"]
    return {
        "main": table(["Correlation", "Best single source", "`ROVER`", "Difference, 95 % interval",
                       "Joint errors against chance", "Same wrong output, %"], main),
        "wer": table([*lead, "Best single source", "`ROVER`", "`BayesROVER`", "`OneCoinROVER`",
                      "Joint errors against chance", "Same wrong output, %"], wer),
        "best": table([*lead, *(f"`{n}`" for n in CLASSES)], best),
        "rover": table([*lead, *(f"`{n}`" for n in CLASSES[1:])], rover),
        "order": table([*lead, "Given order", "10 random orders"], order),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for title, text in tables(load()).items():
        print(f"## {title}\n\n{text}\n")
