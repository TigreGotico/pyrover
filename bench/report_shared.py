"""Tables and plot of docs/shared-errors.md from docs/data/shared.json.

Run: python bench/report_shared.py            prints the tables
     python bench/report_shared.py --plot     writes docs/img/shared-errors.png (needs matplotlib)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
CLASSES = ("ROVER", "WeightedROVER", "AvgConfidenceROVER", "MaxConfidenceROVER", "BayesROVER", "DawidSkeneROVER")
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
                        *(f"{classes[n]['wer']:.2f}" for n in ("ROVER", "BayesROVER", "DawidSkeneROVER")), *measured])
            best.append([*row, *(starred(classes[n]["vs_best"]) for n in CLASSES)])
            rover.append([*row, *(starred(classes[n]["vs_rover"]) for n in CLASSES[1:])])
            order.append([*row, f"{classes['ROVER']['wer']:.2f}", f"{cell['order']['lowest']:.2f} to {cell['order']['highest']:.2f}"])
    lead = ["Scenario", "Correlation"]
    return {
        "main": table(["Correlation", "Best single source", "`ROVER`", "Difference, 95 % interval",
                       "Joint errors against chance", "Same wrong output, %"], main),
        "wer": table([*lead, "Best single source", "`ROVER`", "`BayesROVER`", "`DawidSkeneROVER`",
                      "Joint errors against chance", "Same wrong output, %"], wer),
        "best": table([*lead, *(f"`{n}`" for n in CLASSES)], best),
        "rover": table([*lead, *(f"`{n}`" for n in CLASSES[1:])], rover),
        "order": table([*lead, "Given order", "10 random orders"], order),
    }


def plot(data: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft = "#191919", "#666666"
    lines = [("best single source", ink, "s"), ("ROVER", "#257de0", "o"), ("MaxConfidenceROVER", "#d9622b", "^")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), dpi=160, facecolor="white", sharey=True)
    for ax, (scenario, cells) in zip(axes, data["scenarios"].items()):
        xs = [float(c) for c in cells]
        for label, color, marker in lines:
            ys = [cell["best_single"]["wer"] if label == lines[0][0] else cell["classes"][label]["wer"]
                  for cell in cells.values()]
            ax.plot(xs, ys, marker=marker, ms=8, lw=1.2, color=color, label=label)
        ax.set_title(scenario, color=ink, fontsize=11)
        ax.set_xticks(xs)
        ax.set_xlabel("correlation", color=soft, fontsize=9)
        ax.tick_params(colors=soft, labelsize=9, length=0)
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("WER, %", color=soft, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    data = load()
    for title, text in tables(data).items():
        print(f"## {title}\n\n{text}\n")
    if "--plot" in sys.argv:
        plot(data, DOCS / "img" / "shared-errors.png")
