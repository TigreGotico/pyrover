"""Tables and plot of docs/benchmark.md from docs/data/public.json.

Run: python bench/report_public.py            prints the tables
     python bench/report_public.py --plot     writes docs/img/benchmark.png (needs matplotlib)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
LEARNED = ("AgreementROVER", "BayesROVER", "ClassAwareROVER", "DawidSkeneROVER")

NAMES = {
    "commonvoice": "Common Voice 17",
    "fleurs": "FLEURS",
    "minds14": "MINDS-14",
    "mls": "MLS",
    "mtedx": "mTEDx",
    "voxpopuli": "VoxPopuli",
}


def load() -> dict:
    return json.loads((DOCS / "data" / "public.json").read_text())["sets"]


def table(header: list[str], rows: list[list[str]]) -> str:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def delta(c: dict) -> str:
    return f"{c['delta']:+.2f} [{c['delta_low']:+.2f}, {c['delta_high']:+.2f}]"


def against_rover(d: dict) -> str:
    """The difference; bold when the interval does not contain 0."""
    text = f"{d['delta']:+.2f}"
    return f"**{text}**" if d["delta_low"] > 0 or d["delta_high"] < 0 else text


def tables(sets: dict) -> dict[str, str]:
    split, main, classes, sources, order, shared, bounds = [], [], [], [], [], [], []
    for s, name in NAMES.items():
        r = sets[s]
        rover, best = r["classes"]["ROVER"], r["best_single"]
        dev, test = r["split"]["dev"], r["split"]["test"]
        split.append([name, *(f"{p[k]:,}" for p in (dev, test) for k in ("groups", "utterances", "words"))])
        main.append([name, f"`{best['system']}`", f"{best['test_wer']:.2f}", str(rover["k"]), f"{rover['test_wer']:.2f}", delta(rover)])
        sources.append([name, f"{r['dev_wer'][r['rank'][0]]:.2f}", *(f"{rover['dev_wer_by_k'][k]:.2f}" for k in ("3", "5", "7", "9", "11", "13"))])
        g, c = r["source_order"]["given"], r["source_order"]["centroid"]
        order.append([name, f"{g['rank_order_wer']:.2f}", f"{g['lowest_wer']:.2f} to {g['highest_wer']:.2f}", f"{100 * g['changed_share']:.1f}", f"{c['rank_order_wer']:.2f}", f"{100 * c['changed_share']:.1f}"])
        e = r["shared_errors"]
        shared.append([name, f"{100 * e['same_output_share']['median']:.0f}", f"{e['joint_error_rate_ratio']['median']:.1f}"])
        b = r["bounds"]
        bounds.append([name, str(b["k"]), f"{rover['test_wer']:.2f}", f"{b['oracle_select_wer']:.2f}", f"{b['rover_oracle_wer']:.2f}"])
    for c in next(iter(sets.values()))["classes"]:
        classes.append([f"`{c}`", *(f"{sets[s]['classes'][c]['delta']:+.2f}" for s in NAMES)])
    rover_rows, learned = [], []
    for c in next(iter(sets.values()))["classes"]:
        if c != "ROVER":
            rover_rows.append([f"`{c}`", *(against_rover(sets[s]["classes"][c]["against_rover"]) for s in NAMES)])
    for s, name in NAMES.items():
        for c in LEARNED:
            x = sets[s]["classes"][c]
            setting = f"`k` {x['shrinkage']}" if "shrinkage" in x else f"`labels` {x['labels']}"
            learned.append([name, f"`{c}`", str(x["k"]), setting, f"{x['test_wer']:.2f}", delta(x["against_rover"])])
    three = ["groups", "utterances", "words"]
    return {
        "split": table(["Set", *(f"Dev {x}" for x in three), *(f"Test {x}" for x in three)], split),
        "main": table(["Set", "Best single system", "WER", "Sources", "`ROVER` WER", "Difference, 95 % interval"], main),
        "classes": table(["Class", *NAMES.values()], classes),
        "against_rover": table(["Class", *NAMES.values()], rover_rows),
        "learned": table(["Set", "Class", "Sources", "Setting", "WER", "Difference to `ROVER`, 95 % interval"], learned),
        "sources": table(["Set", "Best single", "3", "5", "7", "9", "11", "13"], sources),
        "order": table(["Set", "Best first", "10 random orders", "Texts that change, %", "`centroid`", "Texts that change, %"], order),
        "shared": table(["Set", "Same wrong output, %", "Joint errors against chance"], shared),
        "bounds": table(["Set", "Sources", "`ROVER`", "Best source of each utterance", "Best path of the network"], bounds),
    }


def plot(sets: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=160, facecolor="white")
    for y, (s, name) in enumerate(reversed(NAMES.items())):
        c, weak = sets[s]["classes"]["ROVER"], sets[s]["weak_intervals"]
        ax.plot([c["delta_low"], c["delta_high"]], [y, y], color=blue, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(c["delta"], y, "o", ms=9, color="white" if weak else blue, mec=blue, mew=2, zorder=3)
        ax.annotate(f"{c['delta']:+.2f}", (c["delta"], y), (0, 8), textcoords="offset points", ha="center", color=ink, fontsize=9)
    ax.axvline(0, color=soft, lw=1, zorder=1)
    ax.text(0.03, len(NAMES) - 0.45, "best single system", color=soft, fontsize=9, va="center")
    ax.set_yticks(range(len(NAMES)), list(reversed(NAMES.values())), color=ink, fontsize=10)
    ax.set_xlim(-2.1, 0.45)
    ax.set_ylim(-0.6, len(NAMES) - 0.2)
    ax.set_xlabel("WER of ROVER minus WER of the best single system, in points (left is better)", color=soft, fontsize=9)
    ax.tick_params(axis="x", colors=soft, labelsize=9, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.99, 0.015, "Lines: 95 % intervals. Open circles: fewer than 10 speakers or talks in the test part, weak interval.", ha="right", color=soft, fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    data = load()
    for title, text in tables(data).items():
        print(f"## {title}\n\n{text}\n")
    if "--plot" in sys.argv:
        plot(data, DOCS / "img" / "benchmark.png")
