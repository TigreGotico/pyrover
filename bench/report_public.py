"""Tables of docs/benchmark.md and docs/algorithms/SplitMergeROVER.md from docs/data/public.json.

Run: python bench/report_public.py            prints the tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
LEARNED = ("AgreementROVER", "BayesROVER", "ClassAwareROVER", "OneCoinROVER")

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


def against_crowdkit(r: dict) -> tuple[float, list[float]]:
    """WER of `SplitMergeROVER` minus WER of `CrowdKitROVER`: on the test part, and on the development part by the number of sources."""
    repair, base = r["classes"]["SplitMergeROVER"], r["classes"]["CrowdKitROVER"]
    assert repair["k"] == base["k"]
    return repair["test_wer"] - base["test_wer"], [x - base["dev_wer_by_k"][k] for k, x in repair["dev_wer_by_k"].items()]


def split_merge_table(sets: dict) -> str:
    """The table of docs/algorithms/SplitMergeROVER.md."""
    rows = []
    for s, name in NAMES.items():
        test, dev = against_crowdkit(sets[s])
        x = sets[s]["classes"]["SplitMergeROVER"]
        rows.append([name, str(x["k"]), f"{test:+.2f}", f"{min(dev):+.2f} to {max(dev):+.2f}", str(sets[s]["classes"]["ROVER"]["k"]), delta(x["against_rover"])])
    return "\n".join("| " + " | ".join(r) + " |" for r in [
        ["Set", "Sources", "Against `CrowdKitROVER`, test", "Against `CrowdKitROVER`, development, 3 to 13 sources", "Sources of `ROVER()`", "Against `ROVER()`, test, 95 % interval"],
        [":---", "---:", "---:", ":---", "---:", ":---"], *rows])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for title, text in (tables(load()) | {"split and merge": split_merge_table(load())}).items():
        print(f"## {title}\n\n{text}\n")
