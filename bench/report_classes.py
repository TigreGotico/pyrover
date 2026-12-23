"""Tables of the classes that docs/data/public.json (Italian speech) and docs/data/crowd-lm.json (CrowdSpeech) measure.

Run: python bench/report_classes.py            prints each table and its page
"""
from __future__ import annotations

import json

from report_public import DOCS, NAMES, delta, load, table

LM = ("LMROVER", "LMNetworkROVER", "LMSearchROVER")


def crowd_lm() -> dict:
    return json.loads((DOCS / "data" / "crowd-lm.json").read_text(encoding="utf-8"))


def interval(d: dict) -> str:
    return f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"


def setting(x: dict) -> str:
    return ", ".join(f"`{k}` {v}" for k, v in x.get("setting", {}).items()) or "default"


def kind(name: str) -> str:
    if name in LM:
        return "main"
    return "comparator" if name == "ROVER" else "exploratory"


def crowd_table(crowd: dict, names) -> str:
    rows = []
    for name in names:
        x = crowd["classes"][name]
        rows.append([f"`{name}`", kind(name), setting(x), *(f"{v:.2f}" for v in x["test_wer_by_split"].values()),
                     f"{x['test_wer']:.2f} [{x['test_low']:.2f}, {x['test_high']:.2f}]",
                     "-" if name == "ROVER" else interval(x["against_rover"])])
    return table(["Class", "Kind", "Setting", "test-clean", "test-other", "Both, 95 % interval",
                  "Difference to `ROVER()`, 95 % interval"], rows)


def against_rover_table(sets: dict, name: str) -> str:
    """One class on the six sets: `MBRDecoding` and `CharVote`."""
    rows = []
    for s, title in NAMES.items():
        x, rover = sets[s]["classes"][name], sets[s]["classes"]["ROVER"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", str(rover["k"]), f"{rover['test_wer']:.2f}",
                     delta(x["against_rover"])])
    return table(["Set", "Sources", "WER", "Sources of `ROVER()`", "`ROVER()` WER", "Difference to `ROVER()`, 95 % interval"], rows)


def word_vote_table(sets: dict) -> str:
    rows = []
    for s, title in NAMES.items():
        c = sets[s]["classes"]
        x, majority = c["WeightedWordVote"], c["MajoritySelect"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", delta(x["against_rover"]),
                     f"{x['test_wer'] - majority['test_wer']:+.2f}"])
    return table(["Set", "Sources", "WER", "Difference to `ROVER()`, 95 % interval", "Difference to `MajoritySelect`"], rows)


def char_vote_table(sets: dict) -> str:
    rows = []
    for s, title in NAMES.items():
        x = sets[s]["classes"]["WeightedCharVote"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", delta(x), delta(x["against_rover"])])
    return table(["Set", "Sources", "WER", "Difference to the best single system, 95 % interval",
                  "Difference to `ROVER()`, 95 % interval"], rows)


def tables(sets: dict, crowd: dict) -> dict[str, list[str]]:
    """{page: its tables}."""
    return {
        "domains/crowd": [crowd_table(crowd, crowd["classes"])],
        "algorithms/MBRDecoding": [against_rover_table(sets, "MBRDecoding"), crowd_table(crowd, ["ROVER", "MBRDecoding"])],
        "algorithms/CharVote": [against_rover_table(sets, "CharVote"), crowd_table(crowd, ["ROVER", "CharVote"])],
        "algorithms/WeightedWordVote": [word_vote_table(sets)],
        "algorithms/WeightedCharVote": [char_vote_table(sets)],
        **{f"algorithms/{name}": [crowd_table(crowd, ["ROVER", name])] for name in LM},
    }


if __name__ == "__main__":
    for page, texts in tables(load(), crowd_lm()).items():
        print(f"## {page}\n\n" + "\n\n".join(texts) + "\n")
