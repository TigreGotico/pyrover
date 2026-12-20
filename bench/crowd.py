"""Crowd aggregation on CrowdSpeech (Pavlichenko, Stelmakh and Ustalov 2021).

Run: python bench/crowd.py --data DIR [--splits dev-clean,dev-other,test-clean,test-other] [--out docs/data/crowd.json]
DIR holds crowdspeech-<split>-crowd.tsv and crowdspeech-<split>-gt.txt (Zenodo record 5574585, CC BY 4.0).
The normalisation and the metric are the evaluation rule of the CrowdSpeech code: it is the rule of the comparison,
not part of pyrover. The metric is the mean over recordings of the word error rate of each recording.
The design is in docs/domains/crowd.md.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from pyrover import (
    ROVER,
    CharROVER,
    CrowdKitROVER,
    HybridSelect,
    MajoritySelect,
    MBRSelect,
    OracleSelect,
    TwoLevelROVER,
    edit_counts,
    paired_bootstrap,
    read_crowd,
)

SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")
B, ALPHA, SEED = 2000, 0.025, 0
EXCLUDE = re.compile(r"(\s{2,})|([^\w' ]|^\s+|\s+$)")
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "crowd.json"

CLASSES = {
    "ROVER": lambda: ROVER(),
    "ROVER(centroid)": lambda: ROVER(order="centroid"),
    "CrowdKitROVER": lambda: CrowdKitROVER(),
    "MBRSelect": lambda: MBRSelect(),
    "MajoritySelect": lambda: MajoritySelect(),
    "HybridSelect": lambda: HybridSelect(),
    "CharROVER": lambda: CharROVER(),
    "TwoLevelROVER": lambda: TwoLevelROVER(),
}
PUBLISHED = {  # Table 4 of the paper, WER in percent
    "dev-clean": {"Oracle": 3.81, "Random": 17.39, "ROVER": 6.76, "RASA": 7.50, "HRRASA": 7.45},
    "dev-other": {"Oracle": 8.26, "Random": 27.73, "ROVER": 13.19, "RASA": 14.21, "HRRASA": 14.20},
    "test-clean": {"Oracle": 4.32, "Random": 18.89, "ROVER": 7.29, "RASA": 8.60, "HRRASA": 8.59},
    "test-other": {"Oracle": 8.50, "Random": 27.28, "ROVER": 13.41, "RASA": 15.67, "HRRASA": 15.66},
}


def normalize(s: str) -> str:
    return EXCLUDE.sub("", s.lower().replace("ё", "е"))


def tokens(s: str) -> list[str]:
    return normalize(s).split()


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    """Independent edit distance, used to check `edit_counts`."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        new = [i]
        for j, h in enumerate(hyp, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (r != h)))
        row = new
    return row[-1]


def read_split(data: Path, split: str):
    crowd = read_crowd((data / f"crowdspeech-{split}-crowd.tsv").read_text(encoding="utf-8"), tokenizer=tokens)
    truth = {}
    for line in (data / f"crowdspeech-{split}-gt.txt").read_text(encoding="utf-8").splitlines():
        name, text = line.split("\t")
        truth[name] = tokens(text)
    return crowd, truth


def errors(ref: list[str], out: list[str]) -> int:
    return edit_counts(ref, out).errors


def score(counts: list[tuple[int, int]]) -> tuple[float, float]:
    """The mean per-recording WER, and the pooled WER, both in percent. A recording with no reference word
    counts 0 when the output is empty and 1 for each output word otherwise."""
    per = [e / n if n else float(e > 0) for n, e in counts]
    return 100 * sum(per) / len(per), 100 * sum(e for _, e in counts) / sum(n for n, _ in counts)


def run_class(make, crowd, truth) -> tuple[list[tuple[int, int]], float]:
    start = time.perf_counter()
    system = make()
    counts = []
    for name, hyps in crowd.items():
        if isinstance(system, (MBRSelect, MajoritySelect, HybridSelect)):
            out = [t.value for t in system.combine(hyps).hypothesis.tokens]
        else:
            out = system(hyps).split()
        counts.append((len(truth[name]), errors(truth[name], out)))
    return counts, time.perf_counter() - start


def split_report(data: Path, split: str, names: list[str]) -> dict:
    crowd, truth = read_split(data, split)
    assert set(crowd) == set(truth)
    answers = sum(len(v) for v in crowd.values())
    for name in list(crowd)[:20]:
        for h in crowd[name]:
            assert errors(truth[name], [t.value for t in h.tokens]) == levenshtein(truth[name], [t.value for t in h.tokens])
    empty_gt = sum(1 for v in truth.values() if not v)
    oracle = [(len(truth[n]), min(errors(truth[n], [t.value for t in h.tokens]) for h in hyps)) for n, hyps in crowd.items()]
    random_per = [
        sum(e / len(truth[n]) if truth[n] else float(e > 0)
            for e in (errors(truth[n], [t.value for t in h.tokens]) for h in hyps)) / len(hyps)
        for n, hyps in crowd.items()
    ]
    report = {
        "recordings": len(crowd),
        "answers": answers,
        "empty_references": empty_gt,
        "empty_answers": sum(1 for v in crowd.values() for h in v if not h.tokens),
        "B": B,
        "alpha": ALPHA,
        "seed": SEED,
        "Oracle": dict(zip(("mean_wer", "pooled_wer"), score(oracle))),
        "Random": {"mean_wer": 100 * sum(random_per) / len(random_per)},
        "classes": {},
    }
    baseline, _ = run_class(CLASSES["ROVER"], crowd, truth)
    for name in names:
        counts, seconds = run_class(CLASSES[name], crowd, truth)
        mean, pooled = score(counts)
        cell = {"mean_wer": mean, "pooled_wer": pooled, "seconds": seconds}
        if name != "ROVER":
            p = paired_bootstrap(counts, baseline, B=B, alpha=ALPHA, seed=SEED)
            cell["delta_pooled_vs_ROVER"] = {"delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high}
        report["classes"][name] = cell
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    result = {"design": {"B": B, "alpha": ALPHA, "metric": "mean per-recording WER in percent"}, "splits": {}}
    for split in args.splits.split(","):
        r = split_report(args.data, split, args.classes.split(","))
        result["splits"][split] = r
        print(f"{split}: {r['recordings']} recordings, {r['answers']} answers, {r['empty_references']} empty references")
        print(f"  Oracle {r['Oracle']['mean_wer']:.2f} (published {PUBLISHED[split]['Oracle']})  Random {r['Random']['mean_wer']:.2f}")
        for name, c in r["classes"].items():
            d = c.get("delta_pooled_vs_ROVER")
            diff = f"  delta {d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]" if d else ""
            print(f"  {name:16s} mean {c['mean_wer']:.2f} pooled {c['pooled_wer']:.2f} {c['seconds']:.1f}s{diff}")
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
