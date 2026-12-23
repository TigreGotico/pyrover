"""Cross-scoring on simulated sources and simulated model scores.

Run: python bench/cross.py
Writes docs/data/cross.json (numbers only) and prints the table of docs/cross-scoring.md.
System h makes hypothesis h. Model m is the model of system m and scores every hypothesis. The score is
    -0.5 * length - link * errors + gauss(0, NOISE) + bias (only when m == h)
with `errors` the true edit distance to the reference. No model is called.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from functools import lru_cache
from pathlib import Path

from pyrover import ROVER, MBRSelect, edit_counts, paired_bootstrap
from pyrover.cross import cross_posteriors
from pyrover.sim import Channel, simulate

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "cross.json"
SEEDS = (0, 1, 2)
UTTERANCES = 500
B = 2000
VOCABULARY = [f"w{i}" for i in range(50)]
RATES = (0.08, 0.12, 0.15, 0.18, 0.22)  # substitution rate of each system
CHANNELS = [Channel(rate, rate / 4, rate / 4, "none") for rate in RATES]
CORRELATION = 0.3
NOISE = 2.0
LINKS = {"strong": 2.0, "weak": 0.5, "none": 0.0}
BIASES = (0.0, 4.0)
ARMS = {
    "mean, T=1": {},
    "mean, T=0.1": {"temperature": 0.1},
    "product, T=0.1": {"temperature": 0.1, "pool": "product"},
    "mean, T=0.1, own score None": {"temperature": 0.1},
}


@lru_cache(maxsize=4096)
def errors_of(a: tuple, b: tuple) -> int:
    """The word errors of `b` against `a`. The arms repeat the same pairs."""
    return edit_counts(a, b).errors


METHODS = {"MBRSelect": MBRSelect(distance=lambda a, b: errors_of(tuple(a), tuple(b))), "ROVER": ROVER()}


def model_scores(errors: list[int], lengths: list[int], link: float, bias: float, rng: random.Random) -> list[list[float]]:
    """One row for each model, one column for each hypothesis. Model m and hypothesis m share a system."""
    return [
        [-0.5 * n - link * e + rng.gauss(0, NOISE) + (bias if m == h else 0.0)
         for h, (e, n) in enumerate(zip(errors, lengths))]
        for m in range(len(errors))
    ]


def arm_weights(arm: str, scores: list[list[float]], lengths: list[int]) -> list[float]:
    if arm.endswith("own score None"):
        scores = [[None if m == h else x for h, x in enumerate(row)] for m, row in enumerate(scores)]
    return cross_posteriors(scores, lengths, **ARMS[arm])


def utterances(seed: int, count: int) -> list[tuple[list[str], list[list[str]]]]:
    """(reference, one hypothesis for each system)."""
    rng = random.Random(f"{seed}:references")
    refs = [[rng.choice(VOCABULARY) for _ in range(rng.randint(5, 20))] for _ in range(count)]
    return [
        (ref, [out[0] for out in simulate(ref, CHANNELS, VOCABULARY, seed=seed * count + i, correlation=CORRELATION)])
        for i, ref in enumerate(refs)
    ]


def scenario(data: list, link: float, bias: float, seed: int, b: int) -> dict:
    """WER of each method without weights and with each arm, and the paired difference to no weights."""
    rng = random.Random(f"{seed}:scores")
    counts = {(method, arm): [] for method in METHODS for arm in ("uniform", *ARMS)}
    for ref, hyps in data:
        errors = [errors_of(tuple(ref), tuple(h)) for h in hyps]
        lengths = [len(h) for h in hyps]
        scores = model_scores(errors, lengths, link, bias, rng)
        texts = [" ".join(h) for h in hyps]
        for arm in ("uniform", *ARMS):
            weights = None if arm == "uniform" else arm_weights(arm, scores, lengths)
            for method, engine in METHODS.items():
                output = engine(texts, weights=weights).split()
                counts[method, arm].append((len(ref), errors_of(tuple(ref), tuple(output))))
    out = {}
    for method in METHODS:
        base = counts[method, "uniform"]
        words = sum(n for n, _ in base)
        out[method] = {"uniform": {"wer": 100 * sum(e for _, e in base) / words}}
        for arm in ARMS:
            p = paired_bootstrap(counts[method, arm], base, B=b, alpha=0.025, seed=0)
            out[method][arm] = {"wer": 100 * sum(e for _, e in counts[method, arm]) / words,
                                "delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high}
    return out


def study(seeds=SEEDS, count: int = UTTERANCES, b: int = B) -> dict:
    """Every scenario, with the utterances of all seeds pooled."""
    data = [u for seed in seeds for u in utterances(seed, count)]
    rows = [{"link": name, "bias": bias, **scenario(data, link, bias, 0, b)}
            for name, link in LINKS.items() for bias in BIASES]
    systems = [100 * sum(edit_counts(ref, hyps[k]).errors for ref, hyps in data) / sum(len(ref) for ref, _ in data)
               for k in range(len(CHANNELS))]
    return {"seeds": list(seeds), "utterances": len(data), "B": b, "system_wer": systems, "scenarios": rows}


def table(data: dict) -> str:
    """One row for each scenario and method: the WER without weights, then the difference of each arm, in points."""
    lines = ["| Link | Bias | Method | No weights | " + " | ".join(ARMS) + " |",
             "| :--- | ---: | :--- | ---: |" + " ---: |" * len(ARMS)]
    for row in data["scenarios"]:
        for method in METHODS:
            cells = []
            for arm in ARMS:
                x = row[method][arm]
                text = f"{x['delta']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]"
                cells.append(f"**{text}**" if x["low"] > 0 or x["high"] < 0 else text)
            lines.append(f"| {row['link']} | {row['bias']:.0f} | `{method}` | {row[method]['uniform']['wer']:.2f} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    start = time.perf_counter()
    data = study()
    a.out.write_text(json.dumps(data, indent=1, sort_keys=True))
    print(table(data))
    print("system WER", [round(x, 2) for x in data["system_wer"]])
    print(f"{len(data['scenarios'])} scenarios, {data['utterances']} utterances, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
