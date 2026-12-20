"""Sum-of-pairs, order sensitivity and WER of the aligners on 5 simulated sources. Run: python bench/aligners.py"""
from __future__ import annotations

import random

from pyrover import ROVER, IterativeAligner, PositionalAligner, ProgressiveAligner, StarAligner, sum_of_pairs
from pyrover.bootstrap import paired_bootstrap, segment_counts
from pyrover.sim import Channel, corrupt

B, ALPHA, SEEDS = 2000, 0.025, range(5)
ITEMS, SOURCES, PERMUTATIONS = 200, 5, 3
VOCABULARY = [f"w{i}" for i in range(50)]
CHANNEL = Channel(substitution=0.12, deletion=0.05, insertion=0.05, confidence="none")  # rates are choices of the script
SUBSTITUTIONS = Channel(substitution=0.12, deletion=0.0, insertion=0.0, confidence="none")
LENGTH = (10, 20)

ALIGNERS = {
    "given": lambda: ProgressiveAligner(order="given"),
    "centroid": lambda: ProgressiveAligner(order="centroid"),
    "star": lambda: StarAligner(),
    "positional": lambda: PositionalAligner(),
    "iterative": lambda: IterativeAligner(ProgressiveAligner()),
    "iter_better": lambda: IterativeAligner(ProgressiveAligner(), keep="better"),
    "iter_stable": lambda: IterativeAligner(ProgressiveAligner(), rounds=10, until="stable"),
    "iter_centroid": lambda: IterativeAligner(ProgressiveAligner(order="centroid")),
}
ITERATIVE = ("iterative", "iter_better", "iter_stable", "iter_centroid")


def simulate(seed: int, channel: Channel) -> tuple[list[list[str]], list[list[list[str]]]]:
    """200 reference sentences and, for each, 5 noisy copies."""
    rng = random.Random(seed)
    references = [[rng.choice(VOCABULARY) for _ in range(rng.randint(*LENGTH))] for _ in range(ITEMS)]
    sources = [[corrupt(r, channel, VOCABULARY, rng)[0] for _ in range(SOURCES)] for r in references]
    return references, sources


def vote(name: str, item: list[list[str]]) -> tuple[str, int]:
    """The output text of `ROVER` on the network of the aligner, and the sum-of-pairs score of that network."""
    rover = ROVER(aligner=ALIGNERS[name]())
    network = rover.align([" ".join(s) for s in item])
    return rover.vote(network).text, sum_of_pairs(network)


def run(name: str, sources, seed: int):
    """Output texts, mean sum of pairs, and the share of (item, permutation) pairs with another text."""
    rng = random.Random(f"{seed}:permutations")
    texts, scores, changed = [], [], 0
    for item in sources:
        text, score = vote(name, item)
        texts.append(text)
        scores.append(score)
        for _ in range(PERMUTATIONS):
            order = list(range(SOURCES))
            rng.shuffle(order)
            changed += vote(name, [item[i] for i in order])[0] != text
    return texts, sum(scores) / len(sources), changed / (PERMUTATIONS * len(sources))


def rows(seed: int, channel: Channel, names) -> dict:
    references, sources = simulate(seed, channel)
    joined = [" ".join(r) for r in references]
    out = {}
    for name in names:
        texts, sp, sensitivity = run(name, sources, seed)
        out[name] = {"sp": sp, "sensitivity": sensitivity, "counts": segment_counts(joined, texts)}
    for x in out.values():
        c = x["counts"]
        pair = paired_bootstrap(c, out["given"]["counts"], B=B, alpha=ALPHA, seed=seed)
        x |= {"wer": sum(e for _, e in c) / sum(n for n, _ in c), "delta": pair.delta, "low": pair.low, "high": pair.high}
    return out


def pooled(per_seed: list[dict]) -> dict:
    """One paired bootstrap over the items of all seeds."""
    counts = {name: [c for r in per_seed for c in r[name]["counts"]] for name in per_seed[0]}
    out = {}
    for name, c in counts.items():
        pair = paired_bootstrap(c, counts["given"], B=B, alpha=ALPHA, seed=0)
        out[name] = (sum(e for _, e in c) / sum(n for n, _ in c), pair.delta, pair.low, pair.high)
    return out


def against_centroid(per_seed: list[dict]) -> dict:
    """One paired bootstrap over the items of all seeds, each aligner against `centroid`."""
    counts = {name: [c for r in per_seed for c in r[name]["counts"]] for name in per_seed[0]}
    out = {}
    for name, c in counts.items():
        pair = paired_bootstrap(c, counts["centroid"], B=B, alpha=ALPHA, seed=0)
        out[name] = (pair.delta, pair.low, pair.high)
    return out


def report(title: str, channel: Channel, names) -> None:
    results = [rows(seed, channel, names) for seed in SEEDS]
    print(title)
    print("seed  aligner       SP      sensitivity  WER      delta vs given  95% interval")
    for seed, r in zip(SEEDS, results):
        for name in names:
            x = r[name]
            print(f"{seed:<5} {name:<14} {x['sp']:7.2f}  {x['sensitivity']:.4f}      {x['wer']:.4f}   {x['delta']:+.4f}         "
                  f"[{x['low']:+.4f}, {x['high']:+.4f}]")
    print("mean over seeds")
    for name in names:
        xs = [r[name] for r in results]
        print(f"      {name:<14} {sum(x['sp'] for x in xs) / 5:7.2f}  {sum(x['sensitivity'] for x in xs) / 5:.4f}      "
              f"{sum(x['wer'] for x in xs) / 5:.4f}   {sum(x['delta'] for x in xs) / 5:+.4f}")
    print("pooled over the 5 seeds (1000 items): WER, delta vs given, interval")
    for name, (wer, delta, low, high) in pooled(results).items():
        print(f"      {name:<14} {wer:.4f}   {delta:+.4f}  [{low:+.4f}, {high:+.4f}]")
    print("pooled over the 5 seeds: delta vs centroid, interval")
    for name, (delta, low, high) in against_centroid(results).items():
        print(f"      {name:<14} {delta:+.4f}  [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    report("substitutions, deletions and insertions", CHANNEL, ("given", "centroid", "star", *ITERATIVE))
    report("substitutions only (equal length)", SUBSTITUTIONS, ("given", "centroid", "star", "positional", *ITERATIVE))
