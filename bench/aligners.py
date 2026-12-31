"""Sum of pairs, order sensitivity and WER of the aligners on 5 simulated sources.

Run: python bench/aligners.py
The script writes docs/data/aligners.json and prints the tables of docs/aligners.md.
"""
from __future__ import annotations

import argparse
import random

from pyrover import ROVER, IterativeAligner, PositionalAligner, ProgressiveAligner, StarAligner, edit_counts
from pyrover.metrics import sum_of_pairs
from pyrover.sim import Channel, corrupt
from results import against, difference, load, mean, report, save, table

SEEDS = range(5)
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
SETTINGS = {
    "mixed": (CHANNEL, ("given", "centroid", "star", *ITERATIVE)),
    "substitutions": (SUBSTITUTIONS, ("given", "centroid", "star", "positional", *ITERATIVE)),
}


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


def measure(name: str, references, sources, seed: int):
    """For each item: word errors, sum of pairs, and the number of permutations that give another text."""
    rng = random.Random(f"{seed}:permutations")
    for reference, item in zip(references, sources):
        text, score = vote(name, item)
        changed = 0
        for _ in range(PERMUTATIONS):
            order = list(range(SOURCES))
            rng.shuffle(order)
            changed += vote(name, [item[i] for i in order])[0] != text
        yield edit_counts(reference, text.split()).errors, score, changed


def run(channel: Channel, names) -> dict:
    """The counts of every item in one list for each seed, and the paired intervals."""
    data = {"words": [], "aligners": {name: {"errors": [], "sum_of_pairs": [], "changed": []} for name in names}}
    for seed in SEEDS:
        references, sources = simulate(seed, channel)
        data["words"].append([len(r) for r in references])
        for name in names:
            columns = zip(*measure(name, references, sources, seed))
            for key, column in zip(("errors", "sum_of_pairs", "changed"), columns):
                data["aligners"][name][key].append(list(column))
        print("seed", seed, flush=True)

    def counts(name: str, seeds) -> list[tuple[int, int]]:
        return [c for s in seeds for c in zip(data["words"][s], data["aligners"][name]["errors"][s])]

    for name, x in data["aligners"].items():
        x["per_seed"] = [against(counts(name, [s]), counts("given", [s]), seed=s) for s in SEEDS]
        x["pooled"], x["against_centroid"] = (against(counts(name, SEEDS), counts(base, SEEDS), seed=0) for base in ("given", "centroid"))
    return data


def rates(data: dict, name: str, seed: int) -> tuple[float, float, float]:
    """Mean sum of pairs, order sensitivity and WER of one seed."""
    x = data["aligners"][name]
    return (mean(x["sum_of_pairs"][seed]), mean(x["changed"][seed]) / PERMUTATIONS,
            sum(x["errors"][seed]) / sum(data["words"][seed]))


def cells(pairs: float, sensitivity: float, wer: float, d: dict) -> list[str]:
    return [f"{pairs:.2f}", f"{sensitivity:.4f}", f"{wer:.4f}", *split(d)]


def split(d: dict) -> list[str]:
    return difference(d, 4, 1).split(" ", 1)


def tables(results: dict) -> dict[str, str]:
    out = {}
    for setting, data in results.items():
        names = data["aligners"]
        out[f"{setting}, per seed"] = table(
            ["Seed", "Aligner", "Sum of pairs", "Order sensitivity", "WER", "`delta` vs `given`", "Interval"], "rlrrrrl",
            [[seed, f"`{n}`", *cells(*rates(data, n, seed), x["per_seed"][seed])] for seed in SEEDS for n, x in names.items()])
        out[f"{setting}, all seeds"] = table(
            ["Aligner", "Sum of pairs (mean)", "Order sensitivity (mean)", "WER (mean)", "Pooled `delta` vs `given`", "Pooled interval"], "lrrrrl",
            [[f"`{n}`", *cells(*map(mean, zip(*(rates(data, n, s) for s in SEEDS))), x["pooled"])] for n, x in names.items()])
    mixed = results["mixed"]["aligners"]

    def pair(name: str, base: str, key: str, units: int, digits: int) -> str:
        """The difference of two aligners in the mean of `key` for each item, with the paired 95 % interval over the items."""
        ours, other = ([(units, x) for seed in mixed[n][key] for x in seed] for n in (name, base))
        return difference(against(ours, other, seed=0), digits, 1)

    out["mixed, sum of pairs and order sensitivity"] = table(
        ["Aligner", "Sum of pairs vs `given`", "Sum of pairs vs `centroid`", "Order sensitivity vs `given`"], "lrrr",
        [[f"`{n}`", pair(n, "given", "sum_of_pairs", 1, 2), pair(n, "centroid", "sum_of_pairs", 1, 2) if n != "centroid" else "-",
          pair(n, "given", "changed", PERMUTATIONS, 3)] for n in mixed if n != "given"])
    out["against centroid"] = table(["Aligner", "`delta` vs `centroid`", "Pooled interval"], "lrl", [
        [f"`{n}`", *split(x["against_centroid"])] for n, x in results["mixed"]["aligners"].items() if n != "centroid"])
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("aligners", {setting: run(channel, names) for setting, (channel, names) in SETTINGS.items()})
    report(tables(load("aligners")))
