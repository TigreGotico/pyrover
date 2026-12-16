"""ConfusionNetworkCombination against ROVER on 1-best input. Run: python bench/cnc.py"""
from __future__ import annotations

import random

from pyrover import ROVER, ConfusionNetworkCombination, WeightedROVER, edit_counts
from pyrover.sim import Channel, simulate


def layout(network):
    return tuple(tuple(sorted(s.cells.items())) for s in network.slots)


def random_cases(n: int = 2000, seed: int = 0) -> None:
    """Letters a to d, 2 to 5 sources of 0 to 12 tokens: how often the text and the slot layout differ."""
    rng = random.Random(seed)
    counts = dict.fromkeys(("cases", "layout", "text", "text with the same layout", "weighted text"), 0)
    for _ in range(n):
        texts = [" ".join(rng.choice("abcd") for _ in range(rng.randint(0, 12))) for _ in range(rng.randint(2, 5))]
        weights = [rng.choice([1, 2, 3]) for _ in texts]
        cnc, rover = ConfusionNetworkCombination().combine(texts), ROVER().combine(texts)
        same = layout(cnc.network) == layout(rover.network)
        counts["cases"] += 1
        counts["layout"] += not same
        counts["text"] += cnc.text != rover.text
        counts["text with the same layout"] += same and cnc.text != rover.text
        counts["weighted text"] += ConfusionNetworkCombination(weights=weights)(texts) != WeightedROVER(weights)(texts)
    print("random cases, counts of a difference against ROVER:", counts)


def simulated(per_rate: int = 150) -> None:
    """WER against the reference: 5 sources of a 30-word reference from 200 words, error rates 10, 20 and 30 %."""
    vocabulary = [f"w{i}" for i in range(200)]
    errors = {"ROVER": 0, "ConfusionNetworkCombination": 0}
    words = cases = 0
    for rate in (0.1, 0.2, 0.3):
        for seed in range(per_rate):
            reference = [random.Random(f"{seed}:{i}").choice(vocabulary) for i in range(30)]
            channels = [Channel(rate * 0.6, rate * 0.2, rate * 0.2, "none")] * 5
            texts = [" ".join(items) for items, _ in simulate(reference, channels, vocabulary, seed=seed + 1000 * round(rate * 10))]
            ref = " ".join(reference)
            errors["ROVER"] += edit_counts(ref, ROVER()(texts)).errors
            errors["ConfusionNetworkCombination"] += edit_counts(ref, ConfusionNetworkCombination()(texts)).errors
            words += len(reference)
            cases += 1
    print(f"simulated: {cases} cases, {words} reference words")
    for name, e in errors.items():
        print(f"  {name}: WER {100 * e / words:.2f} %")


if __name__ == "__main__":
    random_cases()
    simulated()
