"""Anchored alignment against the exact DP: the anchor tables of docs/performance.md and docs/costs.md.

Run: python bench/anchor_tables.py. Writes docs/data/anchors.json. Needs the test extra (`hard_case`).
"""
from __future__ import annotations

import json
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_anchors import hard_case  # noqa: E402

from pyrover import CharCost, Hypothesis, ZeroOne
from pyrover.align import align
from pyrover.network import Network  # noqa: E402
from pyrover.align import _auto_size  # noqa: E402
from pyrover.sim import Channel, simulate  # noqa: E402

LETTERS = list(string.ascii_lowercase)


def words(rng):
    """300 distinct random words of 3 to 8 letters."""
    seen = set()
    while len(seen) < 300:
        seen.add("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8))))
    return sorted(seen)


def step_cost(steps, tokens, net, cost):
    total = 0.0
    for s in steps:
        if s.items[1] == s.items[0]:
            total += cost.delete(net.slots[s.slots[0]], net)
        elif s.slots[1] == s.slots[0]:
            total += cost.insert(tokens[s.items[0]], net)
        else:
            total += cost.match((tokens[s.items[0]],), net.slots[s.slots[0]], net)
    return total


def merges(sources, cost, anchor="auto"):
    """For each merge of `sources`: (anchored cost, exact cost) on the network of the anchored merges before it."""
    net = Network(tuple(Hypothesis.of(s) for s in sources))
    net.seed(0)
    for i in range(1, len(sources)):
        tokens = net.sources[i].tokens
        steps = align(tokens, net.slots, cost, net, anchor=anchor, exact_cells=1)
        exact = align(tokens, net.slots, cost, net)
        yield step_cost(steps, tokens, net, cost), step_cost(exact, tokens, net, cost)
        net.merge(i, steps)


def auto_size(sources):
    net = Network(tuple(Hypothesis.of(s) for s in sources))
    net.seed(0)
    return _auto_size(net.sources[1].tokens, net.slots, net)


def excess(sources, cost, anchor="auto"):
    """The largest excess of the anchored cost over the exact cost in one merge of `sources`."""
    return round(max(got - want for got, want in merges(sources, cost, anchor)), 1)


ANCHORS = (4, 6, 8, 10, 11, "auto")


def alphabet_size(cases=100):
    """`hard_case` on 4 and on 26 letters: the excess of each input for each anchor size."""
    return {
        "4_letters": {str(a): [excess(hard_case(seed, "abcd"), ZeroOne(), a) for seed in range(cases)] for a in ANCHORS},
        "26_letters_auto": [excess(hard_case(seed), ZeroOne()) for seed in range(cases)],
        "auto_sizes_4": sorted({auto_size(hard_case(seed, "abcd")) for seed in range(100)}),
        "auto_sizes_26": sorted({auto_size(hard_case(seed)) for seed in range(100)}),
    }


def gap_pair(vocabulary, rng):
    """600 words, and the same words without words 150 to 449, with 10 % of them replaced."""
    first = rng.choices(vocabulary, k=600)
    second = [rng.choice(vocabulary) if rng.random() < 0.1 else w for w in first[:150] + first[450:]]
    return [first, second]


def noisy_four(vocabulary, rng, seed):
    reference = rng.choices(vocabulary, k=250)
    channels = [Channel(0.25 / 3, 0.25 / 3, 0.25 / 3, "none")] * 4
    return [items for items, _ in simulate(reference, channels, vocabulary, seed=seed)]


def per_case(cases, costs):
    return {name: [excess(sources, cost) for sources in cases] for name, cost in costs.items()}


def gap_table(cases, costs, label):
    out = {}
    for name in ("letters", "words"):
        inputs = []
        for k in range(cases):
            rng = random.Random(f"{label}:{name}:{k}")
            inputs.append(gap_pair(LETTERS if name == "letters" else words(rng), rng))
        out[name] = per_case(inputs, costs)
    return out


def four_table(cases=150):
    out = {}
    for name in ("letters", "words"):
        inputs = []
        for k in range(cases):
            rng = random.Random(f"four:{name}:{k}")
            inputs.append(noisy_four(LETTERS if name == "letters" else words(rng), rng, k))
        out[name] = per_case(inputs, {"ZeroOne": ZeroOne()})
    return out


TABLES = {
    "alphabet_size": (alphabet_size, 100),
    "gap_200": (lambda cases: gap_table(cases, {"ZeroOne": ZeroOne()}, "gap"), 200),
    "four_sources": (four_table, 150),
    "gap_60": (lambda cases: gap_table(cases, {"ZeroOne": ZeroOne(), "CharCost": CharCost()}, "cost"), 60),
}


def main():
    result = {}
    for key, (make, cases) in TABLES.items():
        result[key] = make(cases)
        print(key, "done", flush=True)
    (ROOT / "docs" / "data" / "anchors.json").write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
