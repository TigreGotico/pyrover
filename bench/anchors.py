"""Anchored cost against the Myers distance on 1,000 long synthetic pairs.

Run: python bench/anchors.py
"""
from __future__ import annotations

import argparse
import random

from pyrover import Hypothesis, ZeroOne
from pyrover.align import align
from pyrover.network import Network
from pyrover.sim import Channel, simulate


def myers(a, b):
    """Levenshtein distance by the bit-parallel algorithm of Myers (1999), as in Hyyro (2003)."""
    m = len(a)
    if not m or not b:
        return max(m, len(b))
    peq = {}
    for i, x in enumerate(a):
        peq[x] = peq.get(x, 0) | (1 << i)
    full, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = full, 0, m
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & full
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = (mh | ~(xv | ph)) & full
        mv = ph & xv
    return score


def step_cost(steps, tokens, slots):
    """Total ZeroOne cost of a step list, and a check that it tiles tokens and slots in order."""
    i = j = 0
    total = 0.0
    for s in steps:
        assert (s.items[0], s.slots[0]) == (i, j)
        n, k = s.items[1] - s.items[0], s.slots[1] - s.slots[0]
        assert (n, k) in {(1, 1), (1, 0), (0, 1)}
        if n and k:
            total += 0.0 if tokens[i].value in slots[j].weights else 1.0
        else:
            total += 1.0
        i, j = s.items[1], s.slots[1]
    assert (i, j) == (len(tokens), len(slots))
    return total


def optimal_rate(vocab, draw, pairs=1000, anchor=3, seen=None):
    rng = random.Random(11)
    optimal, worst = 0, []
    for case in range(pairs):
        reference = draw(rng)
        rate = rng.uniform(0.05, 0.30)
        channel = Channel(rate / 3, rate / 3, rate / 3, "none")
        (first, _), (second, _) = simulate(reference, [Channel(0.0, 0.0, 0.0, "none"), channel], vocab, seed=case)
        net = Network((Hypothesis.of(first), Hypothesis.of(second)))
        net.seed(0)
        tokens = net.sources[1].tokens
        steps = align(tokens, net.slots, ZeroOne(), net, anchor=anchor, exact_cells=1)
        if seen:
            seen(len(tokens))
        want = myers(first, second)
        got = step_cost(steps, tokens, net.slots)
        if got == want:
            optimal += 1
        else:
            worst.append((case, got, want))
    return optimal, worst


def main() -> None:
    vocab = [f"w{i}" for i in range(2000)]
    optimal, worst = optimal_rate(vocab, lambda rng: [rng.choice(vocab) for _ in range(2000)])
    print(f"anchor=3: optimal on {optimal} of 1000 pairs")
    print("(pair, anchored cost, optimal cost):", worst[:10])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
