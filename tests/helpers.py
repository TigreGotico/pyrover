from __future__ import annotations

import random

from pyrover import Hypothesis, ProgressiveAligner, Span, ZeroOne


def hyps(texts, weights=None):
    weights = weights or [None] * len(texts)
    return [Hypothesis.of(t, weight=w) for t, w in zip(texts, weights)]


def build(texts, weights=None, **kwargs):
    return ProgressiveAligner(**kwargs).build(hyps(texts, weights))


def random_case(rng):
    """2 to 5 sources of 0 to 12 tokens from a 4-letter alphabet."""
    return [
        [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        for _ in range(rng.randint(2, 5))
    ]


def random_cases(count, seed=0):
    rng = random.Random(seed)
    return [random_case(rng) for _ in range(count)]


def expected_key(values):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return Span(values)


def check_invariant(net):
    """Contract 2.6, plus the weights recomputed from the cells."""
    merged = list(net.order)
    for slot in net.slots:
        assert list(slot.cells) == merged
    for s in merged:
        read = [i for slot in net.slots for i in slot.cells[s]]
        assert read == list(range(len(net.sources[s].tokens)))
    for j, slot in enumerate(net.slots):
        want = {}
        for s in merged:
            key = expected_key(tuple(t.value for t in net.tokens(j, s)))
            want[key] = want.get(key, 0.0) + net.sources[s].weight
        assert list(slot.weights.items()) == list(want.items())


class SpanCost(ZeroOne):
    """Merge of 2 tokens and split into 2 slots, both at cost 0.5."""

    span = 2

    def match(self, tokens, slot, net):
        if len(tokens) == 1:
            return super().match(tokens, slot, net)
        joined = "".join(str(t.value) for t in tokens)
        return 0.5 if joined in slot.weights else None

    def split(self, token, slots, net):
        keys = [list(s.weights) for s in slots]
        if any(len(k) != 1 for k in keys):
            return None
        joined = "".join(str(k[0]) for k in keys)
        return 0.5 if token.value == joined else None


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
