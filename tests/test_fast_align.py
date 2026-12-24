from __future__ import annotations

import random

import pytest

from helpers import hyps
from pyrover import Hypothesis, ZeroOne
from pyrover.align import PREFER, align
from pyrover.costs import Cost
from pyrover.network import Network


class DyadicCost(Cost):
    """Span 1, pure costs in steps of 1/8, some pairs forbidden."""

    def match(self, tokens, slot, net):
        code = ord(tokens[0].value) * 7 + sum(ord(k) for k in slot.weights if k is not None) * 3
        return None if code % 9 == 0 else (code % 8) / 8

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        return (ord(token.value) % 5) / 4

    def delete(self, slot, net):
        return (sum(ord(k) for k in slot.weights if k is not None) % 7) / 8


def random_text(rng):
    return " ".join(rng.choice("abcd") for _ in range(rng.randint(0, 15)))


def test_fast_path_equals_generic_path():
    rng = random.Random(21)
    for case in range(3000):
        net = Network(tuple(hyps([random_text(rng) for _ in range(3)])))
        net.seed(0)
        net.merge(1, align(net.sources[1].tokens, net.slots, ZeroOne(), net))
        cost = ZeroOne() if case % 2 else DyadicCost()
        prefer = rng.sample(PREFER, len(PREFER))
        boundary = rng.choice(["cumulative", "unit"])
        args = (net.sources[2].tokens, net.slots, cost, net, prefer, boundary)
        assert align(*args) == align(*args, _generic=True), case


def test_pair_row_default_is_match_per_slot():
    net = Network(tuple(hyps(["a b", "b a"])))
    net.seed(0)
    token = net.sources[1].tokens[0]
    assert DyadicCost().pair_row(token, net.slots, net) == [
        DyadicCost().match((token,), s, net) for s in net.slots
    ]
    assert ZeroOne().pair_row(token, net.slots, net) == [1.0, 0.0]


def test_zero_one_subclass_with_its_own_match_keeps_it_on_the_fast_path():
    # "x" pairs with nothing: the fast path must not use ZeroOne's own equal-key row.
    class NoX(ZeroOne):
        def match(self, tokens, slot, net):
            return None if tokens[0].value == "x" else super().match(tokens, slot, net)

    net = Network([Hypothesis.of("a x b"), Hypothesis.of("a x b")])
    net.seed(0)
    steps = align(net.sources[1].tokens, net.slots, NoX(), net)
    pairs = [s for s in steps if s.items[1] - s.items[0] == 1 and s.slots[1] - s.slots[0] == 1]
    assert [s.items[0] for s in pairs] == [0, 2]
