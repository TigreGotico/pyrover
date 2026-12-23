from __future__ import annotations

from dataclasses import dataclass

import pytest

from helpers import check_invariant, random_cases
from pyrover import Hypothesis, ProgressiveAligner, Token, ZeroOne
from pyrover.align import align
from pyrover.network import Network, Span


@dataclass(frozen=True)
class Val:
    letter: str


MAPPINGS = {
    "str": lambda c: c,
    "int": lambda c: ord(c) - ord("a"),
    "tuple": lambda c: (c, ord(c)),
    "dataclass": lambda c: Val(c),
}


def shape(net):
    return (
        net.order,
        [s.cells for s in net.slots],
        [list(s.weights.values()) for s in net.slots],
        [[net.key(net.values(j, s)) is None for s in net.order] for j in range(len(net.slots))],
    )


@pytest.mark.parametrize("name", ["int", "tuple", "dataclass"])
def test_value_type_does_not_change_the_network_shape(name):
    make = MAPPINGS[name]
    for case in random_cases(60, seed=3):
        base = ProgressiveAligner().build([Hypothesis.of(c) for c in case])
        other = ProgressiveAligner().build(
            [Hypothesis.of([make(c) for c in src]) for src in case]
        )
        assert shape(other) == shape(base)
        check_invariant(other)


def test_values_are_returned_unchanged():
    net = ProgressiveAligner().build(
        [Hypothesis.of([Val("a"), (1, 2), 7]), Hypothesis.of([Val("a"), (1, 2), 7])]
    )
    assert net.values(0, 0) == (Val("a"),)
    assert net.values(1, 1) == ((1, 2),)
    assert net.values(2, 0) == (7,)


def test_tuple_token_and_span_are_different_keys():
    class JoinTuple(ZeroOne):
        span = 2

        def match(self, tokens, slot, net):
            if len(tokens) == 1:
                return super().match(tokens, slot, net)
            return 0.0 if tuple(t.value for t in tokens) in slot.weights else None

    net = ProgressiveAligner(cost=JoinTuple()).build(
        [Hypothesis.of([("a", "b")]), Hypothesis.of(["a", "b"]), Hypothesis.of([("a", "b")])]
    )
    assert len(net.slots) == 1
    keys = list(net.slots[0].weights.items())
    assert keys == [(("a", "b"), 2.0), (Span(("a", "b")), 1.0)]
    assert keys[0][0] != keys[1][0]


def test_step_key_of_single_token_with_tuple_value_is_the_value():
    net = Network((Hypothesis.of([Token(("a", "b"))]),))
    net.seed(0)
    assert list(net.slots[0].weights) == [("a", "b")]
    assert align(net.sources[0].tokens, net.slots, ZeroOne(), net)[0].items == (0, 1)
