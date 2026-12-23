from __future__ import annotations

import pytest

from helpers import SpanCost, build, check_invariant, hyps, random_cases
from pyrover import Hypothesis, ProgressiveAligner, Token, ZeroOne
from pyrover.align import align
from pyrover.network import Network, Span, default_key


def test_span_never_equals_plain_tuple():
    assert Span(("a", "b")) != ("a", "b")
    assert ("a", "b") != Span(("a", "b"))
    assert Span(("a", "b")) == Span(("a", "b"))
    assert hash(Span(("a", "b"))) == hash(("pyrover.Span", "a", "b"))
    assert len({("a", "b"): 1, Span(("a", "b")): 2}) == 2


def test_default_key():
    assert default_key(()) is None
    assert default_key(("a",)) == "a"
    assert default_key((("a", "b"),)) == ("a", "b")
    assert default_key(("a", "b")) == Span(("a", "b"))
    assert default_key(("a", "b")) != ("a", "b")


def test_three_sources_given_order():
    net = build(["a b c", "a x c", "a b c d"])
    assert net.order == (0, 1, 2)
    assert len(net.slots) == 4
    assert list(net.slots[0].weights.items()) == [("a", 3.0)]
    assert list(net.slots[1].weights.items()) == [("b", 2.0), ("x", 1.0)]
    assert list(net.slots[2].weights.items()) == [("c", 3.0)]
    assert list(net.slots[3].weights.items()) == [(None, 2.0), ("d", 1.0)]
    assert net.slots[3].cells == {0: (), 1: (), 2: (3,)}
    assert list(net.slots[3].cells) == [0, 1, 2]
    check_invariant(net)


def test_source_weights_are_summed():
    net = build(["a b", "a c", "a c"], weights=[2, 1, 1.5])
    assert list(net.slots[1].weights.items()) == [("b", 2.0), ("c", 2.5)]
    assert net.weight(0) == 2.0
    assert net.weight(2) == 1.5


def test_weights_key_order_is_first_support_in_merge_order():
    net = build(["a b", "a c"], weights=[1, 5], order="weight")
    assert net.order == (1, 0)
    assert list(net.slots[1].weights) == ["c", "b"]


def test_empty_seed_then_merge():
    net = build(["", "a b"])
    assert len(net.slots) == 2
    assert net.slots[0].cells == {0: (), 1: (0,)}
    assert net.slots[1].cells == {0: (), 1: (1,)}
    assert list(net.slots[0].weights.items()) == [(None, 1.0), ("a", 1.0)]
    check_invariant(net)


def test_seed_of_empty_hypothesis_has_no_slot():
    net = Network(hyps([""]))
    net.seed(0)
    assert net.slots == []
    assert net.order == (0,)


def test_empty_into_empty_and_empty_into_slots():
    assert build(["", ""]).slots == []
    net = build(["a b", ""])
    assert [s.cells for s in net.slots] == [{0: (0,), 1: ()}, {0: (1,), 1: ()}]
    assert list(net.slots[0].weights.items()) == [("a", 1.0), (None, 1.0)]


def test_values_tokens_weight():
    h = [Hypothesis.of([Token("a", conf=0.9), Token("b")], weight=2.0), Hypothesis.of("a")]
    net = Network(tuple(h))
    net.seed(0)
    assert net.values(1, 0) == ("b",)
    assert net.tokens(0, 0) == (Token("a", conf=0.9),)
    assert net.tokens(0, 0)[0].conf == 0.9
    assert net.weight(0) == 2.0
    assert net.weight(1) == 1.0
    assert net.sources == tuple(h)
    assert net.approximate is False


def test_custom_key_joins_split_forms():
    def key(values):
        return "".join(values) if values else None

    net = ProgressiveAligner(cost=SpanCost(), key=key).build(hyps(["ab c", "a b c"]))
    assert list(net.slots[0].weights.items()) == [("ab", 2.0)]


def test_tuple_valued_token_and_span_stay_apart():
    class TupleMerge(ZeroOne):
        span = 2

        def match(self, tokens, slot, net):
            if len(tokens) == 1:
                return super().match(tokens, slot, net)
            return 0.0 if tuple(t.value for t in tokens) in slot.weights else None

    one = Hypothesis.of([("a", "b")])
    two = Hypothesis.of(["a", "b"])
    net = ProgressiveAligner(cost=TupleMerge()).build([one, two])
    assert len(net.slots) == 1
    assert net.slots[0].cells == {0: (0,), 1: (0, 1)}
    assert list(net.slots[0].weights.items()) == [
        (("a", "b"), 1.0),
        (Span(("a", "b")), 1.0),
    ]


def test_pretty_one_row_per_source_one_column_per_slot():
    net = build(["a b c", "a x c", "a b c d"])
    assert net.pretty() == "a b c *\na x c *\na b c d"


def test_pretty_merge_order_null_and_padding():
    net = build(["the cat sat", "the sat", "the cat sat down"], weights=[1, 1, 3], order="weight")
    assert net.order == (2, 0, 1)
    assert net.pretty() == "\n".join(
        [
            "the cat sat down",
            "the cat sat *",
            "the *   sat *",
        ]
    )


def test_pretty_joins_multi_token_cells_with_plus():
    net = ProgressiveAligner(cost=SpanCost()).build(hyps(["ab c", "a b c"]))
    assert net.pretty() == "ab  c\na+b c"


def test_invariant_after_every_seed_and_merge_on_300_random_cases():
    for case in random_cases(300, seed=1):
        h = [Hypothesis.of(c) for c in case]
        net = Network(tuple(h))
        net.seed(0)
        check_invariant(net)
        for s in range(1, len(h)):
            net.merge(s, align(h[s].tokens, net.slots, ZeroOne(), net))
            check_invariant(net)


def test_key_must_map_the_empty_cell_to_none():
    with pytest.raises(ValueError, match="key"):
        Network((), key=lambda values: "".join(values))
