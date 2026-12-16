from __future__ import annotations

import pytest

from helpers import SpanCost, build, check_invariant, hyps, lev, random_cases
from pyrover import (
    PREFER,
    Network,
    ProgressiveAligner,
    Span,
    Step,
    ZeroOne,
    align,
)


def seeded(*texts):
    net = Network(tuple(hyps(texts)))
    net.seed(0)
    return net


def steps_for(net, source, cost=None):
    return align(net.sources[source].tokens, net.slots, cost or ZeroOne(), net)


def test_prefer_order():
    assert PREFER == ("pair", "delete", "insert", "merge", "split")


def test_delete_against_slot_that_lacks_a_token():
    net = build(["a b c", "a c"])
    assert net.slots[1].cells == {0: (1,), 1: ()}
    assert list(net.slots[1].weights.items()) == [("b", 1.0), (None, 1.0)]


def test_steps_with_a_null_slot_cost_nothing():
    net = seeded("a b c", "a c", "a c")
    steps = steps_for(net, 1)
    expected = [
        Step((0, 1), (0, 1)),
        Step((1, 1), (1, 2)),
        Step((1, 2), (2, 3)),
    ]
    assert steps == expected
    net.merge(1, steps)
    # deleting against the slot that holds None costs 0, so the path is the same
    assert steps_for(net, 2) == expected
    net.merge(2, steps_for(net, 2))
    assert list(net.slots[1].weights.items()) == [("b", 1.0), (None, 2.0)]
    check_invariant(net)


def test_tie_prefers_pair_over_delete():
    net = seeded("a b", "x")
    assert steps_for(net, 1) == [Step((0, 0), (0, 1)), Step((0, 1), (1, 2))]


def test_prefer_can_be_reordered():
    net = seeded("a b", "x")
    steps = align(net.sources[1].tokens, net.slots, ZeroOne(), net, ("delete", "pair", "insert"))
    assert steps == [Step((0, 1), (0, 1)), Step((1, 1), (1, 2))]


def test_insert_at_the_front():
    net = seeded("a", "z a")
    steps = steps_for(net, 1)
    assert steps == [Step((0, 1), (0, 0)), Step((1, 2), (0, 1))]
    net.merge(1, steps)
    assert len(net.slots) == 2
    assert net.slots[0].cells == {0: (), 1: (0,)}
    assert list(net.slots[0].weights.items()) == [(None, 1.0), ("z", 1.0)]
    assert list(net.slots[1].weights.items()) == [("a", 2.0)]


def test_empty_hypothesis_steps():
    net = seeded("a b", "")
    assert steps_for(net, 1) == [Step((0, 0), (0, 1)), Step((0, 0), (1, 2))]
    net = seeded("", "a b", "")
    assert steps_for(net, 1) == [Step((0, 1), (0, 0)), Step((1, 2), (0, 0))]
    assert steps_for(net, 2) == []


def test_merge_move():
    net = seeded("ab c", "a b c")
    steps = steps_for(net, 1, SpanCost())
    assert steps == [Step((0, 2), (0, 1)), Step((2, 3), (1, 2))]
    net.merge(1, steps)
    assert net.slots[0].cells == {0: (0,), 1: (0, 1)}
    assert list(net.slots[0].weights.items()) == [("ab", 1.0), (Span(("a", "b")), 1.0)]
    assert net.values(0, 1) == ("a", "b")
    check_invariant(net)


def test_split_move():
    net = seeded("a b c", "ab c")
    steps = steps_for(net, 1, SpanCost())
    assert steps == [Step((0, 1), (0, 2)), Step((1, 2), (2, 3))]
    net.merge(1, steps)
    assert len(net.slots) == 2
    assert net.slots[0].cells == {0: (0, 1), 1: (0,)}
    assert net.slots[1].cells == {0: (2,), 1: (1,)}
    assert list(net.slots[0].weights.items()) == [(Span(("a", "b")), 1.0), ("ab", 1.0)]
    check_invariant(net)


def test_span_one_cost_never_merges_or_splits():
    net = build(["ab c", "a b c"])
    assert [s.cells for s in net.slots] == [
        {0: (), 1: (0,)},
        {0: (0,), 1: (1,)},
        {0: (1,), 1: (2,)},
    ]


def test_split_keeps_earlier_cells_in_merge_order():
    net = seeded("a b c", "a b c", "ab c")
    net.merge(1, steps_for(net, 1))
    net.merge(2, steps_for(net, 2, SpanCost()))
    assert net.slots[0].cells == {0: (0, 1), 1: (0, 1), 2: (0,)}
    check_invariant(net)


def test_levenshtein_on_200_random_pairs():
    for case in random_cases(200, seed=2):
        one, two = case[0], case[1]
        net = Network(tuple(hyps([" ".join(one), " ".join(two)])))
        net.seed(0)
        steps = align(net.sources[1].tokens, net.slots, ZeroOne(), net, PREFER)
        cost = 0
        for st in steps:
            if st.slots[1] - st.slots[0] == 1 and st.items[1] - st.items[0] == 1:
                cost += one[st.slots[0]] != two[st.items[0]]
            else:
                cost += 1
        assert cost == lev(one, two)
        assert sum(st.items[1] - st.items[0] for st in steps) == len(two)
        assert sum(st.slots[1] - st.slots[0] for st in steps) == len(one)


def test_order_weight_descending_stable():
    net = build(["x", "y", "z"], weights=[1, 3, 2], order="weight")
    assert net.order == (1, 2, 0)
    net = build(["x", "y", "z"], weights=[2, 2, 2], order="weight")
    assert net.order == (0, 1, 2)
    net = build(["x", "y", "z", "w"], weights=[2, 5, 2, 5], order="weight")
    assert net.order == (1, 3, 0, 2)


def test_order_callable():
    net = build(["x", "y", "z"], order=lambda hs: [2, 0, 1])
    assert net.order == (2, 0, 1)
    assert net.pretty() == "z\nx\ny"


def test_order_callable_must_return_a_permutation():
    with pytest.raises(ValueError):
        build(["x", "y"], order=lambda hs: [0, 0])


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_later_orders_raise_not_implemented(order):
    with pytest.raises(NotImplementedError, match=order):
        ProgressiveAligner(order=order)


def test_unknown_order_raises():
    with pytest.raises(ValueError):
        ProgressiveAligner(order="nope")


def test_build_without_sources():
    net = ProgressiveAligner().build([])
    assert net.slots == [] and net.order == ()


def test_delete_against_a_null_slot_costs_zero():
    # Slot 0 holds {b, None} after "b a" and "a"; deleting it costs 0, so "b" pairs with slot 1 at cost 1.
    assert build(["b a", "a", "b"]).pretty() == "b a\n* a\n* b"


class OnlyMerges(ZeroOne):
    """span 3: merging "b c" costs 0, any 3-token merge costs 1, every pair is forbidden."""

    span = 3

    def match(self, tokens, slot, net):
        if len(tokens) == 2:
            return 0.0 if tuple(t.value for t in tokens) == ("b", "c") else None
        return 1.0 if len(tokens) == 3 else None


def test_merge_takes_the_smaller_n_on_a_tie():
    # D[3][1] = 1 by insert "a" + merge "b c" (k=2), or by the 3-token merge (k=3); k=2 comes first.
    net = Network(tuple(hyps(["abc", "a b c"])))
    net.seed(0)
    steps = align(net.sources[1].tokens, net.slots, OnlyMerges(), net)
    assert steps == [Step((0, 1), (0, 0)), Step((1, 3), (0, 1))]


class OnlySplits(ZeroOne):
    """span 3: a split over the slots "b", "c" costs 0, a split over three slots costs 1, every pair is forbidden."""

    span = 3

    def match(self, tokens, slot, net):
        return None

    def split(self, token, slots, net):
        values = tuple(next(iter(s.weights)) for s in slots)
        if len(slots) == 2:
            return 0.0 if values == ("b", "c") else None
        return 1.0


def test_split_takes_the_smaller_n_on_a_tie():
    # D[1][3] = 1 by delete slot "a" + split over "b c" (k=2), or by the 3-slot split (k=3); k=2 comes first.
    net = Network(tuple(hyps(["a b c", "abc"])))
    net.seed(0)
    steps = align(net.sources[1].tokens, net.slots, OnlySplits(), net)
    assert steps == [Step((0, 0), (0, 1)), Step((0, 1), (1, 3))]


def test_prefer_with_an_unknown_move_raises():
    net = seeded("a b")
    with pytest.raises(ValueError, match="insrt"):
        align(net.sources[0].tokens, net.slots, ZeroOne(), net, prefer=("pair", "insrt"))


def test_prefer_without_a_needed_move_raises():
    net = Network(tuple(hyps(["a b", "a b c"])))
    net.seed(0)
    with pytest.raises(ValueError, match="prefer"):
        align(net.sources[1].tokens, net.slots, ZeroOne(), net, prefer=("pair", "delete"))


def test_boundary_default_is_cumulative():
    assert ProgressiveAligner().boundary == "cumulative"
    texts = ["a", "b c b", "b"]
    assert build(texts).pretty() == build(texts, boundary="cumulative").pretty()
    assert build(texts).pretty() == "* * a\nb c b\n* * b"


def test_boundary_unit_charges_the_row_zero_deletions():
    # "b" against {*,b} {*,c} {a,b}: row 0 costs 1 a slot, so b pairs with slot 1.
    assert build(["a", "b c b", "b"], boundary="unit").pretty() == "* * a\nb c b\nb * *"


def test_boundary_unit_steps_on_the_edges():
    net = seeded("a b")
    steps = align(net.sources[0].tokens[:0], net.slots, ZeroOne(), net, boundary="unit")
    assert steps == [Step((0, 0), (0, 1)), Step((0, 0), (1, 2))]
    steps = align(net.sources[0].tokens, [], ZeroOne(), net, boundary="unit")
    assert steps == [Step((0, 1), (0, 0)), Step((1, 2), (0, 0))]


def test_boundary_unit_keeps_the_invariant():
    for texts in random_cases(100, seed=7):
        check_invariant(build(texts, boundary="unit"))


def test_unknown_boundary_raises():
    with pytest.raises(ValueError, match="boundary"):
        ProgressiveAligner(boundary="x")
    net = seeded("a")
    with pytest.raises(ValueError, match="boundary"):
        align(net.sources[0].tokens, net.slots, ZeroOne(), net, boundary="x")
