from __future__ import annotations

import random

import pytest

from helpers import SpanCost, build, check_invariant, hyps, lev, random_cases
from pyrover import ROVER, CrowdKitROVER, IterativeROVER, ProgressiveAligner, SplitMergeROVER, ZeroOne
from pyrover.align import PREFER, Step, align
from pyrover.network import Network, Span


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


@pytest.mark.parametrize("rule", ["fewest", "pair"])  # "pair" is a move, but a string is not a tuple of moves
def test_prefer_with_an_unknown_rule_raises(rule):
    net = seeded("a b")
    with pytest.raises(ValueError, match=f"unknown rule '{rule}'.*'most_equal'"):
        align(net.sources[0].tokens, net.slots, ZeroOne(), net, prefer=rule)


@pytest.mark.parametrize("prefer, name", [("fewest", "fewest"), (("pair", "insrt"), "insrt")])
@pytest.mark.parametrize("make", [ProgressiveAligner, CrowdKitROVER, SplitMergeROVER])
def test_the_constructor_refuses_an_unknown_prefer(make, prefer, name):
    with pytest.raises(ValueError, match=f"'{name}' in prefer"):
        make(prefer=prefer)


def test_most_equal_takes_the_gaps_that_pair_an_equal_word():
    # "b c" against "c d": two pairs cost 2 with no equal word; a deletion, "c" with "c" and an insertion cost 2 too.
    net = seeded("a b c", "a c d")
    tokens = net.sources[1].tokens
    assert steps_for(net, 1) == [Step((0, 1), (0, 1)), Step((1, 2), (1, 2)), Step((2, 3), (2, 3))]
    assert align(tokens, net.slots, ZeroOne(), net, "most_equal") == [
        Step((0, 1), (0, 1)), Step((1, 1), (1, 2)), Step((1, 2), (2, 3)), Step((2, 3), (3, 3)),
    ]


def every_alignment(n, m):
    """All move sequences from (0, 0) to (n, m), as tuples of steps."""
    if not n and not m:
        yield ()
        return
    for di, dj in ((1, 1), (0, 1), (1, 0)):
        if di <= n and dj <= m:
            for path in every_alignment(n - di, m - dj):
                yield (*path, (di, dj))


def most_equal_by_hand(words, slots, boundary):
    """The alignment by enumeration: lowest cost, most equal pairs, then pair, deletion, insertion from the end."""
    ranked = []
    for path in every_alignment(len(words), len(slots)):
        cost = equal = i = j = 0
        for di, dj in path:
            i, j = i + di, j + dj
            edge = boundary == "unit" and (not i or not j)
            if di and dj:
                equal += words[i - 1] in slots[j - 1]
                cost += words[i - 1] not in slots[j - 1]
            else:
                cost += edge or bool(di) or None not in slots[j - 1]
        ranked.append((cost, -equal, [((1, 1), (0, 1), (1, 0)).index(move) for move in reversed(path)]))
    return min(ranked)


@pytest.mark.parametrize("boundary", ["cumulative", "unit"])
def test_most_equal_against_every_alignment(boundary):
    rng = random.Random(0)
    changed = 0
    for _ in range(300):
        texts = [" ".join(rng.choice("abcd") for _ in range(rng.randint(0, 4))) for _ in range(3)]
        net = build(texts[:2], boundary=boundary)
        words = texts[2].split()
        tokens = hyps(texts)[2].tokens
        steps = align(tokens, net.slots, ZeroOne(), net, "most_equal", boundary)
        moves = [(s.items[1] - s.items[0], s.slots[1] - s.slots[0]) for s in steps]
        _, _, want = most_equal_by_hand(words, [set(s.weights) for s in net.slots], boundary)
        assert [((1, 1), (0, 1), (1, 0)).index(move) for move in reversed(moves)] == want, (texts, boundary)
        changed += steps != align(tokens, net.slots, ZeroOne(), net, PREFER, boundary)
    assert changed > 10


@pytest.mark.parametrize("make", [
    lambda: ROVER(aligner=ProgressiveAligner(prefer="most_equal")),
    lambda: IterativeROVER(base=ProgressiveAligner(prefer="most_equal")),
    lambda: CrowdKitROVER(prefer="most_equal"),
    lambda: SplitMergeROVER(prefer="most_equal"),
    lambda: SplitMergeROVER(prefer="most_equal", align21=True),
])
def test_the_classes_that_take_the_rule(make):
    # a: 3 votes. b: 1 against 2 nulls. c: 3 votes. d: 1 against 2 nulls.
    assert make()(["a b c", "a c d", "a c"]) == "a c"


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
