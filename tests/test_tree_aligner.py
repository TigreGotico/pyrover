"""TreeAligner: the refinement of Edgar (2004, Stage 3, steps 3.1 to 3.4). Expected values come from hand arithmetic or
from code written in this file."""
from __future__ import annotations

import random
from collections import Counter
from functools import lru_cache

import pytest

from pyrover import (
    Hypothesis, IterativeAligner, PositionalAligner, POAligner, ProgressiveAligner, ROVER, StarAligner, Token, TreeAligner, describe,
)
from pyrover.align import _align_columns, _tree_groups
from pyrover.metrics import sum_of_pairs


def texts(*sources):
    return [Hypothesis.of(s) for s in sources]


def random_items(n, seed=0, words="abc", longest=6, most=5):
    rng = random.Random(seed)
    for _ in range(n):
        yield texts(*(" ".join(rng.choices(words, k=rng.randint(0, longest))) for _ in range(rng.randint(2, most))))



def test_the_start_network_has_the_tie_rule_of_the_base():
    # "b" joins the slots (-, b) and (a, a) at cost 1 in both places: beside "b", or in place of "a".
    # The sum of pairs is 4 in both networks, so no realignment has a lower one, and the start stays.
    sources = texts("a", "b a", "b")
    assert TreeAligner().build(sources).pretty() == "* a\nb a\n* b"
    assert TreeAligner(ProgressiveAligner(prefer="most_equal")).build(sources).pretty() == "* a\nb a\nb *"


# The start network, with the sum of pairs 3 + 4:    After the move of the group (0, 1, 2), 3 + 3:
#   * a                                                a *
#   * a                                                a *
#   * c                                                c *
#   a c                                                a c
# One source that moves alone gives 5 + 5 or 4 + 5. So no realignment of one source improves the start.
HAND = ("a", "a", "c", "a c")


def test_a_group_moves_where_no_source_moves_alone():
    start = ProgressiveAligner().build(texts(*HAND))
    assert (start.pretty(), sum_of_pairs(start)) == ("* a\n* a\n* c\na c", 7)
    alone = IterativeAligner(rounds=9, until="stable", keep="better").build(texts(*HAND))
    assert sum_of_pairs(alone) == 7
    net = TreeAligner().build(texts(*HAND))
    assert (net.pretty(), sum_of_pairs(net)) == ("a *\na *\nc *\na c", 6)


def columns(*rows):
    """Columns from the rows of `pretty()`, one row for each source."""
    split = [row.split() for row in rows]
    return [{s: ((), None) if v == "*" else ((j,), v) for s, v in enumerate(column)} for j, column in enumerate(zip(*split))]


def test_the_edges_go_from_the_leaves_to_the_root():
    # The shares of slots that differ: 0-1 1/4, 2-3 2/4, 0-2 and 1-2 4/4, 0-3 and 1-3 3/4 and 4/4.
    # UPGMA joins 0 and 1, then 2 and 3, then the two pairs. The second edge at the root cuts the same groups as the first.
    rows = columns("a b c d", "a b c e", "f g h i", "f g c j")
    assert _tree_groups(rows, (0, 1, 2, 3)) == [(0,), (1,), (2,), (3,), (0, 1)]
    # A slot where both are silent does not count: 0-1 1/1, 0-2 2/3, 1-2 2/2. The merge order breaks no tie here.
    rows = columns("a * *", "b * *", "a c d")
    assert _tree_groups(rows, (0, 1, 2)) == [(0,), (1,), (2,)]
    assert _tree_groups(columns("a", "b"), (1, 0)) == [(1,)]


def test_a_slot_where_both_are_silent_does_not_count():
    # 0-1 2/2, 0-2 2/2, 0-3 1/1, 1-2 1/2, 1-3 1/2, 2-3 1/2. The first of the smallest shares is 1-2.
    # With the silent slot, 0-3 has 1/2 and comes first.
    rows = columns("* b", "b a", "a a", "* a")
    assert _tree_groups(rows, (0, 1, 2, 3)) == [(0,), (1,), (2,), (3,), (1, 2)]


def test_upgma_takes_the_mean_over_the_sources_of_a_group():
    # 10 slots. 0-1 1. The distance of 2 to 0 and 1 is 3 and 4: mean 3.5. That of 3 to 0 and 1 is 4 and 5, and to 2 is 4.
    # After (0, 1), the pair (0, 1)-2 with 3.5 comes before 2-3 with 4.
    rows = columns(
        "a a a a a a a a a a",
        "b a a a a a a a a a",
        "a c c c a a a a a a",
        "a d d d d a a a a a",
    )
    groups = _tree_groups(rows, (0, 1, 2, 3))
    assert groups == [(0,), (1,), (2,), (3,), (0, 1)]  # 3 is the other edge at the root


def test_the_mean_counts_each_source_of_a_group():
    # Of 4 slots: 0-1 3, 0-2 3, 0-3 3, 0-4 4, 0-5 2, 1-2 3, 1-3 3, 1-4 3, 1-5 3, 2-3 3, 2-4 1, 2-5 1, 3-4 2, 3-5 3, 4-5 2.
    # First 2-4 with 1, then 5-(2, 4) with (1 + 2) / 2 = 1.5. Then the source 3 has (3 + 3 + 2) / 3 = 8/3 to that group,
    # and 0 has (2 + 3 + 4) / 3 = 3. A mean of the two parts gives 0 and 3 the same: (2 + 3.5) / 2 and (3 + 2.5) / 2.
    rows = columns("c c c b", "c a b a", "a b b b", "a a c c", "a b b c", "a c b b")
    assert _tree_groups(rows, (0, 1, 2, 3, 4, 5))[6:] == [(2, 4), (5, 2, 4), (3, 5, 2, 4)]


def fewest(xs, ys, a, b):
    """The lowest number of pairs of sources that differ, from the recursion over all alignments."""
    def differ(x, y):
        return sum(n * k for u, n in x.items() for v, k in y.items() if u != v)

    @lru_cache(None)
    def best(i, j):
        options = [0] if i == j == 0 else []
        if i and j:
            options.append(best(i - 1, j - 1) + differ(xs[i - 1], ys[j - 1]))
        if i:
            options.append(best(i - 1, j) + differ(xs[i - 1], {None: b}))
        if j:
            options.append(best(i, j - 1) + differ({None: a}, ys[j - 1]))
        return min(options)

    return best(len(xs), len(ys)), differ


def test_the_alignment_of_two_groups_is_the_best_one():
    rng = random.Random(3)
    for _ in range(400):
        a, b = rng.randint(1, 3), rng.randint(1, 3)

        def side(sources):
            rows = [[rng.choice(["x", "y", "z", None]) for _ in range(sources)] for _ in range(rng.randint(0, 6))]
            return [Counter(row) for row in rows if any(row)]

        xs, ys = side(a), side(b)
        best, differ = fewest(xs, ys, a, b)
        assert _align_columns(xs, ys, a, b, best) is None
        for limit in (best + 1, best + 5, 10**6):
            steps = _align_columns(xs, ys, a, b, limit)
            assert [i for i, _ in steps if i is not None] == list(range(len(xs)))
            assert [j for _, j in steps if j is not None] == list(range(len(ys)))
            cost = sum(
                differ({None: a} if i is None else xs[i], {None: b} if j is None else ys[j]) for i, j in steps
            )
            assert cost == best


@pytest.mark.parametrize("base", [ProgressiveAligner(), ProgressiveAligner(order="centroid"), StarAligner(), POAligner()],
                         ids=["given", "centroid", "star", "poa"])
def test_every_source_stays_whole_and_the_sum_of_pairs_never_rises(base):
    lower = 0
    for hyps in random_items(150):
        start, net = base.build(hyps), TreeAligner(base).build(hyps)
        assert net.order == start.order
        for s, h in enumerate(hyps):
            assert [i for slot in net.slots for i in slot.cells[s]] == list(range(len(h.tokens)))
        assert all(any(slot.cells.values()) for slot in net.slots)
        assert sum_of_pairs(net) <= sum_of_pairs(start)
        lower += sum_of_pairs(net) < sum_of_pairs(start)
    assert lower > 10


def test_no_edge_improves_a_network_that_converged():
    many = 0
    for hyps in random_items(100, seed=2):
        aligner = TreeAligner()
        net = aligner.build(hyps)
        limited = TreeAligner(rounds=aligner.cycles_run + 1).build(hyps)
        assert limited.pretty() == net.pretty()
        assert sum_of_pairs(TreeAligner(rounds=1).build(hyps)) >= sum_of_pairs(net)
        many += aligner.cycles_run > 2
    assert many


def test_the_rounds():
    zero, one, free = TreeAligner(rounds=0), TreeAligner(rounds=1), TreeAligner()
    assert zero.build(texts(*HAND)).pretty() == ProgressiveAligner().build(texts(*HAND)).pretty()
    assert sum_of_pairs(one.build(texts(*HAND))) == 6
    free.build(texts(*HAND))
    assert (zero.cycles_run, one.cycles_run, free.cycles_run) == (0, 1, 2)  # the last cycle changes nothing
    free.build(texts("a"))
    assert free.cycles_run == 0


def test_the_weights_of_the_slots_and_the_flag_of_the_start():
    hyps = [Hypothesis.of(s, weight=w) for s, w in zip(HAND, (1, 2, 4, 8))]
    net = TreeAligner().build(hyps)
    assert [slot.weights for slot in net.slots] == [{"a": 11, "c": 4}, {None: 7, "c": 8}]
    assert not net.approximate
    long = texts("a b c d e f g h i j k l", "a b c d x f g h i j k l", "a b c d e f g h i j l")
    base = ProgressiveAligner(anchor=3, exact_cells=100)
    assert base.build(long).approximate and TreeAligner(base).build(long).approximate


def test_a_vote_on_the_refined_network():
    engine = ROVER(aligner=TreeAligner(StarAligner(), rounds=3))
    assert engine(["the cat sat", "the cat sat", "a cat"]) == "the cat sat"
    settings = describe(engine)["settings"]["aligner"]
    assert settings["class"] == "pyrover.align.TreeAligner" and settings["settings"]["rounds"] == 3
    assert engine([[Token("a", 0, 1)], [Token("a", 0, 1), Token("b", 1, 2)]]) == "a b"


def test_small_inputs():
    assert TreeAligner().build([]).slots == []
    assert TreeAligner().build(texts("a b")).pretty() == "a b"
    assert TreeAligner().build(texts("", "")).slots == []
    assert TreeAligner().build(texts("", "a b", "")).pretty() == "* *\na b\n* *"


@pytest.mark.parametrize("rounds", [-1, 1.0, True, "stable"])
def test_wrong_rounds(rounds):
    with pytest.raises(ValueError, match="rounds must be None or an integer of 0 or more"):
        TreeAligner(rounds=rounds)


@pytest.mark.parametrize("base", ["x", ProgressiveAligner])
def test_a_base_that_is_no_aligner(base):
    with pytest.raises(TypeError, match="base takes an object with a build method"):
        TreeAligner(base)


def test_a_positional_base():
    with pytest.raises(ValueError, match="PositionalAligner"):
        TreeAligner(PositionalAligner())
