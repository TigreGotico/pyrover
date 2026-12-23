from __future__ import annotations

import functools
import itertools
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import pyrover
from helpers import bench, close
from pyrover.bootstrap import paired_bootstrap
from pyrover.io import read_rttm, write_rttm
from pyrover.intervals import (
    DOVER,
    Interval,
    IntervalErrors,
    IntervalVote,
    Labelling,
    MultiAnchorDOVER,
    _resolve,
    interval_error,
    max_assignment,
    regions,
)

ROOT = Path(__file__).resolve().parent.parent


def L(*rows, **kw):
    return Labelling.of(list(rows), **kw)


def spans(result):
    return [(i.start, i.end, i.label) for i in result.intervals]


# --- data classes -----------------------------------------------------------------------------------------------


def test_interval_needs_start_before_end_and_finite_numbers():
    assert Interval(0, 1, "a") == Interval(0, 1, "a")
    for bad in [(1, 1), (2, 1), (float("nan"), 1), (0, float("inf")), ("0", 1), (True, 2)]:
        with pytest.raises(ValueError):
            Interval(bad[0], bad[1], "a")


def test_labelling_of_accepts_tuples_intervals_and_labellings():
    a = Labelling.of([(0, 1, "x"), Interval(1, 2, "y")], source="s", weight=2.0)
    assert a.intervals == (Interval(0, 1, "x"), Interval(1, 2, "y"))
    assert (a.source, a.weight) == ("s", 2.0)
    assert Labelling.of(a) is a
    assert Labelling.of(a, weight=3.0).weight == 3.0
    assert Labelling.of(a, weight=3.0).intervals == a.intervals


def test_labelling_sorts_by_start_and_allows_touching():
    a = Labelling.of([(5, 6, "b"), (0, 5, "a")])
    assert [i.start for i in a.intervals] == [0, 5]


def test_labelling_rejects_overlap_inside_one_source():
    with pytest.raises(ValueError, match="overlap"):
        Labelling.of([(0, 5, "a"), (4, 8, "b")])


@pytest.mark.parametrize("weights", [[0, 1], [-1, 1], [float("nan"), 1], [1]])
def test_bad_weights_raise(weights):
    with pytest.raises(ValueError):
        IntervalVote(weights=weights).combine([L((0, 1, "a")), L((0, 1, "a"))])


def test_bad_options_raise():
    with pytest.raises(ValueError):
        IntervalVote(speech="half")
    with pytest.raises(ValueError):
        IntervalVote(tie="random")
    with pytest.raises(ValueError):
        DOVER(order="best")
    with pytest.raises(ValueError):
        DOVER(speech="half")


def test_dover_rejects_labels_that_have_one_string():
    with pytest.raises(ValueError):
        DOVER().combine([L((0, 1, 1), (1, 2, "1")), L((0, 2, "a"))])


# --- regions ----------------------------------------------------------------------------------------------------


def test_regions_hand_case_with_gaps_and_shared_boundaries():
    a = L((0, 4, "a"), (6, 10, "b"))
    b = L((2, 6, "x"), (10, 12, "y"))
    assert regions([a, b]) == [(0, 2), (2, 4), (4, 6), (6, 10), (10, 12)]
    c = L((14, 15, "z"))
    assert regions([a, b, c]) == [(0, 2), (2, 4), (4, 6), (6, 10), (10, 12), (12, 14), (14, 15)]


def test_regions_of_nothing_and_of_one_source():
    assert regions([]) == []
    assert regions([L()]) == []
    assert regions([L((3, 5, "a"), (5, 9, "b"))]) == [(3, 5), (5, 9)]


# --- Hungarian method -------------------------------------------------------------------------------------------


def brute_force_best(matrix):
    r, c = len(matrix), len(matrix[0])
    if r <= c:
        return max(sum(matrix[i][p[i]] for i in range(r)) for p in itertools.permutations(range(c), r))
    return max(sum(matrix[p[j]][j] for j in range(c)) for p in itertools.permutations(range(r), c))


def test_max_assignment_equals_brute_force_on_300_random_matrices():
    rng = random.Random(2024)
    shapes = set()
    for _ in range(300):
        r, c = rng.randint(1, 6), rng.randint(1, 7)
        shapes.add((r, c))
        zero_share = rng.choice([0.0, 0.3, 0.7])
        matrix = [[0 if rng.random() < zero_share else rng.randint(1, 9) for _ in range(c)] for _ in range(r)]
        pairs = max_assignment(matrix)
        assert len({i for i, _ in pairs}) == len(pairs) and len({j for _, j in pairs}) == len(pairs)
        assert all(matrix[i][j] > 0 for i, j in pairs)
        assert sum(matrix[i][j] for i, j in pairs) == brute_force_best(matrix)
    assert any(r > c for r, c in shapes) and any(r < c for r, c in shapes) and any(r == c for r, c in shapes)


def test_max_assignment_hand_cases():
    assert max_assignment([[5, 1], [4, 3]]) == [(0, 0), (1, 1)]
    assert max_assignment([[4, 5], [5, 0]]) == [(0, 1), (1, 0)]  # 10; the diagonal gives 4
    assert max_assignment([[1, 2, 3]]) == [(0, 2)]
    assert max_assignment([[1], [2], [3]]) == [(2, 0)]


def test_max_assignment_zero_rows_zero_columns_and_zero_weights():
    assert max_assignment([]) == []
    assert max_assignment([[], []]) == []
    assert max_assignment([[0, 0], [0, 0]]) == []
    assert max_assignment([[0, 3], [0, 0]]) == [(0, 1)]


# --- interval_error ---------------------------------------------------------------------------------------------


def test_error_missed_speech():
    e = interval_error(L((0, 10, "a"), (10, 20, "b")), L((0, 10, "x")))
    assert e == IntervalErrors(missed=10, false_alarm=0, confusion=0, reference_time=20, rate=0.5)


def test_error_false_alarm():
    e = interval_error(L((0, 10, "a"), (10, 20, "b")), L((0, 10, "x"), (10, 20, "y"), (20, 25, "z")))
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 5, 0, 20)
    assert e.rate == 0.25


def test_error_confusion_and_label_permutation():
    ref = L((0, 10, "a"), (10, 20, "b"), (20, 30, "a"))
    hyp = L((0, 10, "x"), (10, 20, "y"), (20, 30, "y"))
    e = interval_error(ref, hyp)
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 0, 10, 30)
    assert e.rate == pytest.approx(10 / 30)
    renamed = L((0, 10, "y"), (10, 20, "x"), (20, 30, "x"))
    assert interval_error(ref, renamed) == e
    wholly_new = L((0, 10, 7), (10, 20, 8), (20, 30, 8))
    assert interval_error(ref, wholly_new) == e


def test_error_mixed_and_without_reference():
    ref = L((0, 10, "a"), (12, 20, "b"))
    hyp = L((2, 14, "q"))  # 8 of the 10 s of a, 2 s of b; q maps to a: 8 matched
    e = interval_error(ref, hyp)
    # reference 18; both labelled: [2,10) = 8 and [12,14) = 2 -> 10; missed 8; false alarm 12 - 10 = 2; confusion 2
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (8, 2, 2, 18)
    assert e.rate == pytest.approx(12 / 18)
    none = interval_error(L(), L((0, 1, "a")))
    assert (none.false_alarm, none.reference_time, none.rate) == (1, 0, None)


def test_error_of_equal_labellings_is_zero():
    x = L((0, 3, "a"), (3, 9, "b"))
    assert interval_error(x, x).rate == 0


def test_collar_forgives_boundary_errors():
    ref = L((0, 10, "a"))
    # zones [-1, 1] and [9, 11]: reference scored 8 s; the false alarm in [11, 12] is scored, the one in [10, 11] is not
    e = interval_error(ref, L((0, 12, "x")), collar=1)
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 1, 0, 8)
    assert e.rate == 0.125
    assert interval_error(ref, L((0, 12, "x"))).rate == 0.2
    e = interval_error(ref, L((1, 9, "x")), collar=1)  # the missed 2 s are inside the zones
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 0, 0, 8)
    assert interval_error(ref, L((1, 9, "x"))).missed == 2


def test_collar_with_confusion_and_touching_reference_intervals():
    ref = L((0, 10, "a"), (10, 20, "b"))
    hyp = L((0, 15, "x"), (15, 20, "y"))
    # zones [-1, 1], [9, 11], [19, 21]; scored reference [1, 9] and [11, 19] = 16; b against x in [11, 15] = 4
    e = interval_error(ref, hyp, collar=1)
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 0, 4, 16)
    assert e.rate == 0.25
    assert interval_error(ref, hyp).confusion == 5


def test_collar_map_is_computed_on_all_time():
    ref = L((0, 10, "a"))
    hyp = L((0, 4, "x"), (4, 7.5, "y"))  # all time: x 4 > y 3.5; scored time [3, 7]: x 1 < y 3
    e = interval_error(ref, hyp, collar=3)
    assert (e.confusion, e.reference_time) == (3, 4)  # a is mapped to x, not to y
    assert e.rate == 0.75


def test_collar_must_not_be_negative():
    with pytest.raises(ValueError):
        interval_error(L((0, 1, "a")), L((0, 1, "a")), collar=-1)


# --- IntervalVote -----------------------------------------------------------------------------------------------


def test_vote_tie_goes_to_the_first_source_and_is_flagged():
    a, b = L((0, 10, "a")), L((0, 10, "b"))
    r = IntervalVote().combine([a, b])
    assert spans(r) == [(0, 10, "a")]
    assert r.regions[0].tie is True and r.regions[0].winner == "a"
    assert spans(IntervalVote().combine([b, a])) == [(0, 10, "b")]
    assert r.mapping == ()


def test_vote_tie_goes_to_the_first_supporter_not_to_label_order():
    srcs = [L((0, 10, "z")), L((0, 10, "a")), L((0, 10, "a")), L((0, 10, "z"))]
    r = IntervalVote().combine(srcs)  # z and a have 2 votes each; z is supported first
    assert r.regions[0].winner == "z" and r.regions[0].tie


def test_vote_weights_break_a_tie_and_change_a_majority():
    a, b, c = L((0, 10, "a")), L((0, 10, "b")), L((0, 10, "b"))
    assert spans(IntervalVote().combine([a, b, c])) == [(0, 10, "b")]
    r = IntervalVote(weights=[3, 1, 1]).combine([a, b, c])
    assert spans(r) == [(0, 10, "a")] and r.regions[0].tally == (("a", 3.0), ("b", 2.0))
    assert spans(IntervalVote(weights=[1, 2]).combine([a, b])) == [(0, 10, "b")]
    assert not IntervalVote(weights=[1, 2]).combine([a, b]).regions[0].tie
    # the weight of a labelling multiplies the weight given to the vote
    heavy = L((0, 10, "a"), weight=4.0)
    assert spans(IntervalVote(weights=[1, 1, 1]).combine([heavy, b, c])) == [(0, 10, "a")]
    assert spans(IntervalVote(weights=[0.5, 1, 1]).combine([heavy, b, c])) == [(0, 10, "a")]
    assert spans(IntervalVote(weights=[0.25, 1, 1]).combine([heavy, b, c])) == [(0, 10, "b")]


def test_speech_rules_differ_when_the_labels_split():
    srcs = [L((0, 10, "a")), L((0, 10, "b")), L((0, 10, "c"))]
    total = IntervalVote(speech="total").combine(srcs)
    winner = IntervalVote(speech="winner").combine(srcs)
    assert spans(total) == [(0, 10, "a")] and total.regions[0].speech_weight == 3.0
    assert spans(winner) == []
    # two of four sources have a label, with different labels: total weight 2 = half of 4
    four = [L((0, 10, "a")), L((0, 10, "b")), L(), L()]
    assert spans(IntervalVote().combine(four)) == [(0, 10, "a")]
    assert spans(IntervalVote(speech="winner").combine(four)) == []
    # one of four: no rule keeps it
    assert spans(IntervalVote().combine([L((0, 10, "a")), L(), L(), L()])) == []
    # a winner with half of the weight passes both rules
    assert spans(IntervalVote(speech="winner").combine([L((0, 10, "a")), L()])) == [(0, 10, "a")]


def test_vote_merges_adjacent_regions_with_one_label_and_keeps_gaps():
    a = L((0, 5, "a"), (5, 10, "a"))
    b = L((0, 10, "a"))
    r = IntervalVote().combine([a, b])
    assert len(r.regions) == 2 and spans(r) == [(0, 10, "a")]
    gap = IntervalVote().combine([L((0, 4, "a"), (6, 10, "a"))])
    assert spans(gap) == [(0, 4, "a"), (6, 10, "a")]
    assert len(gap.regions) == 3 and gap.regions[1].label is None and gap.regions[1].tally == ()
    diff = IntervalVote().combine([L((0, 4, "a"), (4, 8, "b"))])
    assert spans(diff) == [(0, 4, "a"), (4, 8, "b")]


def test_vote_region_record():
    r = IntervalVote().combine([L((0, 6, "a")), L((3, 9, "b"))])
    assert [(g.start, g.end) for g in r.regions] == [(0, 3), (3, 6), (6, 9)]
    assert r.regions[1].tally == (("a", 1.0), ("b", 1.0)) and r.regions[1].tie
    assert r.regions[0].tally == (("a", 1.0),) and not r.regions[0].tie
    # a region with one label and two sources: speech weight 1 of 2 passes the half rule
    assert spans(r) == [(0, 6, "a"), (6, 9, "b")]


# --- DOVER: Figure 2 of Stolcke and Yoshioka ---------------------------------------------------------------------

# The figure has no time axis. The times are the widths read from the figure, scaled to 100 units and rounded.
FIG_A = [(0, 38, "A1"), (38, 76, "A2"), (76, 100, "A1")]
FIG_B = [(0, 50, "B1"), (50, 88, "B2"), (88, 100, "B3")]
FIG_C = [(0, 41, "C1"), (41, 59, "C2"), (59, 84, "C3"), (84, 100, "C1")]


def test_figure_2_mapping_and_consensus():
    r = DOVER(order="given", rank_weights=False).combine([L(*FIG_A), L(*FIG_B), L(*FIG_C)])
    assert r.mapping == (
        {"A1": "0:A1", "A2": "0:A2"},
        {"B1": "0:A1", "B2": "0:A2", "B3": "1:B3"},  # step 2: B3 has no partner and keeps its label
        {"C1": "0:A1", "C2": "2:C2", "C3": "0:A2"},  # step 3: C2 loses its pair to C3 and keeps its label
    )
    # the region [41, 50) has A2, A1 and C2, one vote each: the label of the first source wins
    tied = [g for g in r.regions if g.tie]
    assert [(g.start, g.end) for g in tied] == [(41, 50)]
    assert tied[0].tally == (("0:A2", 1.0), ("0:A1", 1.0), ("2:C2", 1.0)) and tied[0].winner == "0:A2"
    assert spans(r) == [(0, 41, "0:A1"), (41, 84, "0:A2"), (84, 100, "0:A1")]
    assert [g.label for g in r.regions] == ["0:A1", "0:A1", "0:A2", "0:A2", "0:A2", "0:A2", "0:A1", "0:A1"]


def test_figure_2_each_region_tally():
    r = DOVER(order="given", rank_weights=False).combine([L(*FIG_A), L(*FIG_B), L(*FIG_C)])
    by = {(g.start, g.end): dict(g.tally) for g in r.regions}
    assert by[(0, 38)] == {"0:A1": 3.0}
    assert by[(38, 41)] == {"0:A2": 1.0, "0:A1": 2.0}
    assert by[(50, 59)] == {"0:A2": 2.0, "2:C2": 1.0}
    assert by[(76, 84)] == {"0:A1": 1.0, "0:A2": 2.0}
    assert by[(88, 100)] == {"0:A1": 2.0, "1:B3": 1.0}


def test_figure_2_winner_rule_drops_the_region_with_one_vote_each():
    r = DOVER(order="given", rank_weights=False, speech="winner").combine([L(*FIG_A), L(*FIG_B), L(*FIG_C)])
    assert spans(r) == [(0, 41, "0:A1"), (50, 84, "0:A2"), (84, 100, "0:A1")]


# --- DOVER: the conflict rule ------------------------------------------------------------------------------------


def figure_1_literal(pairs):
    """Figure 1, as written: remove (l -> r, d) when a pair (l' -> r, d') has l' != l and d' >= d."""
    return [
        (l, r, d)
        for (l, r, d, _k) in pairs
        if not any(l2 != l and r2 == r and d2 >= d for (l2, r2, d2, _k2) in pairs)
    ]


def test_conflict_one_label_with_two_partners_prose_keeps_the_longest():
    pairs = [("l", "r1", 10, 0), ("l", "r2", 8, 1)]
    assert figure_1_literal(pairs) == [("l", "r1", 10), ("l", "r2", 8)]  # both stay: the map is not a function
    assert _resolve(pairs) == {"l": "r1"}


def test_conflict_equal_durations_prose_keeps_the_earlier_source():
    pairs = [("l1", "r", 4, 0), ("l2", "r", 4, 1)]
    assert figure_1_literal(pairs) == []  # the literal rule removes both
    assert _resolve(pairs) == {"l1": "r"}
    assert _resolve(list(reversed(pairs))) == {"l1": "r"}  # not a matter of list order


def test_conflict_other_pairs_survive():
    pairs = [("c1", "a1", 54, 0), ("c2", "a2", 18, 0), ("c1", "a1", 41, 1), ("c3", "a2", 25, 1)]
    assert _resolve(pairs) == {"c1": "a1", "c3": "a2"}
    assert {(l, r) for l, r, _ in figure_1_literal(pairs)} == {("c1", "a1"), ("c3", "a2")}


def test_conflict_end_to_end_a_label_with_two_partners():
    s0 = L((0, 10, "X"))
    s1 = L((20, 30, "P"))  # no overlap with X: keeps its own label
    s2 = L((0, 10, "L"), (20, 28, "L"))  # L overlaps X for 10 and P for 8
    r = DOVER(order="given", rank_weights=False).combine([s0, s1, s2])
    assert r.mapping[1] == {"P": "1:P"}
    assert r.mapping[2] == {"L": "0:X"}
    assert spans(r) == [(0, 10, "0:X"), (20, 28, "1:P")]  # [20, 28) is a tie of "1:P" and "0:X": the first source wins


# --- DOVER: order and weights ------------------------------------------------------------------------------------

S_P = [(0, 10, "p"), (10, 20, "q")]
S_U = [(0, 10, "u"), (10, 20, "v")]
S_Z = [(0, 20, "z")]


def test_rank_order_by_mean_error_and_rank_weights():
    srcs = [L(*S_Z), L(*S_P), L(*S_U)]  # errors: P and U 0.25 on the mean, Z 0.5
    r = DOVER().combine(srcs)
    assert r.order == (1, 2, 0)  # the tie of P and U keeps the caller order
    w = r.weights
    assert w[1] == 1.0
    assert w[2] == pytest.approx(0.9330330086)  # 2 ** -0.1
    assert w[0] == pytest.approx(0.8959584598)  # 3 ** -0.1
    assert r.mapping[2] == {"u": "1:p", "v": "1:q"}
    assert r.mapping[1] == {"p": "1:p", "q": "1:q"}


def test_caller_weights_multiply_the_rank_weights():
    srcs = [L(*S_Z), L(*S_P), L(*S_U)]
    r = DOVER(weights=[2.0, 1.0, 1.0]).combine(srcs)
    assert r.order == (1, 2, 0)
    assert r.weights[0] == pytest.approx(2 * 0.8959584598)
    assert r.weights[2] == pytest.approx(0.9330330086)
    r = DOVER(order="given", weights=[2.0, 1.0, 1.0]).combine(srcs)
    assert r.order == (0, 1, 2) and r.weights[0] == pytest.approx(2.0)
    assert r.weights[1] == pytest.approx(2 ** -0.1) and r.weights[2] == pytest.approx(3 ** -0.1)


def test_given_order_without_rank_weights_is_plain_voting():
    r = DOVER(order="given", rank_weights=False).combine([L(*S_Z), L(*S_P), L(*S_U)])
    assert r.order == (0, 1, 2) and r.weights == (1.0, 1.0, 1.0)


def test_rank_weights_decide_a_region_that_ties_without_them():
    first = L((0, 10, "a"), (10, 20, "b"))
    second = L((0, 11, "c"), (11, 20, "d"))  # c maps to a (overlap 10), d maps to b (9); [10, 11) is b against a
    plain = DOVER(order="given", rank_weights=False).combine([first, second])
    assert plain.regions[1].tie and plain.regions[1].winner == "0:b"  # a tie goes to the first source
    ranked = DOVER(order="given", weights=[1.0, 1.2]).combine([first, second])
    assert ranked.regions[1].winner == "0:a"  # 1.2 * 2 ** -0.1 = 1.1196 beats 1.0
    assert spans(ranked) == [(0, 11, "0:a"), (11, 20, "0:b")]


def test_one_source_is_returned_with_common_labels():
    r = DOVER().combine([L((0, 5, "a"), (5, 9, "b"))])
    assert spans(r) == [(0, 5, "0:a"), (5, 9, "0:b")] and r.mapping == ({"a": "0:a", "b": "0:b"},)


def test_no_sources_give_an_empty_result():
    r = DOVER().combine([])
    assert r.intervals == () and r.regions == ()


# --- MultiAnchorDOVER --------------------------------------------------------------------------------------------


def test_each_source_once_as_the_anchor_on_figure_2_by_hand():
    # Anchor A gives the consensus of test_figure_2_mapping_and_consensus: A1 on [0, 41) and [84, 100), A2 on [41, 84).
    # Anchor B, then A, C: A1 -> B1 (38), A2 -> B2 (26); C1 -> B1 (54); C3 -> B2 (25, from B) beats C2 -> B2 (18, from A).
    #   [41, 50) has B1, B2 and C2: the anchor wins. B1 on [0, 50) and [84, 100), B2 on [50, 84).
    # Anchor C, then A, B: A1 -> C1 (54), A2 -> C2 (18); B1 -> C1 (41); B2 -> C2 (26, from A) beats B2 -> C3 (25, from C).
    #   [76, 84) has C3, C1 and C2: the anchor wins. C1 on [0, 41) and [84, 100), C2 on [41, 76), C3 on [76, 84).
    # Last run: B1 -> A1 (57), B2 -> A2 (34), C1 -> A1 (57), C2 -> A2 (35 against 8 for C3).
    r = MultiAnchorDOVER().combine([L(*FIG_A), L(*FIG_B), L(*FIG_C)])
    assert r.mapping == (
        {"0:A1": "0:0:A1", "0:A2": "0:0:A2"},
        {"1:B1": "0:0:A1", "1:B2": "0:0:A2"},
        {"2:C1": "0:0:A1", "2:C2": "0:0:A2", "2:C3": "2:2:C3"},
    )
    assert [(g.start, g.end, dict(g.tally)) for g in r.regions] == [
        (0, 41, {"0:0:A1": 3.0}),
        (41, 50, {"0:0:A2": 2.0, "0:0:A1": 1.0}),
        (50, 76, {"0:0:A2": 3.0}),
        (76, 84, {"0:0:A2": 2.0, "2:2:C3": 1.0}),
        (84, 100, {"0:0:A1": 3.0}),
    ]
    assert spans(r) == [(0, 41, "0:0:A1"), (41, 84, "0:0:A2"), (84, 100, "0:0:A1")]
    assert r.order == (0, 1, 2) and r.weights == (1.0, 1.0, 1.0)


class Ambiguous(Exception):
    """The paper allows two results."""


def frame_dover(columns, weights):
    """Section 2.2 on frames of one unit, by brute force over the injective maps. `columns` holds the label or None of
    each source in each frame, the anchor first. A label that keeps its own name is new in the common space."""
    mapped = []
    for column in columns:
        labels = sorted({x for x in column if x is not None})
        pairs = []
        for earlier in mapped:
            targets = sorted({x for x in earlier if x is not None}, key=str)
            joint = {(x, y): sum(a == x and b == y for a, b in zip(column, earlier)) for x in labels for y in targets}
            totals = {}
            for pick in itertools.permutations([*targets, *[None] * len(labels)], len(labels)):
                chosen = frozenset((x, y) for x, y in zip(labels, pick) if joint.get((x, y)))
                totals.setdefault(sum(joint[p] for p in chosen), set()).add(chosen)
            best = totals[max(totals)]
            if len(best) > 1:
                raise Ambiguous
            pairs += [(joint[p], *p) for p in next(iter(best))]
        durations = {}
        for d, x, y in pairs:
            durations.setdefault(d, set()).add((x, y))
        names = {}
        for d in sorted(durations, reverse=True):
            free = [(x, y) for x, y in durations[d] if x not in names and y not in names.values()]
            if len({x for x, _ in free}) < len(free) or len({y for _, y in free}) < len(free):
                raise Ambiguous
            names.update(free)
        mapped.append([None if x is None else names.get(x, ("own", len(mapped), x)) for x in column])
    out = []
    for votes in zip(*mapped):
        tally = {}
        for label, w in zip(votes, weights):
            if label is not None:
                tally[label] = tally.get(label, 0) + w
        out.append(max(tally, key=tally.get) if 2 * sum(tally.values()) >= sum(weights) and tally else None)
    return out


def frames(rows, length):
    column = [None] * length
    for start, end, label in rows:
        column[start:end] = [label] * (end - start)
    return column


def partition(column):
    names = {None: None}
    return [names.setdefault(x, len(names)) for x in column]


def test_multi_anchor_dover_equals_a_count_of_frames():
    checked = 0
    for seed in range(200):
        sources = make_sources(seed, n_sources=3 + seed % 2, labels=3, items=8)
        weights = random.Random(seed).choices([1, 2, 3], k=len(sources))
        length = max(end for rows in sources for _, end, _ in rows)
        columns = [frames(rows, length) for rows in sources]
        try:
            outputs = []
            for k in range(len(sources)):
                order = [k] + [s for s in range(len(sources)) if s != k]
                outputs.append(frame_dover([columns[s] for s in order], [weights[s] for s in order]))
            ids = [[None if x is None else str(x) for x in out] for out in outputs]
            expected = frame_dover(ids, [1] * len(ids))
        except Ambiguous:
            continue
        got = MultiAnchorDOVER(weights=weights).combine([L(*rows) for rows in sources])
        assert partition(frames(spans(got), length)) == partition(expected), seed
        checked += 1
    assert checked >= 50


def test_the_example_of_the_multi_anchor_page_prints_the_output_that_the_page_shows(capsys):
    page = (ROOT / "docs" / "algorithms" / "MultiAnchorDOVER.md").read_text()
    exec(page.split("```python\n")[1].split("```")[0], {})
    assert capsys.readouterr().out == page.split("```text\n")[1].split("```")[0]


def test_multi_anchor_dover_of_no_source_and_of_one_source():
    assert MultiAnchorDOVER().combine([]).intervals == ()
    assert spans(MultiAnchorDOVER().combine([L((0, 5, "a"), (5, 9, "b"))])) == [(0, 5, "0:0:a"), (5, 9, "0:0:b")]


def test_multi_anchor_dover_uses_the_weights_of_the_sources_and_the_speech_rule():
    a, b, c = L((0, 10, "a")), L((0, 10, "b"), (10, 20, "d")), L((0, 10, "c"))
    # [10, 20) has a label in b only: weight 1 of 3 is dropped, and weight 4 of 6 is kept in all three runs
    assert [i[:2] for i in spans(MultiAnchorDOVER().combine([a, b, c]))] == [(0, 10)]
    assert [i[:2] for i in spans(MultiAnchorDOVER(weights=[1, 4, 1]).combine([a, b, c]))] == [(0, 10), (10, 20)]
    # "winner" on Figure 2: the runs of A and B drop their tie on [41, 50), and that of C its tie on [76, 84). In the
    # last run, C2 has one vote of three on [41, 50), and A2 has two on [76, 84).
    r = MultiAnchorDOVER(speech="winner").combine([L(*FIG_A), L(*FIG_B), L(*FIG_C)])
    assert spans(r) == [(0, 41, "0:0:A1"), (50, 84, "0:0:A2"), (84, 100, "0:0:A1")]
    # The last run uses the rule too. A run drops a region where two labels have one vote each. The runs give a on [6, 10)
    # (c -> a, the earlier source of two equal overlaps), b on [0, 4) (c -> b), and c on both (a -> c, b -> c). The last
    # run maps c to a, so [0, 4) has one vote for b and one for a, of three.
    a, b, c = L((6, 10, "a")), L((0, 4, "b")), L((0, 10, "c"))
    assert spans(MultiAnchorDOVER(speech="winner").combine([a, b, c])) == [(6, 10, "0:0:a")]
    with pytest.raises(ValueError, match="speech"):
        MultiAnchorDOVER(speech="x")
    with pytest.raises(ValueError, match="MultiAnchorDOVER needs sources with no overlap"):
        MultiAnchorDOVER().combine([Labelling.of([(0, 5, "a"), (2, 7, "b")], overlap=True)])


# --- DOVER: invariants -------------------------------------------------------------------------------------------


def canon(result):
    names = {}
    return [(i.start, i.end, names.setdefault(i.label, len(names))) for i in result.intervals]


def make_sources(seed, n_sources=4, labels=3, items=12):
    rng = random.Random(seed)
    out = []
    for s in range(n_sources):
        t, rows = 0, []
        for _ in range(items):
            t += rng.randint(0, 3)
            d = rng.randint(1, 9)
            rows.append((t, t + d, f"s{s}_{rng.randrange(labels)}"))
            t += d
        out.append(rows)
    return out


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("order", ["der", "given"])
def test_renaming_the_labels_of_a_source_keeps_the_output(seed, order):
    rng = random.Random(seed + 100)
    rows = make_sources(seed)
    base = DOVER(order=order).combine([L(*r) for r in rows])
    for victim in range(len(rows)):
        names = sorted({lab for _, _, lab in rows[victim]})
        fresh = [f"zz{rng.randrange(10**6)}_{k}" for k in range(len(names))]
        rng.shuffle(fresh)
        rename = dict(zip(names, fresh))
        changed = [[(a, b, rename[c]) for a, b, c in r] if i == victim else r for i, r in enumerate(rows)]
        out = DOVER(order=order).combine([L(*r) for r in changed])
        assert canon(out) == canon(base)
        assert out.order == base.order


# --- simulation -------------------------------------------------------------------------------------------------


def reference_labelling(rng, length=600, labels=4):
    rows, t, last = [], 0, None
    while t < length:
        t += rng.choice([0, 0, 0, 2, 5])
        d = min(rng.randint(8, 40), length - t)
        if d < 1:
            break
        lab = rng.choice([x for x in range(labels) if x != last])
        rows.append((t, t + d, lab))
        t, last = t + d, lab
    return rows


def noisy_source(rng, reference, name, labels=4, jitter=3, confuse=0.12, miss=0.06, alarm=0.25):
    """Rename the labels at random, jitter every boundary, confuse some stretches, drop some, add some."""
    names = [f"{name}{k}" for k in range(labels)]
    rng.shuffle(names)
    rows, end = [], 0
    for a, b, lab in reference:
        a2 = max(end, a + rng.randint(-jitter, jitter))
        b2 = b + rng.randint(-jitter, jitter)
        if b2 <= a2 or rng.random() < miss:
            end = max(end, a2)
            continue
        if rng.random() < confuse:
            lab = rng.choice([x for x in range(labels) if x != lab])
        rows.append((a2, b2, names[lab]))
        end = b2
    out = []
    for i, (a, b, lab) in enumerate(rows):
        out.append((a, b, lab))
        nxt = rows[i + 1][0] if i + 1 < len(rows) else b + 20
        if nxt - b >= 6 and rng.random() < alarm:
            s = b + rng.randint(0, nxt - b - 4)
            out.append((s, s + rng.randint(2, min(8, nxt - s)), names[rng.randrange(labels)]))
    out.sort()
    return out


def simulate_item(seed, n_sources=5):
    rng = random.Random(seed)
    ref = reference_labelling(rng)
    return L(*ref), [L(*noisy_source(rng, ref, f"s{j}_")) for j in range(n_sources)]


def counts(e: IntervalErrors):
    return (e.reference_time, e.missed + e.false_alarm + e.confusion)


SEEDS = range(5)
ITEMS = 20


@functools.lru_cache(maxsize=None)
def study(seed):
    """Per item: the (reference time, errors) of each source and of DOVER."""
    rows = []
    for item in range(ITEMS):
        ref, sources = simulate_item(seed * 1000 + item)
        out = DOVER().combine(sources)
        rows.append(([counts(interval_error(ref, s)) for s in sources], counts(interval_error(ref, Labelling.of(out.intervals)))))
    return rows


def rate(rows):
    return sum(e for _, e in rows) / sum(n for n, _ in rows)


@pytest.mark.parametrize("seed", SEEDS)
def test_dover_beats_the_mean_source_and_is_compared_with_the_best(seed):
    rows = study(seed)
    n_src = len(rows[0][0])
    per_source = [rate([c[j] for c, _ in rows]) for j in range(n_src)]
    dover = rate([d for _, d in rows])
    mean_source = sum(per_source) / n_src
    assert dover < mean_source
    best = min(range(n_src), key=per_source.__getitem__)
    delta = paired_bootstrap([d for _, d in rows], [c[best] for c, _ in rows], B=1000, alpha=0.025, seed=seed)
    print(f"seed {seed}: mean source {mean_source:.4f}, best source {per_source[best]:.4f}, DOVER {dover:.4f}, "
          f"delta {delta.delta:+.4f} [{delta.low:+.4f}, {delta.high:+.4f}], P(delta < 0) {delta.poi:.3f}")


@pytest.mark.parametrize("seed", SEEDS)
def test_the_simulation_gives_the_result_file(seed):
    assert close(bench("dover").run("DOVER", seed), bench("results").load("dover")["DOVER"][seed])


# --- determinism ------------------------------------------------------------------------------------------------

SCRIPT = """
import random, sys
sys.path.insert(0, "tests")
from test_intervals import simulate_item, spans
from pyrover.intervals import DOVER, IntervalVote
for seed in range(6):
    _, sources = simulate_item(seed, n_sources=4)
    for r in (DOVER().combine(sources), DOVER(order="given", speech="winner").combine(sources), IntervalVote().combine(sources)):
        print(spans(r))
        print([(g.start, g.end, g.tally, g.winner, g.tie, g.speech_weight) for g in r.regions])
        print(r.mapping, r.order, r.weights)
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_output_is_identical_for_two_hash_seeds():
    a, b = run(0), run(1)
    assert a.count("\n") == 6 * 3 * 3
    assert a == b


# --- RTTM -------------------------------------------------------------------------------------------------------


def test_rttm_reads_speaker_lines_and_skips_the_rest():
    lines = [
        ";; a comment",
        "SPKR-INFO f1 1 <NA> <NA> <NA> unknown alice <NA> <NA>",
        "SPEAKER f1 1 0.500 2.250 <NA> <NA> alice <NA> <NA>",
        "",
        "SPEAKER f1 1 3.000 1.000 <NA> <NA> bob <NA> <NA>",
        "SPEAKER f2 1 0.000 0.100 <NA> <NA> alice 0.9 <NA>",
    ]
    got = pyrover.read_rttm(lines)
    assert list(got) == ["f1", "f2"]
    assert got["f1"] == [Interval(0.5, 2.75, "alice"), Interval(3.0, 4.0, "bob")]
    assert got["f2"] == [Interval(0.0, 0.1, "alice")]


def test_rttm_round_trip(tmp_path):
    items = {
        "f1": Labelling.of([(0.5, 2.75, "alice"), (3.0, 4.0, "bob")]),
        "f2": [Interval(0.0, 0.125, "alice")],
    }
    path = tmp_path / "x.rttm"
    pyrover.write_rttm(path, items)
    assert path.read_text().splitlines()[0] == "SPEAKER f1 1 0.500 2.250 <NA> <NA> alice <NA> <NA>"
    got = pyrover.read_rttm(path)
    assert got["f1"] == list(items["f1"].intervals)
    assert got["f2"] == [Interval(0.0, 0.125, "alice")]
    again = tmp_path / "y.rttm"
    pyrover.write_rttm(again, {k: Labelling.of(v) for k, v in got.items()})
    assert again.read_text() == path.read_text()


def test_rttm_errors_name_the_line():
    with pytest.raises(ValueError, match="line 1"):
        pyrover.read_rttm(["SPEAKER f1 1 0.0 0.0 <NA> <NA> a <NA> <NA>"])
    with pytest.raises(ValueError, match="line 2"):
        pyrover.read_rttm(["SPEAKER f1 1 0.0 1.0 <NA> <NA> a <NA> <NA>", "SPEAKER f1 1 x 1.0 <NA> <NA> a <NA> <NA>"])
    with pytest.raises(ValueError, match="line 1"):
        pyrover.read_rttm(["SPEAKER f1 1 0.0 1.0"])
    with pytest.raises(ValueError, match="channel"):
        pyrover.read_rttm(["SPEAKER f1 1 0 1 <NA> <NA> a <NA> <NA>", "SPEAKER f1 2 1 1 <NA> <NA> a <NA> <NA>"])


def test_rttm_writer_rejects_names_with_white_space(tmp_path):
    with pytest.raises(ValueError):
        pyrover.write_rttm(tmp_path / "x", {"f": [Interval(0, 1, "a b")]})
    with pytest.raises(ValueError):
        pyrover.write_rttm(tmp_path / "x", {"f g": [Interval(0, 1, "a")]})


def test_collar_with_intervals_that_start_or_end_on_a_zone_edge():
    # zones (-1, 1) and (9, 11); A maps to X (overlap 5 against 4); scored reference time [1, 9] = 8
    # confusion on [6, 9] (Y), Z on [12, 13] is false alarm outside every zone: (3 + 1) / 8
    e = interval_error([(0, 10, "A")], [(1, 6, "X"), (6, 11, "Y"), (12, 13, "Z")], collar=1)
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time, e.rate) == (0, 1, 3, 8, 0.5)


def test_collar_zones_that_overlap_are_merged():
    # zones (-1, 1), (9, 11), (10, 12), (17, 19): the middle two merge to (9, 12)
    # A maps to P (10 against 7); scored reference [1, 9] and [12, 17] = 13; confusion on [12, 17] = 5
    e = interval_error([(0, 10, "A"), (11, 18, "B")], [(0, 18, "P")], collar=1)
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 0, 5, 13)
    assert e.rate == 5 / 13


def test_read_rttm_accepts_the_minimum_of_eight_fields():
    assert read_rttm(["SPEAKER f 1 0.5 1.0 <NA> <NA> spk"]) == {"f": [Interval(0.5, 1.5, "spk")]}


def test_write_rttm_refuses_an_interval_that_rounds_to_no_duration(tmp_path):
    with pytest.raises(ValueError):
        write_rttm(tmp_path / "x.rttm", {"f": [Interval(0.1, 0.1004, "a")]}, decimals=3)


def test_dover_ranks_first_a_source_that_has_no_other_source_to_score_against():
    # source 0 has no labelled reference to score against (mean 0.0); source 1 has rate 1 against source 0.
    # Rank weights 1 and 1 / 2 ** 0.1: the label of source 0 has more than half of the total weight.
    result = DOVER().combine([[(0, 5, "a")], []])
    assert result.order == (0, 1)
    assert list(result.intervals) == [Interval(0, 5, "0:a")]


def speaker(label, onset):
    return f"SPEAKER m 1 {onset} 1.0 <NA> <NA> {label}"


def test_rttm_lines_with_a_bom_keep_the_first_record():
    out = read_rttm(["\ufeff" + speaker("a", 0.0), speaker("b", 1.0)])
    assert [iv.label for iv in out["m"]] == ["a", "b"]


def test_rttm_with_bare_carriage_returns_is_read_in_full(tmp_path):
    path = tmp_path / "s.rttm"
    path.write_bytes(f"{speaker('a', 0.0)}\r{speaker('b', 1.0)}\r".encode())
    assert [iv.label for iv in read_rttm(path)["m"]] == ["a", "b"]


def test_rttm_fields_are_split_on_ascii_white_space(tmp_path):
    path = tmp_path / "s.rttm"
    write_rttm(path, {"m": [Interval(0.0, 1.0, "Ana\xa0Sousa")]})
    assert [iv.label for iv in read_rttm(path)["m"]] == ["Ana\xa0Sousa"]


def test_rttm_fraction_times_are_written(tmp_path):
    path = tmp_path / "s.rttm"
    write_rttm(path, {"m": [Interval(Fraction(1, 3), 1, "a")]})
    assert path.read_text() == "SPEAKER m 1 0.333 0.667 <NA> <NA> a <NA> <NA>\n"


def test_rttm_removes_a_bom_from_the_first_line_only():
    out = read_rttm([speaker("a", 0.0), "\ufeff" + speaker("b", 1.0)])
    assert [iv.label for iv in out["m"]] == ["a"]
