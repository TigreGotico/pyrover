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

from helpers import bench, close
from pyrover.bootstrap import paired_bootstrap
from pyrover.intervals import (
    DOVER,
    DOVERLap,
    GlobalMappingDOVER,
    Interval,
    IntervalVote,
    Labelling,
    _contradicts,
    _greedy_matching,
    _relative_overlaps,
    _tuple_costs,
    _vote_overlap,
    interval_error,
)

ROOT = Path(__file__).resolve().parent.parent


def L(*rows, **kw):
    return Labelling.of(list(rows), overlap=True, **kw)


def spans(intervals):
    return sorted((i.start, i.end, i.label) for i in intervals)


# --- Labelling(overlap=True) ------------------------------------------------------------------------------------


def test_overlap_labelling_allows_different_labels_to_overlap_and_sorts():
    a = L((5, 15, "b"), (0, 10, "a"))
    assert a.intervals == (Interval(0, 10, "a"), Interval(5, 15, "b"))
    assert a.overlap is True


def test_overlap_labelling_merges_touching_intervals_of_one_label():
    a = L((0, 5, "a"), (5, 8, "a"), (6, 9, "b"), (10, 12, "a"))
    assert spans(a.intervals) == [(0, 8, "a"), (6, 9, "b"), (10, 12, "a")]


def test_overlap_labelling_rejects_two_intervals_of_one_label_that_overlap():
    with pytest.raises(ValueError, match="overlap"):
        L((0, 5, "a"), (4, 8, "a"))
    with pytest.raises(ValueError, match="overlap"):
        L((0, 10, "a"), (2, 3, "b"), (4, 8, "a"))


def test_default_labelling_still_rejects_any_overlap_and_does_not_merge():
    with pytest.raises(ValueError, match="overlap"):
        Labelling.of([(0, 5, "a"), (4, 8, "b")])
    assert Labelling.of([(0, 5, "a"), (5, 8, "a")]).intervals == (Interval(0, 5, "a"), Interval(5, 8, "a"))
    assert Labelling.of([(0, 5, "a")]).overlap is False


def test_of_turns_a_labelling_into_an_overlap_labelling_and_keeps_the_flag():
    plain = Labelling.of([(0, 5, "a"), (5, 8, "b")])
    flagged = Labelling.of(plain, overlap=True)
    assert flagged.overlap is True and flagged.intervals == plain.intervals
    assert Labelling.of(flagged, weight=2.0).overlap is True
    assert Labelling.of(L((0, 5, "a")), overlap=False).overlap is False


def test_interval_vote_and_dover_refuse_an_overlap_labelling():
    ov = L((0, 5, "a"), (2, 7, "b"))
    plain = Labelling.of([(0, 5, "a")])
    for voter in (IntervalVote(), DOVER()):
        with pytest.raises(ValueError, match="DOVERLap"):
            voter.combine([plain, ov])


# --- M_ij: the relative overlap of two labels -------------------------------------------------------------------


def test_relative_overlap_both_rules_by_hand():
    first = L((0, 10, "a"), (20, 30, "a"), (5, 6, "d"))
    second = L((5, 15, "b"), (25, 40, "b"), (100, 110, "c"))
    # a and b: common time (5, 10) and (25, 30) = 10; speaking time 20 and 25.
    # d and b: common time 1; speaking time 1 and 25.
    assert _relative_overlaps(first, second, "sum") == [
        [pytest.approx(10 / 45), 0],
        [pytest.approx(1 / 26), 0],
    ]
    assert _relative_overlaps(first, second, "iou") == [
        [pytest.approx(10 / 35), 0],
        [pytest.approx(1 / 25), 0],
    ]


def test_relative_overlap_of_one_label_against_itself_is_one_half_or_one():
    one = L((0, 8, "a"))
    assert _relative_overlaps(one, one, "sum") == [[pytest.approx(0.5)]]
    assert _relative_overlaps(one, one, "iou") == [[pytest.approx(1.0)]]


# --- the cost tensor of Figure 3 on 3 sources ------------------------------------------------------------------

S0 = L((0, 10, "A"), (10, 20, "B"))
S1 = L((0, 6, "P"), (6, 20, "Q"))
S2 = L((0, 5, "X"), (10, 15, "X"), (5, 10, "Y"), (15, 20, "Z"))
# Common time and speaking time, by hand:
#   A-P 6 of 10+6;  A-Q 4 of 10+14;  B-P 0;  B-Q 10 of 10+14
#   A-X 5 of 10+10; A-Y 5 of 10+5;   A-Z 0;  B-X 5 of 10+10; B-Y 0; B-Z 5 of 10+5
#   P-X 5 of 6+10;  P-Y 1 of 6+5;    P-Z 0;  Q-X 5 of 14+10; Q-Y 4 of 14+5; Q-Z 5 of 14+5
F = Fraction
M01 = {(0, 0): F(6, 16), (0, 1): F(4, 24), (1, 0): 0, (1, 1): F(10, 24)}
M02 = {(0, 0): F(5, 20), (0, 1): F(5, 15), (0, 2): 0, (1, 0): F(5, 20), (1, 1): 0, (1, 2): F(5, 15)}
M12 = {
    (0, 0): F(5, 16), (0, 1): F(1, 11), (0, 2): 0,
    (1, 0): F(5, 24), (1, 1): F(4, 19), (1, 2): F(5, 19),
}  # fmt: skip


def hand_pairs():
    return {
        (0, 1): [[float(M01[i, j]) for j in range(2)] for i in range(2)],
        (0, 2): [[float(M02[i, j]) for j in range(3)] for i in range(2)],
        (1, 2): [[float(M12[i, j]) for j in range(3)] for i in range(2)],
    }


def test_pair_matrices_of_the_three_sources_by_hand():
    for a, b, table in [(S0, S1, M01), (S0, S2, M02), (S1, S2, M12)]:
        got = _relative_overlaps(a, b, "sum")
        for (i, j), expected in table.items():
            assert got[i][j] == pytest.approx(float(expected), abs=1e-15)


def test_cost_tensor_entry_is_minus_the_sum_of_the_three_pair_weights():
    costs = dict((t, c) for c, t in _tuple_costs(hand_pairs(), (2, 2, 3)))
    assert len(costs) == 12
    # C(B, Q, Z) = -(M_BQ + M_BZ + M_QZ)
    assert costs[(1, 1, 2)] == pytest.approx(-float(F(10, 24) + F(5, 15) + F(5, 19)))
    assert costs[(0, 0, 0)] == pytest.approx(-float(F(6, 16) + F(5, 20) + F(5, 16)))
    assert costs[(0, 1, 1)] == pytest.approx(-float(F(4, 24) + F(5, 15) + F(4, 19)))
    assert costs[(1, 0, 2)] == pytest.approx(-float(0 + F(5, 15) + 0))
    assert list(c for _, c in _tuple_costs(hand_pairs(), (2, 2, 3)))[:4] == [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0)]


def test_cost_tensor_of_one_source_is_zero():
    assert _tuple_costs({}, (2,)) == [(0.0, (0,)), (0.0, (1,))]


# --- Algorithm 1 ------------------------------------------------------------------------------------------------


def test_contradicts_compares_each_position_with_the_same_position_of_the_matching():
    matching = [(0, 1)]
    assert _contradicts(matching, (0, 0))  # position 0 repeats
    assert _contradicts(matching, (1, 1))  # position 1 repeats
    assert not _contradicts(matching, (1, 0))  # the value 1 is at position 1 of the matching, not at 0
    assert not _contradicts([], (0, 0))
    assert _contradicts([(2, 2), (0, 1)], (0, 3))


def test_greedy_matching_second_round_maps_a_leftover_label_alone():
    # Sources with 2 and 3 labels. Costs by hand, lowest first:
    # (0,0) -5, (1,1) -4, (1,2) -3, (1,0) -2, (0,1) -1, (0,2) -0.5
    table = {(0, 0): -5, (1, 1): -4, (1, 2): -3, (1, 0): -2, (0, 1): -1, (0, 2): -0.5}
    costs = [(table[t], t) for t in sorted(table)]
    # Round 1 takes (0,0) and (1,1); every other tuple repeats a label. Label 2 of source 1 is left.
    # Round 2 sees the tuples that hold label 2: (1,2) at -3 is the first. Label 1 of source 0 is mapped already.
    assert _greedy_matching(costs, (2, 3)) == [(0, 0), (1, 1), (1, 2)]


def test_greedy_matching_second_round_joins_leftover_labels_of_two_sources():
    # Sources with 1, 2 and 2 labels.
    table = {(0, 0, 0): -4, (0, 1, 1): -3, (0, 1, 0): -2, (0, 0, 1): -1}
    costs = [(table[t], t) for t in sorted(table)]
    # Round 1: (0,0,0); then (0,1,1) repeats label 0 of source 0. Round 2: (0,1,1) holds both leftover labels.
    assert _greedy_matching(costs, (1, 2, 2)) == [(0, 0, 0), (0, 1, 1)]


def test_greedy_matching_ties_keep_the_order_of_the_tuples():
    costs = [(-1.0, (0, 0)), (-1.0, (0, 1)), (-1.0, (1, 0)), (-1.0, (1, 1))]
    assert _greedy_matching(costs, (2, 2)) == [(0, 0), (1, 1)]


def test_greedy_matching_breaks_equal_costs_by_the_lexicographic_order_of_the_tuples():
    # (0, 1, 0) and (1, 0, 0) tie and share label 0 of source 2: the lexicographic first wins round 1.
    costs = [(0.0, (0, 0, 0)), (-1.0, (0, 1, 0)), (-1.0, (1, 0, 0)), (0.0, (1, 1, 0))]
    assert _greedy_matching(costs, (2, 2, 1)) == [(0, 1, 0), (1, 0, 0)]


def test_label_mapping_of_the_three_sources():
    result = DOVERLap().combine([S0, S1, S2])
    # Hand run of Algorithm 1: the cheapest tuple is (B, Q, Z) at -1.0132, then (A, P, X) at -0.9375.
    # Round 2: label Y of source 2 is left; the cheapest tuple with Y is (A, P, Y); Y gets a group of its own.
    assert result.mapping == (
        {"A": "0:A", "B": "0:B"},
        {"P": "0:A", "Q": "0:B"},
        {"X": "0:A", "Y": "2:Y", "Z": "0:B"},
    )


def test_a_common_label_is_named_after_its_member_of_the_lowest_source_index():
    first = L((0, 10, "a"))
    second = L((0, 10, "b"))
    third = L((0, 10, "c"), (20, 30, "d"))
    result = DOVERLap().combine([third, second, first])
    assert result.mapping[0]["c"] == result.mapping[1]["b"] == result.mapping[2]["a"] == "0:c"
    assert result.mapping[0]["d"] == "0:d"


def test_labels_of_one_source_with_the_same_string_raise():
    with pytest.raises(ValueError, match="same string"):
        DOVERLap().combine([L((0, 5, 1), (5, 9, "1")), L((0, 5, "a"))])


# --- rank weights -----------------------------------------------------------------------------------------------


def normalised(values):
    total = sum(values)
    return [v / total for v in values]


RANK_SOURCES = [L((0, 10, "a")), L((0, 8, "p")), L((5, 10, "x"))]
# sum rule: M01 = 8/18, M02 = 5/15, M12 = 3/13. Total overlap: S0 0.7778, S1 0.6752, S2 0.5641.
TOTALS = [8 / 18 + 5 / 15, 8 / 18 + 3 / 13, 5 / 15 + 3 / 13]


def test_total_relative_overlaps_of_the_hand_case():
    assert TOTALS[0] > TOTALS[1] > TOTALS[2]


def test_paper_rank_gives_the_largest_weight_to_the_source_with_the_least_overlap():
    result = DOVERLap().combine(RANK_SOURCES)
    assert result.order == (2, 1, 0)
    expected = normalised([3**-0.1, 2**-0.1, 1.0])
    assert list(result.weights) == pytest.approx(expected, abs=1e-12)


def test_centroid_rank_gives_the_largest_weight_to_the_source_with_the_most_overlap():
    result = DOVERLap(rank="centroid").combine(RANK_SOURCES)
    assert result.order == (0, 1, 2)
    expected = normalised([1.0, 2**-0.1, 3**-0.1])
    assert list(result.weights) == pytest.approx(expected, abs=1e-12)


def test_caller_weights_multiply_the_rank_weights_and_the_result_is_normalised_again():
    result = DOVERLap(weights=[2.0, 1.0, 1.0]).combine(RANK_SOURCES)
    expected = normalised([2.0 * 3**-0.1, 2**-0.1, 1.0])
    assert list(result.weights) == pytest.approx(expected, abs=1e-12)
    assert sum(result.weights) == pytest.approx(1.0)
    labelled = [Labelling.of(s, weight=w) for s, w in zip(RANK_SOURCES, [2.0, 1.0, 1.0])]
    assert list(DOVERLap().combine(labelled).weights) == pytest.approx(expected, abs=1e-12)


def test_equal_total_overlap_ranks_in_caller_order():
    same = [L((0, 10, "a")), L((0, 10, "p")), L((0, 10, "x"))]
    assert DOVERLap().combine(same).order == (0, 1, 2)
    assert DOVERLap(rank="centroid").combine(same).order == (0, 1, 2)


def test_overlap_rule_changes_the_rank_order():
    sources = [L((0, 10, "a")), L((5, 10, "b")), L((6, 10, "c")), L((1, 3, "d"))]
    # Common time: 0-1 5, 0-2 4, 0-3 2, 1-2 4, 1-3 0, 2-3 0. Speaking time 10, 5, 4, 2.
    # sum: M = 1/3, 2/7, 1/6, 4/9. Totals 0.7857, 0.7778, 0.7302, 0.1667: ascending order 3, 2, 1, 0.
    # iou: M = 5/10, 4/10, 2/10, 4/5. Totals 1.1, 1.3, 1.2, 0.2: ascending order 3, 0, 2, 1.
    assert DOVERLap(overlap="sum").combine(sources).order == (3, 2, 1, 0)
    assert DOVERLap(overlap="iou").combine(sources).order == (3, 0, 2, 1)


# --- the vote -------------------------------------------------------------------------------------------------


def vote(rows_by_source, weights, tie="split", labels=("a", "b", "c", "d")):
    sources = [L(*rows) for rows in rows_by_source]
    intervals, votes = _vote_overlap(sources, weights, tie, list(labels))
    return spans(intervals), votes


def test_the_number_of_speakers_rounds_half_to_even():
    # weights 0.5, 0.5. One source has 1 label, the other 2: 1.5 rounds to 2.
    out, votes = vote([[(0, 6, "a")], [(0, 6, "a"), (0, 6, "b")]], [0.5, 0.5])
    assert votes[0].count == 2
    assert out == [(0, 6, "a"), (0, 6, "b")]
    # 2 labels and 3 labels: 2.5 rounds to 2.
    _, votes = vote([[(0, 6, "a"), (0, 6, "b")], [(0, 6, "a"), (0, 6, "c"), (0, 6, "d")]], [0.5, 0.5])
    assert votes[0].count == 2
    # 3 labels and 4 labels: 3.5 rounds to 4.
    rows = [[(0, 6, x) for x in "abc"], [(0, 6, x) for x in "abcd"]]
    assert vote(rows, [0.5, 0.5], labels=("a", "b", "c", "d"))[1][0].count == 4
    # 0.5 rounds to 0: a region with one speaker in one of two equal sources has no output.
    out, votes = vote([[(6, 12, "a")], [(0, 12, "a")]], [0.5, 0.5])
    assert [v.count for v in votes] == [0, 1]
    assert out == [(6, 12, "a")]


def test_the_top_labels_by_tally_are_chosen_with_no_tie():
    rows = [[(0, 6, "a"), (0, 6, "b")], [(0, 6, "a"), (0, 6, "c")], [(0, 6, "d")]]
    out, votes = vote(rows, [0.5, 0.3, 0.2])
    # n = 0.5*2 + 0.3*2 + 0.2*1 = 1.8 -> 2. Tallies: a 0.8, b 0.5, c 0.3, d 0.2.
    assert votes[0].count == 2
    assert out == [(0, 6, "a"), (0, 6, "b")]
    assert dict(votes[0].tally) == pytest.approx({"a": 0.8, "b": 0.5, "c": 0.3, "d": 0.2})
    # n = 0.4 + 0.3 + 0.3 = 1 -> 1: b (0.6) beats a (0.4) although a comes from the first source.
    out, _ = vote([[(0, 6, "a")], [(0, 6, "b")], [(0, 6, "b")]], [0.4, 0.3, 0.3])
    assert out == [(0, 6, "b")]


def test_tie_split_with_one_place_gives_each_tied_label_an_equal_sub_region_in_label_order():
    rows = [[(0, 4, "a")], [(0, 4, "b")]]
    out, votes = vote(rows, [0.5, 0.5])
    assert out == [(0, 2, "a"), (2, 4, "b")]
    assert votes[0].tie is True and votes[0].count == 1
    out, _ = vote(rows, [0.5, 0.5], labels=("b", "a"))  # the order of the common labels decides
    assert out == [(0, 2, "b"), (2, 4, "a")]


def test_tie_split_after_clear_labels_shares_the_remaining_place():
    # n = 2; a has 1.0, b and c have 0.5: a takes the whole region, b and c share one place.
    out, _ = vote([[(0, 4, "a"), (0, 4, "b")], [(0, 4, "a"), (0, 4, "c")]], [0.5, 0.5])
    assert out == [(0, 2, "b"), (0, 4, "a"), (2, 4, "c")]
    # n = 2.5 -> 2: a clear, b c d tied for one place: three sub-regions of width 2.
    rows = [[(0, 6, "a"), (0, 6, "b")], [(0, 6, "a"), (0, 6, "c"), (0, 6, "d")]]
    out, _ = vote(rows, [0.5, 0.5])
    assert out == [(0, 2, "b"), (0, 6, "a"), (2, 4, "c"), (4, 6, "d")]


def test_tie_split_with_two_places_gives_each_sub_region_to_two_labels_in_cyclic_order():
    # n = 1.5 -> 2; a, b and c tie at 0.5; two places, three sub-regions of width 2.
    out, votes = vote([[(0, 6, "a"), (0, 6, "b")], [(0, 6, "c")]], [0.5, 0.5])
    # sub-region 0 gives a and b, 1 gives b and c, 2 gives c and a; touching pieces of one label are merged
    assert out == [(0, 2, "a"), (0, 4, "b"), (2, 6, "c"), (4, 6, "a")]
    time = {x: sum(e - s for s, e, l in out if l == x) for x in "abc"}
    assert time == {"a": 4, "b": 4, "c": 4}
    assert votes[0].count == 2 and votes[0].tie is True


def test_tie_keep_keeps_every_tied_label_even_above_the_count():
    rows = [[(0, 6, "a"), (0, 6, "b")], [(0, 6, "c")]]
    out, votes = vote(rows, [0.5, 0.5], tie="keep")
    assert out == [(0, 6, "a"), (0, 6, "b"), (0, 6, "c")]
    assert votes[0].count == 2 and votes[0].tie is True
    out, _ = vote([[(0, 4, "a")], [(0, 4, "b")]], [0.5, 0.5], tie="keep")
    assert out == [(0, 4, "a"), (0, 4, "b")]


def test_tie_with_exactly_as_many_places_as_tied_labels_is_no_split():
    # n = 2, a and b tied at 0.5 with nothing above: both places are filled, no split.
    out, votes = vote([[(0, 4, "a"), (0, 4, "b")], [(0, 4, "a"), (0, 4, "b")]], [0.5, 0.5])
    assert out == [(0, 4, "a"), (0, 4, "b")]
    assert votes[0].tie is False


def test_tie_keep_with_room_for_every_tied_label_is_no_tie():
    _, votes = vote([[(0, 4, "a"), (0, 4, "b")], [(0, 4, "a"), (0, 4, "b")]], [0.5, 0.5], tie="keep")
    assert votes[0].tie is False


def test_simultaneous_output_follows_the_order_of_the_common_labels():
    sources = [L((0, 4, "a"), (0, 4, "b")), L((0, 4, "a"), (0, 4, "b"))]
    intervals, votes = _vote_overlap(sources, [0.5, 0.5], "split", ["b", "a"])
    assert [(i.start, i.end, i.label) for i in intervals] == [(0, 4, "b"), (0, 4, "a")]
    assert votes[0].labels == ("b", "a")


def test_the_output_merges_touching_regions_of_one_label_and_may_overlap():
    out, _ = vote([[(0, 4, "a"), (2, 8, "b")], [(0, 4, "a"), (2, 8, "b")]], [0.5, 0.5])
    assert out == [(0, 4, "a"), (2, 8, "b")]


# --- GlobalMappingDOVER -------------------------------------------------------------------------------------


def plain(source):
    return Labelling.of(source, overlap=False)


def test_global_mapping_dover_by_hand():
    # The mapping of test_label_mapping_of_the_three_sources: (B, Q, Z), then (A, P, X), and Y alone.
    # The votes: [0, 5) A A A; [5, 6) A A Y; [6, 10) A B Y, the first source wins; [10, 15) B B A; [15, 20) B B B.
    sources = [plain(s) for s in (S0, S1, S2)]
    r = GlobalMappingDOVER(order="given", rank_weights=False).combine(sources)
    assert r.mapping == ({"A": "0:A", "B": "0:B"}, {"P": "0:A", "Q": "0:B"}, {"X": "0:A", "Y": "2:Y", "Z": "0:B"})
    assert [(g.start, g.end, g.label, g.tie) for g in r.regions] == [
        (0, 5, "0:A", False), (5, 6, "0:A", False), (6, 10, "0:A", True), (10, 15, "0:B", False), (15, 20, "0:B", False),
    ]  # fmt: skip
    assert spans(r.intervals) == [(0, 10, "0:A"), (10, 20, "0:B")]


def algorithm_1(columns):
    """Algorithm 1 of the paper on frames of one unit, in fractions: the number of the tuple that first holds each label
    (source, label). None when two tuples with an overlap have one cost: then the paper does not fix the order."""
    names = [list(dict.fromkeys(x for x in column if x is not None)) for column in columns]
    ratio = {}
    for (k, a), (l, b) in itertools.combinations(list(enumerate(columns)), 2):
        for x in names[k]:
            for y in names[l]:
                together = sum(p == x and q == y for p, q in zip(a, b))
                ratio[k, x, l, y] = F(together, a.count(x) + b.count(y))
    cost = {
        t: -sum(ratio[k, t[k], l, t[l]] for k, l in itertools.combinations(range(len(t)), 2)) for t in itertools.product(*names)
    }
    values = [c for c in cost.values() if c]
    if len(set(values)) < len(values):
        return None
    remaining = {(k, x) for k, labels in enumerate(names) for x in labels}
    matching = []
    while remaining:
        round_ = []
        for t in sorted((t for t in cost if remaining & set(enumerate(t))), key=cost.get):
            if not any(set(enumerate(t)) & set(enumerate(u)) for u in round_):
                round_.append(t)
        matching += round_
        remaining -= {label for t in round_ for label in enumerate(t)}
    return {label: n for n, t in reversed(list(enumerate(matching))) for label in enumerate(t)}


def test_global_mapping_dover_equals_a_count_of_frames():
    from test_intervals import frames, make_sources, partition

    checked = differs = 0
    for seed in range(300):
        rows = make_sources(seed, n_sources=3, labels=2 + seed % 2, items=8)
        length = max(end for source in rows for _, end, _ in source)
        columns = [frames(source, length) for source in rows]
        group = algorithm_1(columns)
        if group is None:
            continue
        weights = random.Random(seed).choices([1, 2, 3], k=3)
        expected = []
        for votes in zip(*columns):
            tally = {}
            for k, (label, w) in enumerate(zip(votes, weights)):
                if label is not None:
                    tally[group[k, label]] = tally.get(group[k, label], 0) + w
            expected.append(max(tally, key=tally.get) if tally and 2 * sum(tally.values()) >= sum(weights) else None)
        options = {"order": "given", "rank_weights": False, "weights": weights}
        got = GlobalMappingDOVER(**options).combine(rows)
        assert partition(frames(spans(got.intervals), length)) == partition(expected), seed
        differs += partition(frames(spans(DOVER(**options).combine(rows).intervals), length)) != partition(expected)
        checked += 1
    assert checked >= 50 and differs > 0


@pytest.mark.parametrize("seed", range(5))
def test_global_mapping_dover_has_the_order_of_dover_and_the_mapping_of_doverlap(seed):
    from test_intervals import make_sources

    rows = make_sources(seed)
    got, dover = GlobalMappingDOVER().combine(rows), DOVER().combine(rows)
    assert (got.order, got.weights) == (dover.order, dover.weights)
    assert got.mapping == DOVERLap().combine(rows).mapping


def test_the_example_of_the_global_mapping_page_prints_the_output_that_the_page_shows(capsys):
    page = (ROOT / "docs" / "algorithms" / "GlobalMappingDOVER.md").read_text()
    exec(page.split("```python\n")[1].split("```")[0], {})
    assert capsys.readouterr().out == page.split("```text\n")[1].split("```")[0]


def test_global_mapping_dover_limits():
    assert GlobalMappingDOVER().combine([]).intervals == ()
    four = [[(k, k + 1, x) for k, x in enumerate("abcd")]] * 3
    with pytest.raises(ValueError, match="64 tuples, more than max_tuples=63"):
        GlobalMappingDOVER(max_tuples=63).combine(four)
    assert GlobalMappingDOVER(max_tuples=64).combine(four).intervals
    with pytest.raises(ValueError, match="max_tuples"):
        GlobalMappingDOVER(max_tuples=0)
    with pytest.raises(ValueError, match="GlobalMappingDOVER needs sources with no overlap"):
        GlobalMappingDOVER().combine([L((0, 5, "a"), (2, 7, "b"))])


# --- Figure 2 of the paper ----------------------------------------------------------------------------------


def drop_overlap(source: Labelling) -> Labelling:
    """In each stretch with two or more labels keep the label with the longest total time in the source (first label on a tie)."""
    total, first = {}, {}
    for i in source.intervals:
        total[i.label] = total.get(i.label, 0) + i.end - i.start
        first.setdefault(i.label, len(first))
    cuts = sorted({b for i in source.intervals for b in (i.start, i.end)})
    rows = []
    for lo, hi in zip(cuts, cuts[1:]):
        active = [i.label for i in source.intervals if i.start <= lo and hi <= i.end]
        if active:
            keep = min(active, key=lambda x: (-total[x], first[x]))
            if rows and rows[-1][2] == keep and rows[-1][1] == lo:
                rows[-1] = (rows[-1][0], hi, keep)
            else:
                rows.append((lo, hi, keep))
    return Labelling.of(rows)


# The times are tau0 .. tau6 = 0, 10, ..., 60. In [tau2, tau3] = [20, 30] speaker A is in all 3 sources and
# B in 2 (sources 1 and 2). The labels of each source are its own.
FIG2 = [
    L((0, 40, "A"), (20, 60, "B")),
    L((10, 50, 1), (20, 60, 2)),
    L((0, 30, "x"), (40, 60, "y")),
]


def test_figure_2_dover_lap_gives_both_speakers_where_dover_gives_one():
    out = DOVERLap().combine(FIG2)
    region = next(r for r in out.regions if (r.start, r.end) == (20, 30))
    # n = 2 (w1 + w2) + w3 = 2 - w3, and each normalised rank weight is at most 0.37, so n rounds to 2.
    assert region.count == 2
    assert dict(region.tally).keys() == {"0:A", "0:B"}
    assert dict(region.tally)["0:A"] == pytest.approx(1.0)
    assert dict(region.tally)["0:B"] == pytest.approx(dict(region.tally)["0:A"] - out.weights[2])
    assert set(region.labels) == {"0:A", "0:B"}
    covers = lambda label: any(i.label == label and i.start <= 20 and 30 <= i.end for i in out.intervals)
    assert covers("0:A") and covers("0:B")
    # the overlap of the output
    assert out.mapping[1] == {1: "0:A", 2: "0:B"} and out.mapping[2] == {"x": "0:A", "y": "0:B"}


def test_figure_2_dover_on_the_same_sources_without_overlap_gives_only_a():
    reduced = [drop_overlap(s) for s in FIG2]
    assert spans(reduced[0].intervals) == [(0, 40, "A"), (40, 60, "B")]  # A and B tie at 40; the first label stays
    out = DOVER(order="given", rank_weights=False).combine(reduced)
    region = next(r for r in out.regions if r.start <= 20 and 30 <= r.end)  # the region [10, 30) of the reduced sources
    assert region.label == "0:A"
    assert not any(i.label == "0:B" and i.start < 30 and 20 < i.end for i in out.intervals)


# --- more of the public method -------------------------------------------------------------------------------


def test_no_source_gives_no_result_and_one_source_gives_itself():
    empty = DOVERLap().combine([])
    assert empty.intervals == () and empty.regions == () and empty.mapping == ()
    one = DOVERLap().combine([L((0, 5, "a"), (3, 9, "b"), (12, 15, "a"))])
    assert spans(one.intervals) == [(0, 5, "0:a"), (3, 9, "0:b"), (12, 15, "0:a")]
    assert list(one.weights) == [1.0]


def test_an_empty_source_takes_no_part_in_the_mapping_but_votes_for_no_speaker():
    result = DOVERLap(rank="centroid").combine([L((0, 4, "a")), Labelling.of([], overlap=True), L((0, 4, "b"))])
    assert result.mapping == ({"a": "0:a"}, {}, {"b": "0:a"})


def test_max_tuples_limits_the_size_of_the_cost_tensor():
    four = [L(*[(4 * k, 4 * k + 4, f"s{j}{k}") for k in range(4)]) for j in range(3)]  # 4 * 4 * 4 = 64 tuples
    with pytest.raises(ValueError, match="max_tuples"):
        DOVERLap(max_tuples=63).combine(four)
    assert DOVERLap(max_tuples=64).combine(four).intervals
    with pytest.raises(ValueError, match="exponential"):
        DOVERLap(max_tuples=1).combine(four)


@pytest.mark.parametrize(
    "kwargs",
    [{"overlap": "x"}, {"tie": "first"}, {"rank": "given"}, {"max_tuples": 0}, {"max_tuples": 1.5}, {"max_tuples": True}, {"weights": [0.0]}],
)
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        DOVERLap(**kwargs).combine([L((0, 5, "a"))])


def test_the_example_of_the_docs_runs_as_written():
    page = (ROOT / "docs" / "algorithms" / "DOVERLap.md").read_text()
    code = page.split("```python\n")[1].split("```")[0]
    promised = [line[2:] for line in code.splitlines() if line.startswith("# ")]
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT)}
    )
    assert done.stdout.splitlines() == promised


# --- interval_error with overlap ------------------------------------------------------------------------------


def test_error_with_overlap_hand_case_missed_second_speaker():
    ref = L((0, 10, "A"), (5, 15, "B"))
    hyp = L((0, 10, "X"))
    e = interval_error(ref, hyp)
    # [0,5) one against one, correct. [5,10) two against one: 5 missed. [10,15) one against none: 5 missed.
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (10, 0, 0, 20)
    assert e.rate == pytest.approx(0.5)


def test_error_with_overlap_hand_case_extra_speaker_is_false_alarm():
    e = interval_error(L((0, 10, "A")), L((0, 10, "X"), (0, 10, "Y")))
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 10, 0, 10)
    assert e.rate == pytest.approx(1.0)


def test_error_with_overlap_hand_case_confusion():
    # Overlap of the labels: A-X 6, A-Y 4, A-W 4, B-X 4, B-Y 0, B-W 4. The best map is A->X, B->W (10).
    ref = L((0, 10, "A"), (0, 4, "B"))
    hyp = L((0, 6, "X"), (6, 10, "Y"), (0, 4, "W"))
    e = interval_error(ref, hyp)
    # [0,4): two against two, both right. [4,6): right. [6,10): A against Y, wrong: 4 confusion.
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (0, 0, 4, 14)
    assert e.rate == pytest.approx(4 / 14)


def test_error_with_a_collar_scores_outside_the_zones_after_the_map():
    ref = L((0, 10, "A"), (5, 15, "B"))
    hyp = L((0, 10, "X"))
    e = interval_error(ref, hyp, collar=1.0)
    # Zones (-1,1) (4,6) (9,11) (14,16). Scored: [1,4) [6,9) [11,14). Segments: [1,4) one right,
    # [6,9) two against one: 3 missed, [11,14) one against none: 3 missed.
    assert (e.missed, e.false_alarm, e.confusion, e.reference_time) == (6, 0, 0, 3 + 6 + 3)


def test_error_collar_keeps_the_boundary_between_touching_intervals_of_one_label():
    # md-eval.pl v22, collar 1: scored speaker time 6.00, error 33.33 %. Zones 0-1, 4-6, 9-10; B is mapped to
    # nothing, so 1-3 is correct and 3-4 and 6-9 are confusion.
    errors = interval_error([(0, 5, "A"), (5, 10, "A")], [(0, 3, "A"), (3, 10, "B")], collar=1)
    assert (errors.missed, errors.false_alarm, errors.confusion, errors.reference_time) == (0, 0, 2, 6)
    assert errors.rate == pytest.approx(1 / 3)
    # The same intervals in an overlap labelling are joined, so 4-6 is scored.
    joined = interval_error(Labelling.of([(0, 5, "A"), (5, 10, "A")], overlap=True), [(0, 3, "A"), (3, 10, "B")], collar=1)
    assert (joined.confusion, joined.reference_time) == (2, 8)


def test_error_accepts_overlapping_rows_without_a_labelling():
    e = interval_error([(0, 10, "A"), (5, 15, "B")], [(0, 10, "X")])
    assert e.missed == 10


FRAME = 100


def brute_errors(ref_rows, hyp_rows, collar=0.0):
    """Frame by frame at 0.01, by brute force over every injective map. Times are integers.

    Returns the (missed, false alarm, confusion, reference time) of each map with the most joint time. With a
    collar, maps with the same joint time can differ in the confusion.
    """
    n = FRAME * max(e for _, e, _ in ref_rows + hyp_rows)
    ref_at, hyp_at = [set() for _ in range(n)], [set() for _ in range(n)]
    for rows, at in ((ref_rows, ref_at), (hyp_rows, hyp_at)):
        for a, b, label in rows:
            for f in range(a * FRAME, b * FRAME):
                at[f].add(label)
    rl, hl = sorted({r for _, _, r in ref_rows}), sorted({h for _, _, h in hyp_rows})
    joint = {(r, h): 0 for r in rl for h in hl}
    for R, H in zip(ref_at, hyp_at):
        for r in R:
            for h in H:
                joint[r, h] += 1
    maps = {}
    for pick in itertools.permutations(hl + [None] * len(rl), len(rl)):
        total = sum(joint[r, h] for r, h in zip(rl, pick) if h is not None)
        maps.setdefault(total, set()).add(tuple(zip(rl, pick)))
    bounds = [b for a, e, _ in ref_rows for b in (a, e)]
    results = []
    for chosen in map(dict, maps[max(maps)]):
        missed = alarm = confusion = ref_time = 0
        for f, (R, H) in enumerate(zip(ref_at, hyp_at)):
            mid = (f + 0.5) / FRAME
            if collar and any(abs(mid - b) < collar for b in bounds):
                continue
            correct = sum(chosen[r] in H for r in R)
            missed += max(len(R) - len(H), 0)
            alarm += max(len(H) - len(R), 0)
            confusion += min(len(R), len(H)) - correct
            ref_time += len(R)
        results.append([x / FRAME for x in (missed, alarm, confusion, ref_time)])
    return results


def random_rows(rng, labels, top=30):
    rows = []
    for k in range(labels):
        pieces = rng.randint(1, 3)
        points = sorted(rng.sample(range(top + 1), 2 * pieces))
        rows += [(points[2 * p], points[2 * p + 1], f"l{k}") for p in range(pieces)]
    return rows


def test_error_with_overlap_matches_frame_counting_on_200_random_cases():
    rng = random.Random(7)
    for case in range(200):
        ref, hyp = random_rows(rng, rng.randint(1, 4)), random_rows(rng, rng.randint(1, 5))
        collar = rng.choice([0.0, 0.0, 1.0, 2.5])
        e = interval_error(L(*ref), L(*hyp), collar=collar)
        got = [e.missed, e.false_alarm, e.confusion, e.reference_time]
        candidates = brute_errors(ref, hyp, collar)
        assert any(got == pytest.approx(c, abs=1e-6) for c in candidates), (case, ref, hyp, collar, got, candidates)
        if collar == 0:
            assert len(candidates) == 1 or all(c == candidates[0] for c in candidates)


# --- label renaming and hash seeds ---------------------------------------------------------------------------


def overlap_sources(seed, k=4):
    rng = random.Random(seed)
    return [L(*random_rows(rng, rng.randint(2, 4), top=40), source=f"s{j}") for j in range(k)]


def classes(result):
    """Each output interval with the set of (source, label) that its common label stands for."""
    group = {}
    for s, m in enumerate(result.mapping):
        for label, common in m.items():
            group.setdefault(common, set()).add((s, label))
    return sorted((i.start, i.end, sorted(group[i.label], key=str)) for i in result.intervals)


@pytest.mark.parametrize("seed", range(8))
def test_renaming_the_labels_of_the_sources_does_not_change_the_result(seed):
    sources = overlap_sources(seed)
    rng = random.Random(seed + 100)
    renamed, back = [], []
    for s, source in enumerate(sources):
        names = sorted({i.label for i in source.intervals})
        fresh = [f"z{rng.randrange(10**6)}_{n}" for n in names]
        rng.shuffle(fresh)
        rename = dict(zip(names, fresh))
        renamed.append(Labelling.of([(i.start, i.end, rename[i.label]) for i in source.intervals], overlap=True))
        back.append({v: k for k, v in rename.items()})
    for options in ({}, {"tie": "keep"}, {"rank": "centroid"}, {"overlap": "iou"}):
        base = DOVERLap(**options).combine(sources)
        out = DOVERLap(**options).combine(renamed)
        mapped = [{back[s][label]: c for label, c in m.items()} for s, m in enumerate(out.mapping)]
        again = dataclass_replace(out, mapped)
        assert classes(again) == classes(base)
        assert out.order == base.order and out.weights == base.weights
        assert [(v.start, v.end, v.count) for v in out.regions] == [(v.start, v.end, v.count) for v in base.regions]


def dataclass_replace(result, mapping):
    import dataclasses

    return dataclasses.replace(result, mapping=tuple(mapping))


SCRIPT = """
import sys
sys.path.insert(0, "tests")
from test_doverlap import overlap_sources, spans
from pyrover.intervals import DOVERLap
for seed in range(6):
    for options in ({}, {"tie": "keep"}, {"rank": "centroid"}):
        r = DOVERLap(**options).combine(overlap_sources(seed))
        print(spans(r.intervals))
        print([(g.start, g.end, g.tally, g.count, g.labels, g.tie) for g in r.regions])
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


# --- simulation -------------------------------------------------------------------------------------------------


def reference_with_overlap(rng, length=600, labels=4, interject=0.75):
    """Turns of one speaker at a time, and inside some turns a short stretch of another speaker."""
    rows, t, last = [], 0, None
    while t < length:
        t += rng.choice([0, 0, 0, 2, 5])
        d = min(rng.randint(8, 40), length - t)
        if d < 1:
            break
        lab = rng.choice([x for x in range(labels) if x != last])
        rows.append((t, t + d, lab, "turn"))
        if d >= 12 and rng.random() < interject:
            start = t + rng.randint(2, d // 2)
            rows.append((start, min(start + rng.randint(3, 8), t + d - 1), rng.choice([x for x in range(labels) if x != lab]), "talk"))
        t, last = t + d, lab
    return rows


def overlap_share(rows):
    cuts = sorted({b for a, e, *_ in rows for b in (a, e)})
    both = speech = 0
    for lo, hi in zip(cuts, cuts[1:]):
        n = sum(a <= lo and hi <= e for a, e, *_ in rows)
        speech += (hi - lo) * (n > 0)
        both += (hi - lo) * (n > 1)
    return both / speech


def union_rows(rows):
    """Merge the overlapping or touching stretches of each label."""
    by = {}
    for a, b, lab in rows:
        by.setdefault(lab, []).append([a, b])
    out = []
    for lab, items in by.items():
        items.sort()
        merged = [items[0]]
        for a, b in items[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out += [(a, b, lab) for a, b in merged]
    return sorted(out)


def noisy_overlap_source(rng, reference, name, keep_overlap, labels=4, jitter=3, confuse=0.12, miss=0.06, alarm=0.25):
    names = [f"{name}{k}" for k in range(labels)]
    rng.shuffle(names)
    rows = []
    for a, b, lab, kind in reference:
        if kind == "talk" and (keep_overlap == 0 or rng.random() > keep_overlap):
            continue
        a2, b2 = a + rng.randint(-jitter, jitter), b + rng.randint(-jitter, jitter)
        if b2 <= a2 or rng.random() < miss:
            continue
        if rng.random() < confuse:
            lab = rng.choice([x for x in range(labels) if x != lab])
        rows.append((a2, b2, names[lab]))
        if rng.random() < alarm:
            s = rng.randint(0, 560)
            rows.append((s, s + rng.randint(2, 8), names[rng.randrange(labels)]))
    return union_rows([(max(a, 0), b, lab) for a, b, lab in rows])


# sources 0 to 2 keep about 60 % of the overlapping stretches, sources 3 and 4 never have overlap
KEEP = [0.6, 0.6, 0.6, 0, 0]


def overlap_item(seed):
    rng = random.Random(seed)
    ref = reference_with_overlap(rng)
    reference = L(*[(a, b, lab) for a, b, lab, _ in ref])
    return ref, reference, [L(*noisy_overlap_source(rng, ref, f"s{j}_", KEEP[j])) for j in range(5)]


def counts(e):
    """Integer counts for the bootstrap, in units of 0.01 (the split of a region can give fractions of a unit)."""
    return (round(100 * e.reference_time), round(100 * (e.missed + e.false_alarm + e.confusion)))


SEEDS = range(5)
ITEMS = 20


@functools.lru_cache(maxsize=None)
def study(seed):
    """Per item: the counts of each source, of DOVER on the sources without overlap, and of DOVER-Lap with both ranks."""
    rows = []
    for item in range(ITEMS):
        _, reference, sources = overlap_item(seed * 1000 + item)
        dover = DOVER().combine([drop_overlap(s) for s in sources])
        paper = DOVERLap().combine(sources)
        centroid = DOVERLap(rank="centroid").combine(sources)
        score = lambda out: counts(interval_error(reference, Labelling.of(out.intervals, overlap=True)))
        rows.append(([counts(interval_error(reference, s)) for s in sources], score(dover), score(paper), score(centroid)))
    return rows


def rate(rows):
    return sum(e for _, e in rows) / sum(n for n, _ in rows)


def test_the_simulated_reference_has_about_15_percent_overlap():
    shares = [overlap_share(overlap_item(i)[0]) for i in range(100)]
    assert 0.13 < sum(shares) / len(shares) < 0.17


@pytest.mark.parametrize("seed", SEEDS)
def test_dover_lap_beats_the_mean_source_and_is_compared_with_dover_and_the_best(seed):
    rows = study(seed)
    per_source = [rate([c[j] for c, *_ in rows]) for j in range(5)]
    dover, paper, centroid = (rate([r[k] for r in rows]) for k in (1, 2, 3))
    mean_source = sum(per_source) / 5
    best = min(range(5), key=per_source.__getitem__)
    assert paper < mean_source and centroid < mean_source
    d_best = paired_bootstrap([r[2] for r in rows], [r[0][best] for r in rows], B=1000, alpha=0.025, seed=seed)
    d_dover = paired_bootstrap([r[2] for r in rows], [r[1] for r in rows], B=1000, alpha=0.025, seed=seed)
    d_rank = paired_bootstrap([r[2] for r in rows], [r[3] for r in rows], B=1000, alpha=0.025, seed=seed)
    print(
        f"seed {seed}: mean {mean_source:.4f} best {per_source[best]:.4f} DOVER {dover:.4f} paper {paper:.4f} centroid {centroid:.4f} "
        f"paper-best {d_best.delta:+.4f} [{d_best.low:+.4f}, {d_best.high:+.4f}] "
        f"paper-DOVER {d_dover.delta:+.4f} [{d_dover.low:+.4f}, {d_dover.high:+.4f}] "
        f"paper-centroid {d_rank.delta:+.4f} [{d_rank.low:+.4f}, {d_rank.high:+.4f}]"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_the_simulation_gives_the_result_file(seed):
    assert close(bench("dover").run("DOVERLap", seed), bench("results").load("dover")["DOVERLap"][seed])
