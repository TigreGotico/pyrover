from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pytest

from pyrover import ROVER, CrowdKitROVER, Hypothesis, SplitMergeROVER, Token
from pyrover.sim import Channel, simulate
from helpers import SpanCost

T = Token


def times(result):
    return [(t.value, t.start, t.end) for t in result.tokens]


def flags(result):
    return [sorted(d.flags & {"time_borrowed", "time_interpolated"}) for d in result.decisions]


def test_rule1_timed_supporter_of_lower_weight_beats_untimed_heavier():
    r = ROVER().combine(
        [[T("a")], [T("a", 1.0, 2.0)]], weights=[3.0, 1.0]
    )
    assert times(r) == [("a", 1.0, 2.0)]
    assert flags(r) == [[]]


def test_rule1_heavier_timed_source_gives_times():
    srcs = [[T("a", 1.0, 2.0)], [T("a", 5.0, 6.0)], [T("a")]]
    r = ROVER().combine(srcs, weights=[1.0, 2.0, 5.0])
    assert times(r) == [("a", 5.0, 6.0)]
    assert flags(r) == [[]]


def test_rule2_not_rule1_when_only_a_losing_candidate_has_times():
    r = ROVER().combine([[T("a")], [T("a")], [T("b", 7.0, 8.0)]])
    # "a" wins with 2 votes and nobody supporting it has times: rule 2, not rule 1
    assert times(r) == [("a", 7.0, 8.0)]
    assert flags(r) == [["time_borrowed"]]


def test_rule2_borrows_span_of_other_candidate():
    r = ROVER().combine([[T("a")], [T("a")], [T("b", 1.18, 1.60)]])
    assert times(r) == [("a", 1.18, 1.60)]
    assert flags(r) == [["time_borrowed"]]


def test_rule2_keeps_conf_and_meta_of_best_supporter():
    r = ROVER().combine(
        [[T("a", conf=0.2, meta="x")], [T("a", conf=0.9, meta="y")], [T("b", 1.0, 2.0)]],
        weights=[1.0, 2.0, 1.0],
    )
    [tok] = r.tokens
    assert (tok.value, tok.conf, tok.meta, tok.start, tok.end) == ("a", 0.9, "y", 1.0, 2.0)


def test_rule2_heavier_donor_is_chosen():
    srcs = [[T("a")], [T("a")], [T("b", 1.0, 2.0)], [T("c", 3.0, 4.0)]]
    r = ROVER().combine(srcs, weights=[2.0, 2.0, 1.0, 1.5])
    assert times(r) == [("a", 3.0, 4.0)]


def test_rule2_equal_weight_donors_take_the_earlier_in_merge_order():
    srcs = [[T("a")], [T("a")], [T("b", 1.0, 2.0)], [T("c", 3.0, 4.0)]]
    r = ROVER().combine(srcs)
    assert times(r) == [("a", 1.0, 2.0)]


def test_rule2_null_cell_is_not_a_donor():
    r = ROVER().combine([[T("a")], [T("a")], []])
    assert times(r) == [("a", None, None)]
    assert flags(r) == [[]]


def _aligner():
    from pyrover import ProgressiveAligner

    return ProgressiveAligner(cost=SpanCost())


def test_rule2_two_winner_tokens_share_borrowed_span():
    srcs = [[T("x"), T("y")], [T("x"), T("y")], [T("xy", 1.0, 2.0)]]
    r = ROVER(aligner=_aligner()).combine(srcs)
    assert times(r) == [("x", 1.0, 1.5), ("y", 1.5, 2.0)]
    assert flags(r) == [["time_borrowed"]]


def test_rule2_borrowed_cell_with_two_tokens_uses_first_start_and_last_end():
    srcs = [[T("xy")], [T("xy")], [T("x", 1.0, 1.4), T("y", 1.5, 2.0)]]
    r = ROVER(aligner=_aligner()).combine(srcs)
    assert times(r) == [("xy", 1.0, 2.0)]


def test_rule3_single_untimed_slot_between_timed_neighbours():
    srcs = [[T("a", 0.0, 1.0), T("b"), T("c", 1.6, 2.0)]] * 2
    r = ROVER().combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("b", 1.0, 1.6), ("c", 1.6, 2.0)]
    assert flags(r) == [[], ["time_interpolated"], []]


def test_rule3_run_of_two_untimed_slots_shares_gap_equally():
    srcs = [[T("a", 0.0, 1.0), T("b"), T("c"), T("d", 1.6, 2.0)]] * 2
    r = ROVER().combine(srcs)
    got = times(r)
    assert [g[0] for g in got] == ["a", "b", "c", "d"]
    assert got[1][1:] == (1.0, 1.0 + 0.6 * 1 / 2)
    assert got[2][1:] == (1.0 + 0.6 * 1 / 2, 1.6)
    assert abs(got[1][2] - 1.3) < 1e-12
    assert flags(r) == [[], ["time_interpolated"], ["time_interpolated"], []]


def test_rule3_null_decision_between_timed_neighbours_has_no_tokens():
    srcs = [[T("a", 0.0, 1.0), T("b"), T("c", 1.6, 2.0)], [T("a", 0.0, 1.0), T("c", 1.6, 2.0)],
            [T("a", 0.0, 1.0), T("c", 1.6, 2.0)]]
    r = ROVER().combine(srcs)
    # "b" has one vote of three and loses to the null: no tokens, nothing to time
    assert times(r) == [("a", 0.0, 1.0), ("c", 1.6, 2.0)]
    assert flags(r) == [[], [], []]


def test_rule3_two_output_tokens_split_the_slot_share():
    a, b = T("a", 0.0, 1.0), T("b", 2.0, 3.0)
    srcs = [[a, T("xy"), b], [a, T("x"), T("y"), b], [a, T("x"), T("y"), b]]
    r = ROVER(aligner=_aligner()).combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("x", 1.0, 1.5), ("y", 1.5, 2.0), ("b", 2.0, 3.0)]
    assert flags(r) == [[], ["time_interpolated"], []]


def test_rule3_untimed_slot_at_the_start_has_no_times():
    srcs = [[T("a"), T("b", 1.0, 2.0)]] * 2
    r = ROVER().combine(srcs)
    assert times(r) == [("a", None, None), ("b", 1.0, 2.0)]
    assert flags(r) == [[], []]


def test_rule3_untimed_slot_at_the_end_has_no_times():
    srcs = [[T("a", 1.0, 2.0), T("b")]] * 2
    r = ROVER().combine(srcs)
    assert times(r) == [("a", 1.0, 2.0), ("b", None, None)]
    assert flags(r) == [[], []]


def test_rule3_overlap_leaves_times_none():
    srcs = [[T("a", 0.0, 2.0), T("b"), T("c", 1.5, 3.0)]] * 2
    r = ROVER().combine(srcs)
    assert times(r)[1] == ("b", None, None)
    assert flags(r) == [[], [], []]


def test_rule3_interpolated_times_are_not_neighbours_of_other_interpolations():
    # a run at the end: "b" and "c" untimed after the last timed slot "a": no later neighbour
    srcs = [[T("a", 0.0, 1.0), T("b"), T("c")]] * 2
    r = ROVER().combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("b", None, None), ("c", None, None)]


def test_rule4_no_source_has_times():
    r = ROVER().combine([["a", "b", "c"], ["a", "x", "c"], ["a", "b", "c"]])
    assert times(r) == [("a", None, None), ("b", None, None), ("c", None, None)]
    assert flags(r) == [[], [], []]


def test_rule5_null_winner_has_no_tokens():
    r = ROVER().combine([[T("a", 1.0, 2.0)], [], []])
    assert r.decisions[0].key is None
    assert r.decisions[0].tokens == ()
    assert flags(r) == [[]]


VOCAB = list("abcdef")


def _network_case(seed, shared_clock):
    """3 simulated sources; about half carry times. Returns (sources, weights)."""
    rng = random.Random(seed)
    ref = [rng.choice(VOCAB) for _ in range(rng.randint(3, 10))]
    # a shared clock needs slot k = reference position k: substitutions only
    channel = Channel(0.3, 0.0, 0.0, "none") if shared_clock else Channel(0.2, 0.1, 0.1, "none")
    sources = []
    for items, _ in simulate(ref, [channel] * 3, VOCAB, seed=seed):
        if rng.random() < 0.5:
            sources.append([T(v) for v in items])
            continue
        out, clock = [], 0.0
        for i, v in enumerate(items):
            if shared_clock:
                start = float(i)
                end = start + 0.5
            else:
                start = clock + rng.choice([0.0, 0.1, 0.25])
                end = start + rng.choice([0.0, 0.2, 0.3])
                clock = end
            out.append(T(v, start, end))
        sources.append(out)
    return sources, [rng.choice([1.0, 2.0, 3.0]) for _ in sources]


def _violations(seed, shared_clock):
    """Check (a) and (c) with asserts. Return (b fails, a borrowed slot is in the output)."""
    sources, weights = _network_case(seed, shared_clock)
    r = ROVER().combine(sources, weights=weights)
    source_times = {(t.value, t.start, t.end) for s in sources for t in s if t.start is not None}
    starts = []
    borrowed = any("time_borrowed" in d.flags for d in r.decisions)
    for d in r.decisions:
        for t in d.tokens:
            if t.start is None:
                continue
            assert t.start <= t.end, f"(a) seed {seed}"
            starts.append(t.start)
            if not d.flags & {"time_borrowed", "time_interpolated"}:
                assert (t.value, t.start, t.end) in source_times, f"(c) seed {seed}"
    return starts != sorted(starts), borrowed


def test_property_shared_clock_only_borrowing_breaks_order():
    # Rule 1 copies one source, so with one clock the output stays in order.
    # Rule 2 can take the time of a cell that the alignment put out of order with its
    # neighbours: seed 291 (slot 10 borrows 8.0 after a neighbour that has 9.0).
    broken = [s for s in range(300) if _violations(s, True)[0]]
    assert broken == [291]
    assert _violations(291, True) == (True, True)


def test_property_independent_clocks_keep_a_and_c():
    # (b) cannot hold here: each slot takes its times from a different source clock
    assert any(_violations(s, False)[0] for s in range(300))


def test_rule3_null_inside_a_run_neither_splits_it_nor_takes_a_share():
    # "n" has 1 vote of 3 and loses to the null. b and c form one run over the gap 1.0 to 2.0.
    srcs = [[T("a", 0.0, 1.0), T("b"), T("n"), T("c"), T("d", 2.0, 3.0)]] + [[T("a"), T("b"), T("c"), T("d")]] * 2
    r = ROVER().combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("b", 1.0, 1.5), ("c", 1.5, 2.0), ("d", 2.0, 3.0)]
    assert flags(r) == [[], ["time_interpolated"], [], ["time_interpolated"], []]


def test_rule3_run_shares_the_gap_per_decision_not_per_token():
    # Run: the "x y" decision (k = 2) and "z" (k = 1) over 1.0 to 2.0: each decision takes 0.5.
    srcs = [[T("a", 0.0, 1.0), T("xy"), T("z"), T("b", 2.0, 3.0)]] + [[T("a"), T("x"), T("y"), T("z"), T("b")]] * 2
    r = ROVER(aligner=_aligner()).combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("x", 1.0, 1.25), ("y", 1.25, 1.5), ("z", 1.5, 2.0), ("b", 2.0, 3.0)]


def test_rule3_zero_gap_still_interpolates():
    # The earlier end equals the later start: only "greater than" leaves the times unset.
    r = ROVER().combine([[T("a", 0.0, 1.0), T("b"), T("c", 1.0, 2.0)]] * 2)
    assert times(r)[1] == ("b", 1.0, 1.0)
    assert flags(r)[1] == ["time_interpolated"]


def test_bounds_end_exactly_where_the_float_sum_does_not():
    from pyrover.rover import _bounds

    start, end = 2.08, 8.78
    assert start + (end - start) * 5 / 5 != end  # the formula alone gives 8.780000000000001
    assert _bounds(start, end, 5)[-1] == end


# Segment bounds (contract 6, rules 3 and 4 in this mode)

WORD_ROWS = [
    r
    for r in csv.DictReader(
        open(Path(__file__).parent / "data" / "wanted_cases.tsv", encoding="utf-8"), delimiter="\t"
    )
    if r["kind"] == "word-times"
]
# wt-07 holds a split and a merged form of one word: it needs the split/merge vote.
SPLIT_MERGE = {"wt-07"}


def span_hyps(row):
    ms = json.loads(row["members"])
    ends = [w["end"] for m in ms for w in m.get("words", [])]
    meta = {"start": 0.0, "end": max(ends, default=1.0)}
    out = []
    for m in ms:
        if "words" in m:
            tokens = tuple(Token(w["word"], w["start"], w["end"]) for w in m["words"])
        else:
            tokens = tuple(Token(w) for w in m["text"].split())
        out.append(Hypothesis(tokens, source=m["system"], weight=m["weight"], meta=meta))
    return out


@pytest.mark.parametrize("row", WORD_ROWS, ids=lambda r: r["id"])
def test_word_time_rows(row):
    engine = SplitMergeROVER if row["id"] in SPLIT_MERGE else CrowdKitROVER
    result = engine(mbr=0.5, null_penalty=0.8, segment_bounds=True).combine(span_hyps(row))
    assert result.text == row["wanted_output"]
    flagged = [d for d in result.decisions for _ in d.tokens]
    tokens = result.tokens
    for item in row["wanted_flags"].split(";"):
        if item.startswith("join:"):
            continue  # the consumer's own flag name; pyrover flags a respelling as split_merge
        if item == "no_times":
            assert all(t.start is None and t.end is None for t in tokens)
            assert not any("time_interpolated" in d.flags for d in result.decisions)
            continue
        assert item.startswith("time:")
        i, rest = item[5:].split("=")
        span, source = rest.split("@")
        start, end = (float(x) for x in span.split("-"))
        assert tokens[int(i)].start == pytest.approx(start, abs=1e-9)
        assert tokens[int(i)].end == pytest.approx(end, abs=1e-9)
        assert ("time_interpolated" in flagged[int(i)].flags) == (source == "interpolated")
        assert ("time_borrowed" in flagged[int(i)].flags) == (source == "borrowed")


def seg(tokens, start, end, weight=1.0):
    return Hypothesis(tuple(tokens), weight=weight, meta={"start": start, "end": end})


def test_bounds_run_at_the_start_uses_segment_start():
    srcs = [seg([T("a"), T("b", 1.0, 2.0)], 0.0, 3.0)] * 2
    r = ROVER(segment_bounds=True).combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("b", 1.0, 2.0)]
    assert flags(r) == [["time_interpolated"], []]
    assert times(ROVER().combine(srcs))[0] == ("a", None, None)


def test_bounds_run_at_the_end_uses_segment_end():
    srcs = [seg([T("a", 1.0, 2.0), T("b"), T("c")], 0.5, 4.0)] * 2
    r = ROVER(segment_bounds=True).combine(srcs)
    assert times(r) == [("a", 1.0, 2.0), ("b", 2.0, 3.0), ("c", 3.0, 4.0)]
    assert flags(r) == [[], ["time_interpolated"], ["time_interpolated"]]


def test_bounds_segment_is_min_start_and_max_end_of_sources_with_meta():
    middle = [T("a"), T("b", 1.4, 1.6), T("c")]
    srcs = [
        seg(middle, 2.0, 3.0),
        seg(middle, 1.0, 2.5),
        Hypothesis(tuple(middle), meta={"start": "x", "end": 9.0}),
        Hypothesis(tuple(middle)),
    ]
    r = ROVER(segment_bounds=True).combine(srcs)
    assert times(r) == [("a", 1.0, 1.4), ("b", 1.4, 1.6), ("c", 1.6, 3.0)]
    assert flags(r) == [["time_interpolated"], [], ["time_interpolated"]]


def test_bounds_no_times_gives_no_times_and_no_flag():
    # Rule 4 holds under segment bounds: the span alone is not a time for any token.
    srcs = [seg([T("a"), T("b"), T("c")], 10.0, 13.0)] * 2
    r = ROVER(segment_bounds=True).combine(srcs)
    assert times(r) == [("a", None, None), ("b", None, None), ("c", None, None)]
    assert flags(r) == [[], [], []]


def test_bounds_multi_token_decision_splits_its_part():
    a = T("a", 0.0, 1.0)
    srcs = [seg([a, T("xy")], 0.0, 3.0), seg([a, T("x"), T("y")], 0.0, 3.0), seg([a, T("x"), T("y")], 0.0, 3.0)]
    r = ROVER(aligner=_aligner(), segment_bounds=True).combine(srcs)
    assert times(r) == [("a", 0.0, 1.0), ("x", 1.0, 2.0), ("y", 2.0, 3.0)]


def test_bounds_reversed_gap_leaves_times_alone():
    srcs = [seg([T("a", 3.0, 4.0), T("b")], 0.0, 3.5)] * 2
    r = ROVER(segment_bounds=True).combine(srcs)
    assert times(r) == [("a", 3.0, 4.0), ("b", None, None)]
    assert flags(r) == [[], []]


def test_bounds_without_meta_changes_nothing():
    cases = [
        [[T("a"), T("b", 1.0, 2.0)]] * 2,
        [[T("a", 1.0, 2.0), T("b")]] * 2,
        [[T("a"), T("b")]] * 2,
    ]
    for srcs in cases:
        on = ROVER(segment_bounds=True).combine(srcs)
        off = ROVER().combine(srcs)
        assert times(on) == times(off)
        assert flags(on) == flags(off)


def test_bounds_ignore_nan_and_inf_in_meta_in_both_caller_orders():
    nan_start = seg([T("a"), T("b", 1.0, 2.0)], float("nan"), 2.0)
    inf_end = seg([T("a"), T("b", 1.0, 2.0)], 0.5, float("inf"))
    good = seg([T("a"), T("b", 1.0, 2.0)], 0.25, 2.0)
    want = [("a", 0.25, 1.0), ("b", 1.0, 2.0)]
    for order in ("given", "canonical"):
        for srcs in ([nan_start, inf_end, good], [good, inf_end, nan_start]):
            assert times(ROVER(segment_bounds=True, order=order).combine(srcs)) == want
    tail = [T("a", 0.0, 1.0), T("b")]
    for srcs in ([seg(tail, 0.0, float("inf")), seg(tail, 0.0, 3.0)], [seg(tail, 0.0, 3.0), seg(tail, 0.0, float("inf"))]):
        assert times(ROVER(segment_bounds=True).combine(srcs)) == [("a", 0.0, 1.0), ("b", 1.0, 3.0)]
    only_bad = ROVER(segment_bounds=True).combine([nan_start, inf_end])
    assert times(only_bad) == [("a", None, None), ("b", 1.0, 2.0)]


def test_bounds_a_bool_is_not_a_time():
    src = seg([T("a"), T("b", 1.0, 2.0)], True, 3.0)
    assert times(ROVER(segment_bounds=True).combine([src, src])) == [("a", None, None), ("b", 1.0, 2.0)]
