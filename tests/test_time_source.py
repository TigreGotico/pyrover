from __future__ import annotations

from pyrover import LVROVER, ROVER, Abstain, Blend, Hypothesis, Protect, SplitMergeROVER, Token

T = Token


def sources(result):
    return [d.time_source for d in result.decisions]


def test_default_is_none():
    from pyrover import Decision

    d = Decision(0, None, (), 0.0, None, 0.0, [], {})
    assert d.time_source is None


def test_rule1_first_timed_supporter_by_weight():
    # source 0 is untimed and heaviest, source 2 is timed and heavier than source 1
    r = ROVER().combine([[T("a")], [T("a", 1.0, 2.0)], [T("a", 5.0, 6.0)]], weights=[5.0, 1.0, 2.0])
    assert sources(r) == [2]
    assert r.tokens == [T("a", 5.0, 6.0)]


def test_rule1_equal_weights_take_the_earlier_source():
    r = ROVER().combine([[T("a", 1.0, 2.0)], [T("a", 5.0, 6.0)]])
    assert sources(r) == [0]


def test_rule2_donor_is_the_heavier_timed_cell():
    r = ROVER().combine([[T("a")], [T("a")], [T("b", 1.0, 2.0)], [T("c", 3.0, 4.0)]], weights=[2.0, 2.0, 1.0, 1.5])
    assert sources(r) == [3]
    assert r.decisions[0].flags == {"time_borrowed"}


def test_no_times_anywhere_gives_none():
    r = ROVER().combine([[T("a")], [T("a")], [T("b")]])
    assert sources(r) == [None]


def test_null_winner_gives_none():
    r = ROVER().combine([[T("a", 1.0, 2.0)], [], []])
    assert r.decisions[0].tokens == ()
    assert sources(r) == [None]


def test_interpolated_gives_none():
    x = [T("a", 0.0, 1.0), T("x"), T("c", 2.0, 3.0)]
    r = ROVER().combine([x, x])
    assert sources(r) == [0, None, 0]
    assert r.decisions[1].flags == {"time_interpolated"}


def test_interpolated_with_segment_bounds_gives_none():
    h = lambda: Hypothesis.of([T("x"), T("c", 2.0, 3.0)])
    hyps = [Hypothesis(h().tokens, meta={"start": 0.0, "end": 3.0}), h()]
    r = ROVER(segment_bounds=True).combine(hyps)
    assert r.decisions[0].flags == {"time_interpolated"}
    assert sources(r) == [None, 0]


def test_blend_switch_to_a_supporter_with_times():
    r = ROVER(policies=[Blend(lambda d, n: {"a": 0.0, "b": 10.0})]).combine([[T("a")], [T("a")], [T("b", 1.0, 2.0)]])
    d = r.decisions[0]
    assert (d.key, d.flags) == ("b", {"scorer_override"})
    assert d.time_source == 2


def test_blend_switch_to_a_borrowed_slot_names_the_donor():
    # a and b tie on one vote each; b has no times and borrows from source 2
    r = ROVER(policies=[Blend(lambda d, n: {"a": 0.0, "b": 10.0, "c": 0.0})]).combine(
        [[T("a")], [T("b")], [T("c", 4.0, 5.0)]]
    )
    d = r.decisions[0]
    assert (d.key, d.tokens) == ("b", (T("b", 4.0, 5.0),))
    assert d.flags == {"scorer_tiebreak", "time_borrowed", "tie"}
    assert d.time_source == 2


def test_blend_switch_clears_the_source_of_an_untimed_slot():
    r = ROVER(policies=[Blend(lambda d, n: {"a": 0.0, "b": 10.0})]).combine([[T("a", 1.0, 2.0)], [T("a", 1.0, 2.0)], [T("b")]])
    d = r.decisions[0]
    assert d.key == "b" and d.time_source == 0  # b borrows the span of source 0
    r = ROVER(policies=[Blend(lambda d, n: {"a": 10.0, "b": 0.0})]).combine([[T("a")], [T("b")]])
    assert r.decisions[0].time_source is None


def test_abstain_keep_anchor_own_times():
    r = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine([[T("a", 1.0, 2.0)], [T("b", 3.0, 4.0)]])
    d = r.decisions[0]
    assert (d.key, d.tokens, d.flags) == ("b", (T("b", 3.0, 4.0),), {"kept_anchor", "tie"})
    assert d.time_source == 1


def test_abstain_keep_anchor_borrowed_times_name_the_donor():
    r = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine([[T("a", 1.0, 2.0)], [T("b")]])
    d = r.decisions[0]
    assert d.flags == {"kept_anchor", "time_borrowed", "tie"}
    assert d.time_source == 0


def test_abstain_keep_anchor_without_times_gives_none():
    r = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine([[T("a")], [T("b")]])
    assert r.decisions[0].flags == {"kept_anchor", "tie"}
    assert sources(r) == [None]


def test_abstain_keep_anchor_empty_anchor_cell_gives_none():
    r = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine([[T("a", 1.0, 2.0)], []])
    assert r.decisions[0].tokens == ()
    assert sources(r) == [None]


def test_protect_keep_anchor_switch_names_the_anchor():
    protect = Protect({"w": {"b"}}, action="keep_anchor", anchor=1)
    r = ROVER(policies=[protect]).combine([[T("a", 1.0, 2.0)], [T("b", 3.0, 4.0)]])
    d = r.decisions[0]
    assert (d.key, d.flags) == ("b", {"critical_disagreement", "kept_anchor", "tie"})
    assert d.time_source == 1


def test_protect_keep_anchor_borrowed_times_name_the_donor():
    protect = Protect({"w": {"b"}}, action="keep_anchor", anchor=1)
    r = ROVER(policies=[protect]).combine([[T("a", 1.0, 2.0)], [T("b")]])
    d = r.decisions[0]
    assert "time_borrowed" in d.flags and d.key == "b"
    assert d.time_source == 0


def test_abstain_mask_has_no_single_source():
    r = ROVER(policies=[Abstain()]).combine([[T("a", 1.0, 2.0)], [T("b", 3.0, 4.0)]])
    assert r.decisions[0].flags == {"abstained", "tie"}
    assert sources(r) == [None]


def test_split_merge_keeps_the_source_of_the_cell():
    hyps = [
        [T("new"), T("york")],
        [T("newyork", 0.0, 1.0)],
        [T("newyork", 0.0, 2.0)],
    ]
    r = SplitMergeROVER().combine(hyps)
    assert r.text == "newyork"
    assert sources(r) == [1]


def test_split_merge_convention_keeps_the_source_of_the_cell():
    hyps = [[T("new", 0.0, 0.4), T("york", 0.4, 1.0)], [T("old", 0.0, 1.0)]]
    r = SplitMergeROVER(convention={"new york": "ny"}, weights=[2.0, 1.0]).combine(hyps)
    assert r.text == "ny"
    assert sources(r) == [0]


def test_split_merge_borrowed_cell_keeps_the_donor():
    hyps = [[T("newyork")], [T("newyork")], [T("new", 0.0, 0.4), T("york", 0.4, 1.0)]]
    r = SplitMergeROVER().combine(hyps)
    assert r.text == "newyork"
    assert sources(r) == [2]


def test_lvrover_counts_kept_sources():
    # source 0 has a different token count and is dropped: kept source 1 is index 0
    hyps = [[T("a"), T("b")], [T("x", 1.0, 2.0)], [T("x")]]
    r = LVROVER().combine(hyps)
    assert [d.time_source for d in r.decisions] == [0]
    assert r.tokens == [T("x", 1.0, 2.0)]


def test_lvrover_borrowed():
    r = LVROVER().combine([[T("x")], [T("x")], [T("y", 1.0, 2.0)]])
    assert r.decisions[0].flags == {"time_borrowed"}
    assert sources(r) == [2]


def test_chunks_copy_the_source():
    hyps = [[T("a", 0.0, 1.0), T("b"), T("c", 2.0, 3.0)], [T("a"), T("b"), T("c")], [T("a"), T("b"), T("c", 7.0, 8.0)]]
    r = ROVER().combine(hyps)
    assert sources(r) == [0, None, 0]
    chunks = r.chunks(1)
    assert len(chunks) == 3
    assert [sources(c) for c in chunks] == [[0], [None], [0]]


def test_abstain_null_clears_the_time_source_of_a_timed_winner():
    timed = [[Token("a", 1.0, 2.0)], [Token("a", 1.0, 2.0)], [Token("b", 1.0, 2.0)]]
    result = ROVER(policies=[Abstain(min_margin=1.0, outcome="null")]).combine(timed)
    decision = result.decisions[0]
    assert (decision.key, decision.tokens, decision.time_source) == (None, (), None)
    assert result.to_dict()["decisions"][0]["time_kind"] is None
