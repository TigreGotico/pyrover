from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyrover import ROVER, AvgConfidenceROVER, CrowdKitROVER, Hypothesis, MemberGaps, Token
from helpers import build, random_cases

ROWS = list(csv.DictReader(open(Path(__file__).parent / "data" / "wanted_cases.tsv", encoding="utf-8"), delimiter="\t"))
LONG = [r for r in ROWS if r["kind"] == "long-missing"]
WORD_TIMES = [r for r in ROWS if r["kind"] == "word-times"]


def members(row):
    out = []
    for m in json.loads(row["members"]):
        if "words" in m:
            tokens = tuple(Token(w["word"], w["start"], w["end"]) for w in m["words"])
        else:
            tokens = tuple(Token(w) for w in m["text"].split())
        out.append(Hypothesis(tokens, source=m["system"], weight=m["weight"]))
    return out


def output_positions(result, first, last):
    """Output token positions of the slots first to last."""
    start = sum(len(d.tokens) for d in result.decisions[:first])
    return start, start + sum(len(d.tokens) for d in result.decisions[first:last + 1]) - 1


def slot_flags(result, flag):
    """Output positions (first, last) of each maximal run of tokens whose decision has the flag."""
    pos, runs = 0, []
    for d in result.decisions:
        for _ in d.tokens:
            if flag in d.flags:
                if runs and runs[-1][1] == pos - 1:
                    runs[-1][1] = pos
                else:
                    runs.append([pos, pos])
            pos += 1
    return [tuple(r) for r in runs]


@pytest.mark.parametrize("row", LONG, ids=lambda r: r["id"])
def test_long_missing_rows(row):
    hyps = members(row)
    result = CrowdKitROVER(mbr=0.5, null_penalty=0.8, gaps=MemberGaps(5)).combine(hyps)
    assert result.text == row["wanted_output"]
    want_gaps, want_single = {}, []
    for item in filter(None, row["wanted_flags"].split(";")):
        parts = item.split(":")
        a, b = parts[-1].split("-")
        if parts[0] == "member_gap":
            want_gaps[parts[1]] = (int(a), int(b))
        else:
            want_single.append((int(a), int(b)))
    got = {}
    for s, first, last in result.gaps:
        got[hyps[s].source] = output_positions(result, first, last)
    assert got == want_gaps
    assert slot_flags(result, "single_support") == want_single


def test_lm03_stock_output_has_the_null_win():
    row = next(r for r in LONG if r["id"] == "lm-03")
    stock = CrowdKitROVER(mbr=0.5, null_penalty=0.8).combine(members(row)).text
    assert stock == "domani il treno parte alle otto la cena è pronta in cucina"
    assert stock != row["wanted_output"]


def test_find_runs_of_four_five_and_seven():
    # B is silent over 4, then 5, then 7 consecutive slots; C is silent over 5.
    net = build([
        [f"w{i}" for i in range(20)],
        [f"w{i}" for i in range(20) if not (2 <= i < 6 or 8 <= i < 13 or 14 <= i < 21)],
        [f"w{i}" for i in range(20) if not 0 <= i < 5],
    ])
    assert len(net.slots) == 20
    assert MemberGaps(5).find(net) == [(1, 8, 12), (1, 14, 19), (2, 0, 4)]
    assert MemberGaps(4).find(net) == [(1, 2, 5), (1, 8, 12), (1, 14, 19), (2, 0, 4)]
    assert MemberGaps(8).find(net) == []


@pytest.mark.parametrize("bad", [0, -3, 2.0, "5", None])
def test_min_len_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="min_len"):
        MemberGaps(bad)


def test_find_orders_by_caller_source_then_slot():
    net = build([["a"] * 6, [], ["a"] * 6], [3.0, 1.0, 1.0])
    assert MemberGaps(5).find(net) == [(1, 0, 5)]


def test_source_silent_over_whole_network():
    net = build(["a b c d e f", "", "a b c d e f"])
    assert MemberGaps(5).find(net) == [(1, 0, 5)]
    assert MemberGaps(7).find(net) == []
    short = build(["a b c d", "", "a b c d"])
    assert MemberGaps(5).find(short) == []


def test_silent_source_cannot_veto():
    hyps = [Hypothesis.of("a b c d e f", weight=1.0), Hypothesis.of("", weight=5.0)]
    stock = ROVER().combine(hyps)
    assert stock.text == ""
    gapped = ROVER(gaps=MemberGaps(5)).combine(hyps)
    assert gapped.text == "a b c d e f"
    assert gapped.gaps == [(1, 0, 5)]
    # Every decision: member_gap and single_support (two sources, one supporter).
    assert [sorted(d.flags) for d in gapped.decisions] == [["member_gap", "single_support"]] * 6
    # The total is the weight of the whole network: 1 + 5 = 6. The one candidate has weight 1,
    # so its score and its agreement are 1 / 6, not 1.
    assert gapped.decisions[0].agreement == pytest.approx(1 / 6)
    assert [d.score for d in gapped.decisions] == pytest.approx([1 / 6] * 6)


def test_confidence_voter_divides_by_the_whole_network():
    # Weights: p 2, q 1, silent 7, total 10. alpha 0.5, so score = 0.5 * weight / total + 0.5 * conf.
    # p: 0.5 * 0.2 + 0.5 * 0.5 = 0.35. q: 0.5 * 0.1 + 0.5 * 0.7 = 0.40. q wins.
    # With the reduced total 3 the shares are 2/3 and 1/3, p scores 0.5833, q scores 0.5167, and p wins.
    hyps = [
        Hypothesis((Token("p", conf=0.5),), weight=2.0),
        Hypothesis((Token("q", conf=0.7),), weight=1.0),
        Hypothesis((), weight=7.0),
    ]
    result = AvgConfidenceROVER(alpha=0.5, gaps=MemberGaps(1)).combine(hyps)
    assert result.gaps == [(2, 0, 0)]
    assert result.text == "q"
    assert {c.key: c.score for c in result.decisions[0].candidates} == pytest.approx({"p": 0.35, "q": 0.40})


def test_no_single_support_with_two_supporters():
    r = ROVER(gaps=MemberGaps(2)).combine(["a b c", "a b c", "c"])
    assert r.gaps == [(2, 0, 1)]
    assert [sorted(d.flags) for d in r.decisions] == [["member_gap"], ["member_gap"], []]


def test_reduced_slot_leaves_network_and_cells_alone():
    net = build(["a b c d e f", "a b c d e f", "a"])
    before = [(dict(s.cells), dict(s.weights)) for s in net.slots]
    r = ROVER(gaps=MemberGaps(5)).vote(net)
    assert [(dict(s.cells), dict(s.weights)) for s in net.slots] == before
    for j in range(1, 6):
        assert r.decisions[j].cells == before[j][0]
        assert 2 in r.decisions[j].cells and r.decisions[j].cells[2] == ()
        assert {c.key for c in r.decisions[j].candidates} == {"b c d e f".split()[j - 1]}
    assert r.gaps == [(2, 1, 5)]


def test_gaps_off_changes_nothing_on_random_cases():
    for k, case in enumerate(random_cases(200, seed=7)):
        plain = ROVER().combine(case)
        assert ROVER(gaps=None).combine(case).text == plain.text
        assert plain.gaps == []
        assert all("member_gap" not in d.flags for d in plain.decisions)


def test_gaps_with_large_min_len_changes_nothing():
    for case in random_cases(100, seed=11):
        a = ROVER().combine(case)
        b = ROVER(gaps=MemberGaps(10_000)).combine(case)
        assert [(d.key, sorted(d.flags)) for d in a.decisions] == [(d.key, sorted(d.flags)) for d in b.decisions]


def test_member_gaps_refuses_bool():
    import pytest

    for value in (True, False):
        with pytest.raises(ValueError, match="min_len must be an int of at least 1"):
            MemberGaps(min_len=value)
