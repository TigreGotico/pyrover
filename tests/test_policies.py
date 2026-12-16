from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyrover import (
    ROVER,
    Abstain,
    AvgConfidenceROVER,
    CrowdKitROVER,
    FrequencyVoter,
    Hypothesis,
    SplitMergeROVER,
    Token,
)
from pyrover.voting import form

T = Token
DATA = Path(__file__).parent / "data" / "wanted_cases.tsv"


def load_rows():
    with open(DATA, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [r for r in rows if r["kind"] == "abstain"]


ROWS = load_rows()


def test_wanted_file_has_seven_abstain_rows():
    assert [r["id"] for r in ROWS] == [f"ab-0{i}" for i in range(1, 8)]


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_wanted_case(row):
    members = json.loads(row["members"])
    rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, policies=[Abstain()])
    result = rover.combine([m["text"] for m in members], weights=[m["weight"] for m in members])
    assert result.text == row["wanted_output"]
    wanted = [f for f in row["wanted_flags"].split(";") if f.startswith("abstain:")]
    abstained = [d for d in result.decisions if "abstained" in d.flags]
    assert len(abstained) == len(wanted)
    owner = [d for d in result.decisions for _ in d.tokens]
    for flag in wanted:
        _, position, forms = flag.split(":")
        token = result.tokens[int(position)]
        decision = owner[int(position)]
        assert token.value == "<?>"
        assert "abstained" in decision.flags
        assert {form(c.key) for c in decision.candidates} == set(forms.split("|"))


def plain_key(srcs):
    """Key of the winner of slot 1 without a policy."""
    return ROVER().combine(srcs).decisions[1].key


def test_min_margin_masks_two_against_one_of_four_not_three_against_one():
    rover = ROVER(policies=[Abstain(min_margin=0.25)])
    assert rover(["a x", "a x", "a y", "a z"]) == "a <?>"
    assert rover(["a x", "a x", "a x", "a y"]) == "a x"


def test_default_margin_does_not_mask_two_against_one_of_four():
    assert ROVER(policies=[Abstain()])(["a x", "a x", "a y", "a z"]) == "a x"


def test_min_agreement():
    rover = ROVER(policies=[Abstain(min_agreement=0.6)])
    assert rover(["a x", "a x", "a y", "a z"]) == "a <?>"  # 2 / 4 < 0.6
    assert rover(["a x", "a x", "a x", "a y"]) == "a x"  # 3 / 4
    assert rover(["a x", "a x", "a x", "a y", "a z"]) == "a x"  # 3 / 5 is not below 0.6


def test_custom_mask():
    assert ROVER(policies=[Abstain(mask="[unk]")])(["a x", "a y"]) == "a [unk]"


def test_null_outcome():
    result = ROVER(policies=[Abstain(outcome="null")]).combine(["a x", "a y"])
    assert result.text == "a"
    assert result.decisions[1].tokens == ()
    assert result.decisions[1].flags == {"tie", "abstained"}
    assert result.decisions[0].flags == set()


def test_unknown_outcome_and_anchor():
    with pytest.raises(ValueError):
        Abstain(outcome="other")
    with pytest.raises(ValueError):
        ROVER(policies=[Abstain(outcome="keep_anchor", anchor=5)]).combine(["a x", "a y"])
    with pytest.raises(ValueError):
        ROVER(policies=[Abstain(outcome="keep_anchor", anchor="none")]).combine(["a x", "a y"])


def test_one_candidate_slot_is_never_masked():
    rover = ROVER(policies=[Abstain(min_margin=1.0, min_agreement=1.1)])
    result = rover.combine(["a b", "a b"])
    assert result.text == "a b"
    assert all(d.flags == set() for d in result.decisions)


def test_uncontested_decisions_are_unchanged():
    srcs = [["a", "x", "c"], ["a", "y", "c"], ["a", "x", "c"]]
    plain = ROVER().combine(srcs)
    with_policy = ROVER(policies=[Abstain(min_margin=0.5)]).combine(srcs)
    assert with_policy.text == "a <?> c"
    for i in (0, 2):
        assert with_policy.decisions[i].tokens == plain.decisions[i].tokens
        assert with_policy.decisions[i].flags == plain.decisions[i].flags
    masked, original = with_policy.decisions[1], plain.decisions[1]
    assert masked.candidates == original.candidates
    assert (masked.score, masked.margin, masked.cells) == (original.score, original.margin, original.cells)


def test_mask_when_the_winner_is_null():
    result = ROVER(policies=[Abstain()]).combine(["a", "a x", "a y"])
    assert plain_key(["a", "a x", "a y"]) is None
    assert result.text == "a <?>"
    assert result.decisions[1].flags == {"tie", "abstained"}


def test_mask_times_are_the_span_of_the_timed_cells():
    srcs = [
        [T("a", 0.0, 1.0), T("x", 1.0, 2.0)],
        [T("a"), T("y", 1.5, 2.5)],
        [T("a"), T("z")],
    ]
    result = ROVER(policies=[Abstain()]).combine(srcs)
    assert result.tokens == [T("a", 0.0, 1.0), T("<?>", 1.0, 2.5)]
    assert result.decisions[1].flags == {"tie", "abstained"}


def test_mask_without_timed_cells_has_no_times():
    result = ROVER(policies=[Abstain()]).combine(["a x", "a y"])
    assert (result.tokens[1].start, result.tokens[1].end) == (None, None)


def test_mask_takes_the_span_of_its_own_cells_after_interpolation():
    left, right = T("a", 0.0, 1.0), T("c", 2.0, 3.0)
    timed = [left, T("x", 1.2, 1.8), right]
    untimed = [left, T("y"), right]
    result = ROVER(policies=[Abstain()]).combine([timed, untimed])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [
        ("a", 0.0, 1.0), ("<?>", 1.2, 1.8), ("c", 2.0, 3.0)
    ]
    assert result.decisions[1].flags == {"tie", "abstained"}


def test_untimed_mask_between_timed_neighbours_gets_no_interpolated_times():
    left, right = T("a", 0.0, 1.0), T("c", 2.0, 3.0)
    result = ROVER(policies=[Abstain()]).combine([[left, T("x"), right], [left, T("y"), right]])
    assert (result.tokens[1].start, result.tokens[1].end) == (None, None)
    assert "time_interpolated" not in result.decisions[1].flags
    plain = ROVER().combine([[left, T("x"), right], [left, T("y"), right]])
    assert (plain.tokens[1].start, plain.tokens[1].end) == (1.0, 2.0)


def test_keep_anchor_timed_cell_by_index_and_by_name():
    x = [T("a", 0.0, 1.0), T("x", 1.0, 2.0)]
    y = [T("a", 0.0, 1.0), T("y", 1.2, 2.2)]
    by_index = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine([x, y])
    assert by_index.tokens == [T("a", 0.0, 1.0), T("y", 1.2, 2.2)]
    d = by_index.decisions[1]
    assert (d.flags, d.weight, d.key) == ({"tie", "kept_anchor"}, 0.0, "y")
    assert by_index.decisions[0].weight == 1.0
    named = [Hypothesis(tuple(x), source="m1"), Hypothesis(tuple(y), source="m2")]
    by_name = ROVER(policies=[Abstain(outcome="keep_anchor", anchor="m1")]).combine(named)
    assert by_name.tokens == [T("a", 0.0, 1.0), T("x", 1.0, 2.0)]
    assert by_name.decisions[1].key == "x"


def test_keep_anchor_default_anchor_is_the_first_source():
    result = ROVER(policies=[Abstain(outcome="keep_anchor")]).combine(["a x", "a y"])
    assert result.text == "a x"


def test_keep_anchor_borrows_times_from_the_heaviest_timed_cell():
    srcs = [[T("x")], [T("y", 1.0, 2.0)], [T("z", 3.0, 4.0)]]
    rover = ROVER(policies=[Abstain(min_margin=0.25, outcome="keep_anchor", anchor=0)])
    result = rover.combine(srcs, weights=[1.0, 1.0, 2.0])
    assert result.tokens == [T("x", 3.0, 4.0)]
    d = result.decisions[0]
    assert d.flags == {"kept_anchor", "time_borrowed"}
    assert (d.weight, d.key) == (0.0, "x")


def test_keep_anchor_borrow_tie_goes_to_merge_order():
    srcs = [[T("x")], [T("y", 1.0, 2.0)], [T("z", 3.0, 4.0)]]
    rover = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)])
    result = rover.combine(srcs)
    assert result.tokens == [T("x", 1.0, 2.0)]


def test_keep_anchor_without_any_times_keeps_the_anchor_tokens():
    result = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine(["a x", "a y"])
    d = result.decisions[1]
    assert d.tokens == (T("y"),)
    assert d.flags == {"tie", "kept_anchor"}


def test_keep_anchor_null_cell():
    result = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)]).combine(["a", "a x"])
    d = result.decisions[1]
    assert (d.tokens, d.key, d.weight, d.flags) == ((), None, 0.0, {"tie", "kept_anchor"})
    assert result.text == "a"


def test_keep_anchor_drops_a_stale_time_flag():
    srcs = [[T("x", 1.0, 2.0)], [T("y")], [T("y")]]
    plain = ROVER().combine(srcs)
    assert plain.decisions[0].flags == {"time_borrowed"}
    result = ROVER(policies=[Abstain(min_margin=0.4, outcome="keep_anchor", anchor=0)]).combine(srcs)
    assert result.tokens == [T("x", 1.0, 2.0)]
    assert result.decisions[0].flags == {"kept_anchor"}


def test_policy_works_with_the_frequency_voter_and_weights():
    rover = ROVER(policies=[Abstain()])
    assert rover(["a x", "a y"], weights=[2.0, 1.0]) == "a x"
    assert rover(["a x", "a y", "a z"], weights=[2.0, 1.0, 1.0]) == "a x"
    assert rover(["a x", "a y"], weights=[1.0, 1.0]) == "a <?>"


PORTA = ["il porta bagagli", "il portabagagli", "il porto", "il porto"]


def test_keep_anchor_under_split_merge_gives_the_anchor_words_as_plain_tokens():
    rover = SplitMergeROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)])
    result = rover.combine(PORTA)
    assert result.text == "il porta bagagli"
    assert all(type(t) is Token for t in result.tokens)
    d = result.decisions[1]
    assert (d.key, d.weight, d.flags) == ("portabagagli", 0.0, {"tie", "kept_anchor"})


def test_keep_anchor_under_split_merge_keeps_the_times_of_the_parts():
    timed = [
        [T("il", 0.0, 1.0), T("porta", 1.0, 2.0), T("bagagli", 2.0, 4.0)],
        [T("il", 0.0, 1.0), T("portabagagli", 1.0, 4.0)],
        [T("il", 0.0, 1.0), T("porto", 1.0, 4.0)],
        [T("il", 0.0, 1.0), T("porto", 1.0, 4.0)],
    ]
    result = SplitMergeROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)]).combine(timed)
    assert result.tokens == [T("il", 0.0, 1.0), T("porta", 1.0, 2.0), T("bagagli", 2.0, 4.0)]
    assert all(type(t) is Token for t in result.tokens)
    assert result.decisions[1].flags == {"tie", "kept_anchor"}


def test_keep_anchor_under_split_merge_borrows_one_span_for_untimed_parts():
    srcs = [
        [T("il"), T("porta"), T("bagagli")],
        [T("il", 0.0, 1.0), T("portabagagli", 1.0, 4.0)],
        [T("il"), T("porto")],
        [T("il"), T("porto")],
    ]
    result = SplitMergeROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)]).combine(srcs)
    assert result.decisions[1].tokens == (T("porta", 1.0, 2.5), T("bagagli", 2.5, 4.0))
    assert result.decisions[1].flags == {"tie", "kept_anchor", "time_borrowed"}
    assert all(type(t) is Token for t in result.tokens)


@pytest.mark.parametrize(
    "policy, flags",
    [
        (Abstain(outcome="mask"), {"tie", "abstained"}),
        (Abstain(outcome="null"), {"tie", "abstained"}),
        (Abstain(outcome="keep_anchor", anchor=2), {"tie", "kept_anchor"}),
    ],
)
def test_a_changed_decision_loses_the_split_merge_flag(policy, flags):
    result = SplitMergeROVER(policies=[policy]).combine(PORTA)
    assert result.decisions[1].flags == flags
    plain = SplitMergeROVER().combine(PORTA)
    assert "split_merge" in plain.decisions[1].flags


# Sources "a b", "a", "a" with null penalty 0.5; slot 1 has "b" (weight 1) and null (weight 2).
# Support: b 1, null 2 * 0.5 = 1.0. The two largest are 1.0 and 1.0: margin 0, contested at 0.
# Scores: b 1/3, null 1.0 / 3: a tie. ROVER ranks null first (weight 2 against 1), CrowdKitROVER
# ranks b first (longer form), and both give the same decision.
def test_the_null_penalty_counts_in_the_support_of_every_frequency_voter():
    srcs = ["a b", "a", "a"]
    first = ROVER(voter=FrequencyVoter(0.5), policies=[Abstain()]).combine(srcs)
    second = CrowdKitROVER(null_penalty=0.5, policies=[Abstain()]).combine(srcs)
    assert first.text == second.text == "a <?>"
    assert first.decisions[1].flags == second.decisions[1].flags == {"tie", "abstained"}
    assert [c.vote_weight for c in first.decisions[1].candidates if c.key is None] == [1.0]


# Sources "a b", "a b", "a", "a", "a" with FrequencyVoter(0.5), T = 5.
# Support of b 2, of null 3 * 0.5 = 1.5. Margin (2 - 1.5) / 5 = 0.1. The vote picks b (0.4 > 0.3).
def test_margin_uses_the_support_with_the_null_penalty():
    srcs = ["a b", "a b", "a", "a", "a"]
    voter = FrequencyVoter(0.5)
    assert ROVER(voter=voter, policies=[Abstain(min_margin=0.0)])(srcs) == "a b"
    assert ROVER(voter=voter, policies=[Abstain(min_margin=0.1)])(srcs) == "a <?>"


# Slot 1: x has weight 1 and confidence 0.99, y has weight 2 and confidence 0.1; T = 3.
# Scores (alpha 0.2): x 0.2 / 3 + 0.8 * 0.99 = 0.8587, y 0.4 / 3 + 0.8 * 0.1 = 0.2133. x wins.
# Support x 1, y 2. The two largest are 2 and 1: margin 1 / 3 > 0, so the slot is not contested.
def test_the_rule_uses_the_two_largest_supports_not_the_first_two_candidates():
    srcs = [[T("a", conf=1.0), T("x", conf=0.99)], [T("a", conf=1.0), T("y", conf=0.1)]]
    result = AvgConfidenceROVER(policies=[Abstain()]).combine(srcs, weights=[1.0, 2.0])
    assert result.text == "a x"
    assert result.decisions[1].flags == set()
    assert [c.key for c in result.decisions[1].candidates] == ["x", "y"]


def test_a_changed_decision_has_the_key_of_its_outcome():
    srcs = ["a x", "a y"]
    mask = ROVER(policies=[Abstain(mask="[unk]")]).combine(srcs)
    assert mask.decisions[1].key == "[unk]"
    assert ROVER(policies=[Abstain(outcome="null")]).combine(srcs).decisions[1].key is None
    anchor = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine(srcs)
    assert anchor.decisions[1].key == "y"
    assert mask.decisions[0].key == "a"
