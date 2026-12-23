from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyrover import (
    LVROVER, ROVER, Abstain, Arbitrate, AvgConfidenceROVER, BayesROVER, Blend, CrowdKitROVER, Hypothesis, ISRIVote,
    MemberGaps, ProgressiveAligner, Protect, SplitMergeROVER, TagPairROVER, Token, WPDVROVER,
)
from pyrover.nbest import NBestList, NBestROVER
from pyrover.network import Span, default_key
from pyrover.voting import FrequencyVoter, form
from pyrover.policies import _Protected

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

# ---------------------------------------------------------------------------
# Protect and Blend
# ---------------------------------------------------------------------------

NUMBER_WORDS = {"uno", "due", "tre", "sei", "sette", "otto", "nove", "dieci"}
CLASSES = {
    "negation": {"non", "no", "senza", "nessun", "nessuna"},
    "side": {"destra", "sinistra"},
    "number": lambda value: value.isdigit() or value in NUMBER_WORDS,
}
POLICY_KINDS = ("critical", "scorer")
FLAG_KINDS = ("critical_override", "scorer_override", "scorer_tiebreak", "scorer_blocked")


def load_policy_rows():
    with open(DATA, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [r for r in rows if r["kind"] in POLICY_KINDS]


POLICY_ROWS = load_policy_rows()


def decisions_at(result, position):
    """Decisions that hold output position `position`, plus the null decisions just before it."""
    found, offset = [], 0
    for d in result.decisions:
        if offset <= position < offset + len(d.tokens) or (not d.tokens and offset == position):
            found.append(d)
        offset += len(d.tokens)
    return found


def reference_form(result, decision):
    """Form of the cell of the heaviest source, by plain arithmetic over the weights."""
    network = result.network
    heaviest = max(network.order, key=lambda s: network.weight(s))
    return " ".join(str(v) for v in network.values(decision.index, heaviest))


def flag_problems(result, wanted_flags):
    """Compare the wanted flag column with the result. Returns a list of differences."""
    wanted = [f.split(":", 2) for f in wanted_flags.split(";") if f]
    problems = []
    has = lambda flag: [d for d in result.decisions if flag in d.flags]
    if bool(has("critical_disagreement")) != any(w[0] == "critical_disagreement" for w in wanted):
        problems.append("critical_disagreement")
    for kind in FLAG_KINDS:
        asked = [w for w in wanted if w[0] == kind]
        if len(has(kind)) != len(asked):
            problems.append(f"{kind}: {len(has(kind))} decisions, {len(asked)} wanted")
        for _, position, word in asked:
            ok = False
            for d in decisions_at(result, int(position)):
                if kind not in d.flags:
                    continue
                if kind == "critical_override":
                    ok = ok or reference_form(result, d) == word
                else:
                    ok = ok or form(d.candidates[0].key) == word
            if not ok:
                problems.append(f"{kind}:{position}:{word} not found")
    return problems


def test_flag_mapper_accepts_and_rejects():
    srcs = ["la porta destra", "la porta sinistra", "la porta sinistra"]
    result = ROVER(policies=[Protect(CLASSES)]).combine(srcs, weights=[2.0, 1.5, 1.5])
    assert result.text == "la porta sinistra"
    assert flag_problems(result, "critical_disagreement;critical_override:2:destra") == []
    assert flag_problems(result, "critical_disagreement;critical_override:2:sinistra") == [
        "critical_override:2:sinistra not found"
    ]
    assert flag_problems(result, "critical_disagreement") == ["critical_override: 1 decisions, 0 wanted"]
    assert flag_problems(result, "") == [
        "critical_disagreement", "critical_override: 1 decisions, 0 wanted"
    ]
    assert flag_problems(result, "critical_disagreement;critical_override:1:destra") == [
        "critical_override:1:destra not found"
    ]


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_wanted_abstain_row_with_protect_flags_the_critical_slots(row):
    members = json.loads(row["members"])
    rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, policies=[Protect(CLASSES), Abstain()])
    result = rover.combine([m["text"] for m in members], weights=[m["weight"] for m in members])
    assert result.text == row["wanted_output"]
    wanted = "critical_disagreement" in row["wanted_flags"].split(";")
    assert any("critical_disagreement" in d.flags for d in result.decisions) == wanted


def test_wanted_file_has_critical_and_scorer_rows():
    assert [r["id"] for r in POLICY_ROWS] == [f"cr-0{i}" for i in range(1, 8)] + [
        f"sc-0{i}" for i in range(1, 8)
    ]


# Scores per scorer row, by slot index, written by hand from the note column of the row.
# A key that no member wrote is a key outside the candidates.
ROW_SCORES = {
    # note: "margherita 0.0, margarita -12.0"
    "sc-01": {1: {"margherita": 0.0, "margarita": -12.0}},
    # note: "scorer margin 2 under threshold 5": the scorer prefers margherita by 2
    "sc-02": {1: {"margherita": 0.0, "margarita": -2.0}},
    # note: "prefers the minority negation with margin 9": non 0.0, the empty word -9.0
    "sc-03": {0: {"non": 0.0, None: -9.0}},
    # note: "scorer margin 1": cosa wins over casa by 1
    "sc-04": {1: {"cosa": -2.0, "casa": -3.0}},
    # note: "prefers the empty word with margin 8"
    "sc-05": {4: {None: 0.0, "grazie": -8.0}},
    # note: "the scorer agrees with the vote": both rank colazione first
    "sc-06": {0: {"colazione": 0.0, "colazioni": -6.0}},
    # note: "ranks a spelling that no member wrote first ... best member word wins with margin 6":
    # margheritta (no member) 1.0, margherita 0.0, the other member spellings -6.0
    "sc-07": {1: {"margheritta": 1.0, "margherita": 0.0, "margarita": -6.0, "margerita": -6.0}},
}


def row_scorer(row_id):
    scores = ROW_SCORES[row_id]
    return lambda decision, network: scores.get(decision.index, {})


def run_row(row):
    members = json.loads(row["members"])
    policies = [Protect(CLASSES)]
    if row["kind"] == "scorer":
        policies.append(Blend(row_scorer(row["id"]), threshold=5.0, protect=CLASSES))
    rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, policies=policies)
    return rover.combine([m["text"] for m in members], weights=[m["weight"] for m in members])


@pytest.mark.parametrize("row", POLICY_ROWS, ids=[r["id"] for r in POLICY_ROWS])
def test_policy_row_output(row):
    assert run_row(row).text == row["wanted_output"]


@pytest.mark.parametrize(
    "row",
    POLICY_ROWS,
    ids=[r["id"] for r in POLICY_ROWS],
)
def test_policy_row_flags(row):
    assert flag_problems(run_row(row), row["wanted_flags"]) == []


# --- Protect ---------------------------------------------------------------

SIDE = ["la porta destra", "la porta sinistra", "la porta sinistra"]
SIDE_WEIGHTS = [2.0, 1.5, 1.5]  # sinistra 3.0 beats destra 2.0; source 0 is the heaviest


def side(policy, srcs=SIDE, weights=SIDE_WEIGHTS):
    return ROVER(policies=[policy]).combine(srcs, weights=weights)


def test_protect_flag_marks_the_vote_and_changes_nothing_else():
    result = side(Protect(CLASSES))
    assert result.text == "la porta sinistra"
    assert result.decisions[2].flags == {"critical_disagreement", "critical_override"}
    assert result.decisions[0].flags == set() and result.decisions[1].flags == set()


def test_protect_keep_anchor_switches_to_the_reference_cell():
    result = side(Protect(CLASSES, action="keep_anchor"))
    d = result.decisions[2]
    assert result.text == "la porta destra"
    assert (d.key, d.flags) == ("destra", {"critical_disagreement", "kept_anchor"})


def test_protect_keep_anchor_without_a_switch_still_flags_kept_anchor():
    # The vote already has the word of the anchor: no switch, and the decision is final.
    result = side(Protect(CLASSES, action="keep_anchor", anchor=1))
    assert result.text == "la porta sinistra"
    assert result.decisions[2].flags == {"critical_disagreement", "kept_anchor"}


def test_protect_abstain_masks_the_slot():
    result = side(Protect(CLASSES, action="abstain"))
    assert result.text == "la porta <?>"
    assert result.decisions[2].flags == {"critical_disagreement", "critical_override", "abstained"}
    assert result.decisions[2].key == "<?>"  # a mask has the mask value as its key


def test_protect_abstain_mask_equals_the_abstain_policy_mask():
    srcs = [[T("la"), T("destra", 1.0, 2.0)], [T("la"), T("sinistra", 1.5, 2.5)], [T("la"), T("sinistra")]]
    weights = [2.0, 1.5, 1.5]
    protect = ROVER(policies=[Protect(CLASSES, action="abstain")]).combine(srcs, weights=weights)
    abstain = ROVER(policies=[Abstain(min_margin=1.0)]).combine(srcs, weights=weights)
    assert protect.tokens[1] == abstain.tokens[1] == T("<?>", 1.0, 2.5)


def test_protect_reference_by_index_and_by_name():
    by_index = side(Protect(CLASSES, anchor=0))
    assert "critical_override" in by_index.decisions[2].flags
    assert "critical_override" not in side(Protect(CLASSES, anchor=1)).decisions[2].flags
    named = [Hypothesis.of(t, source=n) for t, n in zip(SIDE, ["m1", "m2", "m3"])]
    by_name = side(Protect(CLASSES, anchor="m1"), srcs=named)
    assert "critical_override" in by_name.decisions[2].flags
    assert "critical_override" not in side(Protect(CLASSES, anchor="m2"), srcs=named).decisions[2].flags
    kept = side(Protect(CLASSES, action="keep_anchor", anchor="m1"), srcs=named)
    assert kept.text == "la porta destra"


def test_protect_no_reference_cell_when_two_sources_share_the_top_weight():
    for action, text in (("flag", "la porta sinistra"), ("keep_anchor", "la porta sinistra"), ("abstain", "la porta <?>")):
        result = side(Protect(CLASSES, action=action), weights=[2.0, 2.0, 1.0])
        assert result.text == text
        flags = result.decisions[2].flags
        assert flags >= {"critical_disagreement"}
        assert not flags & {"critical_override", "kept_anchor"}


def test_protect_ignores_unprotected_and_single_candidate_slots():
    plain = ROVER(policies=[Protect(CLASSES)]).combine(["la porta rossa", "la porta blu", "la porta blu"])
    assert all(d.flags == set() for d in plain.decisions)
    agreed = ROVER(policies=[Protect(CLASSES)]).combine(["non fare", "non fare"])
    assert all(d.flags == set() for d in agreed.decisions)


def test_protect_classes_are_collections_or_predicates():
    assert _Protected(CLASSES).key("sette") and _Protected(CLASSES).key("12") and _Protected(CLASSES).key("senza")
    assert not _Protected(CLASSES).key("porta") and not _Protected(CLASSES).key(None)
    assert _Protected(CLASSES).key(Span(("la", "destra")))
    assert not _Protected(CLASSES).key(Span(("la", "porta")))
    assert _Protected({"list": ["x"], "tuple": ("y",)}).key("y")


def test_protect_unknown_action_and_anchor():
    with pytest.raises(ValueError):
        Protect(CLASSES, action="other")
    with pytest.raises(ValueError):
        side(Protect(CLASSES, anchor=9))
    with pytest.raises(ValueError):
        side(Protect(CLASSES, anchor="nobody"))


def test_protect_switch_takes_the_times_of_the_new_winner_rule_1():
    srcs = [[T("destra", 0.0, 1.0)], [T("sinistra", 1.0, 2.0)], [T("sinistra", 1.2, 2.2)]]
    result = side(Protect(CLASSES, action="keep_anchor"), srcs=srcs)
    assert result.tokens == [T("destra", 0.0, 1.0)]
    assert result.decisions[0].flags == {"critical_disagreement", "kept_anchor"}


def test_protect_switch_borrows_times_rule_2_and_keeps_the_new_flag():
    srcs = [[T("destra")], [T("sinistra", 1.0, 2.0)], [T("sinistra", 1.2, 2.2)]]
    result = side(Protect(CLASSES, action="keep_anchor"), srcs=srcs)
    assert result.tokens == [T("destra", 1.0, 2.0)]
    assert result.decisions[0].flags == {"critical_disagreement", "kept_anchor", "time_borrowed"}


def test_protect_switch_drops_the_time_flag_of_the_old_winner():
    srcs = [[T("destra", 0.0, 1.0)], [T("sinistra")], [T("sinistra")]]
    plain = ROVER().combine(srcs, weights=SIDE_WEIGHTS)
    assert plain.tokens == [T("sinistra", 0.0, 1.0)]
    assert plain.decisions[0].flags == {"time_borrowed"}
    result = side(Protect(CLASSES, action="keep_anchor"), srcs=srcs)
    assert result.tokens == [T("destra", 0.0, 1.0)]
    assert result.decisions[0].flags == {"critical_disagreement", "kept_anchor"}


# --- Blend -----------------------------------------------------------------


def scores_of(mapping):
    return lambda decision, network: mapping


def blend(srcs, mapping, weights=None, **kwargs):
    return ROVER(policies=[Blend(scores_of(mapping), **kwargs)]).combine(srcs, weights=weights)


def test_blend_breaks_a_tie_with_any_margin():
    result = blend(["a x", "a y"], {"x": -2.0, "y": -1.0})
    assert result.text == "a y"
    assert result.decisions[1].flags == {"tie", "scorer_tiebreak"}
    assert result.decisions[1].key == "y"
    assert blend(["a x", "a y"], {"x": -1.0, "y": -2.0}).text == "a x"
    assert blend(["a x", "a y"], {"x": -1.0, "y": -1.0}).text == "a x"  # equal scores: ranked first


def test_blend_tiebreak_needs_the_scored_best_among_the_top_weight():
    srcs = ["a x", "a y", "a z"]
    weights = [2.0, 2.0, 1.0]
    small = blend(srcs, {"x": -9.0, "y": -9.0, "z": -8.0}, weights)
    assert small.text == "a x" and small.decisions[1].flags == {"tie"}
    large = blend(srcs, {"x": -9.0, "y": -9.0, "z": -3.0}, weights)
    assert large.text == "a z" and large.decisions[1].flags == {"tie", "scorer_override"}


def test_blend_override_at_and_below_the_threshold():
    srcs = ["a x", "a x", "a y"]
    at = blend(srcs, {"y": 0.0, "x": -5.0})
    assert at.text == "a y" and at.decisions[1].flags == {"scorer_override"}
    assert blend(srcs, {"y": 0.0, "x": -4.9}).text == "a x"
    assert blend(srcs, {"y": 0.0, "x": -4.0}).decisions[1].flags == set()
    assert blend(srcs, {"y": 0.0, "x": -2.5}, threshold=2.0).text == "a y"


def test_blend_scorer_that_agrees_changes_nothing():
    result = blend(["a x", "a x", "a y"], {"x": 0.0, "y": -50.0})
    assert result.text == "a x" and result.decisions[1].flags == set()


def test_blend_blocks_a_protected_word_on_either_side():
    protect = {"negation": {"non"}}
    out = blend(["a non", "a", "a"], {"non": 0.0, None: -10.0}, protect=protect)
    assert out.text == "a" and out.decisions[1].flags == {"scorer_blocked"}
    inn = blend(["a non", "a non", "a"], {None: 0.0, "non": -10.0}, protect=protect)
    assert inn.text == "a non" and inn.decisions[1].flags == {"scorer_blocked"}
    free = blend(["a non", "a", "a"], {"non": 0.0, None: -10.0})
    assert free.text == "a non" and free.decisions[1].flags == {"scorer_override"}


def test_blend_ignores_a_scorer_key_outside_the_candidates():
    result = blend(["a x", "a x", "a y"], {"zzz": 100.0, "x": 0.0, "y": -1.0})
    assert result.text == "a x" and result.decisions[1].flags == set()
    only_outside = blend(["a x", "a x", "a y"], {"zzz": 100.0})
    assert only_outside.text == "a x" and only_outside.decisions[1].flags == set()


def test_blend_candidate_without_a_score_cannot_be_chosen():
    srcs = ["a y", "a y", "a x"]
    assert blend(srcs, {"y": -50.0}).text == "a y"
    assert blend(srcs, {}).text == "a y"


def test_blend_missing_score_of_the_vote_winner_counts_as_minus_infinity():
    result = blend(["a y", "a y", "a x"], {"x": -100.0})
    assert result.text == "a x" and result.decisions[1].flags == {"scorer_override"}


def test_blend_can_switch_to_null():
    result = blend(["a x", "a x", "a"], {None: 0.0, "x": -5.0})
    d = result.decisions[1]
    assert (result.text, d.key, d.tokens, d.flags) == ("a", None, (), {"scorer_override"})


def test_blend_switch_from_null_gives_tokens():
    result = blend(["a", "a", "a x"], {"x": 0.0, None: -7.0})
    assert result.text == "a x" and result.decisions[1].tokens == (T("x"),)


def test_blend_switch_takes_the_times_of_the_new_winner_rule_1():
    srcs = [[T("x", 0.0, 1.0)], [T("x", 0.0, 1.0)], [T("y", 5.0, 6.0)]]
    result = blend(srcs, {"y": 0.0, "x": -9.0})
    assert result.tokens == [T("y", 5.0, 6.0)]
    assert result.decisions[0].flags == {"scorer_override"}


def test_blend_switch_borrows_times_rule_2():
    srcs = [[T("x", 1.0, 2.0)], [T("x", 1.0, 2.0)], [T("y")]]
    result = blend(srcs, {"y": 0.0, "x": -9.0})
    assert result.tokens == [T("y", 1.0, 2.0)]
    assert result.decisions[0].flags == {"scorer_override", "time_borrowed"}


def test_blend_switch_drops_the_time_flag_of_the_old_winner():
    srcs = [[T("x")], [T("x")], [T("y", 5.0, 6.0)]]
    plain = ROVER().combine(srcs)
    assert plain.tokens == [T("x", 5.0, 6.0)] and plain.decisions[0].flags == {"time_borrowed"}
    result = blend(srcs, {"y": 0.0, "x": -9.0})
    assert result.tokens == [T("y", 5.0, 6.0)]
    assert result.decisions[0].flags == {"scorer_override"}


def test_policies_run_in_list_order_protect_before_blend():
    scores = {"destra": -20.0, "sinistra": 0.0}
    # The word that Protect keeps is final: a later Blend does not change it, with or without `protect`.
    kept_first = ROVER(policies=[Protect(CLASSES, action="keep_anchor"), Blend(scores_of(scores))])
    result = kept_first.combine(SIDE, weights=SIDE_WEIGHTS)
    assert result.text == "la porta destra"
    assert result.decisions[2].flags == {"critical_disagreement", "kept_anchor"}
    guarded = ROVER(policies=[Protect(CLASSES, action="keep_anchor"), Blend(scores_of(scores), protect=CLASSES)])
    assert guarded.combine(SIDE, weights=SIDE_WEIGHTS).text == "la porta destra"



def test_protect_keep_anchor_is_final_when_the_vote_already_has_the_anchor_word():
    # With weights 3, 1, 1 the vote is "destra", the word of the anchor: no switch. The word is still
    # the anchor's, so it is final, and the scorer that prefers "sinistra" does not change it.
    scores = {"destra": -20.0, "sinistra": 0.0}
    rover = ROVER(policies=[Protect(CLASSES, action="keep_anchor", anchor=0), Blend(scores_of(scores))])
    result = rover.combine(SIDE, weights=[3.0, 1.0, 1.0])
    assert result.text == "la porta destra"
    assert result.decisions[2].flags == {"critical_disagreement", "kept_anchor"}


def test_a_switch_under_split_merge_gives_plain_tokens():
    # The vote picks "porto" (3 against 2). The scorer switches to the joined value "portabagagli", whose
    # first supporter in merge order wrote "porta bagagli": the switch gives that source's own two words.
    sources = ["il porto", "il porto", "il porto", "il porta bagagli", "il portabagagli"]
    scorer = lambda decision, network: {"portabagagli": 10.0}
    result = SplitMergeROVER(policies=[Blend(scorer, threshold=1.0)]).combine(sources)
    assert result.text == "il porta bagagli"
    assert result.decisions[1].flags == {"scorer_override"}
    assert all(type(t) is Token for t in result.tokens)
    assert "split_merge" not in result.decisions[1].flags


def test_a_switch_to_an_untimed_joined_word_borrows_one_span_for_its_words():
    # The supporters of "portabagagli" have no times, so rule 2 borrows the span 1-2 of the heaviest
    # timed cell ("porto", weight 1.5); the two words of source 2 share it in equal parts.
    sources = [
        [Token("il", 0, 1), Token("porto", 1, 2)],
        [Token("il", 0, 1), Token("porto", 1, 2)],
        [Token("il"), Token("porta"), Token("bagagli")],
        [Token("il"), Token("portabagagli")],
    ]
    protect = Protect({"x": {"portabagagli", "porto"}}, action="keep_anchor")
    result = SplitMergeROVER(policies=[protect]).combine(sources, weights=[1.5, 1.5, 2.0, 0.5])
    decision = result.decisions[1]
    assert decision.tokens == (Token("porta", 1.0, 1.5), Token("bagagli", 1.5, 2.0))
    assert decision.flags == {"critical_disagreement", "kept_anchor", "time_borrowed"}


def test_a_later_policy_leaves_a_masked_decision_alone():
    classes = {"negation": {"non"}}
    policies = [Protect(classes, action="abstain"), Blend(lambda d, n: {None: 0.0, "non": -1.0}, protect=classes)]
    result = ROVER(policies=policies).combine(["a non", "a", "a"])
    assert result.text == "a <?>"
    # three equal weights: no heaviest source, so no reference and no critical_override
    assert result.decisions[1].flags == {"critical_disagreement", "abstained"}
    policies = [Abstain(min_agreement=0.9), Blend(lambda d, n: {"y": -1.0, "x": -0.999})]
    assert ROVER(policies=policies).combine(["a x", "a x", "a y"]).text == "a <?>"
    policies = [Abstain(), Protect({"side": {"destra", "sinistra"}}, action="keep_anchor", anchor=1)]
    assert ROVER(policies=policies).combine(["la destra", "la sinistra"]).text == "la <?>"


def test_blend_tie_rule_uses_the_two_largest_supports():
    # Ranked by confidence: x (weight 1), y (weight 1), z (weight 2). The two largest supports are 2 and 1,
    # so the slot is not a tie, and a score margin of 0.5 is under the threshold: no switch.
    sources = [
        Hypothesis((Token("a", conf=1.0), Token("x", conf=0.99))),
        Hypothesis((Token("a", conf=1.0), Token("y", conf=0.98))),
        Hypothesis((Token("a", conf=1.0), Token("z", conf=0.1)), weight=2),
    ]
    rover = AvgConfidenceROVER(policies=[Blend(lambda d, n: {"y": -1.0, "x": -1.5})])
    result = rover.combine(sources)
    assert result.text == "a x"
    assert "scorer_tiebreak" not in result.decisions[1].flags


def test_protect_on_empty_input():
    assert ROVER(policies=[Protect({"x": {"a"}})]).combine([]).text == ""


def test_protect_abstain_uses_its_mask():
    result = side(Protect(CLASSES, action="abstain", mask="[unk]"))
    assert result.text == "la porta [unk]"
    assert result.decisions[2].key == "[unk]"


def test_a_decision_kept_by_the_anchor_is_final():
    # Abstain keeps the anchor's "x" in the tied slot; a later Blend must not replace it.
    policies = [Abstain(outcome="keep_anchor", anchor=0), Blend(lambda d, n: {"y": 10.0, "x": 0.0}, threshold=1.0)]
    result = ROVER(policies=policies).combine(["a x", "a y"])
    assert result.text == "a x"
    assert result.decisions[1].flags == {"tie", "kept_anchor"}


def test_protect_reports_a_disagreement_on_a_final_decision_and_changes_nothing():
    policies = [Abstain(min_agreement=0.9), Protect({"negation": {"non"}}, action="keep_anchor", anchor=1)]
    result = ROVER(policies=policies).combine(["a non b", "a b", "a non b"])
    assert result.text == "a <?> b"
    assert result.decisions[1].flags == {"abstained", "critical_disagreement"}


def test_abstain_keep_anchor_on_empty_input():
    assert ROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)]).combine([]).text == ""


# A silent source in a gap slot is not a reference or an anchor there.

def silent_reference_hyps():
    # Source 0 is heaviest and silent over slots 1 to 6. Sources 1 and 2 split on slot 3: c against NOT.
    return [
        Hypothesis.of("x y", weight=3.0),
        Hypothesis.of("x a b c d e f y", weight=1.0),
        Hypothesis.of("x a b NOT d e f y", weight=1.0),
    ]


def disputed_slot(result):
    [decision] = [d for d in result.decisions if "critical_disagreement" in d.flags]
    assert decision.index == 3
    return decision


def test_protect_flag_with_a_silent_reference_does_not_override():
    rover = ROVER(gaps=MemberGaps(5), policies=[Protect({"neg": {"NOT"}})])
    result = rover.combine(silent_reference_hyps())
    assert result.text == "x a b c d e f y"
    assert disputed_slot(result).flags == {"critical_disagreement", "member_gap", "single_support", "tie"}


def test_protect_keep_anchor_with_a_silent_reference_keeps_the_vote():
    rover = ROVER(gaps=MemberGaps(5), policies=[Protect({"neg": {"NOT"}}, action="keep_anchor")])
    result = rover.combine(silent_reference_hyps())
    assert result.text == "x a b c d e f y"
    assert disputed_slot(result).flags == {"critical_disagreement", "member_gap", "single_support", "tie"}


def test_protect_abstain_with_a_silent_reference_still_masks():
    rover = ROVER(gaps=MemberGaps(5), policies=[Protect({"neg": {"NOT"}}, action="abstain")])
    result = rover.combine(silent_reference_hyps())
    assert result.text == "x a b <?> d e f y"
    assert disputed_slot(result).flags == {
        "abstained", "critical_disagreement", "member_gap", "single_support", "tie",
    }


def test_abstain_keep_anchor_with_a_silent_anchor_keeps_the_vote():
    rover = ROVER(gaps=MemberGaps(5), policies=[Abstain(outcome="keep_anchor", anchor=0)])
    result = rover.combine(silent_reference_hyps())
    assert result.text == "x a b c d e f y"
    slot = result.decisions[3]
    assert slot.flags == {"member_gap", "single_support", "tie"}
    assert slot.weight == 1.0


def test_a_name_must_match_one_source_among_the_kept_and_the_dropped():
    # LVROVER drops the first "x" (one token against two); the kept sources hold a second "x".
    hyps = [Hypothesis.of("q", source="x"), Hypothesis.of("a b", source="x"),
            Hypothesis.of("a c", source="m2"), Hypothesis.of("a b", source="m3")]
    with pytest.raises(ValueError, match="names 2 sources"):
        LVROVER(policies=[Abstain(outcome="keep_anchor", anchor="x")]).combine(hyps)


@pytest.mark.parametrize(
    "policy, text",
    [(Abstain(min_margin=0.01), "<?>"), (Protect({"w": ["a", "b"]}, action="keep_anchor", anchor=0), "a")],
)
def test_a_policy_reads_vote_weights_and_not_underflowed_scores(policy, text):
    # 501 sources say a and 500 say b; the posteriors underflow and b wins the vote
    words = ["a"] * 501 + ["b"] * 500
    assert BayesROVER([0.02] * 1000 + [0.022], policies=[policy])(words) == text


# --- the words of a network with a custom key ---


def folded(values):
    return " ".join(values).lower() if values else None


def negation(values):
    """One key for every negation."""
    if not values:
        return None
    word = " ".join(values).lower()
    return "NEG" if word in ("not", "no", "never") else word


def keyed(key, policy):
    return ROVER(aligner=ProgressiveAligner(key=key), policies=[policy])


LOUD = ["pain is NOT acute", "pain is now acute", "pain is now acute"]
LOUD_WEIGHTS = [2, 1.5, 1.5]
NOT_CLASSES = [{"negation": {"NOT"}}, {"negation": lambda v: v == "NOT"}]


@pytest.mark.parametrize("classes", NOT_CLASSES)
@pytest.mark.parametrize("key", [None, folded, negation])
def test_protect_reads_the_words_and_not_only_the_key(classes, key):
    flagged = keyed(key, Protect(classes)).combine(LOUD, LOUD_WEIGHTS)
    assert flagged.text == "pain is now acute"
    assert flagged.decisions[2].flags == {"critical_disagreement", "critical_override"}
    kept = keyed(key, Protect(classes, "keep_anchor")).combine(LOUD, LOUD_WEIGHTS)
    assert (kept.text, kept.decisions[2].flags) == ("pain is NOT acute", {"critical_disagreement", "kept_anchor"})
    masked = keyed(key, Protect(classes, "abstain")).combine(LOUD, LOUD_WEIGHTS)
    assert masked.text == "pain is <?> acute"
    assert "critical_override" in masked.decisions[2].flags


@pytest.mark.parametrize("classes", [{"n": {"not"}}, {"n": lambda v: v == "not"}])
def test_protect_still_reads_the_key(classes):
    # no source wrote "not"; the folded key is "not"
    result = keyed(folded, Protect(classes, "keep_anchor")).combine(LOUD, LOUD_WEIGHTS)
    assert result.text == "pain is NOT acute"


@pytest.mark.parametrize("classes", NOT_CLASSES)
def test_protect_with_a_custom_key_and_a_null_winner(classes):
    result = keyed(folded, Protect(classes, "keep_anchor")).combine(["is NOT", "is", "is"], LOUD_WEIGHTS)
    assert ROVER(aligner=ProgressiveAligner(key=folded))(["is NOT", "is", "is"], LOUD_WEIGHTS) == "is"
    assert result.text == "is NOT"
    # the other way round: the vote has the protected word, and the reference is silent on it
    result = keyed(folded, Protect(classes)).combine(["is", "is NOT", "is NOT"], LOUD_WEIGHTS)
    assert result.text == "is NOT"
    assert result.decisions[1].flags == {"critical_disagreement", "critical_override"}


def test_protect_finds_the_protected_form_of_any_supporter():
    # "not" and "NOT" are one candidate with 2 + 1; "now" has 3.5. The last source alone wrote the listed form.
    result = keyed(folded, Protect({"n": {"NOT"}})).combine(["not", "now", "NOT"], [2, 3.5, 1])
    assert result.text == "now"
    assert result.decisions[0].flags == {"critical_disagreement"}


def test_keep_anchor_does_not_lose_the_protected_form_of_the_reference_to_a_heavier_form():
    # The candidate "not" has the forms NOT (2) and not (1.5 + 1.5); "now" has 5.4 in four sources.
    sources, weights = ["NOT", "not", "not"] + ["now"] * 4, [2, 1.5, 1.5] + [1.35] * 4
    assert keyed(folded, Protect({"n": {"NOT"}})).combine(sources, weights).text == "now"
    kept = keyed(folded, Protect({"n": {"NOT"}}, "keep_anchor")).combine(sources, weights)
    assert (kept.text, kept.decisions[0].key) == ("NOT", "not")
    # the vote already has the candidate of the reference, in the other form
    kept = keyed(folded, Protect({"n": {"NOT"}}, "keep_anchor")).combine(["NOT", "not", "not", "now"], [2, 1.5, 1.5, 1])
    assert (kept.text, kept.decisions[0].flags) == ("NOT", {"critical_disagreement", "kept_anchor"})


def test_protect_when_the_key_puts_a_protected_and_another_word_in_one_candidate():
    def first(values):
        return values[0][:2].lower() if values else None

    sources = ["is NOT", "is now", "is now"]
    plain = ROVER(aligner=ProgressiveAligner(key=first)).combine(sources, LOUD_WEIGHTS)
    assert (plain.text, len(plain.decisions[1].candidates)) == ("is now", 1)
    flagged = keyed(first, Protect({"n": {"NOT"}})).combine(sources, LOUD_WEIGHTS)
    assert flagged.decisions[1].flags == {"critical_disagreement"}
    kept = keyed(first, Protect({"n": {"NOT"}}, "keep_anchor")).combine(sources, LOUD_WEIGHTS)
    assert kept.text == "is NOT"
    # all forms are protected: the key says that they are one word, and nothing is in dispute
    agreed = keyed(folded, Protect({"n": lambda v: v.lower() == "not"}, "abstain")).combine(["NOT", "not", "not"])
    assert (agreed.text, agreed.decisions[0].flags) == ("not", set())


@pytest.mark.parametrize("classes", NOT_CLASSES)
@pytest.mark.parametrize("key", [None, folded, negation])
def test_blend_blocks_a_protected_word_under_a_custom_key(classes, key):
    of = key or (lambda values: values[0])
    against = Blend(lambda d, net: {of(("now",)): 9.0, of(("NOT",)): 0.0}, protect=classes)
    result = keyed(key, against).combine(["is NOT", "is NOT", "is now"])
    assert (result.text, result.decisions[1].flags) == ("is NOT", {"scorer_blocked"})
    towards = Blend(lambda d, net: {of(("now",)): 0.0, of(("NOT",)): 9.0}, protect=classes)
    result = keyed(key, towards).combine(["is now", "is now", "is NOT"])
    assert (result.text, result.decisions[1].flags) == ("is now", {"scorer_blocked"})


def test_blend_blocks_the_removal_of_a_protected_word_under_a_custom_key():
    remove = Blend(lambda d, net: {None: 9.0, "not": 0.0}, protect={"n": {"NOT"}})
    result = keyed(folded, remove).combine(["is NOT", "is NOT", "is"])
    assert (result.text, result.decisions[1].flags) == ("is NOT", {"scorer_blocked"})


def test_protect_sees_a_protected_word_that_a_join_hides():
    # "can not" joins to "cannot", the word of the second source; "can" outvotes both
    sources = ["we can not go", "we cannot go", "we can go", "we can go"]
    rover = SplitMergeROVER(policies=[Protect({"negation": {"not"}})])
    result = rover.combine(sources, weights=[1, 1, 1.5, 1.5])
    assert result.text == "we can go"
    assert "critical_disagreement" in result.decisions[1].flags


# --- a protected word that the class left out of the candidates ---

NOT = {"n": {"NOT"}}


def lv(action="flag", classes=NOT, sources=("a b", "a b", "x NOT"), **kwargs):
    return LVROVER(policies=[Protect(classes, action, **kwargs)]).combine(list(sources))


@pytest.mark.parametrize("classes", [NOT, {"n": lambda v: v == "NOT"}])
def test_protect_flags_a_protected_word_that_lvrover_left_off_its_path(classes):
    # "x" loses slot 0, so the "NOT" of the same source is no candidate of slot 1.
    plain = LVROVER().combine(["a b", "a b", "x NOT"])
    assert [c.key for c in plain.decisions[1].candidates] == ["b"]
    result = lv(classes=classes)
    assert (result.text, [d.flags for d in result.decisions]) == ("a b", [set(), {"critical_disagreement"}])


def test_protect_actions_on_a_word_that_is_no_candidate():
    # source 2 is the reference and its cell is no candidate: there is no reference cell, and the text stays
    kept = lv("keep_anchor", anchor=2, sources=("a b", "a b", "x NOT", "a b"))
    assert (kept.text, kept.decisions[1].flags) == ("a b", {"critical_disagreement"})
    # source 0 is the reference, and the vote has its word
    kept = lv("keep_anchor", anchor=0)
    assert (kept.text, kept.decisions[1].flags) == ("a b", {"critical_disagreement", "kept_anchor"})
    masked = lv("abstain")
    assert (masked.text, masked.decisions[1].flags) == ("a <?>", {"critical_disagreement", "abstained"})


def test_protect_flags_a_protected_reject_character():
    rover = ISRIVote(reject="~", policies=[Protect({"mark": {"~"}})])
    result = rover.combine(["ab", "ab", "a~"])
    assert (result.text, [d.flags for d in result.decisions]) == ("ab", [set(), {"critical_disagreement"}])
    # all sources gave the reject character, so it is the output
    assert [d.flags for d in rover.combine(["a~", "a~"]).decisions] == [set(), set()]


@pytest.mark.parametrize("engine", [TagPairROVER, WPDVROVER])
def test_protect_flags_a_protected_tag_that_the_model_scores_zero(engine):
    rover = engine(policies=[Protect({"verb": {"V"}})]).fit([["N N", "V N"]], ["N N"])
    result = rover.combine(["N N", "N V"])
    assert result.text == "N N"
    assert [d.flags & {"critical_disagreement"} for d in result.decisions] == [set(), {"critical_disagreement"}]


def test_protect_gives_no_sign_for_a_silent_source_or_a_word_that_the_output_holds():
    # the member gap of source 2 is no cell with a word
    result = ROVER(gaps=MemberGaps(1), policies=[Protect(NOT)]).combine(["a b", "a b", "a"])
    assert [d.flags & {"critical_disagreement"} for d in result.decisions] == [set(), set()]
    # slot 1 has the candidates b and c, and the judge puts the word of the last source back before Protect runs
    judge = Arbitrate(lambda span: ("NOT",), min_margin=0.4)
    result = LVROVER(policies=[judge, Protect(NOT)]).combine(["a b", "a b", "a c", "x NOT"])
    assert (result.text, result.decisions[1].flags) == ("a NOT", {"arbitrated"})


def test_blend_does_not_see_a_word_that_is_no_candidate():
    # slot 1 has the candidates b and c; "NOT" lost its place in the vote, and the scorer takes nothing away
    sources = ["a b", "a b", "a c", "x NOT"]
    scorer = lambda d, net: {"b": 0.0, "c": 9.0}
    result = LVROVER(policies=[Blend(scorer, protect=NOT)]).combine(sources)
    assert (result.text, result.decisions[1].flags) == ("a c", {"scorer_override"})
    result = LVROVER(policies=[Protect(NOT), Blend(scorer, protect=NOT)]).combine(sources)
    assert result.decisions[1].flags == {"critical_disagreement", "scorer_override"}


# --- the words that a join hides inside one candidate ---

DENIAL = {"n": {"not"}}


def joined(sources, weights, action="flag", classes=DENIAL, engine=None, **kwargs):
    options = {} if engine is None else engine
    return SplitMergeROVER(policies=[Protect(classes, action, **kwargs)], **options).combine(sources, weights)


@pytest.mark.parametrize("classes", [DENIAL, {"n": lambda v: v == "not"}])
@pytest.mark.parametrize("align21", [False, True])
def test_protect_flags_a_protected_word_inside_a_joined_candidate(align21, classes):
    sources, weights, engine = ["is not able", "is notable", "is notable"], [2, 1.5, 1.5], {"align21": align21}
    plain = SplitMergeROVER(align21=align21).combine(sources, weights)
    assert (plain.text, len(plain.decisions[1].candidates)) == ("is notable", 1)
    flagged = joined(sources, weights, "flag", classes, engine)
    assert (flagged.text, flagged.decisions[1].flags) == ("is notable", {"joined", "critical_disagreement"})
    kept = joined(sources, weights, "keep_anchor", classes, engine)
    assert (kept.text, kept.decisions[1].flags) == ("is not able", {"critical_disagreement", "kept_anchor"})
    masked = joined(sources, weights, "abstain", classes, engine)
    assert (masked.text, masked.decisions[1].flags) == ("is <?>", {"critical_disagreement", "abstained"})


@pytest.mark.parametrize("sources, weights, anchor", [
    (["is not able", "is notable", "is notable", "is now"], [2, 1.5, 1.5, 1], "heaviest"),
    (["is not able", "is notable", "is now", "is now", "is now"], [1, 1.5, 1, 1, 1], 0),
])
def test_keep_anchor_keeps_the_protected_word_of_a_joined_anchor(sources, weights, anchor):
    kept = joined(sources, weights, "keep_anchor", anchor=anchor)
    assert (kept.text, kept.decisions[1].flags) == ("is not able", {"critical_disagreement", "kept_anchor"})


def test_a_joined_candidate_is_in_dispute_also_when_the_output_keeps_the_word():
    result = joined(["can not", "can not", "cannot"], [1, 1, 1])
    assert (result.text, result.decisions[0].flags) == ("can not", {"joined", "split_merge", "critical_disagreement"})
    # the listed word is the joined one, and the output is the split form
    result = joined(["can not", "can not", "cannot"], [1, 1, 1], classes={"n": {"cannot"}})
    assert (result.text, "critical_disagreement" in result.decisions[0].flags) == ("can not", True)
    # both forms hold a protected word, and they are not the same word
    both = {"n": {"not", "notable"}}
    result = joined(["not able", "notable", "notable"], [2, 1.5, 1.5], "keep_anchor", both)
    assert (result.text, result.decisions[0].flags) == ("not able", {"critical_disagreement", "kept_anchor"})


def test_protect_flags_a_spelling_that_comes_from_another_slot():
    # Slot 0 has one candidate, and its three sources wrote "not able". The last source is silent there. It has
    # "notable" four times in later slots, and the heavier spelling of the whole text goes to every slot.
    sources = ["not able p q r s"] * 3 + ["p q r s notable notable notable notable"]
    engine = {"gaps": MemberGaps(1)}
    first = SplitMergeROVER(**engine).combine(sources).decisions[0]
    assert ([t.value for t in first.tokens], [c.sources for c in first.candidates]) == (["notable"], [(0, 1, 2)])
    result = joined(sources, None, engine=engine)
    assert "critical_disagreement" in result.decisions[0].flags
    result = joined(sources, None, "keep_anchor", engine=engine, anchor=0)
    assert result.text.startswith("not able p q r s")


def test_protect_flags_a_word_that_the_spelling_of_another_slot_splits():
    # Only source 0 wrote a word in the slot, "notable". The heavier spelling of the whole text is "not able".
    sources = ["not able not able a notable", "now not able a", "now a b a", "not able b a"]
    weights, engine, classes = [1.5, 3, 2, 1], {"gaps": MemberGaps(1)}, {"n": {"not", "notable"}}
    last = SplitMergeROVER(**engine).combine(sources, weights).decisions[-1]
    assert ([t.value for t in last.tokens], [c.sources for c in last.candidates]) == (["not", "able"], [(0,)])
    result = joined(sources, weights, "flag", classes, engine)
    assert "critical_disagreement" in result.decisions[-1].flags
    result = joined(sources, weights, "keep_anchor", classes, engine, anchor=0)
    assert [t.value for t in result.decisions[-1].tokens] == ["notable"]


def test_a_convention_puts_two_written_words_in_one_candidate():
    # the table gives the same words to both sources, so "not" is in no dispute
    table = {"convention": {"cannot": "can not"}}
    result = joined(["can not", "cannot"], None, engine=table)
    assert (result.text, result.decisions[0].flags) == ("can not", {"joined", "convention"})
    # the table takes the listed word out of the text
    result = joined(["cannot", "cannot"], None, classes={"n": {"cannot"}}, engine=table)
    assert (result.text, result.decisions[0].flags) == ("can not", {"convention", "critical_disagreement"})
    # the output keeps the listed canonical word, and one source wrote another word
    result = joined(["dr", "doctor"], None, classes={"n": {"doctor"}}, engine={"convention": {"dr": "doctor"}})
    assert (result.text, result.decisions[0].flags) == ("doctor", {"convention"})


# --- a key: its own values, None, and two protected forms ---


def test_a_protected_key_makes_its_forms_one_word():
    # one source wrote the listed "not", two wrote "NOT", and the key "not" is listed: no dispute
    result = keyed(folded, Protect({"n": {"not"}}, "abstain")).combine(["not", "NOT", "NOT"])
    assert (result.text, result.decisions[0].flags) == ("NOT", set())


def test_keep_anchor_does_not_take_an_unprotected_form_of_the_reference():
    # the reference wrote "uh", which the key puts with "NOT"; the output form is "NOT"
    def key(values):
        return "k" if values in (("uh",), ("NOT",)) else default_key(values)

    result = keyed(key, Protect({"n": {"NOT"}}, "keep_anchor")).combine(["uh", "NOT", "NOT"], LOUD_WEIGHTS)
    assert (result.text, result.decisions[0].flags) == ("NOT", {"critical_disagreement", "kept_anchor"})


def test_keep_anchor_takes_the_protected_form_that_the_reference_wrote():
    # "NOT" and "NO" are both listed, and the heavier form is "NO"; "now" makes the dispute
    sources, weights = ["NOT", "NO", "NO", "now"], [2, 1.5, 1.5, 1]
    listed = {"n": {"NOT", "NO"}}
    assert keyed(negation, Protect(listed)).combine(sources, weights).text == "NO"
    result = keyed(negation, Protect(listed, "keep_anchor")).combine(sources, weights)
    assert (result.text, result.decisions[0].flags) == ("NOT", {"critical_disagreement", "kept_anchor"})


@pytest.mark.parametrize("sources", [["a NOT", "a b", "a b"], ["a NOT", "a", "a"]])
def test_keep_anchor_is_not_set_on_a_protected_word_with_the_key_none(sources):
    def key(values):
        return None if values == ("NOT",) else default_key(values)

    vote = ROVER(aligner=ProgressiveAligner(key=key)).combine(sources, LOUD_WEIGHTS)
    result = keyed(key, Protect(NOT, "keep_anchor")).combine(sources, LOUD_WEIGHTS)
    assert result.text == vote.text
    assert "critical_disagreement" in result.decisions[1].flags
    assert "kept_anchor" not in result.decisions[1].flags


@pytest.mark.parametrize("classes", [{"n": {"NOT"}, "side": {"left"}}, {"side": {"left"}, "n": {"NOT"}}])
def test_a_word_that_is_no_candidate_is_tested_against_every_class(classes):
    assert lv(classes=classes).decisions[1].flags == {"critical_disagreement"}


def test_keep_anchor_tests_the_form_of_the_reference_against_every_class():
    classes = {"side": {"left"}, "n": {"not"}}
    kept = joined(["is not able", "is notable", "is notable"], [2, 1.5, 1.5], "keep_anchor", classes)
    assert kept.text == "is not able"


# --- Protect and Result.lost_words -------------------------------------------

DENY = {"n": {"not"}}


def casefold_key(values):
    return " ".join(values).casefold() or None


@pytest.mark.parametrize("action", ["flag", "keep_anchor", "abstain"])
def test_lost_words_names_the_dropped_source_and_the_word(action):
    # LVROVER keeps the two sources of 3 tokens and drops the source of 4 tokens
    sources = ["we can go", "we can go", Hypothesis.of("we can not go", source="m3")]
    result = LVROVER(policies=[Protect(DENY, action=action)]).combine(sources)
    assert (result.text, result.lost_words) == ("we can go", (("m3", "not"),))
    assert result.to_dict()["lost_words"] == [["m3", "not"]]


def test_a_source_without_a_name_has_its_index_after_the_kept_sources():
    # the dropped source is the first of the caller, and the third after the two kept sources
    result = LVROVER(policies=[Protect(DENY)]).combine(["we can not go", "we can go", "we can go"])
    assert result.lost_words == ((2, "not"),)


def test_lost_words_counts_each_time_a_source_wrote_the_word():
    kept = "it is not red and it can go"
    result = LVROVER(policies=[Protect(DENY)]).combine([kept, kept, "it is not red and it can not go"])
    assert result.lost_words == ((2, "not"),)


@pytest.mark.parametrize("sources", [
    ["we do not go", "we do not go", "we do not go now"],  # the output holds the word
    ["we can go", "we can go", "we can go now"],  # the dropped source wrote no protected word
    ["we can not go", "we can not go", "we can not go"],
])
def test_lost_words_is_empty_when_the_output_holds_the_words(sources):
    assert LVROVER(policies=[Protect(DENY)]).combine(sources).lost_words == ()


def test_lost_words_is_empty_when_keep_anchor_brings_the_word_back():
    protect = Protect(DENY, action="keep_anchor", anchor=1)
    result = LVROVER(policies=[protect]).combine(["we do go", "we not go", "we do not go"])
    assert (result.text, result.lost_words) == ("we not go", ())
    nbest = NBestList(["we do go", "we do not go"], [[0.0], [-10000.0]], source="c")
    lists = [NBestList(["we do go"], [[0.0]], source="a"), NBestList(["we not go"], [[0.0]], source="b"), nbest]
    result = NBestROVER(policies=[Protect(DENY, action="keep_anchor", anchor="b#1")]).combine(lists)
    assert (result.text, result.lost_words) == ("we not go", ())


@pytest.mark.parametrize("action", ["flag", "abstain"])
def test_a_flagged_decision_accounts_for_the_word_that_it_disputes(action):
    # slot 1 has "not" against "b": the decision is flagged, also when the mask replaces it
    result = LVROVER(policies=[Protect(DENY, action=action)]).combine(["a not x", "a b x", "a not x y"])
    assert (result.decisions[1].flags >= {"critical_disagreement"}, result.lost_words) == (True, ())
    # a second "not" of the dropped source has no flagged decision
    result = LVROVER(policies=[Protect(DENY, action=action)]).combine(["a not x", "a b x", "a not x not"])
    assert result.lost_words == ((2, "not"),)


def test_lost_words_counts_the_key_of_each_output_token():
    # the class holds only "NOT", the output holds "not", and the key makes them one word
    rover = NBestROVER(aligner=ProgressiveAligner(key=casefold_key), policies=[Protect({"n": {"NOT"}})])
    nbest = NBestList(["we can not go", "we can NOT go"], [[0.0], [-10000.0]])
    result = rover.combine([nbest])
    assert (result.text, result.lost_words) == ("we can not go", ())


def test_protect_on_a_chunk_adds_no_word_of_a_whole_source():
    sources = ["a b not c d e", "a b not c d e", "a b not c d e f"]
    result = LVROVER().combine(sources)
    chunks = result.chunks(2)
    assert [c.text for c in chunks] == ["a b", "not c", "d e"]
    for chunk in chunks:
        Protect(DENY)(chunk)
    assert [c.lost_words for c in chunks] == [(), (), ()]


def test_a_chunk_does_not_copy_the_lost_words_of_the_result():
    result = LVROVER(policies=[Protect(DENY)]).combine(["a b", "a b", "a not b"])
    assert result.lost_words == ((2, "not"),)
    assert [c.lost_words for c in result.chunks(1)] == [(), ()]


def test_lost_words_holds_a_character_that_isrivote_did_not_vote():
    # the region "c9" ends at its first round, where two sources of three have no character
    result = ISRIVote(policies=[Protect({"d": {"9"}})]).combine(["ab", "ab", "abc9"])
    assert (result.text, result.lost_words) == ("ab", ((2, "9"),))


def test_lost_words_holds_a_word_that_has_no_key():
    def key(values):
        return None if values == ("not",) else default_key(values)

    result = ROVER(aligner=ProgressiveAligner(key=key), policies=[Protect(DENY)]).combine(["a not", "a not"])
    assert (result.text, result.lost_words) == ("a", ((0, "not"), (1, "not")))


def test_a_word_of_the_convention_table_counts_once():
    rover = SplitMergeROVER(convention={"gonna": "going to"}, policies=[Protect({"p": {"to"}})])
    result = rover.combine(["going to go", "going to go"])
    assert (result.text, result.lost_words) == ("going to go", ())


def test_two_protects_add_their_words_once():
    policies = [Protect(DENY), Protect({"m": {"not", "may"}})]
    result = LVROVER(policies=policies).combine(["we go", "we go", "we may not go"])
    assert result.lost_words == ((2, "not"), (2, "may"))


def test_a_name_that_two_sources_share_gives_the_index():
    # both systems have no name, so both second hypotheses are "#2": the indexes come after the two kept ones
    lists = [NBestList(["we go", "we not go"], [[0.0], [-10000.0]]) for _ in range(2)]
    assert NBestROVER(policies=[Protect(DENY)]).combine(lists).lost_words == ((2, "not"), (3, "not"))
