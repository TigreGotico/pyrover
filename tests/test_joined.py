from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyrover import ROVER, Blend, Hypothesis, SplitMergeROVER
from pyrover.network import Span
from pyrover.voting import MinRiskVoter

DATA = Path(__file__).parent / "data" / "wanted_cases.tsv"
JOINED_ROWS = ("sm-02", "sm-04", "sm-07", "nd-07")


def members(texts):
    return [Hypothesis.of(t, source=str(i), weight=1.0) for i, t in enumerate(texts)]


def test_align21_risk_joins_the_two_words_without_space():
    # Slot 1 holds the candidates portabagagi, portabagaglo, portabagaglia, portabagagl and the
    # Span (porta, bagagli). With mbr=0.5 the risk of a candidate is 2 + 0.5 * (sum of edit distances
    # to the other four); the tails after the common prefix "portabagag" are i, lo, lia, l.
    # join="": "portabagagli" is at 1 from i, lo, lia and l, so its sum is 4 and its score -4.
    #          The best other one is portabagagl: 1 + 1 + 2 + 1 = 5, score -4.5.
    # join=" ": "porta bagagli" is one edit farther from each: sum 8, score -6.
    #           portabagagl: 1 + 1 + 2 + 2 = 6, score -5, and it wins.
    texts = ["il portabagagi", "il portabagaglo", "il portabagaglia", "il porta bagagli", "il portabagagl"]
    tie = ("score", "vote_weight", "length", "text")
    rover = SplitMergeROVER(align21=True, mbr=0.5)
    assert rover.voter.join == ""
    assert rover.combine(members(texts)).text == "il porta bagagli"
    rover.voter = MinRiskVoter(0.5, 1.0, tie_break=tie, join=" ")
    assert rover.combine(members(texts)).text == "il portabagagl"


def test_align21_false_keeps_the_space_join():
    assert SplitMergeROVER(mbr=0.5).voter.join == " "
    assert SplitMergeROVER(align21=True).voter.__class__.__name__ == "FrequencyVoter"


def test_join_changes_nothing_for_keys_that_are_not_span():
    texts = ["a casa blu", "a cosa blu", "a caso bl", "a casa rossa", "a mela blu"]
    a = ROVER(voter=MinRiskVoter(0.5)).combine(members(texts))
    b = ROVER(voter=MinRiskVoter(0.5, join="")).combine(members(texts))
    assert a.text == b.text
    assert [[c.score for c in d.candidates] for d in a.decisions] == [
        [c.score for c in d.candidates] for d in b.decisions
    ]


def wanted(ids):
    with DATA.open(newline="") as handle:
        return [r for r in csv.DictReader(handle, delimiter="\t") if r["id"] in ids]


@pytest.mark.parametrize("row", wanted(JOINED_ROWS), ids=lambda r: r["id"])
def test_wanted_rows_flag_joined_on_the_named_slot(row):
    texts = [m["text"] for m in json.loads(row["members"])]
    slot = int(row["wanted_flags"].split(":")[1])
    result = SplitMergeROVER(mbr=0.5, null_penalty=0.8).combine(members(texts))
    assert result.text == row["wanted_output"]
    assert [d.index for d in result.decisions if "joined" in d.flags] == [slot]


def test_split_form_without_join_support_has_no_joined():
    result = SplitMergeROVER().combine(members(["il porta bagagli"] * 3))
    assert result.text == "il porta bagagli"
    assert not any("joined" in d.flags for d in result.decisions)


def test_align21_two_token_cell_flags_joined():
    # no source wrote portabagagli, so nothing is pre-joined: the 2:1 move gives the cell of two tokens
    texts = ["il portabagagi", "il porta bagagli", "il porta bagagli"]
    result = SplitMergeROVER(align21=True).combine(members(texts))
    assert result.text == "il porta bagagli"
    assert result.decisions[1].key == Span(("porta", "bagagli"))
    assert [d.index for d in result.decisions if "joined" in d.flags] == [1]


def test_policy_switch_drops_joined():
    texts = ["il portabagagli", "il portabagagli", "il porta bagagli", "il portabagaglio"]
    assert "joined" in SplitMergeROVER().combine(members(texts)).decisions[1].flags
    result = SplitMergeROVER().combine(members(texts))
    Blend(lambda d, n: {"portabagaglio": 9.0, "portabagagli": 0.0}, threshold=5.0)(result)
    assert result.decisions[1].key == "portabagaglio"
    assert "scorer_override" in result.decisions[1].flags
    assert "joined" not in result.decisions[1].flags


def test_a_one_token_respelling_of_the_table_is_not_a_join():
    result = SplitMergeROVER(convention={"e-mail": "email"}).combine(["send e-mail now"] * 3)
    assert result.text == "send email now"
    assert result.decisions[1].flags == {"convention"}


def test_a_two_token_entry_of_the_table_is_a_join():
    result = SplitMergeROVER(convention={"e mail": "email"}).combine(["send e mail now"] * 3)
    assert result.text == "send email now"
    assert result.decisions[1].flags == {"convention", "joined"}
