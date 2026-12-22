from __future__ import annotations

import pytest

from pyrover import ROVER, SplitMergeROVER


# Ten invented one-slot cases. Each source says one of two variants; no engine
# may fold the variants into a third form or discard the losing said form.
CASES = [
    ("colour", "color", "colour"),
    ("gray", "grey", "gray"),
    ("e-mail", "email", "e-mail"),
    ("New", "new", "New"),
    ("cat", "kat", "cat"),
    ("phone", "fone", "phone"),
    ("theatre", "theater", "theatre"),
    ("centre", "center", "centre"),
    ("begin", "start", "begin"),
    ("quick", "fast", "quick"),
]


@pytest.mark.parametrize("engine_class", [ROVER, SplitMergeROVER])
@pytest.mark.parametrize("first, variant, winner", CASES)
def test_a_said_variant_is_never_folded(engine_class, first, variant, winner):
    texts = [first, first, variant]

    result = engine_class().combine(texts)

    assert result.text == winner
    assert len(result.decisions) == 1
    decision = result.decisions[0]
    assert decision.key == winner
    assert {candidate.key for candidate in decision.candidates} == {first, variant}
    assert not decision.flags & {"convention", "split_merge", "joined", "unproposed"}


@pytest.mark.parametrize("texts, winner", [(["a lot", "a lot", "alot"], "a lot"), (["alot", "alot", "a lot"], "alot")])
def test_rover_never_folds_a_word_boundary(texts, winner):
    result = ROVER().combine(texts)

    assert result.text == winner
    keys = {candidate.key for decision in result.decisions for candidate in decision.candidates}
    assert keys - {None} == {"a", "lot", "alot"}
    assert not any(decision.flags & {"convention", "split_merge", "joined", "unproposed"} for decision in result.decisions)


@pytest.mark.parametrize(
    "texts, winner, flags",
    [
        (["a lot", "a lot", "alot"], "a lot", {"joined", "split_merge"}),
        (["alot", "alot", "a lot"], "alot", {"joined"}),
    ],
)
def test_split_merge_joins_a_word_boundary_and_writes_the_heavier_form(texts, winner, flags):
    """The join is the design of the class: docs/algorithms/SplitMergeROVER.md, Part 1."""
    result = SplitMergeROVER().combine(texts)

    assert result.text == winner
    (decision,) = result.decisions
    assert [candidate.key for candidate in decision.candidates] == ["alot"]
    assert decision.flags & {"convention", "split_merge", "joined", "unproposed"} == flags
