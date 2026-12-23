import math

import pytest

from pyrover import AcousticROVER, ROVER
from pyrover.voting import AcousticVoter


def table_scorer(table, calls=None):
    """Scores by the form of each candidate; None for a form missing from the table."""

    def scorer(candidates, slot, net):
        if calls is not None:
            calls.append(len(candidates))
        return [table.get(c.key) for c in candidates]

    return scorer


def test_acoustic_score_overrides_the_majority():
    # b: 0.5 * 1/3 + 0.5 / (1 + e^-2) = 0.607065; x: 0.5 * 2/3 + 0.5 * e^-2 / (1 + e^-2) = 0.392935
    calls = []
    result = AcousticROVER(table_scorer({"b": 0.0, "x": -2.0}, calls), alpha=0.5).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a b c"
    assert calls == [2]  # only the slot where the members disagree
    assert result.decisions[1].score == pytest.approx(0.5 / 3 + 0.5 / (1 + math.exp(-2)))


def test_alpha_one_is_the_plain_vote():
    calls = []
    result = AcousticROVER(table_scorer({"b": 0.0, "x": -9.0}, calls), alpha=1.0).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a x c"
    assert calls == []


def test_alpha_direction_selects_the_expected_candidate():
    sources = ["a b c", "a x c", "a x c"]
    scorer = table_scorer({"b": 0.0, "x": -2.0})
    assert AcousticROVER(scorer, alpha=0.9).combine(sources).text == "a x c"
    assert AcousticROVER(scorer, alpha=0.1).combine(sources).text == "a b c"


def test_small_margin_backs_off_to_the_vote():
    rover = AcousticROVER(table_scorer({"b": 0.0, "x": -2.0}), alpha=0.5, margin=3.0)
    assert rover.combine(["a b c", "a x c", "a x c"]).text == "a x c"


def test_missing_score_backs_off_to_the_vote():
    assert AcousticROVER(table_scorer({"b": 0.0}), alpha=0.0).combine(["a b c", "a x c", "a x c"]).text == "a x c"
    assert AcousticROVER(lambda c, s, n: None, alpha=0.0).combine(["a b c", "a x c", "a x c"]).text == "a x c"


def test_temperature_flattens_the_acoustic_share():
    # T = 100: b gets 0.5 * 1/3 + 0.5 / (1 + e^-0.02) = 0.419167, below x (0.580833)
    rover = AcousticROVER(table_scorer({"b": 0.0, "x": -2.0}), alpha=0.5, temperature=100.0)
    assert rover.combine(["a b c", "a x c", "a x c"]).text == "a x c"


def test_null_first_keeps_a_word_that_the_audio_holds():
    # word class: 0.5 * 1/3 + 0.5 / (1 + e^-1) = 0.532196 > 0.5; the plain vote drops b (null 2 of 3)
    sources = ["a b c", "a c", "a c"]
    assert ROVER().combine(sources).text == "a c"
    rover = AcousticROVER(table_scorer({"b": 0.0, None: -1.0}), alpha=0.5, null_first=True)
    result = rover.combine(sources)
    assert result.text == "a b c"
    assert result.decisions[1].score == pytest.approx(0.5 / 3 + 0.5 / (1 + math.exp(-1)))


def test_null_first_then_the_word_choice():
    # null against x (best word): word class 0.5 * 0.5 + 0.5 / (1 + e^-3) = 0.726287, null 0.273713
    # words: b 0.5 * 0.5 + 0.5 * 0.268941 = 0.384471; x 0.25 + 0.5 * 0.731059 = 0.615529
    sources = ["a b c", "a x c", "a c", "a c"]
    voter = AcousticVoter(table_scorer({"b": -1.0, "x": 0.0, None: -3.0}), alpha=0.5, null_first=True)
    result = ROVER(voter=voter).combine(sources)
    assert result.text == "a x c"
    scores = {c.key: c.score for c in result.decisions[1].candidates}
    assert scores[None] == pytest.approx(1 - 0.726287, abs=1e-6)
    assert scores["x"] == pytest.approx(0.726287, abs=1e-6)
    assert scores["b"] == pytest.approx(0.726287 * 0.384471 / 0.615529, abs=1e-6)


def test_bad_parameters_are_refused():
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, alpha=1.5)
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, temperature=0.0)
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, temperature=float("inf"))
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, margin=-0.1)
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, margin=float("inf"))
    with pytest.raises(ValueError):
        AcousticVoter(lambda c, s, n: None, margin=float("nan"))
    with pytest.raises(TypeError):
        AcousticROVER(lambda c, s, n: None, voter=AcousticVoter(lambda c, s, n: None))


def test_wrong_length_scorer_list_is_refused():
    with pytest.raises(ValueError, match="one score per candidate"):
        AcousticROVER(lambda c, s, n: [0.0], alpha=0.5).combine(["a b c", "a x c", "a x c"])


def test_nan_score_backs_off_to_the_vote():
    result = AcousticROVER(table_scorer({"b": float("nan"), "x": -2.0}), alpha=0.0).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a x c"
    assert all(math.isfinite(c.score) for c in result.decisions[1].candidates)


def test_positive_infinity_score_backs_off_to_the_vote():
    result = AcousticROVER(table_scorer({"b": float("inf"), "x": -2.0}), alpha=0.0).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a x c"
    assert all(math.isfinite(c.score) for c in result.decisions[1].candidates)


def test_negative_infinity_score_remains_usable():
    result = AcousticROVER(table_scorer({"b": float("-inf"), "x": -2.0}), alpha=0.0).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a x c"
    scores = {c.key: c.score for c in result.decisions[1].candidates}
    assert scores["b"] == 0.0
    assert scores["x"] == 1.0


def test_all_negative_infinity_scores_back_off_to_the_vote():
    result = AcousticROVER(table_scorer({"b": float("-inf"), "x": float("-inf")}), alpha=0.0).combine(["a b c", "a x c", "a x c"])
    assert result.text == "a x c"
    assert all(math.isfinite(c.score) for c in result.decisions[1].candidates)


def test_null_first_with_no_finite_word_score_backs_off_to_the_vote():
    sources = ["a b c", "a c", "a c"]
    scorer = table_scorer({"b": float("-inf"), None: 0.0})
    result = AcousticROVER(scorer, alpha=0.0, null_first=True).combine(sources)
    assert result.text == "a c"
    assert all(math.isfinite(c.score) for c in result.decisions[1].candidates)
