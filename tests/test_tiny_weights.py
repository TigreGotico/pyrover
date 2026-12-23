"""Weights near the smallest float: the votes give the value of their formulas."""
from __future__ import annotations

import math
import sys
from fractions import Fraction

import pytest

from pyrover import AcousticROVER, AvgConfidenceROVER, ConsensusMT, SCTKROVER, Token
from pyrover.cross import cross_posteriors
from pyrover.llm import sample_weights

SMALLEST = math.ulp(0.0)  # 5e-324


def one(value, conf):
    return [Token(value, conf=conf)]


def scores(result):
    return {c.key: float(c.score) for c in result.decisions[0].candidates}


@pytest.mark.parametrize("tiny", [SMALLEST, 3 * SMALLEST, 1e-310, sys.float_info.min, 1e-300])
@pytest.mark.parametrize("a, b, text", [(0.3, 0.52, "a"), (0.1, 0.4, "b")])
def test_the_mean_confidence_of_a_source_with_a_tiny_weight(tiny, a, b, text):
    # score(a) = 0.2 + 0.8 a, score(b) = 0.8 b: 0.44 against 0.416, then 0.28 against 0.32
    result = AvgConfidenceROVER().combine([one("a", a), one("b", b)], [1.0, tiny])
    assert result.text == text
    assert scores(result) == pytest.approx({"a": 0.2 + 0.8 * a, "b": 0.8 * b})


def test_the_mean_confidence_when_all_weights_are_tiny():
    # weights 3 u and 1 u for "a": C(a) = (3 * 0.9 + 0.1) / 4 = 0.7; N(a) / N = 4 / 5
    sources = [one("a", 0.9), one("a", 0.1), one("b", 0.6)]
    result = AvgConfidenceROVER().combine(sources, [3 * SMALLEST, SMALLEST, SMALLEST])
    assert scores(result) == pytest.approx({"a": 0.2 * 0.8 + 0.8 * 0.7, "b": 0.2 * 0.2 + 0.8 * 0.6})


def test_the_share_of_the_slot_confidence_with_tiny_weights():
    # "a" has all the weight and confidence 0, so "b" and "c" share the confidence of the slot: 0.52 / 0.82 and 0.3 / 0.82
    sources = [one("a", 0.0), one("b", 0.52), one("c", 0.3)]
    result = SCTKROVER("avgconf", alpha=0.0).combine(sources, [1.0, SMALLEST, SMALLEST])
    assert scores(result) == pytest.approx({"a": 0.0, "b": 0.52 / 0.82, "c": 0.3 / 0.82})


def test_a_tiny_fraction_weight():
    result = AvgConfidenceROVER().combine([one("a", 0.3), one("b", 0.52)], [1, Fraction(1, 10**400)])
    assert scores(result) == pytest.approx({"a": 0.44, "b": 0.416})


def test_confidences_that_cancel_give_a_clear_error():
    # the confidence of the slot is 1 - 1 + 0.6 u, so the share of "a" is about 1 / u
    sources = [one("a", 1), one("b", -1), one("c", 0.6)]
    for tiny in (SMALLEST, Fraction(1, 10**400)):
        with pytest.raises(ValueError, match="confidences of a slot cancel"):
            SCTKROVER("avgconf", 0.3).combine(sources, [1, 1, tiny])
    # a share that a float holds: 1 / (0.6e-300)
    result = SCTKROVER("avgconf", 0.0).combine(sources, [1, 1, Fraction(1, 10**300)])
    assert scores(result)["a"] == pytest.approx(1 / 0.6 * 1e300)


def equal(candidates, slot, net):
    return [0.0] * len(candidates)


@pytest.mark.parametrize("weight", [SMALLEST, 1e-310, Fraction(1, 10**350)])
def test_null_first_with_a_word_of_a_tiny_weight(weight):
    # in slot 1 the words "b" and "c" have the weights 3 : 1, so within the words 0.5 * 3/4 + 0.5 / 2 against
    # 0.5 / 4 + 0.5 / 2. The class of the words has 0.5 * 0 + 0.5 / 2 = 0.25, which "b" takes, "c" 0.6 of it.
    sources, weights = ["a", "a", "a", "a b", "a c"], [1.0, 1.0, 1.0, 3 * weight, weight]
    result = AcousticROVER(equal, null_first=True).combine(sources, weights)
    assert result.text == "a"
    got = {c.key: c.score for c in result.decisions[1].candidates}
    assert got == pytest.approx({None: 0.75, "b": 0.25, "c": 0.25 * 0.375 / 0.625})


def test_the_library_gives_no_weight_below_the_smallest_normal_float():
    assert cross_posteriors([[0.0, -1e6]], [1, 1]) == [1.0, sys.float_info.min]
    # exp(-740) is about 4e-322, not 0
    assert sample_weights([[-1.0], [-900.0], [-741.0]]) == [1.0, sys.float_info.min, sys.float_info.min]


def test_the_consumers_take_the_weights_of_the_library():
    weights = cross_posteriors([[0.0, -1e6]], [1, 1])
    assert AvgConfidenceROVER()([one("a", 0.7), one("b", 0.6)], weights) == "a"
    assert ConsensusMT().combine_nbest([["a b"], ["c d"]], weights).text == "a b"
    weights = sample_weights([[-1.0]] * 3 + [[-900.0]])
    assert AcousticROVER(equal, null_first=True)(["a", "a", "a", "a b"], weights) == "a"
