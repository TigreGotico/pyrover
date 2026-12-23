"""Tests of pyrover.cross_posteriors. Expected values are hand arithmetic."""
import math
import sys
from itertools import permutations

import pytest

from pyrover import ROVER, MBRSelect, WeightedROVER
from pyrover.cross import cross_posteriors

L2, L3, L4, L6 = math.log(2), math.log(3), math.log(4), math.log(6)
TINY = sys.float_info.min
INF = math.inf


def flat(scores, **kwargs):
    """No length calibration."""
    return cross_posteriors(scores, [1] * len(scores[0]), length_power=0, **kwargs)


def test_mean_and_product_by_hand():
    scores = [[L3, 0], [0, 0]]  # model 0: 3/4, 1/4; model 1: 1/2, 1/2
    assert flat(scores) == pytest.approx([0.625, 0.375])
    r = math.sqrt(3)  # sqrt(3/4 * 1/2) / sqrt(1/4 * 1/2)
    assert flat(scores, pool="product") == pytest.approx([r / (r + 1), 1 / (r + 1)])


def test_model_weights_by_hand():
    scores = [[L3, 0], [0, 0]]
    assert flat(scores, model_weights=[3, 1]) == pytest.approx([0.6875, 0.3125])  # .75 * .75 + .25 * .5
    r = 3**0.75
    assert flat(scores, model_weights=[3, 1], pool="product") == pytest.approx([r / (r + 1), 1 / (r + 1)])


@pytest.mark.parametrize("pool", ["mean", "product"])
def test_temperature_by_hand(pool):
    assert flat([[2 * L3, 0]], temperature=2, pool=pool) == pytest.approx([0.75, 0.25])


def test_equal_scores_of_different_lengths_are_not_a_tie():
    # -6 / 3 = -2 and -6 / 4 = -1.5
    low = 1 / (1 + math.exp(0.5))
    assert cross_posteriors([[-6, -6]], [3, 4]) == pytest.approx([low, 1 - low])


def test_none_beside_minus_infinity_removes_a_hypothesis_of_the_product_pool():
    assert flat([[0, -INF, None], [0, -INF, 5.0]], pool="product") == [1.0, TINY, TINY]


@pytest.mark.parametrize("pool", ["mean", "product"])
def test_a_model_with_one_score_adds_no_preference_and_flattens(pool):
    alone = flat([[2 * L3, 0]], pool=pool)
    both = flat([[2 * L3, 0], [None, -4.0]], pool=pool)
    # mean: (0.9 + 0.5) / 2 = 0.7. product: the mean log score is half, ln 3, so 0.75
    assert alone == pytest.approx([0.9, 0.1])
    assert both == pytest.approx([0.7, 0.3] if pool == "mean" else [0.75, 0.25])


def test_opposite_huge_scores_cancel_in_the_product_pool():
    assert flat([[1.7e308, -1.7e308], [-1.7e308, 1.7e308]], pool="product") == [0.5, 0.5]


def test_a_log_linear_mean_beyond_the_float_range_is_bad_input():
    # the 45 rounded shares add up to more than 1, so the mean of the largest float is past it
    top = sys.float_info.max
    with pytest.raises(ValueError, match="too large"):
        flat([[-top, -top]] * 45, model_weights=[1 / k for k in range(1, 46)], pool="product")


@pytest.mark.parametrize("length, power", [(5, 1000), (5, 1000.0), (10**400, 1.0), (10**400, 0.0)])
def test_a_divisor_that_is_too_large_is_bad_input(length, power):
    with pytest.raises(ValueError, match="too large"):
        cross_posteriors([[-1.0]], [length], length_power=power)


def test_the_default_divides_by_the_length():
    # -2 ln 4 over 2 tokens and -ln 2 over 1 token: ln(1/4) and ln(1/2)
    assert cross_posteriors([[-2 * L4, -L2]], [2, 1]) == pytest.approx([1 / 3, 2 / 3])


def test_a_length_power_between_0_and_1():
    # -2 ln 3 / sqrt(4) = -ln 3
    assert cross_posteriors([[-2 * L3, 0]], [4, 1], length_power=0.5) == pytest.approx([0.25, 0.75])


def test_an_empty_hypothesis_counts_as_one_unit():
    assert cross_posteriors([[-L3, -L3]], [0, 1]) == pytest.approx([0.5, 0.5])
    assert cross_posteriors([[-L2, -2 * L2]], [0, 2]) == pytest.approx([0.5, 0.5])
    assert cross_posteriors([[-L3, 0]], [0, 1]) == pytest.approx([0.25, 0.75])


def test_none_takes_the_lowest_score_of_its_model():
    assert flat([[L6, L2, None]]) == pytest.approx([0.6, 0.2, 0.2])
    assert flat([[L3, 0], [None, 0]]) == pytest.approx([0.625, 0.375])


def test_the_floor_of_none_is_on_the_calibrated_scale():
    # per token: ln 3 / 1 and 0 / 5; the unscored hypothesis of 7 tokens gets 0
    assert cross_posteriors([[L3, 0, None]], [1, 5, 7]) == pytest.approx([0.6, 0.2, 0.2])


@pytest.mark.parametrize("pool", ["mean", "product"])
def test_none_never_puts_a_hypothesis_above_one_that_its_model_scored(pool):
    out = flat([[-1.0, -5.0, None]], pool=pool)
    assert out[2] == out[1] < out[0]


def test_a_model_that_scores_nothing_takes_no_part():
    one = flat([[L3, 0]])
    for empty in ([None, None], [-INF, -INF], [None, -INF]):
        for pool in ("mean", "product"):
            assert flat([[L3, 0], empty], model_weights=[1, 9], pool=pool) == pytest.approx(one)


def test_minus_infinity():
    scores = [[0, -INF], [0, 0]]
    assert flat(scores) == pytest.approx([0.75, 0.25])
    assert flat(scores, pool="product") == [1.0, TINY]
    assert flat([[0, -INF]]) == [1.0, TINY]
    assert flat([[0, -INF], [-INF, 0]]) == pytest.approx([0.5, 0.5])


def test_none_beside_minus_infinity_is_minus_infinity():
    assert flat([[0, -INF, None]]) == [1.0, TINY, TINY]


def test_an_underflow_is_the_smallest_normal_float():
    assert flat([[0.0, -10000.0]]) == [1.0, TINY]
    assert flat([[0.0, -10000.0]], pool="product") == [1.0, TINY]


def test_large_scores_and_weights_do_not_overflow():
    for pool in ("mean", "product"):
        assert flat([[1e308, 1e308], [-1e308, -1e308]], model_weights=[1e308, 1e308], pool=pool) == [0.5, 0.5]


def test_a_model_weight_that_underflows_keeps_the_result_finite():
    assert flat([[0, -INF], [0, 0]], model_weights=[1e-320, 1e300], pool="product") == [1.0, TINY]


def test_one_hypothesis():
    for pool in ("mean", "product"):
        assert cross_posteriors([[-7.0], [None]], [3], pool=pool) == [1.0]


def test_ties_are_exact():
    # a cyclic matrix: each hypothesis gets the same three scores, from different models
    scores = [[0.1, 0.7, 0.3], [0.7, 0.3, 0.1], [0.3, 0.1, 0.7]]
    for pool in ("mean", "product"):
        a, b, c = flat(scores, pool=pool)
        assert a == b == c


SCORES = [[-3.0, -4.5, None, -9.0], [-2.0, -2.5, -8.0, -INF], [-6.0, -1.0, -2.0, -3.0]]
LENGTHS = [3, 4, 0, 5]
WEIGHTS = [1.0, 2.0, 0.5]


@pytest.mark.parametrize("pool", ["mean", "product"])
def test_permutations_of_models_and_hypotheses(pool):
    base = cross_posteriors(SCORES, LENGTHS, model_weights=WEIGHTS, pool=pool)
    assert math.fsum(base) == pytest.approx(1)
    for p in permutations(range(3)):
        out = cross_posteriors([SCORES[m] for m in p], LENGTHS, model_weights=[WEIGHTS[m] for m in p], pool=pool)
        assert out == base
    for p in permutations(range(4)):
        out = cross_posteriors([[r[h] for h in p] for r in SCORES], [LENGTHS[h] for h in p],
                               model_weights=WEIGHTS, pool=pool)
        assert out == [base[h] for h in p]


@pytest.mark.parametrize("pool", ["mean", "product"])
def test_a_constant_on_a_row_changes_nothing_without_length_calibration(pool):
    base = cross_posteriors(SCORES, LENGTHS, length_power=0, pool=pool)
    for m in range(3):
        rows = [[x if x is None or n != m else x + 11.5 for x in r] for n, r in enumerate(SCORES)]
        assert cross_posteriors(rows, LENGTHS, length_power=0, pool=pool) == pytest.approx(base)


def test_with_length_calibration_the_constant_is_per_unit():
    lengths = [2, 4]
    base = cross_posteriors([[-2.0, -8.0]], lengths)
    assert cross_posteriors([[-2.0 + 3 * 2, -8.0 + 3 * 4]], lengths) == pytest.approx(base)
    # the same constant on both entries changes the result: -2+6 and -8+6 per token are 2 and -0.5
    assert cross_posteriors([[4.0, -2.0]], lengths) == pytest.approx([1 / (1 + math.exp(-2.5)), 1 / (1 + math.exp(2.5))])
    assert base == pytest.approx([1 / (1 + math.exp(-1)), 1 / (1 + math.exp(1))])


TEXTS = ["a b c", "a d x", "a d y"]


def test_the_weights_go_into_mbr_and_the_network_vote():
    weights = flat([[math.log(0.4), math.log(0.3), math.log(0.3)]])
    assert weights == pytest.approx([0.4, 0.3, 0.3])
    assert MBRSelect()(TEXTS, weights=weights) == "a d x"
    assert WeightedROVER(weights)(TEXTS) == "a d c"
    assert ROVER()(TEXTS, weights) == "a d c"


def test_the_scores_change_the_choice():
    weights = flat([[0, 0, 5.0]])
    assert MBRSelect()(TEXTS) == "a d x"
    assert MBRSelect()(TEXTS, weights=weights) == "a d y"
    assert ROVER()(TEXTS, weights) == "a d y"


def test_an_empty_hypothesis_and_a_floor_weight_pass_through_the_classes():
    texts = ["", "a b", "a b"]
    weights = cross_posteriors([[0.0, -INF, -INF]], [0, 2, 2])
    assert weights == [1.0, TINY, TINY]
    assert MBRSelect()(texts, weights=weights) == ""
    assert ROVER()(texts, weights) == ""


@pytest.mark.parametrize("scores, lengths, kwargs, message", [
    ([], [], {}, "no model"),
    ([[]], [], {}, "no hypothesis"),
    ([[1.0, 2.0]], [1], {}, "2 scores for 1 lengths"),
    ([[1.0], [1.0, 2.0]], [1], {}, "2 scores for 1 lengths"),
    ([[1.0]], [-1], {}, "length"),
    ([[1.0]], [1.5], {}, "length"),
    ([[1.0]], [True], {}, "length"),
    ([[math.nan]], [1], {}, "score"),
    ([[INF]], [1], {}, "score"),
    ([["1"]], [1], {}, "score"),
    ([[True]], [1], {}, "score"),
    ([[1.0]], [1], {"temperature": 0}, "temperature"),
    ([[1.0]], [1], {"temperature": -1}, "temperature"),
    ([[1.0]], [1], {"temperature": INF}, "temperature"),
    ([[1.0]], [1], {"temperature": math.nan}, "temperature"),
    ([[1.0]], [1], {"length_power": -0.5}, "length_power"),
    ([[1.0]], [1], {"length_power": math.nan}, "length_power"),
    ([[1.0]], [1], {"model_weights": [1, 1]}, "2 model weights for 1 models"),
    ([[1.0]], [1], {"model_weights": [0]}, "model weight"),
    ([[1.0]], [1], {"model_weights": [-1]}, "model weight"),
    ([[1.0]], [1], {"model_weights": [INF]}, "model weight"),
    ([[1.0]], [1], {"pool": "max"}, "pool"),
    ([[None]], [1], {}, "no model gives"),
    ([[-INF, None]], [1, 1], {}, "no model gives"),
    ([[0, -INF], [-INF, 0]], [1, 1], {"pool": "product"}, "every hypothesis"),
])
def test_bad_input(scores, lengths, kwargs, message):
    with pytest.raises(ValueError, match=message):
        cross_posteriors(scores, lengths, **kwargs)
