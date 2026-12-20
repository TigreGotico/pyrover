"""Weighted self-consistency (wang2022): MajoritySelect(aggregate=...) and sample_weights."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest

from pyrover import Hypothesis, MajoritySelect, sample_weights

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_llm", ROOT / "bench" / "llm.py")
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_llm"] = bench
spec.loader.exec_module(bench)


def pick(answers, weights, aggregate):
    return MajoritySelect(aggregate=aggregate).combine([str(a) for a in answers], weights=weights)


def test_sum_and_mean_agree_on_a_heavy_single_answer():
    # [7, 7, 3], weights [0.2, 0.2, 0.9], total 1.3.
    # sum: 7 -> 0.4/1.3, 3 -> 0.9/1.3. mean: 7 -> 0.4/2 = 0.2, 3 -> 0.9/1 = 0.9. Both choose 3, source 2.
    s = pick([7, 7, 3], [0.2, 0.2, 0.9], "sum")
    assert s.scores == pytest.approx((0.4 / 1.3, 0.4 / 1.3, 0.9 / 1.3), abs=1e-12)
    assert s.index == 2
    m = pick([7, 7, 3], [0.2, 0.2, 0.9], "mean")
    assert m.scores == pytest.approx((0.2, 0.2, 0.9), abs=1e-12)
    assert m.index == 2


def test_sum_and_mean_choose_differently():
    # [7, 7, 7, 3], weights [0.5, 0.5, 0.5, 0.9], total 2.4.
    # sum: 7 -> 1.5/2.4 = 0.625, 3 -> 0.9/2.4 = 0.375: answer 7, source 0.
    # mean: 7 -> 1.5/3 = 0.5, 3 -> 0.9/1 = 0.9: answer 3, source 3.
    s = pick([7, 7, 7, 3], [0.5, 0.5, 0.5, 0.9], "sum")
    assert s.scores == pytest.approx((0.625, 0.625, 0.625, 0.375), abs=1e-12)
    assert (s.index, s.text) == (0, "7")
    m = pick([7, 7, 7, 3], [0.5, 0.5, 0.5, 0.9], "mean")
    assert m.scores == pytest.approx((0.5, 0.5, 0.5, 0.9), abs=1e-12)
    assert (m.index, m.text) == (3, "3")


def test_default_aggregate_is_sum():
    assert MajoritySelect().aggregate == "sum"
    assert MajoritySelect().combine(["a", "a", "b"]).scores == pytest.approx((2 / 3, 2 / 3, 1 / 3), abs=1e-12)


def test_mean_with_equal_weights_scores_each_answer_by_its_weight():
    # Weights 1: the mean of each answer is 1, so every answer ties; the first source wins.
    s = MajoritySelect(aggregate="mean").combine(["a", "a", "b"])
    assert s.scores == pytest.approx((1.0, 1.0, 1.0), abs=1e-12)
    assert s.index == 0


def test_mean_ties_go_to_the_higher_weight_source_then_the_first():
    # Answers a, a, b with weights 1, 3, 2: mean(a) = 4/2 = 2, mean(b) = 2: a tie. The highest weight is 3: source 1.
    s = MajoritySelect(aggregate="mean").combine(["a", "a", "b"], weights=[1, 3, 2])
    assert s.scores == pytest.approx((2.0, 2.0, 2.0), abs=1e-12)
    assert s.index == 1


def test_mean_none_key_takes_no_part_and_leaves_the_count():
    # keys 4, None, 4, 5 with weights 1, 9, 3, 2: mean(4) = 4/2 = 2, mean(5) = 2/1 = 2; None has no score.
    def number(h):
        v = h.tokens[0].value
        return v if v.isdigit() else None

    s = MajoritySelect(key=number, aggregate="mean").combine(["4", "x", "4", "5"], weights=[1, 9, 3, 2])
    assert s.scores[1] is None and s.scores[0] == pytest.approx(2.0) and s.scores[3] == pytest.approx(2.0)
    assert s.index == 2  # the tie at 2.0 goes to the highest weight, 3


@pytest.mark.parametrize("value", ["avg", "Sum", "", None, 1])
def test_unknown_aggregate_raises(value):
    with pytest.raises(ValueError, match="aggregate"):
        MajoritySelect(aggregate=value)


# --- sample_weights ---


def test_sample_weights_normalized_against_an_independent_computation():
    # Means: [-1, -3] / 2 -> -1.0; [-0.5, -0.5, -2.0] / 3 -> -1.0; [-4.0] -> -4.0. Best = -1.0.
    lp = [[-0.5, -1.5], [-0.5, -0.5, -2.0], [-4.0]]
    w = sample_weights(lp)
    assert w == pytest.approx([1.0, 1.0, math.exp(-3.0)], abs=1e-15)


def test_sample_weights_unnormalized_against_an_independent_computation():
    # Sums: -2.0, -3.0, -4.0. Best = -2.0: weights exp(0), exp(-1), exp(-2).
    lp = [[-0.5, -1.5], [-0.5, -0.5, -2.0], [-4.0]]
    w = sample_weights(lp, normalize=False)
    assert w == pytest.approx([1.0, math.exp(-1.0), math.exp(-2.0)], abs=1e-15)


def test_sample_weights_best_is_one():
    assert max(sample_weights([[-2.0, -2.5], [-0.1, -0.3], [-9.0]])) == 1.0


def test_sample_weights_accepts_ints_and_zero():
    assert sample_weights([[0, 0], [-1, -1]]) == pytest.approx([1.0, math.exp(-1.0)])


def test_sample_weights_long_sample_does_not_underflow_after_the_shift():
    # Sums of -800 and -801: exp(-800) is 0.0, so unshifted weights are 0.0. With the shift the ratio exp(-1) stays.
    lp = [[-1.0] * 800, [-1.0] * 801]
    assert math.exp(-800.0) == 0.0
    assert sample_weights(lp, normalize=False) == pytest.approx([1.0, math.exp(-1.0)])


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("aggregate", ["sum", "mean"])
def test_the_shift_changes_no_selection(aggregate, normalize):
    # Short samples: the unshifted weights exp(score) are far from 0.0. The same selection with both.
    answers = ["a", "b", "a", "c", "b", "a"]
    lp = [[-0.2, -0.4], [-0.1, -0.1, -0.2], [-0.5], [-0.3, -0.3], [-0.15, -0.25], [-0.6, -0.1, -0.1]]
    scores = [(sum(s) / len(s)) if normalize else sum(s) for s in lp]
    unshifted = [math.exp(x) for x in scores]
    assert min(unshifted) > 1e-3
    shifted = sample_weights(lp, normalize)
    a = MajoritySelect(aggregate=aggregate).combine(answers, weights=shifted)
    b = MajoritySelect(aggregate=aggregate).combine(answers, weights=unshifted)
    assert a.index == b.index
    scale = max(unshifted)
    ratio = [x / y for x, y in zip(unshifted, shifted)]
    assert ratio == pytest.approx([scale] * len(lp), rel=1e-12)
    if aggregate == "sum":  # the shares are equal: the scale cancels
        assert a.scores == pytest.approx(b.scores, abs=1e-12)
    else:  # the means differ by the scale
        assert [x * scale for x in a.scores] == pytest.approx(list(b.scores), rel=1e-12)


@pytest.mark.parametrize(
    "logprobs",
    [
        [],
        [[]],
        [[-1.0], []],
        [[-1.0, 0.5]],
        [[float("nan")]],
        [[float("inf")]],
        [[float("-inf")]],
        [["-1"]],
        [[None]],
        [[True]],
        [["ab"]],
    ],
)
def test_sample_weights_refusals(logprobs):
    with pytest.raises(ValueError):
        sample_weights(logprobs)


def test_sample_weights_feed_hypothesis_weights():
    w = sample_weights([[-0.1, -0.1], [-0.2]])
    assert w == pytest.approx([1.0, math.exp(-0.2 + 0.1)])
    assert all(Hypothesis.of("a", weight=x).weight == x for x in w)


@pytest.mark.parametrize("aggregate", ["sum", "mean"])
def test_a_very_improbable_sample_gets_the_smallest_positive_weight(aggregate):
    # exp(-9999 + 0.1) is 0.0: the weight is the floor, and the vote runs. The answer "b" has weight 1.0 against 5e-324.
    w = sample_weights([[-9999.0], [-0.1]])
    assert w == [math.ulp(0.0), 1.0] and math.ulp(0.0) == 5e-324
    assert MajoritySelect(aggregate=aggregate).combine(["a", "b"], weights=w).text == "b"


@pytest.mark.parametrize("aggregate", ["sum", "mean"])
def test_a_long_unnormalized_sample_gets_the_floor_and_the_vote_runs(aggregate):
    # Sums -150, -900, -180: exp(-750) is 0.0. The answers a, b, a: "a" has the weight 1 + exp(-30), "b" the floor.
    lp = [[-0.3] * 500, [-0.3] * 3000, [-0.3] * 600]
    w = sample_weights(lp, normalize=False)
    assert w[0] == 1.0 and w[1] == math.ulp(0.0) and w[2] == pytest.approx(math.exp(-30.0))
    assert MajoritySelect(aggregate=aggregate).combine(["a", "b", "a"], weights=w).text == "a"


def test_the_mean_vote_depends_on_the_scale_of_the_weights():
    # Answers a, a, b. mean: a = (4 + 1) / 2 = 2.5, b = 3 / 1 = 3: b. Scaled by 1e-13: 2.5e-13 and 3e-13 differ by
    # less than the tie 1e-12, so the highest weight (4e-13, source 0) wins: a. The sum score is a share: a = 5/8, b = 3/8.
    for scale, mean_text in ((1.0, "b"), (1e-13, "a")):
        w = [4 * scale, 1 * scale, 3 * scale]
        assert MajoritySelect(aggregate="mean").combine(["a", "a", "b"], weights=w).text == mean_text
        sel = MajoritySelect(aggregate="sum").combine(["a", "a", "b"], weights=w)
        assert sel.text == "a" and sel.scores == pytest.approx((5 / 8, 5 / 8, 3 / 8), abs=1e-12)


class _Float(float):
    pass


def test_sample_weights_accepts_a_float_subclass_and_any_iterable():
    w = sample_weights([[_Float(-0.5), _Float(-1.5)], (x for x in (-2.0, -2.0)), iter([-3, -1])])
    assert w == pytest.approx([math.exp(0.0), math.exp(-1.0), math.exp(-1.0)])
    assert sample_weights(x for x in [[-1.0], [-1.0]]) == [1.0, 1.0]


def test_sample_weights_refuses_a_sum_that_overflows():
    with pytest.raises(ValueError, match="too large"):
        sample_weights([[-1e308, -1e308]])


@pytest.mark.parametrize("normalize", [1, 0, None, "yes"])
def test_sample_weights_refuses_a_normalize_that_is_not_a_bool(normalize):
    with pytest.raises(ValueError, match="normalize"):
        sample_weights([[-1.0]], normalize=normalize)


def test_sample_weights_adds_exactly():
    # The exact sum of [-1e16, -1.0, -1.0] is -10000000000000002, the single value of the second sample.
    # A left-to-right sum gives -1e16 (1e16 + 1 is not a float), so it would give the weights [1.0, exp(-2)].
    from fractions import Fraction

    exact = Fraction(-10**16) + Fraction(-1) + Fraction(-1)
    assert exact == Fraction(-10000000000000002) and float(exact) == -10000000000000002.0
    assert -1e16 + -1.0 + -1.0 == -1e16
    assert sample_weights([[-1e16, -1.0, -1.0], [-10000000000000002.0]], normalize=False) == [1.0, 1.0]


# --- the simulation ---


@pytest.mark.parametrize("setting", list(bench.SETTINGS))
def test_simulation_holds_in_all_seeds(setting):
    # m = 5, the 5 seeds of the bench: what the intervals show in every seed of the setting.
    for seed in bench.SEEDS:
        r = bench.rows(seed, 5, setting)
        assert r["majority"]["delta"] == 0.0
        assert r["first"]["high"] < 0  # one sample is worse than the vote
        assert all(0.0 <= v["acc"] <= 1.0 for v in r.values())
        sn, su = r["sum normalized"], r["sum unnormalized"]
        if setting == "flat":
            assert sn["low"] <= 0 <= sn["high"]  # the weights carry no information: no gain
            assert su["high"] < 0  # the unnormalized weights lose
        elif setting == "informative":
            assert sn["low"] > 0
        else:
            assert sn["low"] > 0
            assert su["high"] < 0  # the unnormalized weight penalizes the long correct samples


def test_simulation_is_deterministic():
    assert bench.errors(3, 5, "informative") == bench.errors(3, 5, "informative")


# ---- the docs


def blocks(page, kind):
    return [part.split("```")[0] for part in page.split(f"```{kind}\n")[1:]]


def test_the_examples_of_the_recipe_print_the_output_that_the_page_shows(capsys):
    text = (ROOT / "docs" / "domains" / "llm.md").read_text()
    code, shown = blocks(text, "python"), blocks(text, "text")
    assert len(code) == len(shown) == 2
    for c, expected in zip(code, shown):
        exec(c, {})
        assert capsys.readouterr().out == expected
