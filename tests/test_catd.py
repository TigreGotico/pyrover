"""CATD of li2014, Algorithm 1, against the tables of the paper and hand arithmetic."""
from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from pyrover import CATD, ROVER, Abstain, Hypothesis, describe
from pyrover.reliability import _chi2_isf

# The 0.025 quantile of a chi-square variable: P(X <= x) = 1 - exp(-x / 2) for 2 degrees of freedom. For 1 degree, X = Z^2.
TWO = -2 * math.log(0.975)
ONE = NormalDist().inv_cdf(0.5125) ** 2


def item(*pairs):
    """`item("w1:x")` is one source `w1` that gives "x"."""
    return [Hypothesis.of(v, source=w) for w, v in (p.split(":") for p in pairs)]


ITEMS = [item("w1:x", "w2:x", "w3:y"), item("w1:x", "w2:y")]


def share_of(weights):
    total = sum(weights.values())
    return pytest.approx({w: x / total for w, x in weights.items()}, rel=1e-9)


def test_the_quantile_gives_the_tables_of_the_paper():
    # Table 5 (p. 429): the upper bounds of the variances 0.1 and 3 for 200 claims and for 2. Table 6 (p. 430): the weights.
    rows = [(200, 0.1), (200, 3), (2, 0.1), (2, 3)]
    upper = [n * variance / _chi2_isf(0.975, n) for n, variance in rows]
    assert upper == pytest.approx([0.1229, 3.6871, 3.9498, 118.49], rel=1e-4, abs=5e-5)
    weights = [1 / u for u in upper]
    assert [w / sum(weights) for w in weights] == pytest.approx([0.9385, 0.0313, 0.0292, 0.0010], abs=5e-5)


def test_the_weights_from_the_mean_by_hand():
    # Item 1 has the mean (2/3, 1/3): the squared error is 2/9 for x and 8/9 for y. Item 2 has (1/2, 1/2): 1/2 for each.
    # Sums: 13/18 for w1 and w2, with 2 answers, and 8/9 for w3, with 1 answer.
    rover = CATD(by="source").fit(ITEMS)
    assert rover.reliabilities == share_of({"w1": TWO * 18 / 13, "w2": TWO * 18 / 13, "w3": ONE * 9 / 8})
    assert list(rover.reliabilities) == ["w1", "w2", "w3"]


def test_the_weights_from_the_mode_by_hand():
    # The mode is x in item 1. Item 2 is a tie, and the first source gives x. A wrong key has the squared error 1 + 1.
    rover = CATD(by="source", start="mode", floor=0.01).fit(ITEMS)
    assert rover.reliabilities == share_of({"w1": TWO / 0.01, "w2": TWO / 2, "w3": ONE / 2})


def test_a_second_round_reads_the_truths_of_the_first_by_hand():
    # w1 and w2 have the weight a, and w3 has b. The share of y in item 1 is e = b / (2a + b). Item 2 stays (1/2, 1/2).
    a, b = TWO * 18 / 13, ONE * 9 / 8
    e = b / (2 * a + b)
    rover = CATD(by="source", rounds=2).fit(ITEMS)
    x, y = TWO / (2 * e**2 + 1 / 2), ONE / (2 * (1 - e) ** 2)
    assert rover.reliabilities == share_of({"w1": x, "w2": x, "w3": y})


def test_a_source_with_few_answers_has_a_small_weight():
    # The mean squared error of w3 is 1/8 and that of w1 is (1/8 + 9 * 2/9) / 10 = 0.2125, but w3 has one answer.
    items = [item("w1:a", "w2:a", "w3:a", "w4:b")] + [item("w1:a", "w2:a", "w4:b")] * 9
    last = item("w3:y", "w1:x")
    rover = CATD(by="source").fit(items)
    assert ROVER()(last) == "y"
    assert rover(last) == "x"


def test_a_source_with_no_error_gets_the_floor():
    # the one answer of w3 is in an item where all agree, so its squared error is 0
    items = [item("w1:a", "w3:a"), item("w1:a", "w2:b")]
    rover = CATD(by="source", floor=1e-3).fit(items)
    assert rover.reliabilities == share_of({"w1": TWO / 0.5, "w2": ONE / 0.5, "w3": ONE / 1e-3})
    assert CATD(by="source").fit(items)(item("w1:x", "w3:y")) == "y"
    assert CATD(by="source", floor=0.5).fit(items)(item("w3:y", "w1:x")) == "x"


def test_the_score_is_the_weighted_mean_of_the_vectors():
    # Eq. 1: the vectors of x and y with the weights 0.6 and 0.3 of three sources
    (decision,) = CATD([0.6, 0.1, 0.3]).combine(["x", "x", "y"]).decisions
    assert {c.key: c.score for c in decision.candidates} == pytest.approx({"x": 0.7, "y": 0.3})
    assert decision.agreement == pytest.approx(0.7)


def test_by_index_and_by_source_are_one_method():
    rows = [["a b c", "a b d", "a c"], ["b", "b", "a"], ["", "a b", "a b"]]
    named = [[Hypothesis.of(text, source=f"s{i}") for i, text in enumerate(row)] for row in rows]
    for start in ("mean", "mode"):
        by_index = CATD(start=start, rounds=3).fit(rows)
        by_source = CATD(by="source", start=start, rounds=3).fit(named)
        assert by_index.reliabilities == tuple(by_source.reliabilities.values())
        assert math.fsum(by_index.reliabilities) == pytest.approx(1)


def test_a_weight_of_a_source_has_no_part():
    heavy = [[Hypothesis.of(h.tokens, source=h.source, weight=k + 1) for k, h in enumerate(row)] for row in ITEMS]
    fitted = CATD(by="source").fit(heavy)
    assert fitted.reliabilities == CATD(by="source").fit(ITEMS).reliabilities
    assert [h.weight for h in fitted.align(heavy[0]).sources] == list(fitted.reliabilities.values())


def test_a_weight_of_a_source_does_not_change_the_order_of_the_alignment():
    items = [["a b c d", "b x c", "x d c e"], ["a c d d", "c a d", "a a b"]]
    heavy = [[Hypothesis.of(text, weight=w) for w, text in enumerate(row, 1)] for row in items]
    assert CATD(order="weight").fit(heavy).reliabilities == CATD(order="weight").fit(items).reliabilities


def test_the_squared_distance_with_three_keys_by_hand():
    # The mean is (1/2, 1/4, 1/4). a: 1/4 + 1/16 + 1/16 = 3/8. b and c: 9/16 + 1/4 + 1/16 = 7/8. One answer each.
    rover = CATD(by="source").fit([item("w1:a", "w2:a", "w3:b", "w4:c")])
    assert rover.reliabilities == pytest.approx({"w1": 0.35, "w2": 0.35, "w3": 0.15, "w4": 0.15})


def test_the_smallest_settings_give_finite_weights():
    assert CATD(alpha=1e-10).fit([["a", "a", "b"]] * 20).reliabilities[2] < 1 / 3
    assert CATD(floor=1e-100).fit([["a", "a"]] * 5).reliabilities == (0.5, 0.5)


@pytest.mark.parametrize("q", [1e-300, 1e-6, 0.3, 0.975, 0.9999])
def test_the_quantile_of_two_and_four_degrees_in_both_tails(q):
    # P(X > x) = exp(-x/2) for 2 degrees of freedom, and exp(-x/2) (1 + x/2) for 4
    assert _chi2_isf(q, 2) == pytest.approx(-2 * math.log(q), rel=1e-9)
    h = _chi2_isf(q, 4) / 2
    assert math.exp(-h) * (1 + h) == pytest.approx(q, rel=1e-9)


def test_policies_and_settings():
    assert CATD([1, 1], policies=[Abstain()])(["x", "y"]) == "<?>"
    settings = describe(CATD().fit([["x", "x"]]))["settings"]
    assert settings["reliabilities"] == [0.5, 0.5]
    assert (settings["alpha"], settings["start"], settings["rounds"], settings["floor"]) == (0.05, "mean", 1, 1e-5)


@pytest.mark.parametrize("make, error, text", [
    (lambda: CATD()(["x", "x"]), ValueError, r"call fit\(\) first or give reliabilities"),
    (lambda: CATD(weights=[1, 2]), TypeError, "takes no weights: the reliabilities are the weights"),
    (lambda: CATD([1, 1]).combine(["x", "y"], [1, 2]), TypeError, "takes no weights"),
    (lambda: CATD(voter=None), TypeError, "sets its own voter"),
    (lambda: CATD(by="name"), ValueError, "by must be"),
    (lambda: CATD({"a": 1}), TypeError, "mapping from a source name with by='source'"),
    (lambda: CATD([1, 2], by="source"), TypeError, "mapping from a source name with by='source'"),
    (lambda: CATD([1, 0]), ValueError, "greater than 0, got 0"),
    (lambda: CATD(alpha=1), ValueError, "alpha must be"),
    (lambda: CATD(start="median"), ValueError, "unknown start 'median'; allowed: mean, mode"),
    (lambda: CATD(rounds=0), ValueError, "rounds must be"),
    (lambda: CATD(floor=0), ValueError, "floor must be"),
    (lambda: CATD(floor=5e-324), ValueError, "floor must be"),
    (lambda: CATD(alpha=1e-16), ValueError, "alpha must be"),
    (lambda: CATD([1, 1])(["x"]), ValueError, "2 reliabilities for 1 sources"),
    (lambda: CATD({"a": 1}, by="source")(item("b:x")), ValueError, "no reliability for the source 'b'"),
    (lambda: CATD({"a": 1}, by="source")(item("a:x", "a:y")), ValueError, "2 sources with the name 'a'"),
    (lambda: CATD().fit([["", ""]]), ValueError, "no source has a cell in any slot"),
    (lambda: CATD().fit([["x", "x"], ["x"]]), ValueError, "item 1 has 1 sources"),
])
def test_wrong_use(make, error, text):
    with pytest.raises(error, match=text):
        make()
