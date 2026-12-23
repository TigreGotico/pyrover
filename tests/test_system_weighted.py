"""`SystemWeightedConfidenceROVER` against hand arithmetic on Eq. 2 of Hoffmeister et al. 2006:

score(w) = 1/L * sum over the systems l of [alpha * delta(w, w_l) + (1 - alpha) * lambda_l * conf_l(w)]
"""
from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

import pytest

from pyrover import (
    ROVER,
    Hypothesis,
    MaxConfidenceROVER,
    SystemWeightedConfidenceROVER,
    SystemWeightedConfidenceVoter,
    Token,
    WeightedROVER,
)

ROOT = Path(__file__).resolve().parents[1]


def source(*words_and_confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in words_and_confs])


def scores(rover, sources, slot=0, **kwargs):
    decision = rover.combine(sources, **kwargs).decisions[slot]
    return {c.key: c.score for c in decision.candidates}


THREE = [source(("x", 0.9)), source(("y", 0.6)), source(("y", 0.1))]


def test_three_sources_with_unequal_weights():
    got = scores(SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5), THREE)
    assert got == pytest.approx({
        "x": (0.5 * 1 + 0.5 * (3 * 0.9)) / 3,
        "y": (0.5 * 2 + 0.5 * (2 * 0.6 + 2 * 0.1)) / 3,
    })


def test_the_winner_differs_from_max_confidence_and_from_weighted_rover():
    # x: 1.85 / 3 = 0.617; y: 1.7 / 3 = 0.567
    assert SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5)(THREE) == "x"
    # y: 0.5 * 2/3 + 0.5 * 0.6 = 0.633; x: 0.5 * 1/3 + 0.5 * 0.9 = 0.617
    assert MaxConfidenceROVER(alpha=0.5, null_conf=0.5)(THREE) == "y"
    # the weights as source weights: y has 4 of 7 votes
    assert WeightedROVER([3, 2, 2])(THREE) == "y"


WITH_NULL = [source(("a", 0.8), ("b", 0.9)), source(("a", 0.8)), source(("a", 0.8), ("c", 0.4))]


def test_a_slot_with_a_null():
    got = scores(SystemWeightedConfidenceROVER([1, 3, 1], alpha=0.5, null_conf=0.5), WITH_NULL, slot=1)
    assert got == pytest.approx({
        "b": (0.5 + 0.5 * 1 * 0.9) / 3,
        None: (0.5 + 0.5 * 3 * 0.5) / 3,  # the weight of the silent system multiplies null_conf
        "c": (0.5 + 0.5 * 1 * 0.4) / 3,
    })
    assert SystemWeightedConfidenceROVER([1, 3, 1], alpha=0.5, null_conf=0.5)(WITH_NULL) == "a"
    assert SystemWeightedConfidenceROVER([1, 1, 1], alpha=0.5, null_conf=0.5)(WITH_NULL) == "a b"


def test_alpha_zero_is_the_weighted_confidence_alone():
    got = scores(SystemWeightedConfidenceROVER([3, 2, 2], alpha=0, null_conf=0), THREE)
    assert got == pytest.approx({"x": 3 * 0.9 / 3, "y": (2 * 0.6 + 2 * 0.1) / 3})


def test_alpha_one_is_the_vote_share_and_reads_no_confidence():
    got = scores(SystemWeightedConfidenceROVER([3, 2, 2], alpha=1, null_conf=0), ["x", "y", "y"])
    assert got == pytest.approx({"x": 1 / 3, "y": 2 / 3})


def test_a_source_weight_counts_the_source_that_many_times():
    rover = SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5)
    doubled = SystemWeightedConfidenceROVER([3, 2, 2, 2], alpha=0.5, null_conf=0.5)
    weighted = scores(rover, THREE, weights=[1, 2, 1])
    assert weighted == pytest.approx({
        "x": (0.5 * 1 + 0.5 * (3 * 0.9)) / 4,
        "y": (0.5 * 3 + 0.5 * (2 * 2 * 0.6 + 2 * 0.1)) / 4,
    })
    assert scores(doubled, [THREE[0], THREE[1], THREE[1], THREE[2]]) == pytest.approx(weighted)


def test_the_system_weights_follow_the_sources_in_any_merge_order():
    given = scores(SystemWeightedConfidenceROVER([3, 2, 1], alpha=0, null_conf=0), THREE)
    reordered = scores(SystemWeightedConfidenceROVER([3, 2, 1], alpha=0, null_conf=0, order=lambda hyps: [2, 1, 0]), THREE)
    assert given == pytest.approx({"x": 3 * 0.9 / 3, "y": (2 * 0.6 + 1 * 0.1) / 3})
    assert reordered == pytest.approx(given)


def equation_2(words, confs, lambdas, alpha, null_conf, weights):
    """Eq. 2 term by term; a system without the word gives it no vote and no confidence."""
    out = {}
    for w in set(words):
        total = Fraction(0)
        for word, conf, lam, weight in zip(words, confs, lambdas, weights):
            delta = int(word == w)
            confidence = (null_conf if w is None else conf) if delta else 0
            total += weight * (alpha * delta + (1 - alpha) * lam * confidence)
        out[w] = total / sum(weights)
    return out


def test_random_slots_agree_with_exact_arithmetic():
    rng = random.Random(0)
    decided = 0
    for _ in range(500):
        n = rng.randint(1, 6)
        words = [rng.choice(["a", "b", "c", None]) for _ in range(n)]
        words[rng.randrange(n)] = "a"  # a slot needs one word
        confs = [Fraction(rng.randint(0, 100), 100) for _ in range(n)]
        lambdas = [Fraction(rng.randint(0, 12), 4) for _ in range(n)]
        weights = [rng.randint(1, 3) for _ in range(n)]
        alpha, null_conf = Fraction(rng.randint(0, 10), 10), Fraction(rng.randint(0, 10), 10)
        sources = [source() if w is None else source((w, float(c))) for w, c in zip(words, confs)]
        rover = SystemWeightedConfidenceROVER(
            [float(x) for x in lambdas], alpha=float(alpha), null_conf=float(null_conf))
        result = rover.combine(sources, weights=weights)
        assert len(result.decisions) == 1
        want = equation_2(words, confs, lambdas, alpha, null_conf, weights)
        got = {c.key: c.score for c in result.decisions[0].candidates}
        assert got == pytest.approx({k: float(v) for k, v in want.items()})
        best = sorted(want, key=want.get, reverse=True)
        if len(best) == 1 or want[best[0]] != want[best[1]]:
            assert result.decisions[0].candidates[0].key == best[0]
            decided += 1
    assert decided > 400


@pytest.mark.parametrize("weights", [[1, -1], [1, float("nan")], [1, "2"]])
def test_a_bad_system_weight_is_refused(weights):
    with pytest.raises(ValueError, match="system_weights"):
        SystemWeightedConfidenceROVER(weights, alpha=0.5, null_conf=0.5)


@pytest.mark.parametrize("weights", [[1], [1, 1, 1]])
def test_the_count_of_system_weights_is_the_count_of_sources(weights):
    with pytest.raises(ValueError, match="system weights for 2 sources"):
        SystemWeightedConfidenceROVER(weights, alpha=1, null_conf=0)(["a", "b"])


def test_the_class_sets_its_own_voter():
    with pytest.raises(TypeError, match="sets its own voter"):
        SystemWeightedConfidenceROVER([1], alpha=1, null_conf=0, voter=SystemWeightedConfidenceVoter([1], 1, 0))


def test_the_bench_searches_the_weights_on_the_development_errors(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    import shared

    def dev_errors(weights, alpha, null_conf):
        # fewest errors: weight 0 2.0, weight 3 0.0, alpha 0.8, null_conf 0.3
        return abs(weights[0] - 2.0) + abs(weights[3]) + abs(alpha - 0.8) + abs(null_conf - 0.3)

    assert shared.choose_system_weights(dev_errors) == ((2.0, 1.0, 1.0, 0.0, 1.0), 0.8, 0.3)


def test_the_system_weights_are_stored_as_plain_numbers():
    class Narrow(float):
        pass

    voter = SystemWeightedConfidenceVoter([Narrow(2), Fraction(1, 2), 1], alpha=0.5, null_conf=0.5)
    assert [type(x) for x in voter.system_weights] == [float, Fraction, int]


def test_a_generator_of_system_weights_is_read_once():
    rover = SystemWeightedConfidenceROVER((w for w in [3, 2, 2]), alpha=0.5, null_conf=0.5)
    assert rover.voter.system_weights == (3, 2, 2)
    assert rover(THREE) == "x"


# the middle system has no confidence: with default_conf 0.2 it gives 2 * 0.2 to y
UNSCORED = [source(("x", 0.9)), source(("y", None)), source(("y", 0.1))]


def test_default_conf_is_the_confidence_of_a_token_without_one():
    want = {"x": (0.5 + 0.5 * 3 * 0.9) / 3, "y": (1.0 + 0.5 * (2 * 0.2 + 2 * 0.1)) / 3}
    rover = SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5, default_conf=0.2)
    assert scores(rover, UNSCORED) == pytest.approx(want)
    voter = SystemWeightedConfidenceVoter([3, 2, 2], alpha=0.5, null_conf=0.5, default_conf=0.2)
    assert scores(ROVER(voter=voter), UNSCORED) == pytest.approx(want)


def test_the_voter_takes_a_tie_break():
    # p and q: (0.5 + 0.5 * 0.4) / 2 each. The default chain takes the first source, "text_desc" takes q.
    tied = [source(("p", 0.4)), source(("q", 0.4))]
    assert ROVER(voter=SystemWeightedConfidenceVoter([1, 1], alpha=0.5, null_conf=0))(tied) == "p"
    voter = SystemWeightedConfidenceVoter([1, 1], alpha=0.5, null_conf=0, tie_break=("score", "text_desc"))
    assert ROVER(voter=voter)(tied) == "q"
