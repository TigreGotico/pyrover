"""BAYCOM of lecouteux2008, section 5.5.8, Eq. 5.33 to 5.38, against hand arithmetic."""
from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction

import pytest

from pyrover import BAYCOM, Hypothesis, MajoritySelect, Token

LOW, HIGH = 0.1, 0.9


def said(text, conf=None):
    return Hypothesis(tuple(Token(word, conf=conf) for word in text.split()))


# Source 0 is right in 7 of 8 items: the right ones have a high confidence, the wrong one a low one.
# Sources 1 and 2 are right in 5 of 8 items, and their confidence is always high.
DEV = [[said("r" if j < 7 else "w", HIGH if j < 7 else LOW), *[said("r" if j < 5 else "v", HIGH)] * 2] for j in range(8)]
REFERENCES = ["r"] * 8


def fitted(**options):
    return BAYCOM(**{"bins": 2, **options}).fit(DEV, REFERENCES)


def test_the_probabilities_of_a_fit():
    engine = fitted()
    assert engine.accuracies == pytest.approx((8 / 10, 6 / 10, 6 / 10))
    # source 0: 7 right in the high bin and 1 wrong in the low bin; source 1: 5 right and 3 wrong, all in the high bin
    assert engine.right_scores == (pytest.approx((1 / 9, 8 / 9)), pytest.approx((1 / 7, 6 / 7)), pytest.approx((1 / 7, 6 / 7)))
    assert engine.wrong_scores == (pytest.approx((2 / 3, 1 / 3)), pytest.approx((1 / 5, 4 / 5)), pytest.approx((1 / 5, 4 / 5)))


def test_one_reliable_and_confident_source_beats_two_weak_ones():
    sources = [said("x", HIGH), said("y", HIGH), said("y", HIGH)]
    chosen = fitted().combine(sources)
    # x: 0.8 / 0.2 * (8/9) / (1/3) = 32/3. y: (0.6 / 0.4 * (6/7) / (4/5)) ** 2 = (45/28) ** 2
    assert (chosen.index, chosen.text) == (0, "x")
    y = 2 * math.log(45 / 28)
    assert chosen.scores == pytest.approx((math.log(32 / 3), y, y), abs=1e-12)
    assert MajoritySelect().combine(sources).text == "y"


def test_the_same_source_loses_with_a_low_confidence():
    chosen = fitted().combine([said("x", LOW), said("y", HIGH), said("y", HIGH)])
    assert (chosen.index, chosen.text) == (1, "y")
    assert chosen.scores[0] == pytest.approx(math.log(4 * (1 / 9) / (2 / 3)), abs=1e-12)


def test_n_is_the_number_of_different_hypotheses():
    chosen = fitted().combine([said("x"), said("y"), said("z")])
    # N = 3: each source has the factor N - 1 = 2
    assert chosen.scores == pytest.approx((math.log(0.8 * 2 / 0.2), math.log(0.6 * 2 / 0.4), math.log(0.6 * 2 / 0.4)))


def test_n_is_at_least_labels():
    sources = [said("x"), said("y"), said("y")]
    assert fitted()(sources) == "x"  # N = 2: 4 against 1.5 ** 2
    chosen = fitted(labels=4).combine(sources)  # N = 4: 12 against 4.5 ** 2
    assert chosen.text == "y"
    assert chosen.scores == pytest.approx((math.log(12), 2 * math.log(4.5), 2 * math.log(4.5)))
    three = [said("x"), said("y"), said("z")]
    assert fitted(labels=3).combine(three).scores == fitted().combine(three).scores


def test_a_source_that_is_mostly_wrong_is_evidence_against_its_hypothesis_when_n_is_2():
    engine = BAYCOM().fit([["a", "a", "a"]] + [["b", "c", "d"]] * 3, ["a"] * 4)  # each accuracy is (1 + 1) / (4 + 2)
    sources = ["x", "y", "y"]
    assert engine.combine(sources).scores == pytest.approx((math.log(1 / 2), 2 * math.log(1 / 2), 2 * math.log(1 / 2)))
    assert engine(sources) == "x"
    engine.labels = 4  # each source has the factor 1/2 * 3
    assert engine(sources) == "y"


def test_sources_that_agree_give_one_hypothesis():
    chosen = fitted().combine([said("x y")] * 3)
    assert (chosen.index, chosen.text) == (0, "x y")
    assert chosen.scores == pytest.approx([math.log(4 * 1.5 * 1.5)] * 3)  # N = 1 counts as 2


def test_a_source_without_a_confidence_has_only_its_accuracy():
    chosen = fitted().combine([said("x"), said("y", HIGH), said("", None)])
    assert chosen.scores == pytest.approx((math.log(8), math.log(2 * 45 / 28), math.log(3)))
    # in a fit, it counts for the accuracy and not for the distributions
    engine = BAYCOM(bins=2).fit([["a"], [said("a", HIGH)], [said("b", LOW)]], ["a"] * 3)
    assert engine.accuracies == pytest.approx((3 / 5,))
    assert engine.right_scores == (pytest.approx((1 / 3, 2 / 3)),)
    assert engine.wrong_scores == (pytest.approx((2 / 3, 1 / 3)),)


def test_the_score_is_the_mean_of_the_confidences_that_a_source_has():
    engine = fitted()
    mixed = Hypothesis((Token("x", conf=0.2), Token("x"), Token("x", conf=0.9)))  # 0.55 is in the high bin
    assert engine.combine([mixed, "y", "y"]).scores[0] == pytest.approx(math.log(32 / 3))


@pytest.mark.parametrize("conf", [b / 10 for b in range(11)])
def test_a_confidence_on_an_edge_is_in_the_bin_below_for_any_number_of_tokens(conf):
    low = max(round(conf * 10) - 1, 0)  # (0.2, 0.3] is bin 2, and 0 is in bin 0
    for n in range(1, 40):
        engine = BAYCOM().fit([[said("a " * n, conf)]], ["a " * n])
        assert engine.right_scores[0].index(max(engine.right_scores[0])) == low, n


def test_the_prior_is_the_natural_logarithm_of_a_probability():
    p = {("x",): 0.1, ("y",): 0.9}
    seen = []

    def log_prior(hypothesis):
        seen.append(tuple(t.value for t in hypothesis.tokens))
        return math.log(p[seen[-1]])

    chosen = fitted(log_prior=log_prior).combine([said("x"), said("y"), said("y")])
    assert chosen.text == "y"  # 0.1 * 4 against 0.9 * 1.5 ** 2
    assert chosen.scores == pytest.approx((math.log(0.4), math.log(2.025), math.log(2.025)))
    assert seen == [("x",), ("y",)]  # once for each hypothesis


@pytest.mark.parametrize("seed", range(20))
def test_the_scores_give_the_posterior_of_equation_5_34(seed):
    """The product over all sources, with the wrong ones, in fractions: counted here, not read from the class."""
    rng = random.Random(seed)
    truth, m = "abc", rng.randint(2, 5)
    dev = [[said(rng.choice(truth), rng.choice([0.2, 0.5, 0.7, 1.0])) for _ in range(m)] for _ in range(12)]
    references = [rng.choice(truth) for _ in dev]
    bin_of = {0.2: 0, 0.5: 1, 0.7: 2, 1.0: 3}  # four bins: (0, 0.25], (0.25, 0.5], (0.5, 0.75], (0.75, 1]
    hits, counts = [0] * m, Counter()
    for sources, reference in zip(dev, references):
        for i, h in enumerate(sources):
            right = h.tokens[0].value == reference
            hits[i] += right
            counts[i, right] += 1
            counts[i, right, bin_of[h.tokens[0].conf]] += 1
    sources = [said(rng.choice(truth), rng.choice([0.2, 0.5, 0.7, 1.0])) for _ in range(m)]
    words = [h.tokens[0].value for h in sources]
    n = max(len(set(words)), 2)

    def joint(word):  # Eq. 5.34 to 5.36, with P(h) left out
        product = Fraction(1)
        for i, h in enumerate(sources):
            p, right = Fraction(hits[i] + 1, 12 + 2), words[i] == word
            product *= p if right else (1 - p) / (n - 1)
            product *= Fraction(counts[i, right, bin_of[h.tokens[0].conf]] + 1, counts[i, right] + 4)
        return product

    chosen = BAYCOM(bins=4).fit(dev, references).combine(sources)
    assert joint(words[chosen.index]) == max(map(joint, words))
    for word, score in zip(words, chosen.scores):
        assert score - chosen.score == pytest.approx(math.log(joint(word) / joint(words[chosen.index])), abs=1e-9)


def test_a_tie_goes_to_the_first_source():
    assert fitted().combine([said("x", None), said("y"), said("z")]).index == 0
    engine = BAYCOM().fit([["a", "a"], ["b", "b"]], ["a", "a"])
    assert engine(["x", "y"]) == "x" and engine(["y", "x"]) == "y"


def test_the_input_hooks_apply_to_the_references():
    engine = BAYCOM(tokenizer=list, detokenizer="".join, normalizer=lambda t: Token(t.value.lower()))
    assert engine.fit([["AB", "a"]], ["ab"]).accuracies == pytest.approx((2 / 3, 1 / 3))


def test_errors():
    for options in ({"labels": 1}, {"labels": 2.5}, {"bins": 0}, {"bins": True}):
        with pytest.raises(ValueError, match="must be an integer"):
            BAYCOM(**options)
    with pytest.raises(ValueError, match="call fit"):
        BAYCOM().combine(["a"])
    with pytest.raises(ValueError, match="3 sources at fit, 2 sources now"):
        fitted().combine(["a", "b"])
    with pytest.raises(ValueError, match="1 references for 2 items"):
        BAYCOM().fit([["a"], ["b"]], ["a"])
    for conf in (-0.1, 1.5):
        with pytest.raises(ValueError, match="a confidence must be a number in 0 to 1"):
            fitted().combine([said("x", conf), "y", "y"])
        with pytest.raises(ValueError, match="a confidence must be a number in 0 to 1"):
            BAYCOM().fit([[said("x", conf)]], ["x"])
    for call in (lambda: BAYCOM(weights=[1]), lambda: fitted().combine(["a", "b", "b"], weights=[1, 2, 3])):
        with pytest.raises(TypeError, match="BAYCOM takes no weights: the learned probabilities are the weights"):
            call()
    with pytest.raises(ValueError, match="not a finite number"):
        fitted(log_prior=lambda h: -math.inf).combine(["a", "b", "b"])


def test_a_fit_that_raises_leaves_the_engine_as_it_is():
    engine = fitted()
    before = engine.accuracies, engine.right_scores, engine.wrong_scores
    with pytest.raises(ValueError):
        engine.fit([[said("x", 7)] * 3], ["x"])
    assert (engine.accuracies, engine.right_scores, engine.wrong_scores) == before
