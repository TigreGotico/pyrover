from __future__ import annotations

import collections
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import pyrover
from pyrover import (
    IROVER,
    ROVER,
    BayesROVER,
    Hypothesis,
    LogisticRegression,
    ProgressiveAligner,
    SplitMergeCost,
    Token,
    describe,
    edit_counts,
    paired_bootstrap,
    segment_counts,
    tune,
)
from pyrover.sim import Channel, simulate
from pyrover.tune import Item

from helpers import SpanCost

ROOT = Path(__file__).resolve().parent.parent

def lower(token):
    return replace(token, value=token.value.lower())


# Position of each default feature in a row.
SHARE, RANK, WINNER, NULL, NTOKENS, SUPPORT, CONF_MEAN, CONF_MAX, HAS_CONF, MARGIN, CANDIDATES, SOURCES = range(12)


class Recorder:
    """A classifier that records what it is given and answers with `answer(row)`."""

    def __init__(self, answer=lambda row: 0.5, pairs=False):
        self.answer = answer
        self.pairs = pairs
        self.fitted = []
        self.asked = []

    def fit(self, rows, labels):
        self.fitted.append(([list(r) for r in rows], list(labels)))
        return self

    def predict_proba(self, rows):
        self.asked.append([list(r) for r in rows])
        out = [self.answer(r) for r in rows]
        return [[1 - p, p] for p in out] if self.pairs else out


def trained(classifier=None, n_sources=3, **kwargs):
    """An IROVER whose classifier has seen one item; `classifier` is the object that answers later."""
    engine = IROVER(classifier=classifier or Recorder(), **kwargs)
    sources = ["a b"] + ["a c"] * (n_sources - 1)
    return engine.fit([sources], ["a b"])


# --- 1. labels ---------------------------------------------------------------------------------

# s0: a b c d e p
# s1: a x c * e q
# s2: a b c d e r
# Slots: a | b | c | d | e | p. Candidates in vote order (weight, then merge order):
#   b: [b (s0, s2), x (s1)]   d: [d (s0, s2), null (s1)]   p: [p (s0), q (s1), r (s2)]
SOURCES3 = ["a b c d e p", "a x c e q", "a b c d e r"]


def fit_rows(reference, sources=SOURCES3, **kwargs):
    recorder = Recorder()
    engine = IROVER(classifier=recorder, **kwargs).fit([sources], [reference])
    (rows, labels), = recorder.fitted
    return engine, rows, labels


def test_the_network_of_the_hand_case():
    assert IROVER().align(SOURCES3).pretty() == "\n".join([
        "a b c d e p",
        "a x c * e q",
        "a b c d e r",
    ])


def test_labels_substitution_deletion_and_insertion():
    # Reference "a x c e q z": x for slot b, nothing for slot d (null), q for slot p, and z has no slot.
    engine, rows, labels = fit_rows("a x c e q z")
    assert labels == [0, 1,  0, 1,  0, 1, 0]
    assert [r[NULL] for r in rows] == [0, 0, 0, 1, 0, 0, 0]
    assert engine.trained == (7, 3)


def test_a_slot_with_no_positive_candidate_trains_as_all_negative():
    # y is in no source: slot b has no positive candidate. Slots d and p are as before.
    _, rows, labels = fit_rows("a y c e q z")
    assert labels == [0, 0,  0, 1,  0, 1, 0]


def test_the_reference_goes_through_the_normaliser_and_the_tokenizer():
    _, _, labels = fit_rows("A X C E Q Z", normalizer=lower)
    assert labels == [0, 1,  0, 1,  0, 1, 0]
    _, _, labels = fit_rows(["a", "x", "c", "e", "q", "z"])
    assert labels == [0, 1,  0, 1,  0, 1, 0]


def test_only_slots_with_disagreement_train():
    recorder = Recorder()
    IROVER(classifier=recorder).fit([["a b c", "a b c", "a b c"], ["a b", "a c", "a b"]], ["a b c", "a c"])
    (rows, labels), = recorder.fitted
    # the first item agrees everywhere; the second has one slot with 2 candidates
    assert labels == [0, 1]
    assert [r[CANDIDATES] for r in rows] == [2, 2]


def test_rows_of_several_items_follow_the_items():
    recorder = Recorder()
    IROVER(classifier=recorder).fit([["a b", "a c", "a b"], ["x y", "x z", "x z"]], ["a c", "x y"])
    (rows, labels), = recorder.fitted
    # item 0: b (2 sources) 0, c 1. item 1: z (2 sources) 0, y 1.
    assert labels == [0, 1, 0, 1]
    assert [r[SHARE] for r in rows] == pytest.approx([2 / 3, 1 / 3, 2 / 3, 1 / 3])


def test_the_null_cell_of_the_reference_side_labels_the_null_candidate():
    # "a b" and "a" against the reference "a": slot 1 holds b and the null; the reference has no word there.
    _, rows, labels = fit_rows("a", ["a b", "a", "a b"])
    assert [r[NULL] for r in rows] == [0, 1]
    assert labels == [0, 1]


def test_a_reference_word_split_over_two_slots_gives_those_slots_no_label():
    class Split(SpanCost):
        def split(self, token, slots, net):
            return 0.5 if token.value == "ab" and len(slots) == 2 else None

    recorder = Recorder()
    engine = IROVER(classifier=recorder, aligner=ProgressiveAligner(cost=Split()))
    engine.fit([["k a b z", "k x y w", "k a b z"]], ["k ab z"])
    (rows, labels), = recorder.fitted
    # slots a and b are in disagreement but the reference word covers both: only slot z trains
    assert labels == [1, 0] and engine.trained == (2, 1)


# --- 3. features -------------------------------------------------------------------------------


def test_features_of_each_candidate_by_hand():
    _, rows, _ = fit_rows("a x c e q z")
    b, x, d, null, p, q, r = rows
    # slot b, vote: b has 2 of 3, x has 1 of 3
    assert b[:CANDIDATES + 1] == pytest.approx([2 / 3, 0, 1, 0, 1, 2 / 3, 0, 0, 0, 1 / 3, 2])
    assert b[SOURCES:] == [1, 0, 1]
    assert x[:CANDIDATES + 1] == pytest.approx([1 / 3, 1, 0, 0, 1, 1 / 3, 0, 0, 0, 1 / 3, 2])
    assert x[SOURCES:] == [0, 1, 0]
    # slot d: the null has no token
    assert null[:CANDIDATES + 1] == pytest.approx([1 / 3, 1, 0, 1, 0, 1 / 3, 0, 0, 0, 1 / 3, 2])
    assert null[SOURCES:] == [0, 1, 0]
    assert d[SOURCES:] == [1, 0, 1]
    # slot p: three single supporters, tied; the margin is 0; order of the vote is p, q, r
    assert [row[RANK] for row in (p, q, r)] == [0, 1, 2]
    assert [row[WINNER] for row in (p, q, r)] == [1, 0, 0]
    assert p[MARGIN] == 0 and p[CANDIDATES] == 3
    assert [row[SOURCES:] for row in (p, q, r)] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_the_number_of_tokens_of_a_form():
    recorder = Recorder()
    engine = IROVER(classifier=recorder, aligner=ProgressiveAligner(cost=SpanCost()))
    engine.fit([["k ab", "k a b", "k ab"]], ["k ab"])
    (rows, labels), = recorder.fitted
    assert [r[NTOKENS] for r in rows] == [1, 2] and labels == [1, 0]


def test_confidence_features():
    def hyp(*pairs):
        return Hypothesis(tuple(Token(w, conf=c) for w, c in pairs))

    s0 = hyp(("a", 0.9), ("b", 0.9))
    s1 = hyp(("a", 0.8), ("x", 0.2))
    s2 = hyp(("a", 0.7), ("b", 0.5))
    recorder = Recorder()
    IROVER(classifier=recorder).fit([[s0, s1, s2]], ["a b"])
    (rows, _), = recorder.fitted
    b, x = rows
    assert (b[CONF_MEAN], b[CONF_MAX], b[HAS_CONF]) == pytest.approx((0.7, 0.9, 1))
    assert (x[CONF_MEAN], x[CONF_MAX], x[HAS_CONF]) == pytest.approx((0.2, 0.2, 1))


def test_the_confidence_of_a_cell_is_the_mean_of_its_tokens_and_needs_every_token():
    def run_case(second):
        recorder = Recorder()
        s0 = Hypothesis((Token("k", conf=1.0), Token("ab", conf=0.9)))
        s1 = Hypothesis((Token("k", conf=1.0), *second))
        s2 = Hypothesis((Token("k", conf=1.0), Token("ab", conf=0.7)))
        IROVER(classifier=recorder, aligner=ProgressiveAligner(cost=SpanCost())).fit([[s0, s1, s2]], ["k ab"])
        (rows, _), = recorder.fitted
        return rows[1]

    both = run_case((Token("a", conf=0.4), Token("b", conf=0.6)))
    assert (both[NTOKENS], both[CONF_MEAN], both[CONF_MAX], both[HAS_CONF]) == pytest.approx((2, 0.5, 0.5, 1))
    partial = run_case((Token("a", conf=0.4), Token("b")))
    assert (partial[NTOKENS], partial[CONF_MEAN], partial[CONF_MAX], partial[HAS_CONF]) == (2, 0, 0, 0)


def test_no_confidence_gives_zeros_and_a_zero_indicator():
    _, rows, _ = fit_rows("a x c e q z")
    assert all(r[CONF_MEAN] == 0 and r[CONF_MAX] == 0 and r[HAS_CONF] == 0 for r in rows)


def test_the_indicators_follow_the_caller_order_not_the_merge_order():
    recorder = Recorder()
    engine = IROVER(classifier=recorder, weights=[1, 1, 5])
    engine.fit([["a b", "a c", "a d"]], ["a d"])
    (rows, labels), = recorder.fitted
    # the third source weighs most: it merges first, but its indicator stays third
    assert [r[SOURCES:] for r in rows] == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    assert labels == [1, 0, 0]


def test_the_hook_adds_features_after_the_default_ones():
    seen = []

    def hook(candidate, slot_index, network):
        seen.append((candidate.key, slot_index, len(network.slots)))
        return [slot_index, 10 * len(candidate.sources)]

    recorder = Recorder()
    IROVER(classifier=recorder, features=hook).fit([["a b", "a c", "a b"]], ["a b"])
    (rows, _), = recorder.fitted
    assert [r[SOURCES + 3:] for r in rows] == [[1, 20], [1, 10]]
    assert seen == [("b", 1, 2), ("c", 1, 2)]


def test_a_hook_with_a_changing_length_is_refused():
    lengths = iter([1, 2])
    with pytest.raises(ValueError, match="features"):
        IROVER(classifier=Recorder(), features=lambda c, j, n: [0.0] * next(lengths)).fit([["a b", "a c"]], ["a b"])


# --- 2. LogisticRegression ---------------------------------------------------------------------


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def reference_fit(rows, labels, l2, steps=200000):
    """Nesterov gradient descent on the standardised problem: the loss is the summed log loss plus l2 / 2 times |w|^2."""
    n, d = len(rows), len(rows[0])
    mean = [sum(r[k] for r in rows) / n for k in range(d)]
    std = [math.sqrt(sum((r[k] - mean[k]) ** 2 for r in rows) / n) for k in range(d)]
    x = [[(r[k] - mean[k]) / std[k] if std[k] > 0 else 0.0 for k in range(d)] for r in rows]
    lipschitz = 0.25 * sum(1 + sum(v * v for v in row) for row in x) + l2
    w, b = [0.0] * d, 0.0
    yw, yb = list(w), b
    t = 1.0
    for _ in range(steps):
        gw, gb = [l2 * v for v in yw], 0.0
        for row, y in zip(x, labels):
            e = sigmoid(yb + sum(v * c for v, c in zip(yw, row))) - y
            gb += e
            for k in range(d):
                gw[k] += e * row[k]
        if max(abs(g) for g in gw + [gb]) < 1e-11:
            break
        nw = [v - g / lipschitz for v, g in zip(yw, gw)]
        nb = yb - gb / lipschitz
        t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
        yw = [a + (t - 1) / t2 * (a - c) for a, c in zip(nw, w)]
        yb = nb + (t - 1) / t2 * (nb - b)
        w, b, t = nw, nb, t2
    return w, b, mean, std


DATA = [
    [1.0, 5.0, 0.0], [2.0, 3.0, 0.0], [3.0, 8.0, 0.0], [4.0, 1.0, 0.0], [5.0, 4.0, 0.0],
    [2.5, 7.0, 0.0], [3.5, 2.0, 0.0], [4.5, 6.0, 0.0], [1.5, 9.0, 0.0], [5.5, 0.5, 0.0],
]
LABELS = [0, 0, 1, 0, 1, 1, 0, 1, 0, 1]


@pytest.mark.parametrize("l2", [1.0, 0.1, 5.0])
def test_logistic_regression_matches_an_independent_fit(l2):
    model = LogisticRegression(l2=l2).fit(DATA, LABELS)
    w, b, mean, std = reference_fit(DATA, LABELS, l2)
    assert model.weights == pytest.approx(w, abs=1e-6)
    assert model.intercept == pytest.approx(b, abs=1e-6)
    assert model.mean == pytest.approx(mean, abs=1e-12)
    assert model.scale == pytest.approx(std, abs=1e-12)
    fresh = [[2.0, 4.0, 0.0], [5.0, 1.0, 0.0], [0.0, 9.0, 0.0]]
    want = [sigmoid(b + sum(v * (r[k] - mean[k]) / std[k] for k, v in enumerate(w) if std[k] > 0)) for r in fresh]
    assert model.predict_proba(fresh) == pytest.approx(want, abs=1e-6)


def test_a_constant_feature_keeps_weight_0_and_is_ignored():
    model = LogisticRegression().fit(DATA, LABELS)
    assert model.weights[2] == 0.0
    shifted = [r[:2] + [99.0] for r in DATA]
    again = LogisticRegression().fit(shifted, LABELS)
    assert again.weights == model.weights
    assert again.predict_proba([[2.0, 4.0, 5.0]]) == model.predict_proba([[2.0, 4.0, 0.0]])


def test_a_feature_with_a_constant_value_in_training_is_0_after_standardising_at_any_value():
    model = LogisticRegression().fit(DATA, LABELS)
    assert model.predict_proba([[2.0, 4.0, 1e9]]) == model.predict_proba([[2.0, 4.0, -3.0]])


def test_solve_pivots_on_the_largest_entry():
    from pyrover.irover import _solve

    assert _solve([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0]) == [3.0, 2.0]
    assert _solve([[1e-20, 1.0], [1.0, 1.0]], [1.0, 2.0]) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError, match="singular"):
        _solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_one_feature_by_hand():
    # x = -1, +1 with labels 0, 1: mean 0 and std 1. By symmetry the intercept is 0 and
    # d/dw: 2 (sigmoid(w) - 1) + l2 w = 0.
    model = LogisticRegression(l2=1.0).fit([[-1.0], [1.0]], [0, 1])
    low, high = 0.0, 5.0
    for _ in range(200):
        mid = (low + high) / 2
        if 2 * (sigmoid(mid) - 1) + mid < 0:
            low = mid
        else:
            high = mid
    assert model.intercept == pytest.approx(0.0, abs=1e-9)
    assert model.weights[0] == pytest.approx(low, abs=1e-9)
    assert model.predict_proba([[1.0], [-1.0]]) == pytest.approx([sigmoid(low), 1 - sigmoid(low)], abs=1e-9)


def test_the_intercept_is_not_penalised():
    # 9 positives and 1 negative on a feature that tells nothing: the intercept is the log odds of the
    # penalised-weight-free fit, ln(9) in the standardised space; l2 would shrink it.
    rows = [[float(i % 2)] for i in range(10)]
    labels = [1] * 9 + [0]
    model = LogisticRegression(l2=50.0).fit(rows, labels)
    w, b, _, _ = reference_fit(rows, labels, 50.0)
    assert model.intercept == pytest.approx(b, abs=1e-6)
    assert model.intercept > 1.5  # a penalty of 50 on the intercept would hold it near 0


def test_separable_data_stays_finite():
    rows = [[float(i)] for i in range(6)]
    model = LogisticRegression().fit(rows, [0, 0, 0, 1, 1, 1])
    assert all(math.isfinite(v) for v in [*model.weights, model.intercept])
    p = model.predict_proba(rows)
    assert all(0 < v < 1 for v in p) and p == sorted(p)
    w, b, _, _ = reference_fit(rows, [0, 0, 0, 1, 1, 1], 1.0)
    assert model.weights == pytest.approx(w, abs=1e-6)


def test_one_class_only_stays_finite():
    # no boundary: the weights are 0 and the probability is (k + 1) / (n + 2)
    ones = LogisticRegression().fit([[0.0], [1.0], [2.0]], [1, 1, 1])
    assert ones.weights == [0.0] and ones.predict_proba([[0.0], [7.0]]) == pytest.approx([4 / 5, 4 / 5])
    zeros = LogisticRegression().fit([[0.0], [1.0]], [0, 0])
    assert zeros.predict_proba([[5.0]]) == pytest.approx([1 / 4])


def test_logistic_regression_is_deterministic():
    one = LogisticRegression().fit(DATA, LABELS)
    two = LogisticRegression().fit([list(r) for r in DATA], list(LABELS))
    assert (one.weights, one.intercept) == (two.weights, two.intercept)
    assert one.predict_proba(DATA) == two.predict_proba(DATA)


def test_predict_probabilities_do_not_overflow():
    model = LogisticRegression().fit(DATA, LABELS)
    p = model.predict_proba([[1e6, -1e6, 0.0], [-1e6, 1e6, 0.0]])
    assert all(0.0 <= v <= 1.0 and math.isfinite(v) for v in p)


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan, True, "1"])
def test_l2_must_be_a_positive_number(bad):
    with pytest.raises(ValueError, match="l2"):
        LogisticRegression(l2=bad)


def test_fit_arguments_are_checked():
    with pytest.raises(ValueError):
        LogisticRegression().fit([], [])
    with pytest.raises(ValueError):
        LogisticRegression().fit([[1.0], [2.0]], [0])
    with pytest.raises(ValueError):
        LogisticRegression().fit([[1.0], [2.0, 3.0]], [0, 1])


# --- 3 and 4. the classifier of the caller and the decoding ----------------------------------


def test_a_classifier_that_returns_pairs_is_read_at_p1():
    # prefer a candidate that source 0 supports; the pair is [1 - p, p]
    def answer(row):
        return 0.9 if row[SOURCES] == 1 else 0.1

    engine = trained(Recorder(answer, pairs=True))
    assert engine(["a", "b", "b"]) == "a"
    # with the pairs read at p0 the vote winner (b) would win
    swapped = trained(Recorder(lambda row: 0.1 if row[SOURCES] == 1 else 0.9, pairs=True))
    assert swapped(["a", "b", "b"]) == "b"


def test_a_classifier_that_returns_floats_is_read_as_they_are():
    engine = trained(Recorder(lambda row: 0.9 if row[SOURCES] == 1 else 0.1))
    assert engine(["a", "b", "b"]) == "a"


def test_the_classifier_choice_is_flagged_and_the_vote_data_stay():
    engine = trained(Recorder(lambda row: 0.9 if row[SOURCES] == 1 else 0.1))
    result = engine.combine(["a", "b", "b"])
    d, = result.decisions
    assert d.key == "a" and d.flags == {"classifier_choice"}
    assert [c.key for c in d.candidates] == ["b", "a"]
    assert d.score == pytest.approx(1 / 3) and d.agreement == pytest.approx(1 / 3)
    assert d.margin == pytest.approx(1 / 3 - 2 / 3)


def test_no_flag_when_the_classifier_agrees_with_the_vote():
    engine = trained(Recorder(lambda row: 0.9 if row[WINNER] == 1 else 0.1))
    d, = engine.combine(["a", "b", "b"]).decisions
    assert d.key == "b" and d.flags == set() and d.margin == pytest.approx(1 / 3)


def test_equal_probabilities_go_to_the_vote_rank():
    # candidates by rank: x (3 sources), y, z (1 source each). Ranks 1 and 2 get the highest, equal probability.
    engine = trained(Recorder(lambda row: 0.8 if row[RANK] >= 1 else 0.2), n_sources=5)
    result = engine.combine(["z", "y", "x", "x", "x"])
    d, = result.decisions
    assert [c.key for c in d.candidates] == ["x", "z", "y"]
    assert d.key == "z" and d.flags == {"classifier_choice"}


def test_equal_probabilities_everywhere_keep_the_vote_winner():
    engine = trained(Recorder(lambda row: 0.5), n_sources=5)
    d, = engine.combine(["z", "y", "x", "x", "x"]).decisions
    assert d.key == "x" and d.flags == set()


def test_slots_with_one_candidate_keep_their_word_and_are_not_scored():
    recorder = Recorder(lambda row: 0.9 if row[SOURCES] == 1 else 0.1)
    engine = trained(recorder)
    recorder.asked.clear()
    result = engine.combine(["k a m", "k b m", "k b m"])
    assert result.text == "k a m"
    (asked,) = recorder.asked  # one call, only the two candidates of the middle slot
    assert len(asked) == 2 and [r[CANDIDATES] for r in asked] == [2, 2]
    assert [d.flags for d in result.decisions] == [set(), {"classifier_choice"}, set()]


def test_null_threshold_chooses_the_null_when_no_candidate_is_sure():
    recorder = Recorder(lambda row: 0.3)
    engine = trained(recorder, null_threshold=0.5)
    result = engine.combine(["a b", "a c", "a d"])
    first, second = result.decisions
    assert first.flags == set() and first.key == "a"
    assert second.key is None and second.tokens == () and second.flags == {"classifier_choice", "tie"}
    assert result.text == "a"
    assert [c.key for c in second.candidates] == ["b", "c", "d"]  # the vote candidates stay


def test_null_threshold_does_not_fire_at_equality_or_above():
    for threshold in (0.3, 0.2):
        engine = trained(Recorder(lambda row: 0.3), null_threshold=threshold)
        assert engine(["a b", "a c", "a d"]) == "a b"


def test_null_threshold_fires_only_when_every_candidate_is_below_it():
    engine = trained(Recorder(lambda row: 0.6 if row[RANK] == 1 else 0.3), null_threshold=0.5)
    assert engine(["a b", "a c", "a d"]) == "a c"


def test_null_threshold_off_by_default_and_not_applied_when_the_slot_has_a_null_cell():
    assert IROVER().null_threshold is None
    assert trained(Recorder(lambda row: 0.01))(["a b", "a c", "a d"]) == "a b"
    # source 2 has no word in slot 1: the null is already a candidate, so no extra null is made
    engine = trained(Recorder(lambda row: 0.2 if row[NULL] == 0 else 0.1), null_threshold=0.5)
    result = engine.combine(["a b", "a c", "a"])
    assert result.text == "a b"
    assert [c.key for c in result.decisions[1].candidates] == ["b", "c", None]


def test_combine_before_fit_raises():
    with pytest.raises(RuntimeError, match="IROVER needs fit"):
        IROVER().combine(["a b", "a c"])
    with pytest.raises(RuntimeError, match="IROVER needs fit"):
        IROVER()(["a b", "a c"])


def test_voter_is_refused_like_in_the_other_classes():
    from pyrover import FrequencyVoter

    with pytest.raises(TypeError, match="IROVER sets its own voter"):
        IROVER(voter=FrequencyVoter())


def test_fit_checks_its_arguments():
    with pytest.raises(ValueError, match="item 1 has 2 sources, item 0 has 3"):
        IROVER(classifier=Recorder()).fit([["a", "b", "c"], ["a", "b"]], ["a", "a"])
    with pytest.raises(ValueError, match="empty"):
        IROVER(classifier=Recorder()).fit([], [])
    with pytest.raises(ValueError, match="2 references for 1 items"):
        IROVER(classifier=Recorder()).fit([["a", "b"]], ["a", "b"])
    with pytest.raises(ValueError, match="no slot with disagreement"):
        IROVER(classifier=Recorder()).fit([["a b", "a b"]], ["a b"])


def test_combine_needs_the_number_of_sources_of_the_fit():
    engine = trained(Recorder())
    with pytest.raises(ValueError, match="3 sources"):
        engine.combine(["a b", "a c"])


def test_fit_returns_self_and_a_second_fit_replaces_the_first():
    recorder = Recorder()
    engine = IROVER(classifier=recorder)
    assert engine.fit([["a b", "a c"]], ["a b"]) is engine
    assert engine.trained == (2, 1)
    engine.fit([["a b", "a c"], ["x y", "x z"]], ["a c", "x y"])
    assert engine.trained == (4, 2) and len(recorder.fitted) == 2


def test_the_default_classifier_is_a_logistic_regression_with_the_given_l2():
    engine = IROVER(l2=0.25)
    assert isinstance(engine.classifier, LogisticRegression) and engine.classifier.l2 == 0.25
    assert IROVER().classifier.l2 == 1.0


def test_default_classifier_end_to_end_small_case():
    # Source 1 is always right; sources 0 and 2 err differently. The vote has no majority on b slots.
    dev = [["p q", "a q", "z q"], ["r s", "b s", "y s"], ["t u", "c u", "x u"]]
    engine = IROVER().fit(dev, ["a q", "b s", "c u"])
    assert engine.trained == (9, 3)
    # the first slot of a new item: three different words; source 1 is trusted
    assert engine(["k m", "d m", "e m"]) == "d m"


def test_describe_lists_the_settings_after_a_fit():
    engine = IROVER(l2=2.0, null_threshold=0.4).fit([["a b", "a c", "a b"]], ["a b"])
    record = json.loads(json.dumps(describe(engine)))
    assert record["settings"]["null_threshold"] == 0.4
    assert record["settings"]["trained"] == [2, 1]


def test_a_policy_that_replaces_the_decision_removes_the_flag():
    from pyrover import Abstain

    engine = trained(Recorder(lambda row: 0.9 if row[SOURCES] == 1 else 0.1), policies=[Abstain(min_agreement=0.9)])
    d, = engine.combine(["a", "b", "b"]).decisions
    assert "abstained" in d.flags and "classifier_choice" not in d.flags


def test_the_example_of_the_docs_runs_as_written():
    page = (ROOT / "docs" / "algorithms" / "IROVER.md").read_text()
    code = [b.split("```")[0] for b in page.split("```python\n")[1:]]
    namespace = {}
    exec(code[1], namespace)  # the first block is the hook; the second is the example
    irover = namespace["irover"]
    assert irover.trained == (16, 8)
    assert ROVER()(["y", "y", "z"]) == "y" and irover(["y", "y", "z"]) == "z"
    assert BayesROVER().fit(namespace["dev"], namespace["references"])(["y", "y", "z"]) == "z"
    assert irover.combine(["y", "y", "z"]).decisions[0].flags == {"classifier_choice"}
    # the hook of the page works with timed tokens and the null
    exec(code[0], namespace)
    timed = [Hypothesis((Token("a", 0.0, 1.0),)), Hypothesis((Token("b", 0.0, 2.0),)), Hypothesis((Token("b", 0.0, 2.0),))]
    engine = IROVER(features=namespace["hook"]).fit([timed], ["b"])
    assert engine.trained == (2, 1)


def test_the_class_is_in_the_catalogue():
    assert pyrover.catalogue()["IROVER"] == "hillard2007"
    assert "IROVER" in pyrover.__all__ and "LogisticRegression" in pyrover.__all__


# --- 5. simulation ------------------------------------------------------------------------------

VOCAB = [f"w{i}" for i in range(40)]


def make_items(seed, count, channels, length=15, correlation=0.0):
    rng = random.Random(f"items:{seed}")
    items = []
    for k in range(count):
        reference = [rng.choice(VOCAB) for _ in range(length)]
        outs = simulate(reference, channels, VOCAB, seed=seed * 10000 + k, correlation=correlation)
        sources = [[Token(v, conf=c) for v, c in zip(values, confs)] for values, confs in outs]
        items.append((sources, reference))
    return items


def run(engine, items):
    return [engine.combine(sources).values for sources, _ in items]


def counts(engine, items):
    return segment_counts([r for _, r in items], run(engine, items))


def wer(c):
    return sum(e for _, e in c) / sum(n for n, _ in c)


def split_run(seed, channels, **kwargs):
    train = make_items(seed, 200, channels, **kwargs)
    test = make_items(seed + 1000, 200, channels, **kwargs)
    return train, test


def fit_irover(train, **kwargs):
    return IROVER(**kwargs).fit([s for s, _ in train], [r for _, r in train])


MIXED = [
    Channel(substitution=s, deletion=d, insertion=i, confidence="informative")
    for s, d, i in [(0.12, 0.04, 0.03), (0.15, 0.05, 0.04), (0.18, 0.05, 0.05), (0.2, 0.06, 0.05), (0.25, 0.06, 0.06)]
]


def test_informative_confidence_gives_a_lower_wer_than_rover():
    train, test = split_run(1, MIXED)
    iro = counts(fit_irover(train), test)
    base = counts(ROVER(), test)
    interval = paired_bootstrap(iro, base, B=1000, alpha=0.025, seed=0)
    print("informative", wer(iro), wer(base), interval.delta, interval.low, interval.high)
    assert interval.high < 0


def points(a, b):
    """The difference of the WER of `a` and `b` and its 95 % interval, as the docs tables write them."""
    i = paired_bootstrap(a, b, B=1000, alpha=0.025, seed=0)
    return f"{100 * i.delta:+.2f} [{100 * i.low:+.2f}, {100 * i.high:+.2f}]"


def docs_row(*cells):
    page = (ROOT / "docs" / "algorithms" / "IROVER.md").read_text()
    assert "| " + " | ".join(str(c) for c in cells) + " |" in page


def strip_confidence(items):
    return [([[Token(t.value) for t in source] for source in sources], reference) for sources, reference in items]


def test_noise_confidence_with_equal_sources_adds_nothing_to_the_vote_features():
    # Measured on 6 seeds: IROVER beats ROVER by about 1 point of WER on these sources, and it does
    # the same with the confidences removed. The gain comes from the vote features (rank, null, margin,
    # number of candidates), not from the noise.
    equal = [Channel(substitution=0.2, deletion=0.05, insertion=0.05, confidence="noise")] * 5
    gaps = []
    for seed in (21, 22, 23, 24, 25, 26):
        train, test = split_run(seed, equal)
        noisy_counts = counts(fit_irover(train), test)
        noisy = wer(noisy_counts)
        plain = wer(counts(fit_irover(strip_confidence(train)), strip_confidence(test)))
        base_counts = counts(ROVER(), test)
        base = wer(base_counts)
        interval = points(noisy_counts, base_counts)
        docs_row(seed, f"{100 * base:.2f}", f"{100 * noisy:.2f}", f"{100 * plain:.2f}", interval)
        print("noise", seed, noisy, plain, base)
        assert noisy < base and plain < base
        gaps.append(noisy - plain)
    assert abs(sum(gaps) / len(gaps)) < 0.001


def test_noise_confidence_with_unequal_sources_gains_through_the_source_indicators():
    noisy = [
        Channel(substitution=s, deletion=0.04, insertion=0.04, confidence="noise")
        for s in (0.05, 0.15, 0.3, 0.4, 0.5)
    ]
    train, test = split_run(3, noisy)
    iro = counts(fit_irover(train), test)
    base = counts(ROVER(), test)
    interval = paired_bootstrap(iro, base, B=1000, alpha=0.025, seed=0)
    print("noise unequal", wer(iro), wer(base), interval.delta, interval.low, interval.high)
    assert interval.high < 0


@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15])
def test_unequal_sources_without_confidence(seed):
    channels = [
        Channel(substitution=s, deletion=0.04, insertion=0.04, confidence="none")
        for s in (0.05, 0.12, 0.2, 0.3, 0.4)
    ]
    train, test = split_run(seed, channels)
    counted = [
        counts(engine, test)
        for engine in (fit_irover(train), ROVER(), BayesROVER().fit([s for s, _ in train], [r for _, r in train]))
    ]
    iro, rover, bayes = map(wer, counted)
    print("unequal", seed, "IROVER", iro, "ROVER", rover, "Bayes", bayes)
    assert iro < rover and iro < bayes
    docs_row(seed, f"{100 * iro:.2f}", f"{100 * rover:.2f}", f"{100 * bayes:.2f}",
             points(counted[0], counted[1]), points(counted[0], counted[2]))


# --- 6. tune ------------------------------------------------------------------------------------


def test_tune_select_fits_irover_on_each_fold():
    channels = [Channel(substitution=s, confidence="informative") for s in (0.1, 0.2, 0.3)]
    items = [Item(sources, reference, f"g{k % 3}") for k, (sources, reference) in enumerate(make_items(5, 30, channels, length=10))]
    selection = tune.select(lambda **p: IROVER(**p), items, ks=(3,), grid={"l2": [0.1, 1.0]}, fit=True)
    assert len(selection.folds) == 3
    assert selection.final.params["l2"] in (0.1, 1.0)
    assert all(f.held_out_words == 100 for f in selection.folds)
    assert selection.held_out_wer < selection.best_single_held_out_wer


# --- 8. determinism ----------------------------------------------------------------------------

SCRIPT = """
import random
from pyrover import IROVER, Token
from pyrover.sim import Channel, simulate

vocab = [f"w{i}" for i in range(30)]
rng = random.Random(3)
channels = [Channel(substitution=0.2, confidence="informative")] * 4
data = []
for k in range(40):
    ref = [rng.choice(vocab) for _ in range(12)]
    outs = simulate(ref, channels, vocab, seed=k)
    data.append(([[Token(v, conf=c) for v, c in zip(vs, cs)] for vs, cs in outs], ref))
engine = IROVER().fit([s for s, _ in data[:30]], [r for _, r in data[:30]])
print(engine.classifier.weights, engine.classifier.intercept, engine.trained)
for sources, _ in data[30:]:
    result = engine.combine(sources)
    print(result.text, [(d.key, d.score, sorted(d.flags)) for d in result.decisions])
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_the_result_is_the_same_for_two_hash_seeds():
    zero, one = run_script(0), run_script(1)
    assert zero.count("\n") == 11
    assert zero == one


def test_the_gain_on_equal_sources_comes_from_ties_as_the_docs_table_says():
    # the table "Slot in ROVER()" of docs/algorithms/IROVER.md: seed 21, equal sources, no confidence
    equal = [Channel(substitution=0.2, deletion=0.05, insertion=0.05, confidence="noise")] * 5
    train, test = split_run(21, equal)
    train, test = strip_confidence(train), strip_confidence(test)
    engine = fit_irover(train)
    kinds = collections.Counter()
    errors = collections.Counter()
    for sources, reference in test:
        base, chosen = ROVER().combine(sources), engine.combine(sources)
        for a, b in zip(base.decisions, chosen.decisions):
            if a.key != b.key:
                votes = (round(a.candidates[0].weight), round(a.candidates[1].weight))
                kinds["tie" in a.flags, a.key is None, b.key is None, votes] += 1
        errors["rover"] += edit_counts(reference, base.values).errors
        errors["irover"] += edit_counts(reference, chosen.values).errors
    assert dict(errors) == {"rover": 148, "irover": 111}
    assert dict(kinds) == {
        (True, True, False, (2, 2)): 25,
        (True, False, False, (2, 2)): 16,
        (False, True, False, (3, 2)): 5,
        (True, True, False, (1, 1)): 2,
    }


# --- baselines that use the same references -------------------------------------------------------

PENALTIES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
EQUAL_NOISE = [Channel(substitution=0.2, deletion=0.05, insertion=0.05, confidence="noise")] * 5
UNEQUAL_NONE = [
    Channel(substitution=s, deletion=0.04, insertion=0.04, confidence="none") for s in (0.05, 0.12, 0.2, 0.3, 0.4)
]


def penalised(p):
    return ROVER(voter=pyrover.FrequencyVoter(null_penalty=p))


@pytest.mark.parametrize(
    "channels, seed, penalty, base_wer, irover_wer",
    [
        (EQUAL_NOISE, 21, 0.6, 3.67, 3.87),
        (EQUAL_NOISE, 22, 0.6, 4.20, 4.40),
        (EQUAL_NOISE, 23, 0.6, 3.60, 3.20),
        (EQUAL_NOISE, 24, 0.6, 3.97, 3.77),
        (EQUAL_NOISE, 25, 0.6, 3.63, 3.60),
        (EQUAL_NOISE, 26, 0.9, 4.30, 3.70),
        (UNEQUAL_NONE, 11, 0.6, 2.07, 2.33),
        (UNEQUAL_NONE, 12, 0.9, 2.00, 2.00),
        (UNEQUAL_NONE, 13, 0.6, 2.50, 2.50),
        (UNEQUAL_NONE, 14, 0.6, 2.57, 2.53),
        (UNEQUAL_NONE, 15, 0.6, 1.90, 1.93),
    ],
)
def test_a_null_penalty_chosen_on_the_training_part_is_as_good_without_confidence(channels, seed, penalty, base_wer, irover_wer):
    # the table "Baseline with a null penalty" of docs/algorithms/IROVER.md
    train, test = split_run(seed, channels)
    chosen = min(PENALTIES, key=lambda p: (wer(counts(penalised(p), train)), abs(p - 1)))
    assert chosen == penalty
    assert round(100 * wer(counts(penalised(chosen), test)), 2) == base_wer
    iro, base = counts(fit_irover(train), test), counts(penalised(chosen), test)
    assert round(100 * wer(iro), 2) == irover_wer
    sources = "Equal, noise confidence" if channels is EQUAL_NOISE else "Unequal, no confidence"
    docs_row(sources, seed, chosen, f"{base_wer:.2f}", f"{irover_wer:.2f}", points(iro, base))


def test_max_confidence_rover_table_of_the_docs():
    """The `MaxConfidenceROVER` table of docs/algorithms/IROVER.md."""
    train, test = split_run(1, MIXED)
    iro = counts(fit_irover(train), test)
    rule = pyrover.MaxConfidenceROVER
    _, alpha, null_conf = min(
        (wer(counts(rule(alpha=a, null_conf=n), train)), a, n)
        for a in (0.1, 0.3, 0.5, 0.7, 0.9) for n in (0.2, 0.4, 0.6, 0.8)
    )
    assert (alpha, null_conf) == (0.5, 0.4)
    page = (ROOT / "docs" / "algorithms" / "IROVER.md").read_text()
    for label, engine in (
        ("defaults, `alpha=0.7`, `null_conf=0.6`", rule()),
        (f"chosen on the training part, `alpha={alpha}`, `null_conf={null_conf}`", rule(alpha=alpha, null_conf=null_conf)),
    ):
        base = counts(engine, test)
        assert f"| {label} | {100 * wer(base):.2f} | {points(iro, base)} |" in page


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_null_threshold_accepts_both_ends(threshold):
    assert IROVER(null_threshold=threshold).null_threshold == threshold


def test_logistic_regression_fits_a_single_row():
    # one class of one row: the docstring gives (k + 1) / (n + 2), so 2/3 for a positive row and 1/3 for a negative one
    for label, expected in ((1, 2 / 3), (0, 1 / 3)):
        model = LogisticRegression().fit([[0.3, 2.0]], [label])
        assert model.predict_proba([[5.0, -1.0]]) == [pytest.approx(expected, abs=1e-12)]


# ---------------------------------------------------------------- constant features

FLAGS = (0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1)
TARGET = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0]


@pytest.mark.parametrize("constant", [0.1, 0.7, 0.5])
def test_a_constant_feature_has_no_effect_on_a_prediction(constant):
    model = LogisticRegression().fit([[constant, v] for v in FLAGS], TARGET)
    assert model.scale[0] == 0.0
    near, far = model.predict_proba([[constant, 1], [5 * constant, 1]])
    assert near == far


def with_conf(word, conf):
    return Hypothesis((Token(word, conf=conf),))


@pytest.mark.parametrize("conf", [0.7, 0.5])
def test_a_confidence_that_is_constant_in_training_has_no_information(conf):
    words = ["zxa", "cxz", "aaa", "aaa", "axz", "aaa"]
    rover = IROVER().fit([[with_conf(w, conf) for w in item] for item in words], list("acaaaa"))
    assert rover([with_conf("p", 0.5), with_conf("p", 0.5), with_conf("q", 0.9)]) == "p"


def test_a_mean_confidence_over_three_supporters_is_the_constant():
    # (0.7 + 0.7 + 0.7) / 3 is not 0.7 in floats: the column must still be constant
    items = [[with_conf(w, 0.7) for w in item] for item in ("aaabb", "aabbb", "ababa", "aaaab")]
    rover = IROVER().fit(items, ["a", "b", "a", "a"])
    assert rover.classifier.scale[6] == rover.classifier.scale[7] == 0.0


def test_equal_margins_from_different_splits_are_one_constant():
    # 3 against 2 and 2 against 1 give the margin 1/5, but 3/5 - 2/5 and 2/5 - 1/5 differ in floats
    items = [list(item) for item in ("aaabb", "bbaaa", "aabcd", "cdaab", "ababa", "acadb")]
    rover = IROVER(l2=0.1).fit(items, ["a", "b", "a", "a", "b", "a"])
    assert rover.classifier.scale[9] == 0.0
    assert rover.classifier.mean[9] == pytest.approx(0.2, abs=1e-12)


class OneType(float):
    pass


class OtherType(float):
    """A float type that `statistics.mean` does not mix with `OneType`, as numpy float32 and float."""


def test_confidences_of_two_float_types():
    words = ["zxa", "cxz", "aaa", "aaa", "axz", "aaa"]
    items = [[with_conf(w, kind(0.7)) for w, kind in zip(item, (OneType, OtherType, float))] for item in words]
    rover = IROVER().fit(items, list("acaaaa"))
    assert rover([with_conf("p", OneType(0.5)), with_conf("p", OtherType(0.5)), with_conf("q", 0.9)]) == "p"


class ThreeForOne(SplitMergeCost):
    span = 3


def test_the_mean_confidence_of_a_cell_of_three_tokens_is_the_constant():
    # the cell "new york city" has three confidences of 0.7, and (0.7 + 0.7 + 0.7) / 3 is not 0.7 in floats
    def source(text):
        return Hypothesis(tuple(Token(w, conf=0.7) for w in text.split()))

    items = [[source(a), source("new york city"), source(b)] for a, b in
             (("newyorkcity", "newyorkcity"), ("newyorkcity", "new york city"), ("new york city", "newyorkcity"))]
    rows = []

    class Record(LogisticRegression):
        def fit(self, features, labels):
            rows.extend(features)
            return super().fit(features, labels)

    rover = IROVER(classifier=Record(), aligner=ProgressiveAligner(cost=ThreeForOne(), boundary="unit"))
    assert any(len(cell) == 3 for slot in rover.align(items[0]).slots for cell in slot.cells.values())
    rover.fit(items, ["newyorkcity"] * 3)
    assert {(row[6], row[7]) for row in rows if row[8]} == {(0.7, 0.7)}  # row[8]: a supporter has a confidence
