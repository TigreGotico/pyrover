"""SCTKROVER against the score formulas of `print_linear` in SCTK src/sclite/rover.c, written out by hand here."""
from __future__ import annotations

import random

import pytest

from pyrover import ROVER, SCTKROVER, Hypothesis, Token
from pyrover.voting import ConfidenceVoter


def sources(*rows):
    return [Hypothesis.of([Token(w, conf=c) for w, c in row]) for row in rows]


def case_a():
    words = [("a b c", [0.9, 0.9, 0.9]), ("a x c", [0.9, 0.4, 0.9]), ("a b c", [0.9, 0.5, 0.9]), ("a c", [0.9, 0.9])]
    return sources(*[list(zip(ws.split(), cs)) for ws, cs in words])


def program_scores(arcs, method, alpha, null_conf):
    """{word: score} for the arcs [(word or None, conf)] of one node, as the program computes it."""
    occ, conf_sum, conf_max, total_conf = {}, {}, {}, 0.0
    for word, conf in arcs:
        conf = null_conf if word is None else conf
        occ[word] = occ.get(word, 0) + 1
        conf_sum[word] = conf_sum.get(word, 0.0) + conf
        conf_max[word] = max(conf_max.get(word, 0.0), conf)
        total_conf += conf
    part = {
        "meth1": lambda w: conf_sum[w] / occ[w],
        "maxconf": lambda w: conf_max[w],
        "avgconf": lambda w: conf_sum[w] / total_conf,
    }[method]
    return {w: alpha * occ[w] / len(arcs) + (1 - alpha) * part(w) for w in occ}


def test_avgconf_is_the_share_of_the_confidence_of_the_slot():
    # slot 1: b .9, x .4, b .5, null .8, sum 2.6
    d = SCTKROVER(method="avgconf", alpha=0.2, null_conf=0.8).combine(case_a()).decisions[1]
    scores = {c.key: c.score for c in d.candidates}
    assert d.key == "b"
    assert scores == pytest.approx(
        {"b": 0.1 + 0.8 * 1.4 / 2.6, "x": 0.05 + 0.8 * 0.4 / 2.6, None: 0.05 + 0.8 * 0.8 / 2.6}, abs=1e-12
    )


def test_meth1_is_the_mean_confidence():
    # b: .1 + .8 * .7 = .66; null: .05 + .8 * .8 = .69
    d = SCTKROVER(method="meth1", alpha=0.2, null_conf=0.8).combine(case_a()).decisions[1]
    assert d.key is None and d.score == pytest.approx(0.69, abs=1e-12)


@pytest.mark.parametrize("method", ["meth1", "avgconf", "maxconf"])
def test_scores_equal_the_program_formula_on_random_slots(method):
    rng = random.Random(7)
    slots = 0
    for _ in range(300):
        rows = [[(rng.choice("abc"), round(rng.uniform(0.05, 1), 2)) for _ in range(rng.randint(1, 6))] for _ in range(4)]
        alpha, null_conf = rng.choice([0.0, 0.3, 0.7]), rng.choice([0.1, 0.5, 0.8])
        result = SCTKROVER(method=method, alpha=alpha, null_conf=null_conf).combine(sources(*rows))
        for j, d in enumerate(result.decisions):
            arcs = []
            for s in range(4):
                tokens = result.network.tokens(j, s)
                arcs.append((tokens[0].value, tokens[0].conf) if tokens else (None, None))
            want = program_scores(arcs, method, alpha, null_conf)
            assert {c.key: c.score for c in d.candidates} == pytest.approx(want, abs=1e-12)
            slots += 1
    assert slots > 1000


def test_avgconf_with_weights_uses_weighted_confidences():
    # weights 3, 1: a 3 * .5 = 1.5, b 1 * .9 = .9, sum 2.4
    d = SCTKROVER(method="avgconf", alpha=0.0, weights=[3, 1]).combine(sources([("a", 0.5)], [("b", 0.9)])).decisions[0]
    assert {c.key: c.score for c in d.candidates} == pytest.approx({"a": 1.5 / 2.4, "b": 0.9 / 2.4}, abs=1e-12)


def test_avgconf_with_no_confidence_in_the_slot_keeps_the_vote_share():
    d = SCTKROVER(method="avgconf", alpha=0.5).combine(sources([("a", 0.0)], [("a", 0.0)], [("b", 0.0)])).decisions[0]
    assert {c.key: c.score for c in d.candidates} == pytest.approx({"a": 1 / 3, "b": 1 / 6}, abs=1e-12)


def test_share_mode_with_the_null_fraction():
    # weights 1, 2, 1: a 1 * .5, null 2 * (2 / 4) = 1, b 1 * .9, sum 2.4
    hyps = [Hypothesis.of([Token("a", conf=0.5), Token("z", conf=1.0)]), Hypothesis.of([Token("z", conf=1.0)]),
            Hypothesis.of([Token("b", conf=0.9), Token("z", conf=1.0)])]
    voter = ConfidenceVoter("share", alpha=0.4, null_conf_mode="fraction")
    d = ROVER(voter=voter, weights=[1, 2, 1]).combine(hyps).decisions[0]
    want = {"a": 0.1 + 0.6 * 0.5 / 2.4, None: 0.2 + 0.6 * 1 / 2.4, "b": 0.1 + 0.6 * 0.9 / 2.4}
    assert {c.key: c.score for c in d.candidates} == pytest.approx(want, abs=1e-12)
