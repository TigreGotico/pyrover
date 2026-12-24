from __future__ import annotations

import contextlib
import io
import itertools
import math
import os
import random
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

from helpers import assert_prints_its_comments, docs_section, fenced
from pyrover import (
    ROVER, Abstain, BayesROVER, OneCoinROVER, Hypothesis, MemberGaps, PositionalAligner, Token, WeightedROVER,
    describe,
)
from pyrover.reliability import ReliabilityVoter
from pyrover.voting import FrequencyVoter, build_candidates
from pyrover.gaps import without

ROOT = Path(__file__).resolve().parent.parent
WORDS = [f"w{i}" for i in range(10)]


# --- the voter ---------------------------------------------------------------------------------


def scores(result, j=0):
    return {c.key: c.score for c in result.decisions[j].candidates}


def test_voter_labels_3_by_hand():
    # sources x, y, y with p = .9, .6, .6 and k = 3.
    # x: .9 * .2 * .2 = .036; y: .05 * .6 * .6 = .018; the one label that nobody gave: .05 * .2 * .2 = .002; total .056
    result = ROVER(voter=ReliabilityVoter([0.9, 0.6, 0.6], labels=3)).combine(["x", "y", "y"])
    s = scores(result)
    assert s["x"] == pytest.approx(9 / 14, abs=1e-12)
    assert s["y"] == pytest.approx(9 / 28, abs=1e-12)
    assert result.text == "x"
    assert ROVER()(["x", "y", "y"]) == "y"


def test_voter_labels_10_by_hand():
    # x: .9 * (.4/9)^2, y: (.1/9) * .36, 8 labels that nobody gave: (.1/9) * (.4/9)^2 each
    x = F(9, 10) * (F(4, 10) / 9) ** 2
    y = (F(1, 10) / 9) * F(36, 100)
    nobody = 8 * (F(1, 10) / 9) * (F(4, 10) / 9) ** 2
    total = x + y + nobody
    result = ROVER(voter=ReliabilityVoter([0.9, 0.6, 0.6], labels=10)).combine(["x", "y", "y"])
    s = scores(result)
    assert s["x"] == pytest.approx(float(x / total), abs=1e-12)
    assert s["y"] == pytest.approx(float(y / total), abs=1e-12)
    assert x < y
    assert result.text == "y"


def brute_force(accuracies, labels, given):
    """Eq. 14 of Zhang et al. 2016 with exact fractions. `given[i]` is a word, or None for a silent source."""
    words = sorted({g for g in given if g is not None})
    k = max(labels, len(words))
    options = words + [f"#nobody{i}" for i in range(k - len(words))]
    weight = {}
    for option in options:
        product = F(1)
        for p, g in zip(accuracies, given):
            if g is not None:
                p = F(p)
                product *= p if g == option else (1 - p) / (k - 1)
        weight[option] = product
    total = sum(weight.values())
    return {w: weight[w] / total for w in words}


def test_voter_matches_the_brute_force_on_500_random_slots():
    rng = random.Random(11)
    checked = beyond_k = silent_seen = 0
    while checked < 500:
        m = rng.randint(1, 6)
        accuracies = [rng.uniform(0.05, 0.95) for _ in range(m)]
        labels = rng.choice([2, 2, 3, 4, 10])
        given = [rng.choice("abcde") for _ in range(m)]
        silent = {i for i in range(m) if rng.random() < 0.3}
        if len(silent) == m:
            continue
        voter = ReliabilityVoter(accuracies, labels)
        net = ROVER().align(given)
        slot = without(net.slots[0], net, silent)
        candidates = build_candidates(slot, net)
        voter.score(candidates, slot, net)
        want = brute_force(accuracies, labels, [None if i in silent else g for i, g in enumerate(given)])
        assert len(candidates) == len(want)
        for c in candidates:
            assert c.score == pytest.approx(float(want[c.key]), abs=1e-12)
        checked += 1
        beyond_k += len(candidates) > labels
        silent_seen += bool(silent)
    assert beyond_k > 20 and silent_seen > 100  # the random cases do reach both paths


def test_voter_scores_do_not_depend_on_the_merge_order():
    accuracies = [0.9, 0.55, 0.7, 0.3]
    sources = ["a", "b", "b", "c"]
    seen = {
        order: scores(ROVER(voter=ReliabilityVoter(accuracies, 10), order=order).combine(sources))
        for order in ("given", "weight", "canonical", "centroid")
    }
    assert seen["given"] == seen["canonical"] == seen["weight"] == seen["centroid"]  # equal bits


def test_voter_uses_the_accuracy_of_the_caller_index_not_the_merge_order():
    # "canonical" merges the sources in another order than the caller gives them
    sources = ["b", "a"]
    voter = ReliabilityVoter([0.9, 0.6], 10)
    for order in ("given", "canonical"):
        assert ROVER(voter=voter, order=order)(sources) == "b"


def test_voter_on_a_multi_word_network_scores_every_slot():
    result = ROVER(voter=ReliabilityVoter([0.9, 0.6, 0.6], labels=3)).combine(["a x", "a y", "a y"])
    # slot 0: all say a: .9 * .6 * .6 = .324 against 2 labels of nobody at .05 * .2 * .2 = .002 each: .324 / .328 = 81/82
    assert scores(result, 0)["a"] == pytest.approx(81 / 82, abs=1e-12)
    assert scores(result, 1)["x"] == pytest.approx(9 / 14, abs=1e-12)


def test_voter_with_member_gaps_ignores_the_silent_source():
    # source 2 has no word in the run, so only sources 0 and 1 vote there
    sources = ["a b c d e", "a b c d e", "a"]
    rover = ROVER(voter=ReliabilityVoter([0.6, 0.6, 0.9], labels=2), gaps=MemberGaps(min_len=3))
    result = rover.combine(sources)
    # slot 1: sources 0, 1 say b; source 2 is silent. q(b) = .36 / (.36 + .16)
    assert scores(result, 1)["b"] == pytest.approx(9 / 13, abs=1e-12)
    assert "member_gap" in result.decisions[1].flags
    # without the gap rule, source 2 votes null with .9
    plain = ROVER(voter=ReliabilityVoter([0.6, 0.6, 0.9], labels=2)).combine(sources)
    assert scores(plain, 1)["b"] != scores(result, 1)["b"]


def test_voter_errors():
    for bad in ([], [0.0, 0.5], [1.0], [-0.1], [1.5], [float("nan")], [float("inf")], [True], ["0.5"], [None]):
        with pytest.raises(ValueError, match="accuracies"):
            ReliabilityVoter(bad)
    for bad in (1, 0, -3, True, 2.5, "3", None):
        with pytest.raises(ValueError, match="labels"):
            ReliabilityVoter([0.5], labels=bad)
    assert ReliabilityVoter([0.5, F(1, 2), 1], labels=2) if False else ReliabilityVoter([0.5, F(1, 2)], labels=2).accuracies == (0.5, 0.5)
    with pytest.raises(ValueError, match=r"3 accuracies for 2 sources"):
        ROVER(voter=ReliabilityVoter([0.9, 0.8, 0.7])).combine(["a", "b"])
    with pytest.raises(ValueError, match=r"1 accuracies for 2 sources"):
        ROVER(voter=ReliabilityVoter([0.9])).combine(["a", "b"])


def test_voter_tie_break_is_the_default_chain():
    assert ReliabilityVoter([0.5]).tie_break == ("score", "weight", "order")
    assert ReliabilityVoter([0.5], tie_break=("text",)).tie_break == ("text",)
    # two equal sources disagree: the first source wins by order
    assert ROVER(voter=ReliabilityVoter([0.7, 0.7]))(["b", "a"]) == "b"


# --- one M step and one E step by hand ---------------------------------------------------------


def em_by_fractions(patterns, labels, rounds, exact=True):
    """The accuracies after `rounds` rounds of M step then E step, with exact fractions (floats when `exact` is False).

    `patterns` is a list of tuples of labels 0..labels-1, one tuple for each slot."""
    m = len(patterns[0])
    one = F(1) if exact else 1.0
    q = []
    for pattern in patterns:  # Eq. 3.1: the vote share
        q.append([one * pattern.count(l) / m for l in range(labels)])
    for _ in range(rounds):
        p = [sum(q[j][pat[i]] for j, pat in enumerate(patterns)) / len(patterns) for i in range(m)]
        if not exact:
            p = [float(x) for x in p]
        q = []
        for pat in patterns:
            weight = []
            for l in range(labels):
                product = one
                for i in range(m):
                    product *= p[i] if pat[i] == l else (1 - p[i]) / (labels - 1)
                weight.append(product)
            q.append([w / sum(weight) for w in weight])
    return p


def test_one_m_step_and_one_e_step_by_hand():
    # three slots, three sources, k = 2: aaa, aab, aba (a = label 0, b = label 1)
    items = [["a", "a", "a"], ["a", "a", "b"], ["a", "b", "a"]]
    # Start, vote share: q(aaa) = (1, 0); q(aab) = q(aba) = (2/3, 1/3)
    # M step: p0 = (1 + 2/3 + 2/3) / 3 = 7/9; p1 = (1 + 2/3 + 1/3) / 3 = 2/3; p2 = (1 + 1/3 + 2/3) / 3 = 2/3
    one = OneCoinROVER(labels=2, max_iter=1).fit(items)
    assert one.accuracies == pytest.approx((7 / 9, 2 / 3, 2 / 3), abs=1e-12)
    # E step with p = (7/9, 2/3, 2/3):
    #   aaa: label a 7/9 * 2/3 * 2/3 = 28/81, label b 2/9 * 1/3 * 1/3 = 2/81, so q = (14/15, 1/15)
    #   aab: label a 7/9 * 2/3 * 1/3 = 14/81, label b 2/9 * 1/3 * 2/3 = 4/81, so q = (7/9, 2/9)
    #   aba: label a 7/9 * 1/3 * 2/3 = 14/81, label b 2/9 * 2/3 * 1/3 = 4/81, so q = (7/9, 2/9)
    # M step: p0 = (14/15 + 7/9 + 7/9) / 3 = 112/135; p1 = (14/15 + 7/9 + 2/9) / 3 = 29/45; p2 = 29/45
    two = OneCoinROVER(labels=2, max_iter=2).fit(items)
    assert two.accuracies == pytest.approx((112 / 135, 29 / 45, 29 / 45), abs=1e-12)
    # the same numbers from an independent computation with fractions
    pats = [(0, 0, 0), (0, 0, 1), (0, 1, 0)]
    assert [float(x) for x in em_by_fractions(pats, 2, 1)] == pytest.approx(one.accuracies, abs=1e-12)
    assert [float(x) for x in em_by_fractions(pats, 2, 2)] == pytest.approx(two.accuracies, abs=1e-12)
    assert (one.iterations, one.converged) == (1, False)


def test_em_with_three_labels_and_a_silent_source_matches_the_fractions():
    # k = 3, sources a, b, c with a label of each in 3 slots; the fractions code has no silent source
    items = [["x", "y", "x"], ["x", "x", "z"], ["y", "y", "y"], ["z", "z", "x"]]
    pats = [(0, 1, 0), (0, 0, 1), (0, 0, 0), (0, 0, 1)]  # numbered by first appearance
    for rounds in (1, 2, 5):
        got = OneCoinROVER(labels=3, max_iter=rounds, tol=0.0).fit(items).accuracies
        want = [float(x) for x in em_by_fractions(pats, 3, rounds)]
        assert got == pytest.approx(want, abs=1e-12)


def test_em_divides_a_silent_source_by_its_own_slots():
    # source 2 is silent in the 4 slots of "b c d e" with min_len 4, so it has a cell in 1 slot of the first item
    items = [["a b c d e", "a b c d e", "a"]]
    fit = OneCoinROVER(labels=2, gaps=MemberGaps(min_len=4), max_iter=1).fit(items)
    # slot 0 pattern (0,0,0); slots 1..4 pattern (0,0,None). Start q = (1, 0) in all patterns.
    # p0 = p1 = 5/5 = 1 (clipped to 1 - 1e-6); p2 = 1/1 = 1 (clipped)
    assert fit.accuracies == pytest.approx((1 - 1e-6, 1 - 1e-6, 1 - 1e-6), abs=1e-15)
    items = [["a b c d e", "a b c d f", "a"]]
    fit = OneCoinROVER(labels=2, gaps=MemberGaps(min_len=4), max_iter=1).fit(items)
    # slots: (a a a), (b b -), (c c -), (d d -), (e f -) with k = 2; start q = vote share
    # p0 = (1 + 1 + 1 + 1 + 1/2) / 5 = 9/10; p1 = (1 + 1 + 1 + 1 + 1/2) / 5; p2 = 1 / 1, clipped
    assert fit.accuracies == pytest.approx((0.9, 0.9, 1 - 1e-6), abs=1e-12)


def test_bayes_by_hand():
    # references a, a, b, c; source 0 says a, a, b, c (4 hits); source 1 says a, b, b, a (hits: a, b = 2)
    items = [["a", "a"], ["a", "b"], ["b", "b"], ["c", "a"]]
    fit = BayesROVER().fit(items, ["a", "a", "b", "c"])
    # p = (hits + 1) / (n + 2): (4 + 1) / 6 and (2 + 1) / 6
    assert fit.accuracies == (5 / 6, 3 / 6)
    assert fit.accuracies == pytest.approx((5 / 6, 0.5), abs=1e-15)


def test_bayes_counts_slots_with_insertions_and_deletions():
    # reference "a b c": source 0 "a c" has a null for b (a miss); source 1 "a b c" has 3 hits. n = 3
    fit = BayesROVER().fit([["a c", "a b c"]], ["a b c"])
    assert fit.accuracies == pytest.approx((3 / 5, 4 / 5), abs=1e-15)
    # reference "a": source 0 inserts z (the true key of that slot is null: a miss); source 1 has a null there (a hit)
    fit = BayesROVER().fit([["a z", "a"]], ["a"])
    assert fit.accuracies == pytest.approx((2 / 4, 3 / 4), abs=1e-15)


def test_bayes_divides_by_the_slots_where_a_source_has_a_cell():
    # source 2 is silent in the 4 last slots: n = 1 for it
    fit = BayesROVER(gaps=MemberGaps(min_len=4)).fit([["a b c d e", "a b c d f", "a"]], ["a b c d e"])
    assert fit.accuracies == pytest.approx((6 / 7, 5 / 7, 2 / 3), abs=1e-15)


def test_bayes_ignores_gaps_of_the_reference():
    fit = BayesROVER(gaps=MemberGaps(min_len=2)).fit([["a b c", "a b c"]], ["a"])
    # the reference has 3 slots, of which 2 are null; the sources are right in none of those two slots, but they have a cell in all
    assert fit.accuracies == pytest.approx((2 / 5, 2 / 5), abs=1e-15)


# --- fit: shapes and errors ----------------------------------------------------------------------


def test_fit_returns_self_and_sets_a_tuple_of_floats():
    bayes = BayesROVER()
    assert bayes.fit([["a", "b"]], ["a"]) is bayes
    assert isinstance(bayes.accuracies, tuple) and all(type(p) is float for p in bayes.accuracies)
    ds = OneCoinROVER()
    assert ds.fit([["a", "b", "a"]]) is ds
    assert isinstance(ds.accuracies, tuple) and all(type(p) is float for p in ds.accuracies)
    assert len(ds.accuracies) == 3


def test_fit_again_replaces_the_accuracies_and_the_voter():
    bayes = BayesROVER()
    bayes.fit([["a", "b"]], ["a"])
    first = bayes.accuracies
    bayes.fit([["a", "b"], ["b", "b"]], ["b", "b"])
    assert bayes.accuracies != first
    assert bayes.voter.accuracies == bayes.accuracies
    ds = OneCoinROVER().fit([["a", "b", "a"]])
    first_ds = ds.accuracies
    ds.fit([["a", "b", "a"], ["a", "a", "a"], ["b", "b", "a"]])
    assert ds.voter.accuracies == ds.accuracies
    assert ds.accuracies != first_ds


def test_fit_errors():
    for rover in (BayesROVER(), OneCoinROVER()):
        extra = (["a"],) if isinstance(rover, BayesROVER) else ()
        with pytest.raises(ValueError, match="empty"):
            rover.fit([], *([[]] if extra else []))
        with pytest.raises(ValueError, match="item 2"):
            rover.fit([["a", "b"], ["a", "b"], ["a"]], *(([["a"] * 3]) if extra else []))
        with pytest.raises(ValueError, match="no source"):
            rover.fit([[]], *([["a"]] if extra else []))
    with pytest.raises(ValueError, match="2 references for 1 items"):
        BayesROVER().fit([["a", "b"]], ["a", "a"])


def test_one_coin_refuses_a_source_that_is_silent_everywhere():
    with pytest.raises(ValueError, match="source 1"):
        OneCoinROVER(gaps=MemberGaps(min_len=2)).fit([["a b c", "", "a b c"]])
    # Bayes: no cell at all gives (0 + 1) / (0 + 2)
    fit = BayesROVER(gaps=MemberGaps(min_len=2)).fit([["a b c", "", "a b c"]], ["a b c"])
    assert fit.accuracies[1] == 0.5


def test_combine_errors():
    for rover in (BayesROVER(), OneCoinROVER()):
        with pytest.raises(ValueError, match="call fit"):
            rover.combine(["a", "b"])
        with pytest.raises(ValueError, match="call fit"):
            rover(["a", "b"])
    for cls in (BayesROVER, OneCoinROVER):
        with pytest.raises(TypeError, match="the accuracies are the weights"):
            cls([0.9, 0.8], weights=[1, 2])
        with pytest.raises(TypeError, match="the accuracies are the weights"):
            cls([0.9, 0.8]).combine(["a", "b"], weights=[1, 2])
        with pytest.raises(TypeError, match="sets its own voter"):
            cls([0.9, 0.8], voter=FrequencyVoter())
        with pytest.raises(ValueError, match="labels"):
            cls(labels=1)
        with pytest.raises(ValueError, match="accuracies"):
            cls([0.9, 1.0])
        with pytest.raises(ValueError, match="3 accuracies for 2 sources"):
            cls([0.9, 0.8, 0.7]).combine(["a", "b"])
    for bad in (0, -1, True, 1.5, "5"):
        with pytest.raises(ValueError, match="max_iter"):
            OneCoinROVER(max_iter=bad)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            OneCoinROVER(tol=bad)


def test_accuracies_given_to_the_constructor_vote_without_a_fit():
    for cls in (BayesROVER, OneCoinROVER):
        rover = cls([0.9, 0.6, 0.6], labels=3)
        assert rover.accuracies == (0.9, 0.6, 0.6)
        assert rover(["x", "y", "y"]) == "x"


def test_describe_lists_the_accuracies():
    rover = BayesROVER(labels=4).fit([["a", "b"]], ["a"])
    settings = describe(rover)["settings"]
    assert settings["voter"]["class"] == "pyrover.reliability.ReliabilityVoter"
    assert settings["voter"]["settings"]["accuracies"] == list(rover.accuracies)
    assert settings["voter"]["settings"]["labels"] == 4
    assert describe(OneCoinROVER())["settings"]["voter"] is None


# --- the planted accuracies --------------------------------------------------------------------


def planted_items(rng, accuracies, n, labels=10):
    """Labels drawn from the one-coin model: a source is right with probability p, else uniformly wrong."""
    items, truth = [], []
    for _ in range(n):
        z = rng.randrange(labels)
        truth.append(WORDS[z])
        item = []
        for p in accuracies:
            if rng.random() < p:
                item.append(WORDS[z])
            else:
                item.append(WORDS[rng.choice([l for l in range(labels) if l != z])])
        items.append(item)
    return items, truth


PLANTED = (0.95, 0.85, 0.7, 0.7, 0.6)


@pytest.mark.parametrize("seeds", [3, pytest.param(20, marks=pytest.mark.slow)])
def test_planted_accuracies_are_estimated_in_every_seed(seeds):
    worst = {"ds": 0.0, "bayes": 0.0}
    for seed in range(seeds):
        items, truth = planted_items(random.Random(seed), PLANTED, 2000)
        ds = OneCoinROVER(labels=10).fit(items)
        bayes = BayesROVER(labels=10).fit(items, truth)
        for name, fit in (("ds", ds), ("bayes", bayes)):
            error = max(abs(a - b) for a, b in zip(fit.accuracies, PLANTED))
            worst[name] = max(worst[name], error)
            assert error < 0.05, (name, seed, fit.accuracies)
            e = fit.accuracies
            assert e[0] > e[1] > e[2] and e[0] > e[1] > e[3] and e[2] > e[4] and e[3] > e[4], (name, seed, e)
        assert ds.converged, seed
    print("worst error", worst)


# --- the log-likelihood never falls --------------------------------------------------------------


def log_likelihood(p, items, labels):
    """sum over slots of log sum_l (1/k) prod_i P(z_i | l): one-word items, explicit labels, plain floats."""
    total = 0.0
    for item in items:
        words = sorted(set(item))
        k = max(labels, len(words))
        options = words + [None] * (k - len(words))
        terms = []
        for option in options:
            term = 0.0
            for pi, w in zip(p, item):
                term += math.log(pi) if w == option else math.log((1 - pi) / (k - 1))
            terms.append(math.exp(term) / k)
        total += math.log(math.fsum(terms))
    return total


@pytest.mark.parametrize("cases", [10, pytest.param(50, marks=pytest.mark.slow)])
def test_log_likelihood_never_falls_from_one_round_to_the_next(cases):
    rng = random.Random(5)
    compared = 0
    for case in range(cases):
        m = rng.randint(2, 5)
        labels = rng.choice([3, 5, 10])
        truth_p = [rng.uniform(0.3, 0.9) for _ in range(m)]
        items, _ = planted_items(rng, truth_p, rng.randint(20, 80), labels=labels)
        items = [[w for w in item] for item in items]
        previous = -math.inf
        for rounds in range(1, 13):
            fit = OneCoinROVER(labels=labels, max_iter=rounds, tol=0.0).fit(items)
            if min(fit.accuracies) <= 1e-6 or max(fit.accuracies) >= 1 - 1e-6:
                break  # the clip changes the step
            ll = log_likelihood(fit.accuracies, items, labels)
            assert ll >= previous - 1e-9, (case, rounds, ll, previous)
            assert fit.log_likelihood == pytest.approx(ll, abs=1e-8)
            previous = ll
            compared += rounds > 1
    assert compared > 4 * cases  # most cases run many rounds without a clipped accuracy


def test_tol_and_max_iter_decide_when_the_loop_stops():
    items = [["a", "a", "a"], ["a", "a", "b"], ["a", "b", "a"]]
    loose = OneCoinROVER(labels=2, tol=0.5).fit(items)
    assert (loose.iterations, loose.converged) == (2, True)  # the first change that can be measured is after round 2
    tight = OneCoinROVER(labels=2, tol=1e-12, max_iter=500).fit(items)
    assert tight.converged and 2 < tight.iterations < 500
    # a change equal to tol stops the loop: tol is the change between round 2 and round 3
    two, three = (OneCoinROVER(labels=2, max_iter=n).fit(items).accuracies for n in (2, 3))
    change = max(abs(a - b) for a, b in zip(two, three))
    assert 0 < change
    exact = OneCoinROVER(labels=2, tol=change).fit(items)
    assert (exact.iterations, exact.converged) == (3, True)
    capped = OneCoinROVER(labels=2, tol=0.0, max_iter=3).fit(items)
    assert (capped.iterations, capped.converged) == (3, False)


def test_an_accuracy_is_clipped_to_the_open_interval():
    fit = OneCoinROVER(labels=10).fit([["a", "a", "b"]] * 50)
    assert fit.accuracies == (1 - 1e-6, 1 - 1e-6, 1e-6)


def test_em_depends_on_the_pattern_counts_only():
    items = [["a", "a", "b"], ["a", "b", "b"], ["c", "c", "c"], ["a", "a", "a"]]
    once = OneCoinROVER(labels=4).fit(items)
    many = OneCoinROVER(labels=4).fit(items * 250)
    assert many.accuracies == pytest.approx(once.accuracies, abs=1e-12)
    assert many.log_likelihood == pytest.approx(250 * once.log_likelihood, rel=1e-12)


# --- order, hash seed ----------------------------------------------------------------------------


def test_permuting_the_sources_permutes_the_accuracies():
    rng = random.Random(3)
    items, truth = planted_items(rng, PLANTED, 400)
    perm = [3, 0, 4, 1, 2]
    permuted = [[item[i] for i in perm] for item in items]
    for make, args in ((OneCoinROVER, ()), (BayesROVER, (truth,))):
        a = make().fit(items, *args).accuracies
        b = make().fit(permuted, *args).accuracies
        assert b == pytest.approx([a[i] for i in perm], abs=1e-9)


def test_the_order_of_the_items_does_not_change_a_bit():
    rng = random.Random(4)
    items, truth = planted_items(rng, PLANTED, 300)
    order = list(range(300))
    rng.shuffle(order)
    shuffled = [items[i] for i in order]
    shuffled_truth = [truth[i] for i in order]
    ds = OneCoinROVER().fit(items)
    ds2 = OneCoinROVER().fit(shuffled)
    assert ds.accuracies == ds2.accuracies
    assert (ds.iterations, ds.converged, ds.log_likelihood) == (ds2.iterations, ds2.converged, ds2.log_likelihood)
    assert BayesROVER().fit(items, truth).accuracies == BayesROVER().fit(shuffled, shuffled_truth).accuracies


SCRIPT = """
import random
from pyrover import BayesROVER, OneCoinROVER, MemberGaps
rng = random.Random(9)
items, truth = [], []
for _ in range(200):
    n = rng.randint(1, 5)
    ref = [rng.choice("abcdef") for _ in range(n)]
    truth.append(" ".join(ref))
    row = []
    for p in (0.9, 0.7, 0.5):
        row.append(" ".join(w if rng.random() < p else rng.choice("abcdefg") for w in ref if rng.random() < 0.95))
    items.append(row)
ds = OneCoinROVER(labels=7, gaps=MemberGaps(min_len=2)).fit(items)
bayes = BayesROVER(labels=7).fit(items, truth)
print(ds.accuracies, ds.iterations, ds.converged, ds.log_likelihood)
print(bayes.accuracies)
for rover in (ds, bayes):
    result = rover.combine(items[0])
    print(result.text, [(d.key, d.score, d.margin) for d in result.decisions])
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_the_output_is_the_same_for_three_hash_seeds():
    outputs = [run_script(seed) for seed in (0, 1, 2)]
    assert outputs[0].count("\n") == 4
    assert outputs[0] == outputs[1] == outputs[2]


# --- the known limit: shared errors --------------------------------------------------------------


def shared_error_items(seed=2, n=1000, labels=10):
    """Source 0 is right with probability .9. Sources 1 to 4 always say the same word, right with probability .6."""
    rng = random.Random(seed)
    items, truth = [], []
    for _ in range(n):
        z = rng.randrange(labels)
        wrong = lambda: WORDS[rng.choice([l for l in range(labels) if l != z])]
        good = WORDS[z] if rng.random() < 0.9 else wrong()
        weak = WORDS[z] if rng.random() < 0.6 else wrong()
        items.append([good, weak, weak, weak, weak])
        truth.append(WORDS[z])
    return items, truth


def test_one_coin_trusts_sources_that_share_their_errors():
    # Ghahramani and Kim 2003: independence "results in performance biased toward majority voting".
    items, truth = shared_error_items()
    ds = OneCoinROVER(labels=10).fit(items)
    assert all(p > ds.accuracies[0] for p in ds.accuracies[1:])
    assert ds.accuracies[0] < 0.6 and ds.accuracies[1:] == (1 - 1e-6,) * 4  # the four copies reach the clip
    # the real accuracy of source 0 is higher than that of the four copies
    real = [sum(item[i] == t for item, t in zip(items, truth)) / len(items) for i in range(5)]
    assert real[0] > max(real[1:]) + 0.2


def test_bayes_ranks_the_good_source_first_on_the_same_case():
    items, truth = shared_error_items()
    bayes = BayesROVER(labels=10).fit(items, truth)
    assert bayes.accuracies[0] > max(bayes.accuracies[1:])
    assert bayes.accuracies[0] == pytest.approx(0.9, abs=0.05)
    assert bayes.accuracies[1] == pytest.approx(0.6, abs=0.05)


# --- the engines with the rest of pyrover ------------------------------------------------------


def test_combine_with_a_policy_times_chunks_and_a_record():
    tokens = [
        [Token("a", 0.0, 0.5), Token("b", 0.5, 1.0), Token("c", 1.0, 1.5)],
        [Token("a", 0.0, 0.5), Token("x", 0.5, 1.0), Token("c", 1.0, 1.5)],
        [Token("a", 0.0, 0.5), Token("x", 0.5, 1.0), Token("c", 1.0, 1.5)],
    ]
    # slot 1 with k = 3: b .95 * .225 * .225 = .04809375; x .025 * .55 * .55 = .0075625; nobody .025 * .225 * .225 = .001265625
    total = 0.04809375 + 0.0075625 + 0.001265625
    result = BayesROVER([0.95, 0.55, 0.55], labels=3).combine(tokens)
    assert [d.key for d in result.decisions] == ["a", "b", "c"]
    assert result.decisions[1].score == pytest.approx(0.04809375 / total, abs=1e-12)
    assert result.decisions[1].margin == pytest.approx((0.04809375 - 0.0075625) / total, abs=1e-12)
    # times: the winner "b" has one supporter, with its own times
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0.0, 0.5), ("b", 0.5, 1.0), ("c", 1.0, 1.5)]
    record = result.to_dict()
    assert record["text"] == "a b c"
    assert record["decisions"][1]["candidates"][0]["score"] == result.decisions[1].score
    # a chunk ends only at a slot where the sources agree: the contested slot 1 keeps "a b c" together
    assert [(c.span, c.text) for c in result.chunks(1)] == [((0, 3, 0.0, 1.5), "a b c")]
    # Abstain reads the vote weights, not the scores: 1 against 2 is a margin of 1/3
    masked = BayesROVER([0.95, 0.55, 0.55], labels=3, policies=[Abstain(min_margin=0.5)]).combine(tokens)
    assert masked.text == "a <?> c" and "abstained" in masked.decisions[1].flags
    kept = BayesROVER([0.95, 0.55, 0.55], labels=3, policies=[Abstain(min_margin=0.2)]).combine(tokens)
    assert kept.text == "a b c"


def test_positional_aligner_and_other_rover_arguments_are_accepted():
    rover = OneCoinROVER([0.8, 0.7, 0.6], aligner=PositionalAligner(), tokenizer=str.split)
    assert rover(["a b", "a c", "a c"]) in ("a b", "a c")
    assert isinstance(rover, ROVER) and not isinstance(rover, WeightedROVER)


def test_weighted_rover_is_not_changed():
    assert WeightedROVER([1, 1, 3])(["a", "a", "b"]) == "b"


# --- the examples of the docs ------------------------------------------------------------------


def run_example(name, heading="Example"):
    """Run the first code block of a section of a docs page; return the printed lines and the lines that the comments promise."""
    code = fenced(docs_section(f"algorithms/{name}.md", heading))[0]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        namespace = {}
        exec(code, namespace)
    promised = [line.split("# ", 1)[1] for line in code.splitlines() if line.startswith("print(") and "# " in line]
    return out.getvalue().splitlines(), promised, namespace


def test_the_example_of_bayes_rover_runs_as_written():
    printed, promised, ns = run_example("BayesROVER")
    assert printed == promised == ["(0.6666666666666666, 0.8333333333333334, 0.75)", "y", "x"]
    # 7, 9 and 8 hits on 10 slots with the reference a..j: (hits + 1) / 12
    assert ns["rover"].accuracies == pytest.approx((8 / 12, 10 / 12, 9 / 12), abs=1e-15)


def test_the_example_of_the_one_coin_rover_runs_as_written():
    assert assert_prints_its_comments(fenced(docs_section("algorithms/OneCoinROVER.md", "Example"))[0]) == ["bus", "car"]
    printed, promised, ns = run_example("OneCoinROVER", "A longer example")
    assert printed == promised == ["[0.829, 0.917, 0.829]", "8 True", "y", "x"]
    p = ns["rover"].accuracies
    assert p[0] == p[2] and p[1] > p[0]  # the first and the third source have the same counts


def test_the_labels_effect_of_the_docs():
    # labels = 3: x has 9/14 of the probability; labels = 10: y wins
    assert BayesROVER([0.9, 0.6, 0.6], labels=3)(["x", "y", "y"]) == "x"
    assert BayesROVER([0.9, 0.6, 0.6], labels=10)(["x", "y", "y"]) == "y"
    assert scores(BayesROVER([0.9, 0.6, 0.6], labels=3).combine(["x", "y", "y"]))["x"] == pytest.approx(9 / 14, abs=1e-12)


def test_the_accuracies_of_the_one_coin_example_match_a_plain_em():
    _, _, ns = run_example("OneCoinROVER", "A longer example")
    patterns = [tuple({w: n for n, w in enumerate(dict.fromkeys(row))}[w] for w in row) for row in ns["items"]]
    want = [float(x) for x in em_by_fractions(patterns, 10, 8, exact=False)]
    assert list(ns["rover"].accuracies) == pytest.approx(want, abs=1e-9)


def test_an_even_split_of_equal_accuracies_is_a_tie_for_every_order_of_the_sources():
    for p in (0.51, 0.63, 0.7, 0.9, 0.99):
        for m in (2, 4, 6):
            for xs in itertools.combinations(range(m), m // 2):
                texts = ["x" if i in xs else "y" for i in range(m)]
                decision = BayesROVER([p] * m).combine(texts).decisions[0]
                assert (decision.key, decision.flags) == (texts[0], {"tie"}), (p, texts)


def test_a_word_that_only_the_reference_has_does_not_lengthen_a_gap():
    # B has no w1 and no w2: a run of 2 slots in the vote, below min_len. The reference word r is a miss for all.
    sources = ["x w1 w2 q", "x q", "x w1 w2 q"]
    fit = BayesROVER(gaps=MemberGaps(3)).fit([sources], ["x w1 w2 r q"])
    assert fit.accuracies == pytest.approx((5 / 7, 3 / 7, 5 / 7))
    # a run of 3 slots is a gap, and the reference word inside it belongs to the gap
    sources = ["x w1 w2 w3 q", "x q", "x w1 w2 w3 q"]
    fit = BayesROVER(gaps=MemberGaps(3)).fit([sources], ["x w1 w2 r w3 q"])
    assert fit.accuracies == pytest.approx((6 / 8, 3 / 4, 6 / 8))


def test_a_new_value_of_labels_changes_the_vote():
    rover = BayesROVER([0.9, 0.6, 0.6], labels=3)
    assert rover(["x", "y", "y"]) == "x"
    rover.labels = 10
    assert rover(["x", "y", "y"]) == "y"
    assert rover.accuracies == (0.9, 0.6, 0.6)
    with pytest.raises(ValueError, match="labels"):
        rover.labels = 1
    assert rover.labels == 10


def test_the_documented_defaults():
    assert ReliabilityVoter([0.5]).labels == BayesROVER().labels == OneCoinROVER().labels == 10
    assert (OneCoinROVER().max_iter, OneCoinROVER().tol) == (100, 1e-6)


@pytest.mark.parametrize("cls", [BayesROVER, OneCoinROVER])
def test_describe_lists_the_labels_before_and_after_a_change(cls):
    rover = cls(labels=4)
    assert describe(rover)["settings"]["labels"] == 4
    rover.accuracies = [0.9, 0.8]
    rover.labels = 5
    settings = describe(rover)["settings"]
    assert settings["labels"] == settings["voter"]["settings"]["labels"] == 5


# ---------------------------------------------------------------- underflow and order of the sums


@pytest.mark.parametrize("sources, accuracy, other", [(1001, 0.02, 0.022), (131, 1e-6, 1.1e-6)])
def test_posteriors_that_underflow_keep_their_order(sources, accuracy, other):
    # both accuracies are below 1/10, so a supporter is evidence against its label: fewer supporters win
    half = (sources + 1) // 2
    decision = BayesROVER([accuracy] * (sources - 1) + [other]).combine(["a"] * half + ["b"] * (sources - half)).decisions[0]
    assert decision.key == "b"
    assert "tie" not in decision.flags
    assert decision.margin > 0
    assert all(c.score < sys.float_info.min for c in decision.candidates)


def test_an_exact_tie_that_underflows_stays_a_tie():
    decision = BayesROVER([0.02] * 1000).combine(["a"] * 500 + ["b"] * 500).decisions[0]
    assert "tie" in decision.flags
    assert decision.candidates[0].score == decision.candidates[1].score


@pytest.mark.parametrize("cases", [20, pytest.param(100, marks=pytest.mark.slow)])
def test_the_scores_and_the_winner_do_not_depend_on_the_order_of_the_sources(cases):
    rng = random.Random(0)
    for _ in range(cases):
        accuracies = [rng.choice([0.3, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95]) for _ in range(5)]
        words = [rng.choice("abc") for _ in range(5)]
        seen = []
        for order in itertools.permutations(range(5)):
            d = BayesROVER([accuracies[i] for i in order]).combine([words[i] for i in order]).decisions[0]
            seen.append({c.key: c.score for c in d.candidates})
        assert all(s == seen[0] for s in seen), (accuracies, words)


def test_a_slot_with_a_normal_and_two_underflowed_posteriors():
    # q(b) and q(c) are about exp(-58 * 16) and exp(-59 * 16) times q(a) = 1
    decision = BayesROVER([0.999999] * 63).combine(["a"] * 60 + ["b"] * 2 + ["c"]).decisions[0]
    scores = {c.key: c.score for c in decision.candidates}
    assert scores["a"] == pytest.approx(1.0, abs=1e-12)
    assert 0 < scores["c"] < scores["b"] < sys.float_info.min
    assert decision.key == "a"
    assert decision.margin == pytest.approx(1.0, abs=1e-12)


def test_a_subnormal_posterior_ranks_above_one_that_is_zero():
    # q(b) is near 1e-313, a subnormal float; q(c) is 0 in floats
    decision = BayesROVER([0.999999] * 76).combine(["a"] * 60 + ["b"] * 15 + ["c"]).decisions[0]
    scores = {c.key: c.score for c in decision.candidates}
    assert 0 < scores["c"] < scores["b"] < sys.float_info.min
