"""Accuracies keyed by the name of a source (`by="source"`): hand examples, errors, the differential test of the
sparse EM against the frozen copy of the index code, and a simulation of crowd workers."""
from __future__ import annotations

import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import reliability_reference as reference
from pyrover import (
    ROVER, AgreementROVER, BayesROVER, ClassAwareROVER, OneCoinROVER, Hypothesis, edit_counts, describe,
)
from pyrover.reliability import ReliabilityVoter, _em, _posterior
from pyrover.sim import Channel, corrupt

ROOT = Path(__file__).resolve().parent.parent
CLASSES = (BayesROVER, AgreementROVER, OneCoinROVER)


def item(*pairs):
    """One item: the sources `name:word`, in the order of the caller."""
    return [Hypothesis.of(word, source=name) for name, word in (p.split(":") for p in pairs)]


# Three workers over three items. Worker a is at position 0 in item 0 and at position 2 in item 1.
ITEMS = [item("a:x", "b:x", "c:y"), item("c:x", "b:z", "a:x"), item("b:x", "a:w")]
REFS = ["x", "x", "x"]
# a hits items 0 and 1, misses 2: h = 2, n = 3. b hits 0 and 2, misses 1: h = 2, n = 3. c misses 0, hits 1: h = 1, n = 2.
# H = 5, N = 8, pooled = (5 + 1) / (8 + 2) = 3/5.


def test_bayes_by_source_prior_0_by_hand():
    fit = BayesROVER(by="source", prior=0).fit(ITEMS, REFS)
    assert fit.accuracies == {"a": 2 / 3, "b": 2 / 3, "c": 1 / 2}
    assert fit.default == 3 / 5


def test_bayes_by_source_prior_2_by_hand():
    # (h + 2 * 3/5) / (n + 2): a and b (2 + 6/5) / 5 = 16/25; c (1 + 6/5) / 4 = 11/20
    fit = BayesROVER(by="source", prior=2).fit(ITEMS, REFS)
    assert fit.accuracies == pytest.approx({"a": 0.64, "b": 0.64, "c": 0.55}, abs=1e-15)
    assert fit.default == pytest.approx(0.6, abs=1e-15)
    assert list(fit.accuracies) == ["a", "b", "c"]


def test_the_vote_reads_the_accuracy_by_name_from_eq_14():
    fit = BayesROVER(by="source", prior=2, labels=3).fit(ITEMS, REFS)
    # worker d is unseen and gets the pooled 0.6; the order differs from every item of the fit.
    # x: a right .64, c wrong (1 - .55) / 2 = .225, d wrong (1 - .6) / 2 = .2 -> .0288
    # y: a wrong (1 - .64) / 2 = .18, c right .55, d right .6 -> .0594
    # the one label that nobody gave: .18 * .225 * .2 = .0081; the total is .0963
    result = fit.combine(item("d:y", "a:x", "c:y"))
    scores = {c.key: c.score for c in result.decisions[0].candidates}
    assert scores["x"] == pytest.approx(0.0288 / 0.0963, abs=1e-12)
    assert scores["y"] == pytest.approx(0.0594 / 0.0963, abs=1e-12)
    assert result.text == "y"
    # the same vote with the accuracies of the table written out for a voter of the same table
    voter = ReliabilityVoter(fit.accuracies, labels=3, default=fit.default)
    assert {c.key: c.score for c in ROVER(voter=voter).combine(item("c:y", "d:y", "a:x")).decisions[0].candidates} == pytest.approx(scores, abs=1e-15)


def test_the_voter_with_a_mapping_scores_by_hand():
    voter = ReliabilityVoter({"a": 0.9, "b": 0.6}, labels=3, default=0.6)
    # x: .9 * .2 * .2 = .036; y: .05 * .6 * .6 = .018; the one label that nobody gave: .05 * .2 * .2 = .002; total .056
    result = ROVER(voter=voter).combine(item("c:y", "a:x", "b:y"))
    scores = {c.key: c.score for c in result.decisions[0].candidates}
    # a is x with .9; b and c are y with .6 each
    assert scores["x"] == pytest.approx(9 / 14, abs=1e-12)
    assert scores["y"] == pytest.approx(9 / 28, abs=1e-12)


def test_the_voter_with_a_sequence_is_not_changed():
    result = ROVER(voter=ReliabilityVoter([0.9, 0.6, 0.6], labels=3)).combine(["x", "y", "y"])
    assert {c.key: c.score for c in result.decisions[0].candidates} == pytest.approx({"x": 9 / 14, "y": 9 / 28}, abs=1e-12)


def test_one_coin_by_source_one_round_by_hand():
    items = [item("a:x", "b:x", "c:y"), item("c:x", "b:y", "a:y")]
    # the vote shares: item 0 x 2/3, y 1/3; item 1 (c x, b y, a y) x 1/3, y 2/3
    # a: 2/3 + 2/3 = 4/3 of 2 slots; b: 2/3 + 2/3 = 4/3 of 2; c: 1/3 + 1/3 = 2/3 of 2. H = 10/3, N = 6, pooled 13/24
    zero = OneCoinROVER(by="source", prior=0, max_iter=1).fit(items)
    assert zero.accuracies == pytest.approx({"a": 2 / 3, "b": 2 / 3, "c": 1 / 3}, abs=1e-15)
    assert zero.default == pytest.approx(13 / 24, abs=1e-15)
    assert (zero.iterations, zero.converged) == (1, False)
    # (4/3 + 6 * 13/24) / 8 = 55/96 and (2/3 + 13/4) / 8 = 47/96
    six = OneCoinROVER(by="source", prior=6, max_iter=1).fit(items)
    assert six.accuracies == pytest.approx({"a": 55 / 96, "b": 55 / 96, "c": 47 / 96}, abs=1e-15)
    assert six.default == pytest.approx(13 / 24, abs=1e-15)


def test_agreement_by_source_by_hand():
    items = [item("a:x", "b:x", "c:y"), item("c:y", "b:x", "a:x"), item("a:y", "b:y", "c:x")]
    # the consensus is x, x, y. a and b agree 3 times of 3, c 0 times of 3: H = 6, N = 9, pooled 7/11
    fit = AgreementROVER(by="source", prior=2).fit(items)
    assert fit.accuracies == pytest.approx({"a": 47 / 55, "b": 47 / 55, "c": 14 / 55}, abs=1e-15)
    assert fit.default == pytest.approx(7 / 11, abs=1e-15)
    assert (fit.rounds_run, fit.converged) == (1, True)


@pytest.mark.parametrize("cls", CLASSES)
def test_the_fitted_accuracy_keys_follow_the_sorted_source_names(cls):
    items = [item("c:x", "a:x", "b:y"), item("b:x", "c:x", "a:y")]
    args = (items, ["x", "x"]) if cls is BayesROVER else (items,)
    fit = cls(by="source").fit(*args)
    assert list(fit.accuracies) == ["a", "b", "c"]


def test_one_coin_keys_are_sorted_with_an_unsorted_first_pattern():
    items = [item("b:x", "c:x"), item("a:x", "b:x", "c:y")]
    fit = OneCoinROVER(by="source", max_iter=1).fit(items)
    assert list(fit.accuracies) == ["a", "b", "c"]


@pytest.mark.parametrize("cls", CLASSES)
def test_items_may_have_different_numbers_of_sources_by_source_but_not_by_index(cls):
    items = [item("a:x", "b:x"), item("a:x")]
    args = (items, ["x", "x"]) if cls is BayesROVER else (items,)
    assert set(cls(by="source").fit(*args).accuracies) == {"a", "b"}
    with pytest.raises(ValueError, match="item 1 has 1 sources, item 0 has 2"):
        cls().fit(*args)


@pytest.mark.parametrize("cls", CLASSES)
def test_an_item_with_no_source_is_refused_by_source(cls):
    with pytest.raises(ValueError, match="item 1 has no source"):
        cls(by="source").fit(*([[item("a:x"), []], ["x", "x"]] if cls is BayesROVER else [[item("a:x"), []]]))


@pytest.mark.parametrize("cls", CLASSES)
def test_a_name_that_the_table_lacks_gets_the_default(cls):
    rover = cls(accuracies={"a": 0.9}, by="source", default=0.6, labels=3)
    assert rover.default == 0.6
    result = rover.combine(item("a:x", "z:y", "q:y"))
    # x .9 * .2 * .2 = .036; y .05 * .6 * .6 = .018; nobody .002
    assert {c.key: c.score for c in result.decisions[0].candidates}["x"] == pytest.approx(9 / 14, abs=1e-12)


@pytest.mark.parametrize("cls", CLASSES)
def test_a_name_that_the_table_lacks_is_refused_without_a_default(cls):
    rover = cls(accuracies={"a": 0.9}, by="source")
    with pytest.raises(ValueError, match="no accuracy for the source 'z'"):
        rover.combine(item("a:x", "z:y"))


@pytest.mark.parametrize("cls", CLASSES)
def test_a_duplicate_name_is_refused_in_the_vote(cls):
    rover = cls(accuracies={"a": 0.9, "b": 0.8}, by="source")
    with pytest.raises(ValueError, match="the vote has 2 sources with the name 'a'"):
        rover.combine(item("a:x", "b:x", "a:y"))


def test_a_duplicate_name_is_refused_in_the_fit_and_names_the_item():
    items = [item("a:x", "b:x"), item("a:x", "b:x", "b:y")]
    with pytest.raises(ValueError, match="item 1 has 2 sources with the name 'b'"):
        BayesROVER(by="source").fit(items, ["x", "x"])
    with pytest.raises(ValueError, match="item 1 has 2 sources with the name 'b'"):
        OneCoinROVER(by="source").fit(items)
    with pytest.raises(ValueError, match="item 1 has 2 sources with the name 'b'"):
        AgreementROVER(by="source").fit(items)


def test_sources_without_a_name_share_one_name_and_are_refused():
    with pytest.raises(ValueError, match="2 sources with the name ''"):
        OneCoinROVER(by="source").fit([["x y", "x z"]])


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("by", ["name", "Index", None, 0, ""])
def test_a_bad_by_is_refused(cls, by):
    with pytest.raises(ValueError, match="by must be 'index' or 'source'"):
        cls(by=by)


def test_class_aware_rover_has_no_by():
    with pytest.raises(TypeError):
        ClassAwareROVER({"d": {"1"}}, by="source")
    assert "by" not in describe(ClassAwareROVER({"d": {"1"}}))["settings"]


@pytest.mark.parametrize("cls", CLASSES)
def test_a_prior_needs_by_source(cls):
    with pytest.raises(TypeError, match="need by='source'"):
        cls(prior=3)
    with pytest.raises(TypeError, match="need by='source'"):
        cls(default=0.5)
    with pytest.raises(TypeError, match="need by='source'"):
        cls(accuracies={"a": 0.5})
    with pytest.raises(TypeError, match="mapping"):
        cls(accuracies=[0.5, 0.5], by="source")
    assert cls().prior == 10 and cls(prior=10).prior == 10 and cls(by="source", prior=2.5).prior == 2.5


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("prior", [-1, -0.001, True, False, float("nan"), float("inf"), "3", None])
def test_a_bad_prior_is_refused(cls, prior):
    with pytest.raises(ValueError, match="prior must be a finite number of at least 0"):
        cls(by="source", prior=prior)


@pytest.mark.parametrize("p", [0, 1, -0.1, 1.5, True, float("nan"), "0.5", None])
def test_each_accuracy_of_a_mapping_and_the_default_are_checked(p):
    with pytest.raises(ValueError, match="0 < p < 1"):
        ReliabilityVoter({"a": 0.5, "b": p})
    with pytest.raises(ValueError, match="0 < p < 1"):
        BayesROVER(accuracies={"a": p}, by="source")
    if p is not None:
        with pytest.raises(ValueError, match="0 < p < 1"):
            BayesROVER(by="source", default=p)
        with pytest.raises(ValueError, match="0 < p < 1"):
            ReliabilityVoter({"a": 0.5}, default=p)


def test_the_voter_refuses_an_empty_mapping_without_a_default_and_a_default_with_a_sequence():
    with pytest.raises(ValueError, match="must not be empty"):
        ReliabilityVoter({})
    assert ReliabilityVoter({}, default=0.5).accuracies == {}
    with pytest.raises(TypeError, match="default needs accuracies that are a mapping"):
        ReliabilityVoter([0.5, 0.5], default=0.5)


def test_describe_lists_by_prior_default_and_the_table():
    fit = BayesROVER(by="source", prior=2).fit(ITEMS, REFS)
    settings = describe(fit)["settings"]
    assert (settings["by"], settings["prior"], settings["default"]) == ("source", 2, fit.default)
    assert settings["voter"]["settings"]["accuracies"] == fit.accuracies
    assert settings["voter"]["settings"]["default"] == fit.default


def test_a_second_fit_replaces_the_table_and_the_default():
    rover = BayesROVER(by="source", prior=2).fit(ITEMS, REFS)
    first = (rover.accuracies, rover.default)
    rover.fit([item("e:x", "f:y")], ["x"])
    assert set(rover.accuracies) == {"e", "f"} and rover.default != first[1]
    assert rover.voter.default == rover.default


def test_labels_keep_the_table_and_the_default():
    rover = BayesROVER(by="source", prior=2).fit(ITEMS, REFS)
    table, default = rover.accuracies, rover.default
    rover.labels = 4
    assert (rover.accuracies, rover.default, rover.voter.labels) == (table, default, 4)


def test_a_perfect_worker_is_kept_inside_the_clip_in_every_class():
    items = [item("a:x", "b:x", "c:x")] * 3
    clipped = {"a": 1 - 1e-6, "b": 1 - 1e-6, "c": 1 - 1e-6}
    assert OneCoinROVER(by="source", prior=0).fit(items).accuracies == clipped
    assert AgreementROVER(by="source", prior=0).fit(items).accuracies == clipped
    assert BayesROVER(by="source", prior=0).fit(items, ["x"] * 3).accuracies == clipped
    # every worker has 3 hits in 3 slots: H = N = 9, and the pooled accuracy is 10/11; q is 1 up to the clip, 1e-6
    assert OneCoinROVER(by="source", prior=2).fit(items).default == pytest.approx(10 / 11, abs=1e-5)


def test_setting_default_changes_the_vote_for_an_unseen_name():
    rover = BayesROVER(accuracies={"a": 0.9}, by="source", default=0.6, labels=3)
    votes = item("a:x", "z:y", "q:y")
    first = rover.combine(votes).decisions[0].candidates[0].score
    rover.default = 0.3
    assert rover.voter.default == 0.3
    assert rover.combine(votes).decisions[0].candidates[0].score != first
    with pytest.raises(ValueError, match="0 < p < 1"):
        rover.default = 1


# --- by="source" with fixed names is by="index" -------------------------------------------------


def fixed_items(seed, n=40, workers=4, labels=5):
    rng = random.Random(seed)
    out, refs = [], []
    for _ in range(n):
        words = [rng.choice("abcde"[:labels]) for _ in range(3)]
        refs.append(" ".join(words))
        row = []
        for w in range(workers):
            p = 0.9 - 0.15 * w
            row.append(Hypothesis.of(" ".join(x if rng.random() < p else rng.choice("abcde"[:labels]) for x in words if rng.random() < 0.95), source=f"w{w}"))
        out.append(row)
    return out, refs


def test_one_coin_by_source_with_fixed_names_and_prior_0_is_by_index_to_the_last_bit():
    # The M step of the index path is h / n. With k = 0 the formula is (h + 0 * p) / (n + 0), the same floats.
    # The sums are `math.fsum`, so the order of the terms is not a cause of a difference.
    for seed in range(5):
        items, _ = fixed_items(seed)
        by_index = OneCoinROVER().fit(items)
        by_source = OneCoinROVER(by="source", prior=0).fit(items)
        assert list(by_source.accuracies.values()) == list(by_index.accuracies)
        assert list(by_source.accuracies) == ["w0", "w1", "w2", "w3"]
        assert (by_source.iterations, by_source.converged, by_source.log_likelihood) == (
            by_index.iterations, by_index.converged, by_index.log_likelihood)


def test_bayes_by_source_is_not_by_index_because_the_estimates_differ():
    # The index path counts (h + 1) / (n + 2), and the worker path counts (h + k p) / (n + k): no k gives (h + 1) / (n + 2)
    # for every p, so the two agree only when p = 1/2 and k = 2. Here h/n against (h + 1)/(n + 2) by hand.
    items = [item("a:x", "b:y"), item("a:x", "b:x")]
    index = BayesROVER().fit(items, ["x", "x"])
    assert index.accuracies == (3 / 4, 2 / 4)
    source = BayesROVER(by="source", prior=0).fit(items, ["x", "x"])
    assert source.accuracies == {"a": 1 - 1e-6, "b": 1 / 2}  # a has 2 of 2: clipped
    # H = 3, N = 4, p = 4/6: with k = 2, (2 + 4/3) / 4 for a and (1 + 4/3) / 4 for b
    two = BayesROVER(by="source", prior=2).fit(items, ["x", "x"])
    assert two.accuracies == pytest.approx({"a": 5 / 6, "b": 7 / 12}, abs=1e-15)


# --- the sparse EM against the frozen copy of the index code --------------------------------------


def random_patterns(rng):
    m = rng.randint(2, 6)
    labels = rng.randint(2, 20)
    counts = Counter()
    for _ in range(rng.randint(5, 40)):
        silent = {i for i in range(m) if rng.random() < 0.3}
        if len(silent) == m:
            silent.discard(rng.randrange(m))
        numbers = {}
        row = []
        for i in range(m):
            if i in silent:
                row.append(None)
            else:
                word = rng.randrange(min(labels, 5))
                row.append(numbers.setdefault(word, len(numbers)))
        counts[tuple(row)] += rng.randint(1, 4)
    for i in range(m):  # every source has a cell somewhere
        if all(p[i] is None for p in counts):
            counts[tuple(0 if j == i else None for j in range(m))] += 1
    return counts, m, labels


def sparse(counts):
    return Counter({tuple((i, g) for i, g in enumerate(p) if g is not None): n for p, n in counts.items()})


@pytest.mark.parametrize("fits", [100, pytest.param(500, marks=pytest.mark.slow)])
def test_the_sparse_em_is_the_frozen_em_on_random_fits_to_the_last_bit(fits):
    rng = random.Random(2026)
    converged = Counter()
    for fit_number in range(fits):
        counts, m, labels = random_patterns(rng)
        max_iter = rng.choice([1, 2, 3, 100])
        tol = rng.choice([0.0, 1e-6, 1e-3])
        want = reference.em(counts, m, labels, max_iter, tol)
        got = _em(sparse(counts), m, labels, max_iter, tol)[:4]
        assert got == want, fit_number
        converged[want[2]] += 1
    print(f"differential: {fits} fits equal, {converged[True]} converged, {converged[False]} not")
    assert min(converged[True], converged[False]) > fits / 10


def test_the_sparse_posterior_is_the_frozen_posterior_on_random_slots_with_class_accuracies():
    rng = random.Random(7)
    for _ in range(500):
        m = rng.randint(2, 6)
        labels = rng.randint(2, 20)
        given = [rng.choice([None, 0, 1, 2, 3]) if rng.random() < 0.7 else None for _ in range(m)]
        if all(g is None for g in given):
            given[0] = 0
        c = max(g for g in given if g is not None) + 1
        p = [rng.uniform(0.05, 0.95) for _ in range(m)]
        label_p = None if rng.random() < 0.5 else [[rng.uniform(0.05, 0.95) for _ in range(m)] for _ in range(c)]
        pairs = [(i, g) for i, g in enumerate(given) if g is not None]
        assert _posterior(pairs, p, labels, label_p) == reference.posterior(given, p, labels, label_p)


@pytest.mark.parametrize("fits", [20, pytest.param(100, marks=pytest.mark.slow)])
def test_the_sparse_em_with_a_prior_of_0_is_the_frozen_em_but_for_the_clip_of_the_pooled_value(fits):
    # prior 0 and the index code differ in no float: the test above runs with prior None, this one with 0
    rng = random.Random(11)
    for _ in range(fits):
        counts, m, labels = random_patterns(rng)
        assert _em(sparse(counts), m, labels, 100, 1e-6, 0)[:4] == reference.em(counts, m, labels, 100, 1e-6)


def test_the_em_by_hand_with_a_prior_matches_exact_fractions():
    # two sources, patterns (x, x) 2 times and (x, y) 1 time: the vote shares of (x, y) are 1/2 and 1/2
    counts = Counter({((0, 0), (1, 0)): 2, ((0, 0), (1, 1)): 1})
    p, iterations, converged, _, pooled = _em(counts, 2, 2, 1, 0.0, 2)
    # source 0: 2 * 1 + 1/2 = 5/2 of 3; source 1: 2 * 1 + 1/2 = 5/2 of 3; H = 5, N = 6, pooled = 6/8 = 3/4
    assert pooled == pytest.approx(3 / 4, abs=1e-15)
    assert p == pytest.approx([(5 / 2 + 2 * 3 / 4) / 5] * 2, abs=1e-15)
    assert (iterations, converged) == (1, False)


# --- a simulation of crowd workers ---------------------------------------------------------------


def crowd(seed, workers=40, per_item=5, items=300, length=8, labels=10):
    """`workers` workers of accuracy 0.55 to 0.95; each item has `per_item` workers drawn at random."""
    rng = random.Random(seed)
    vocabulary = [f"w{i}" for i in range(labels)]
    accuracy = {f"w{i:02d}": rng.uniform(0.55, 0.95) for i in range(workers)}
    channel = {name: Channel(1 - p, 0.0, 0.0, "none") for name, p in accuracy.items()}
    data, refs = [], []
    for _ in range(items):
        ref = [rng.choice(vocabulary) for _ in range(length)]
        names = rng.sample(sorted(accuracy), per_item)
        data.append([Hypothesis.of(corrupt(ref, channel[n], vocabulary, rng)[0], source=n) for n in names])
        refs.append(ref)
    return accuracy, data, refs


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0] * len(v)
        for rank, i in enumerate(order):
            out[i] = rank
        return out

    n = len(xs)
    d2 = sum((a - b) ** 2 for a, b in zip(ranks(xs), ranks(ys)))
    return 1 - 6 * d2 / (n * (n * n - 1))


def wer(system, data, refs):
    errors = sum(edit_counts(r, system.combine(h).text.split()).errors for h, r in zip(data, refs))
    return errors / sum(len(r) for r in refs)


@pytest.mark.parametrize("seed", [0, *(pytest.param(seed, marks=pytest.mark.slow) for seed in range(1, 5))])
def test_one_coin_by_source_recovers_the_rank_of_the_workers_and_beats_rover(seed):
    accuracy, data, refs = crowd(seed)
    fit = OneCoinROVER(by="source", labels=10).fit(data)
    answers = Counter(h.source for hyps in data for h in hyps)
    seen = sorted(n for n in accuracy if answers[n] >= 30)
    rho = spearman([accuracy[n] for n in seen], [fit.accuracies[n] for n in seen])
    gain = wer(ROVER(), data, refs) - wer(fit, data, refs)
    print(f"{len(seen)} workers, spearman {rho:.3f}, WER ROVER - DS {gain:+.4f}")
    assert rho >= 0.9
    assert gain > 0


# --- the result does not depend on the hash seed -------------------------------------------------

SCRIPT = """
import random
from pyrover import AgreementROVER, BayesROVER, OneCoinROVER, Hypothesis
rng = random.Random(5)
data, refs = [], []
for _ in range(120):
    ref = [rng.choice("abcdef") for _ in range(4)]
    refs.append(" ".join(ref))
    data.append([Hypothesis.of(" ".join(w if rng.random() < 0.5 + 0.1 * (i % 5) else rng.choice("abcdef") for w in ref),
                               source=f"w{i}") for i in rng.sample(range(30), rng.randint(2, 6))])
ds = OneCoinROVER(by="source").fit(data)
print(ds.accuracies, ds.default, ds.iterations, ds.converged, ds.log_likelihood)
bayes = BayesROVER(by="source").fit(data, refs)
print(bayes.accuracies, bayes.default)
agree = AgreementROVER(by="source").fit(data)
print(agree.accuracies, agree.default, agree.rounds_run)
for rover in (ds, bayes, agree):
    result = rover.combine(data[0])
    print(result.text, [(d.key, d.score, d.margin) for d in result.decisions])
"""


def test_the_output_by_source_is_the_same_for_two_hash_seeds():
    outputs = []
    for seed in (0, 1):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
        done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
        outputs.append(done.stdout)
    assert outputs[0].count("\n") == 6
    assert outputs[0] == outputs[1]
