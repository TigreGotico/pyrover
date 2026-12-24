from __future__ import annotations

import itertools
import math
import os
import random
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

from pyrover import ROVER, MemberGaps, NaiveBayesROVER, Hypothesis, WeightedROVER, describe

ROOT = Path(__file__).resolve().parent.parent


def chars(**kwargs):
    kwargs.setdefault("smoothing", 0)  # the rule of the paper; the default of the class is 1
    return NaiveBayesROVER(tokenizer=list, detokenizer="".join, **kwargs)


def scores(rover, hyps):
    """The candidates of the only slot of one combination: key -> score."""
    (decision,) = rover.combine(hyps).decisions
    return {c.key: c.score for c in decision.candidates}


# Hand case 1. Three sources, three items of two characters. The reference of each item, then the sources:
#   item 1: ref ab, S0 ab, S1 bb, S2 ab      slots (ref: S0 S1 S2): (a: a b a) (b: b b b)
#   item 2: ref ba, S0 aa, S1 ba, S2 bb      slots: (b: a b b) (a: a a b)
#   item 3: ref aa, S0 aa, S1 aa, S2 ab      slots: (a: a a a) (a: a a b)
# Slots with the reference a: 4 (item 1 first, item 2 second, item 3 both). With b: 2. N = 6.
# P(a) = 4/6, P(b) = 2/6. C_i(c, x), as c given x (the reference):
#   x = a (4 slots)   S0: a 4, b 0   S1: a 3, b 1   S2: a 2, b 2
#   x = b (2 slots)   S0: a 1, b 1   S1: a 0, b 2   S2: a 0, b 2
# Accuracies: S0 (4 + 1) / 6, S1 (3 + 2) / 6, S2 (2 + 2) / 6.
CASE1 = (["ab", "ba", "aa"], [["ab", "bb", "ab"], ["aa", "ba", "bb"], ["aa", "aa", "ab"]])


def case1(**kwargs):
    references, rows = CASE1
    return chars(**kwargs).fit(rows, references)


def test_hand_case_one_scores_are_the_products_of_the_table():
    rover = case1()
    assert rover.accuracies == (5 / 6, 5 / 6, 4 / 6)
    # slot a b b: a = 4/6 * 4/4 * 1/4 * 2/4 = 1/12, b = 2/6 * 1/2 * 2/2 * 2/2 = 1/6
    got = scores(rover, ["a", "b", "b"])
    assert got["a"] == pytest.approx(math.log(F(1, 12)), abs=1e-12)
    assert got["b"] == pytest.approx(math.log(F(1, 6)), abs=1e-12)
    assert rover(["a", "b", "b"]) == "b"
    # slot a a b: a = 4/6 * 1 * 3/4 * 2/4 = 1/4, b = 2/6 * 1/2 * 0 * 1 = 0
    got = scores(rover, ["a", "a", "b"])
    assert got["a"] == pytest.approx(math.log(F(1, 4)), abs=1e-12)
    assert got["b"] == -math.inf
    assert rover(["a", "a", "b"]) == "a"


# Hand case 2: sources 0 and 1 are poor on b, source 2 is reliable. One character in each item.
#   4 items with the reference b: (S0 S1 S2) = (a a b) (a a b) (b a b) (b b b)
#   4 items with the reference a: (a a a) in each
# N = 8, P(a) = P(b) = 4/8.
#   x = b (4 slots)  S0: a 2, b 2   S1: a 3, b 1   S2: a 0, b 4
#   x = a (4 slots)  S0: a 4        S1: a 4        S2: a 4
# Accuracies: S0 (4 + 2) / 8 = 3/4, S1 (4 + 1) / 8 = 5/8, S2 8/8 = 1.
CASE2 = (
    ["b", "b", "b", "b", "a", "a", "a", "a"],
    [["a", "a", "b"], ["a", "a", "b"], ["b", "a", "b"], ["b", "b", "b"]] + [["a", "a", "a"]] * 4,
)


def case2(**kwargs):
    references, rows = CASE2
    return chars(**kwargs).fit(rows, references)


def test_two_poor_sources_that_agree_lose_to_the_reliable_third():
    rover = case2()
    assert rover.accuracies == (3 / 4, 5 / 8, 1.0)
    # slot a a b: a = 1/2 * 1 * 1 * 0 = 0, b = 1/2 * 2/4 * 3/4 * 4/4 = 3/16
    got = scores(rover, ["a", "a", "b"])
    assert got["a"] == -math.inf
    assert got["b"] == pytest.approx(math.log(F(3, 16)), abs=1e-12)
    assert rover(["a", "a", "b"]) == "b"
    assert ROVER(tokenizer=list, detokenizer="".join)(["a", "a", "b"]) == "a"


def test_when_every_score_is_minus_infinity_the_best_source_wins():
    # slot b b a: a has P0(b|a) = 0, b has P2(a|b) = 0. The best source in training is S2 (accuracy 1).
    rover = case2()
    result = rover.combine(["b", "b", "a"])
    (decision,) = result.decisions
    assert [c.score for c in decision.candidates] == [-math.inf, -math.inf]
    assert result.text == "a"
    assert decision.margin == 0.0
    assert "tie" in decision.flags
    # with order="given" the first source of the caller wins
    assert case2(order="given")(["b", "b", "a"]) == "b"


def test_the_merge_order_is_the_accuracy_order_and_a_tie_keeps_the_caller_order():
    assert case2().align(["a", "b", "c"]).order == (2, 0, 1)
    assert case2(order="given").align(["a", "b", "c"]).order == (0, 1, 2)
    assert case1().align(["a", "b", "c"]).order == (0, 1, 2)  # S0 and S1 have the accuracy 5/6, S2 has 4/6


def test_smoothing_changes_the_winner_of_a_zero_slot():
    # smoothing 1 over the keys {a, b, null}: K = 3
    # slot b b a: a = 5/11 * 1/7 * 1/7 * 5/7 = 25/3773, b = 5/11 * 3/7 * 2/7 * 1/7 = 30/3773
    rover = case2(smoothing=1)
    got = scores(rover, ["b", "b", "a"])
    assert got["a"] == pytest.approx(math.log(F(25, 3773)), abs=1e-12)
    assert got["b"] == pytest.approx(math.log(F(30, 3773)), abs=1e-12)
    assert rover(["b", "b", "a"]) == "b"
    assert case2()(["b", "b", "a"]) == "a"


def test_a_key_that_the_references_never_hold_scores_minus_infinity():
    # S0 wrote z in one item where the reference has b. z is a key of the table but not of the references.
    rover = chars().fit([["z", "b"], ["b", "b"], ["a", "a"]], ["b", "b", "a"])
    got = scores(rover, ["z", "b"])
    assert got["z"] == -math.inf
    # b = P(b) * P0(z|b) * P1(b|b) = 2/3 * 1/2 * 1
    assert got["b"] == pytest.approx(math.log(F(1, 3)), abs=1e-12)
    assert rover(["z", "b"]) == "b"
    # with smoothing the key has a count of 0 + smoothing
    smooth = chars(smoothing=1).fit([["z", "b"], ["b", "b"], ["a", "a"]], ["b", "b", "a"])
    assert math.isfinite(scores(smooth, ["z", "b"])["z"])


def test_agreement_keeps_the_key_even_when_the_table_has_not_seen_it():
    rover = case2()
    assert rover(["a", "a", "a"]) == "a"
    assert rover(["z", "z", "z"]) == "z"
    assert rover(["b", "b", "b"]) == "b"
    assert scores(rover, ["z", "z", "z"]) == {"z": -math.inf}


def test_the_null_is_a_key_like_any_other():
    # item 1: ref ab, S0 a (null at b), S1 ab.  item 2: ref a, S0 a, S1 ab (null at b of the reference)
    # slots: (a: a a) (b: null b) (a: a a) (null: null b)
    # N = 4, P(a) = 2/4, P(b) = 1/4, P(null) = 1/4
    # S0: x = b: null 1.  x = null: null 1.   S1: x = b: b 1.  x = null: b 1.
    rover = chars().fit([["a", "ab"], ["a", "ab"]], ["ab", "a"])
    assert rover.accuracies == (3 / 4, 3 / 4)
    # slot (null, b): null = 1/4 * P0(null|null) 1 * P1(b|null) 1 = 1/4; b = 1/4 * P0(null|b) 1 * P1(b|b) 1 = 1/4
    got = scores(rover, ["", "b"])
    assert got[None] == pytest.approx(math.log(F(1, 4)), abs=1e-12)
    assert got["b"] == pytest.approx(math.log(F(1, 4)), abs=1e-12)


def test_refusals():
    for smoothing in (-1, -0.5, float("nan"), float("inf"), True, "1", None):
        with pytest.raises(ValueError, match="smoothing"):
            NaiveBayesROVER(smoothing=smoothing)
    with pytest.raises(ValueError, match="order"):
        NaiveBayesROVER(order="weight")
    with pytest.raises(TypeError, match="voter"):
        NaiveBayesROVER(voter=object())
    with pytest.raises(TypeError, match="weights"):
        NaiveBayesROVER(weights=[1, 2])
    with pytest.raises(TypeError, match="gaps"):
        NaiveBayesROVER(gaps=MemberGaps(3))
    with pytest.raises(TypeError, match="weights"):
        case2().combine(["a", "b", "c"], [1, 2, 3])


def test_combine_needs_a_fit():
    with pytest.raises(ValueError, match="call fit"):
        NaiveBayesROVER()(["a", "b"])


def test_fit_refuses_bad_training_data():
    with pytest.raises(ValueError, match="empty"):
        NaiveBayesROVER().fit([], [])
    with pytest.raises(ValueError, match="no source"):
        NaiveBayesROVER().fit([[]], ["a"])
    with pytest.raises(ValueError, match="item 1 has 1 sources, item 0 has 2"):
        NaiveBayesROVER().fit([["a", "b"], ["a"]], ["a", "a"])
    with pytest.raises(ValueError, match="1 references for 2 items"):
        NaiveBayesROVER().fit([["a", "b"], ["a", "b"]], ["a"])
    with pytest.raises(ValueError, match="no token"):
        NaiveBayesROVER().fit([["", ""]], [""])


def test_a_failed_fit_keeps_the_earlier_fit():
    rover = case2()
    before = (rover.accuracies, rover.voter)
    with pytest.raises(ValueError):
        rover.fit([["a", "b"], ["a"]], ["a", "a"])
    assert (rover.accuracies, rover.voter) == before
    assert rover(["a", "a", "b"]) == "b"


def test_combine_with_another_number_of_sources_than_the_fit_raises():
    with pytest.raises(ValueError, match="fitted with 3 sources, 2 sources given"):
        case2()(["a", "b"])


def test_a_second_fit_replaces_the_first():
    rover = case2()
    rover.fit(CASE1[1], CASE1[0])
    assert rover.accuracies == (5 / 6, 5 / 6, 4 / 6)


def test_the_default_smoothing_is_1():
    assert NaiveBayesROVER().smoothing == 1.0
    references, rows = CASE2
    rover = NaiveBayesROVER(tokenizer=list, detokenizer="".join).fit(rows, references)
    # same table as the smoothing 1 case: slot b b a has a = 25/3773 and b = 30/3773
    assert rover(["b", "b", "a"]) == "b"
    assert scores(rover, ["b", "b", "a"])["b"] == pytest.approx(math.log(F(30, 3773)), abs=1e-12)


def test_describe_lists_the_parameters():
    settings = describe(case2(smoothing=0.5))["settings"]
    assert settings["smoothing"] == 0.5
    assert settings["order"] == "accuracy"


def test_the_policies_and_the_words_work_as_in_rover():
    references = ["the cat sat", "a dog ran"]
    rows = [["the cat sat", "the cat sad", "the hat sat"], ["a dog ran", "a dog run", "a log ran"]]
    rover = NaiveBayesROVER().fit(rows, references)
    assert rover(["the cat sat", "the cat sad", "the hat sat"]) == "the cat sat"


# --- an independent check with exact fractions ---------------------------------------------------


def exact_choice(rows, references, test, smoothing):
    """The keys of the maximum of the exact product of Eq. 5, that product, and the key of the best source by accuracy.

    One token or none in each cell, so each item is one slot, and an item with no token has no slot.
    A cell with no token is the key None."""
    items = []
    for r, row in zip(references, rows):
        if r or any(row):
            items.append((r or None, [c or None for c in row]))
    m, n = len(rows[0]), len(items)
    keys = {None} | {r for r, _ in items} | {c for _, row in items for c in row}
    a, k = F(smoothing), len(keys)
    given = {x: sum(r == x for r, _ in items) for x in keys}

    def p_source(i, c, x):
        den = given.get(x, 0) + a * k
        return (sum(1 for r, row in items if r == x and row[i] == c) + a) / den if den else F(0)

    seen = [c or None for c in test]
    product = {}
    for x in set(seen):
        value = (given.get(x, 0) + a) / (n + a * k)
        for i in range(m):
            value *= p_source(i, seen[i], x)
        product[x] = value
    top = max(product.values())
    accuracy = [sum(row[i] == r for r, row in items) / n for i in range(m)]
    best = min(range(m), key=lambda i: (-accuracy[i], i))
    return {x for x, v in product.items() if v == top}, top, seen[best]


@pytest.mark.parametrize("smoothing", [0, 1, F(1, 2)])
def test_the_vote_equals_the_exact_argmax_on_random_cases(smoothing):
    rng = random.Random(11 + int(smoothing * 2))
    letters = "abc"
    checked = zeros = 0
    for _ in range(300):
        m = rng.randint(2, 4)
        n = rng.randint(2, 8)
        references = ["".join(rng.choice(letters) for _ in range(rng.randint(0, 1))) for _ in range(n)]
        rows = [["".join(rng.choice(letters) for _ in range(rng.randint(0, 1))) for _ in range(m)] for _ in range(n)]
        if not any(references) and not any(any(row) for row in rows):
            continue
        test = ["".join(rng.choice(letters) for _ in range(rng.randint(0, 1))) for _ in range(m)]
        rover = chars(smoothing=float(smoothing)).fit(rows, references)
        got = rover.combine(test).decisions
        if not got:
            continue
        (decision,) = got
        argmax, top, best = exact_choice(rows, references, test, smoothing)
        checked += 1
        if top == 0:
            zeros += 1
            assert decision.key == best, (rows, references, test)
        else:
            assert decision.key in argmax, (rows, references, test)
    assert checked > 250
    assert (zeros > 0) == (smoothing == 0)


# --- permutation and determinism ---------------------------------------------------------------


def test_the_sources_in_any_order_give_the_same_output_with_accuracy_order():
    references, rows = CASE2
    tests = [["a", "a", "b"], ["b", "b", "a"], ["a", "b", "b"], ["b", "a", "a"], ["z", "a", "b"], ["a", "", "b"]]
    expected = [case2()(t) for t in tests]
    for perm in itertools.permutations(range(3)):
        rover = chars().fit([[row[i] for i in perm] for row in rows], references)
        assert [rover([t[i] for i in perm]) for t in tests] == expected, perm


SCRIPT = """
import random
from pyrover import NaiveBayesROVER

rng = random.Random(5)
for smoothing in (0, 1):
    for order in ("accuracy", "given"):
        refs = ["".join(rng.choice("abcd") for _ in range(rng.randint(2, 6))) for _ in range(30)]
        rows = [["".join(c if rng.random() < 0.7 else rng.choice("abcd") for c in r) for _ in range(4)] for r in refs]
        rover = NaiveBayesROVER(tokenizer=list, detokenizer="".join, smoothing=smoothing, order=order).fit(rows, refs)
        print(rover.accuracies)
        for row in rows[:10]:
            result = rover.combine(row)
            print(result.text, [(d.key, d.score, d.margin, sorted(d.flags)) for d in result.decisions])
"""


def test_the_output_is_the_same_for_two_hash_seeds():
    outputs = []
    for seed in (0, 123):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
        done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0].count("\n") == 44


@pytest.mark.parametrize("fits", [80, pytest.param(400, marks=pytest.mark.slow)])
def test_a_fit_does_not_depend_on_the_earlier_fit(fits):
    rng = random.Random(4)
    for _ in range(fits):
        refs = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(12)]
        rows3 = [["".join(c if rng.random() < 0.6 else rng.choice("abc") for c in r) for _ in range(3)] for r in refs]
        rows2 = [["".join(c if rng.random() < 0.6 else rng.choice("abc") for c in r) for _ in range(2)] for r in refs]
        refit = chars().fit(rows3, refs).fit(rows2, refs)
        fresh = chars().fit(rows2, refs)
        assert refit.accuracies == fresh.accuracies
        for row in rows2[:6]:
            assert refit.combine(row).decisions[0].candidates[0].score == fresh.combine(row).decisions[0].candidates[0].score


def test_combine_with_more_sources_than_fitted_raises():
    with pytest.raises(ValueError, match="fitted with 3 sources, 4 sources given"):
        case2()(["a", "b", "c", "a"])


@pytest.mark.parametrize("sources", [2, 4])
def test_a_network_with_another_number_of_sources_than_fitted_raises(sources):
    from pyrover import ProgressiveAligner

    network = ProgressiveAligner().build([Hypothesis.of(["a"]) for _ in range(sources)])
    with pytest.raises(ValueError, match=f"fitted with 3 sources, {sources} sources given"):
        case2().vote(network)


@pytest.mark.parametrize("smoothing", [5e-324, 1e308])
def test_an_extreme_smoothing_does_not_crash(smoothing):
    rover = case2(smoothing=smoothing)
    assert rover(["a", "a", "b"]) in ("a", "b")
    assert rover(["b", "b", "a"]) in ("a", "b")


def test_the_sources_can_be_an_iterator():
    assert case2()(iter(["a", "a", "b"])) == "b"


@pytest.mark.parametrize("sources", [["a"], "a"])
def test_weights_are_refused_before_the_number_and_the_type_of_the_sources(sources):
    fitted = NaiveBayesROVER().fit([["a", "b"]], ["a"])
    with pytest.raises(TypeError, match="^NaiveBayesROVER takes no weights$"):
        fitted.combine(sources, weights=[1.0])
