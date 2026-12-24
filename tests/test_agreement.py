from __future__ import annotations

import itertools
import os
import random
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from pyrover import AgreementROVER, Hypothesis, Protect
from pyrover.reliability import ReliabilityVoter
from pyrover.bootstrap import paired_bootstrap

from helpers import bench, close, slow

_generators = bench("generators")
make_items = _generators.make_items

ROOT = Path(__file__).resolve().parent.parent

# Three sources on four items of one word. The equal-weight vote is a, b, d, f.
HAND = [["a", "a", "a"], ["b", "b", "c"], ["d", "e", "d"], ["f", "f", "g"]]

# Source 0 agrees with the vote on 6 of 7 items; the sources 1 and 2 each on 4 of 7. The last item,
# x / y / y, is the one that the weights can turn.
SPLIT = [
    ["a", "a", "b"], ["c", "c", "d"], ["e", "e", "f"],
    ["g", "h", "g"], ["i", "j", "i"], ["k", "l", "k"],
    ["x", "y", "y"],
]


def test_round_one_accuracies_by_hand():
    # votes: a b d f. Source 0 agrees on 4 of 4: 5/6. Source 1 misses d: 3 of 4, 4/6. Source 2 misses b and f: 2 of 4, 3/6.
    rover = AgreementROVER(rounds=1).fit(HAND)
    assert rover.accuracies == pytest.approx((5 / 6, 4 / 6, 3 / 6), abs=1e-15)


def test_the_hand_case_converges_after_one_round():
    # with these accuracies the votes are a b d f again: b by 0 and 1, d by 0 and 2, f by 0 and 1
    rover = AgreementROVER().fit(HAND)
    assert (rover.rounds_run, rover.converged) == (1, True)
    assert rover.accuracies == pytest.approx((5 / 6, 4 / 6, 3 / 6), abs=1e-15)


def test_a_source_equal_to_the_vote_everywhere_gets_n_plus_1_over_n_plus_2():
    rover = AgreementROVER().fit([["a", "a", "a"]] * 5 + [["b", "b", "c"]])
    assert rover.accuracies[0] == pytest.approx(7 / 8, abs=1e-15)
    assert rover.accuracies[1] == pytest.approx(7 / 8, abs=1e-15)
    assert rover.accuracies[2] == pytest.approx(6 / 8, abs=1e-15)


def weighted_winner(values, accuracies, labels):
    """The winner of a slot by Eq. 14, in exact arithmetic (labels 3, so (1 - p) / 2 is rational)."""
    score = {}
    for v in set(values):
        s = F(1)
        for given, p in zip(values, accuracies):
            s *= p if given == v else (1 - p) / (labels - 1)
        score[v] = s
    return max(score, key=score.get)


def test_the_rounds_limit_stops_a_vote_that_still_changes():
    # round 0: x / y / y votes y. Counts: 7/9, 5/9, 5/9. With 3 labels, x beats y: .7778 * .2222^2 = .0384 against .5556^2 * .1111 = .0343
    acc = (F(7, 9), F(5, 9), F(5, 9))
    assert weighted_winner(["x", "y", "y"], acc, 3) == "x"
    for values in SPLIT[:-1]:
        assert weighted_winner(values, acc, 3) == max(set(values), key=values.count)
    one = AgreementROVER(rounds=1, labels=3).fit(SPLIT)
    assert one.accuracies == pytest.approx((7 / 9, 5 / 9, 5 / 9), abs=1e-15)
    assert (one.rounds_run, one.converged) == (1, False)
    assert one.combine(SPLIT[-1]).text == "x"


def test_the_second_round_counts_the_changed_vote():
    # the vote of the last item is now x: source 0 agrees on 7 of 7, 8/9; sources 1 and 2 on 3 of 7, 4/9
    two = AgreementROVER(rounds=10, labels=3).fit(SPLIT)
    assert two.accuracies == pytest.approx((8 / 9, 4 / 9, 4 / 9), abs=1e-15)
    assert (two.rounds_run, two.converged) == (2, True)


def test_round_zero_is_the_equal_weight_vote_of_the_class_settings():
    # weights are refused; the first vote uses the aligner and the policies of the class
    with pytest.raises(TypeError):
        AgreementROVER(weights=[1, 2, 3])
    with pytest.raises(TypeError):
        AgreementROVER(voter=None)


def test_parameters_are_checked():
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError, match="rounds"):
            AgreementROVER(rounds=bad)
    with pytest.raises(ValueError, match="labels"):
        AgreementROVER(labels=1)


def test_the_fit_checks_its_input_like_the_other_classes():
    with pytest.raises(ValueError, match="empty"):
        AgreementROVER().fit([])
    with pytest.raises(ValueError, match="item 1 has 2 sources"):
        AgreementROVER().fit([["a", "b", "c"], ["a", "b"]])
    with pytest.raises(ValueError, match="fit"):
        AgreementROVER().combine(["a", "b", "c"])


def test_fit_returns_the_engine_and_the_voter_is_a_reliability_voter():
    rover = AgreementROVER(labels=7)
    assert rover.fit(HAND) is rover
    assert isinstance(rover.voter, ReliabilityVoter) and rover.voter.labels == 7


def test_the_accuracies_do_not_depend_on_the_order_of_the_items():
    base = AgreementROVER(labels=3).fit(SPLIT)
    for seed in range(5):
        items = SPLIT[:]
        random.Random(seed).shuffle(items)
        shuffled = AgreementROVER(labels=3).fit(items)
        assert shuffled.accuracies == base.accuracies
        assert (shuffled.rounds_run, shuffled.converged) == (base.rounds_run, base.converged)


def test_the_accuracies_follow_the_sources_in_any_order():
    base = AgreementROVER(labels=3).fit(SPLIT)
    for order in itertools.permutations(range(3)):
        permuted = AgreementROVER(labels=3).fit([[item[i] for i in order] for item in SPLIT])
        assert permuted.accuracies == tuple(base.accuracies[i] for i in order)


_agreement = bench("agreement")
ACCURACIES, pooled = _agreement.ACCURACIES, _agreement.pooled


@pytest.mark.parametrize("seeds", [3, slow(20)])
def test_the_order_of_the_accuracies_is_recovered_without_references(seeds):
    recovered = 0
    for seed in range(seeds):
        data = make_items(ACCURACIES, seed)
        p = AgreementROVER().fit([srcs for _, srcs in data]).accuracies
        recovered += p[0] > p[1] > max(p[2], p[3]) > p[4]
    assert recovered == seeds
    page = (ROOT / "docs" / "algorithms" / "AgreementROVER.md").read_text(encoding="utf-8")
    assert "the accuracies come out in the right order in 20 of 20 seeds" in page


def difference(counts, name, base):
    return paired_bootstrap(counts[name], counts[base], B=2000, alpha=0.025, seed=0)


@pytest.mark.parametrize("seeds", [range(1), slow(range(5))])
def test_independent_errors_the_vote_does_not_change(seeds):
    counts, _ = pooled((0.0,) * 5, seeds)
    for name in ("AgreementROVER", "OneCoinROVER"):
        d = difference(counts, name, "ROVER")
        assert d.low <= d.delta <= d.high and d.low <= 0 <= d.high


@pytest.mark.parametrize("seeds", [range(2), slow(range(5))])
def test_shared_errors_of_the_weak_sources_pull_the_weights_to_the_majority(seeds):
    counts, fitted = pooled((0.0, 0.5, 0.5, 0.5, 0.5), seeds)
    # the source with the accuracy 0.95 gets less than a weak source in each seed
    assert all(p[0] < max(p[2], p[3]) for p in fitted)
    d = difference(counts, "AgreementROVER", "ROVER")
    assert d.low > 0  # worse than ROVER()
    d = difference(counts, "AgreementROVER", "OneCoinROVER")
    assert d.low <= 0 <= d.high


@pytest.mark.parametrize("case, seeds", [("independent", range(1)), ("the same, correlation 0.5", range(2))])
def test_the_first_seeds_give_the_errors_of_the_result_file(case, seeds):
    counts, _ = pooled(_agreement.CASES[case], seeds)
    stored = bench("results").load("agreement")[case]["errors"]
    assert {name: [e for _, e in row] for name, row in counts.items()} == {name: row[: 100 * len(seeds)] for name, row in stored.items()}


@pytest.mark.parametrize("case", _agreement.CASES)
def test_the_intervals_of_the_result_file_follow_from_its_errors(case):
    stored = bench("results").load("agreement")[case]
    assert close(_agreement.intervals(stored["errors"]), stored["against"])


@pytest.mark.slow
@pytest.mark.parametrize("correlation", [0.0, 0.3, 0.5])
def test_the_simulation_gives_the_result_file(correlation):
    script = bench("agreement")
    (case,) = (name for name, row in script.CASES.items() if row == (0.0, *[correlation] * 4))
    assert close(script.study(script.CASES[case]), bench("results").load("agreement")[case])


SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT / 'bench')!r})
from generators import make_items
from pyrover import AgreementROVER
data = make_items({ACCURACIES!r}, 3, items=20)
rover = AgreementROVER().fit([s for _, s in data])
print(rover.accuracies, rover.rounds_run, rover.converged)
for _, s in data[:3]:
    print(rover.combine(s).text)
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_the_output_is_the_same_for_hash_seeds_0_and_1():
    first, second = run_script(0), run_script(1)
    assert first.count("\n") == 4
    assert first == second


def test_start_vote_takes_the_options_of_the_class():
    # Three-way ties go to the first source in merge order; reversed, that is source 2.
    # Source 0: 9 of 12 slots, source 1: 9, source 2: 11; (hits + 1) / (slots + 2).
    items = [["a b c", "a x c", "a y c"]] * 3 + [["a b c", "a b c", "a y c"]]
    rover = AgreementROVER(rounds=1, order=lambda hyps: list(range(len(hyps)))[::-1]).fit(items)
    assert rover.accuracies == pytest.approx([10 / 14, 10 / 14, 12 / 14], abs=1e-12)


def test_fit_counts_against_the_vote_before_the_policies():
    # Consensus per block: a 1 c, x 2 z, a 1 c, x 1 z. Hits of 12 slots: 10, 11, 12, three blocks.
    items = [["a 1 c", "a 2 c", "a 1 c"], ["x 1 z", "x 2 z", "x 2 z"], ["a 1 c"] * 3, ["x 2 z", "x 1 z", "x 1 z"]] * 3
    guard = Protect({"digit": lambda w: w.isdigit()}, action="abstain")
    rover = AgreementROVER(labels=3, policies=[guard]).fit(items)
    assert rover.accuracies == pytest.approx([31 / 38, 34 / 38, 37 / 38], abs=1e-12)
    assert rover.policies == (guard,)
    assert "2" not in rover(["x 1 z", "x 2 z", "x 2 z"]).split()


def _cut(token):
    """A normaliser that is not idempotent: it cuts one final s each time."""
    return replace(token, value=token.value[:-1] if token.value.endswith("s") else token.value)


def test_fit_normalises_the_sources_once():
    rover = AgreementROVER(normalizer=_cut).fit([["glass"] * 3] * 8)
    assert rover.accuracies == pytest.approx((9 / 10,) * 3, abs=1e-15)
    assert rover.converged
    assert rover(["glass"] * 3) == "glas"


def test_the_later_vote_after_a_fit_with_such_a_normaliser():
    # by hand, on "glas glas dog" 8 times and "cat dog cat": consensus glas and cat, so 10/11, 9/11 and 2/11
    items = [["glass", "glass", "dogs"]] * 8 + [["cat", "dog", "cat"]]
    rover = AgreementROVER(normalizer=_cut).fit(items)
    assert rover.accuracies == pytest.approx((10 / 11, 9 / 11, 2 / 11), abs=1e-15)
    assert rover(["x", "y", "z"]) == "x"
    assert rover(["glass", "glass", "dogs"]) == "glas"


def test_round_zero_uses_equal_weights_not_those_of_the_hypotheses():
    rows = [("a", "b", "b"), ("c", "d", "d"), ("e", "f", "f")]
    items = [[Hypothesis.of(x, weight=w) for x, w in zip(row, (5, 1, 1))] for row in rows]
    rover = AgreementROVER().fit(items)
    assert rover.accuracies == pytest.approx((1 / 5, 4 / 5, 4 / 5), abs=1e-15)
    assert rover(["x", "y", "y"]) == "y"


@pytest.mark.parametrize(
    "item, accuracies",
    [
        (["dogs", "dog", "cat"], (9 / 10, 9 / 10, 1 / 10)),  # without the normaliser: 9/10, 1/10, 1/10
        (["glass", "glas", "glas"], (1 / 10, 9 / 10, 9 / 10)),  # with it applied twice: 9/10 for each
    ],
)
def test_fit_counts_each_source_normalised_exactly_once(item, accuracies):
    rover = AgreementROVER(normalizer=_cut).fit([item] * 8)
    assert rover.accuracies == pytest.approx(accuracies, abs=1e-15)
