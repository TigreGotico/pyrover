from __future__ import annotations

import itertools
import math
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from pyrover import paired_bootstrap
from pyrover.bootstrap import bootstrap_wer, interval, mean_and_se, segment_counts

ROOT = Path(__file__).resolve().parent.parent


def test_segment_counts_by_hand():
    refs = ["a b c d", "e f", "g"]
    hyps = ["a b x d", "e", "g h i"]
    # 1 substitution; 1 deletion; 2 insertions
    assert segment_counts(refs, hyps) == [(4, 1), (2, 1), (1, 2)]


def test_segment_counts_lower_and_length_check():
    assert segment_counts(["A b"], ["a b"], lower=True) == [(2, 0)]
    with pytest.raises(ValueError):
        segment_counts(["a"], [])


def test_wer_by_hand_on_three_segments():
    r = bootstrap_wer([(10, 1), (20, 3), (5, 1)], B=10)
    assert r.wer == 5 / 35
    assert r.segments == 3 and r.B == 10 and r.alpha == 0.025


def test_interval_thousand():
    assert interval([float(i) for i in range(1, 1001)], 0.05) == (50.0, 951.0)


def test_interval_ignores_input_order():
    reps = [float(i) for i in range(1, 1001)]
    assert interval(reps[::-1], 0.05) == (50.0, 951.0)


def test_interval_ten():
    reps = [3.0, 1.0, 4.0, 1.5, 9.0, 2.6, 5.0, 3.5, 8.0, 9.7]
    # alpha*B = 1: smallest and largest
    assert interval(reps, 0.1) == (1.0, 9.7)


def test_interval_non_integer_alpha_b():
    reps = [float(i) for i in range(1, 11)]
    # alpha*B = 0.7 -> k = 1 (at least 1)
    assert interval(reps, 0.07) == (1.0, 10.0)
    # alpha*B = 2.5 -> k = 2: r[2], r[B-2+1] = r[9]
    assert interval(reps, 0.25) == (2.0, 9.0)


def test_mean_and_se_by_hand():
    mean, se = mean_and_se([1.0, 2.0, 3.0, 6.0])
    assert mean == 3.0
    # squares 4+1+0+9 = 14, over B-1 = 3
    assert se == math.sqrt(14 / 3)


def exact_distribution(counts):
    s = len(counts)
    return [
        sum(counts[i][1] for i in pick) / sum(counts[i][0] for i in pick)
        for pick in itertools.product(range(s), repeat=s)
    ]


def test_exact_check_three_segments():
    counts = [(10, 1), (20, 3), (5, 1)]
    exact = exact_distribution(counts)
    assert len(exact) == 27
    exact_mean = sum(exact) / 27
    r = bootstrap_wer(counts, B=20000, seed=3)
    assert abs(r.wer_boot - exact_mean) < 0.002
    # the percentile values of the exact distribution are in the support
    support = set(exact)
    assert r.low in support and r.high in support
    assert min(exact) <= r.low <= r.high <= max(exact)
    assert r.low == pytest.approx(min(exact), abs=0.1)


def test_exact_standard_error_three_segments():
    counts = [(10, 1), (20, 3), (5, 1)]
    exact = exact_distribution(counts)
    m = sum(exact) / 27
    exact_se = math.sqrt(sum((x - m) ** 2 for x in exact) / 27)
    r = bootstrap_wer(counts, B=20000, seed=3)
    assert abs(r.se_boot - exact_se) < 0.003


def test_exact_percentile_matches_cdf():
    # a degenerate case: every segment has the same ratio, so every replication equals W
    r = bootstrap_wer([(10, 2), (10, 2), (10, 2)], B=50)
    assert (r.low, r.high, r.se_boot) == (0.2, 0.2, 0.0)
    assert r.wer_boot == pytest.approx(0.2)


def test_paired_identical_systems():
    counts = [(10, 1), (20, 3), (5, 1)]
    p = paired_bootstrap(counts, counts, B=200)
    assert p.delta == 0 and p.se_boot == 0 and p.poi == 0.0
    assert (p.low, p.high) == (0.0, 0.0)
    assert p.delta_boot == 0.0


def test_paired_a_better_on_every_segment():
    a = [(10, 0), (20, 1), (5, 0)]
    b = [(10, 2), (20, 3), (5, 1)]
    p = paired_bootstrap(a, b, B=500)
    assert p.delta == (0 + 1 + 0 - 2 - 3 - 1) / 35
    assert p.poi == 1.0
    assert p.high < 0


def test_paired_a_worse_on_every_segment():
    a = [(10, 2), (20, 3), (5, 1)]
    b = [(10, 0), (20, 1), (5, 0)]
    p = paired_bootstrap(a, b, B=500)
    assert p.poi == 0.0 and p.low > 0


def test_paired_hand_case_plus_one_minus_one():
    # e^A - e^B is +1 on segment 1 and -1 on segment 2; n = 10 each
    a = [(10, 2), (10, 1)]
    b = [(10, 1), (10, 2)]
    p = paired_bootstrap(a, b, B=40000, seed=5)
    assert p.delta == 0.0
    # exact: samples (1,1) -> +2/20, (2,2) -> -2/20, (1,2) and (2,1) -> 0, each 1/4
    assert abs(p.poi - 0.25) < 0.01
    assert abs(p.delta_boot) < 0.002
    assert p.se_boot == pytest.approx(math.sqrt(0.5 * 0.1**2), abs=0.002)
    assert (p.low, p.high) == (-0.1, 0.1)


def test_paired_rejects_different_references():
    with pytest.raises(ValueError):
        paired_bootstrap([(10, 1)], [(11, 1)])
    with pytest.raises(ValueError):
        paired_bootstrap([(10, 1), (3, 0)], [(10, 1)])


def test_same_seed_same_result_and_other_seed_differs():
    counts = [(10, 1), (20, 3), (5, 1), (7, 2)]
    assert bootstrap_wer(counts, seed=4) == bootstrap_wer(counts, seed=4)
    assert bootstrap_wer(counts, seed=4) != bootstrap_wer(counts, seed=5)
    assert paired_bootstrap(counts, counts, seed=4) == paired_bootstrap(counts, counts, seed=4)


SCRIPT = """
from pyrover import paired_bootstrap
from pyrover.bootstrap import bootstrap_wer
a = [(10, 1), (20, 3), (5, 1), (7, 2), (12, 0)]
b = [(10, 2), (20, 3), (5, 0), (7, 2), (12, 1)]
print(bootstrap_wer(a, B=300, seed=9))
print(paired_bootstrap(a, b, B=300, seed=9))
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT
    ).stdout


def test_identical_for_three_hash_seeds():
    outs = [run(s) for s in (0, 1, 2)]
    assert outs[0].count("Interval") == 2
    assert outs[0] == outs[1] == outs[2]


def test_zero_length_segments_redraw():
    counts = [(0, 0), (0, 0), (10, 1)]
    r = bootstrap_wer(counts, B=300, seed=1)
    assert r.wer == 0.1
    assert r.redrawn > 0
    # every accepted replication contains the one real segment at least once
    assert r.low == r.high == 0.1
    # the chance that a draw has no real segment is (2/3)^3 = 8/27; redraws ~ B * (8/27)/(19/27)
    assert 50 < r.redrawn < 200


def test_no_redraw_without_zero_segments():
    assert bootstrap_wer([(5, 1), (5, 2)], B=50).redrawn == 0


def test_all_zero_length_raises():
    with pytest.raises(ValueError):
        bootstrap_wer([(0, 0), (0, 0)])
    with pytest.raises(ValueError):
        paired_bootstrap([(0, 0)], [(0, 0)])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"B": 1},
        {"alpha": 0.0},
        {"alpha": 0.5},
        {"alpha": -0.1},
        {"B": 10.0},
    ],
)
def test_argument_errors(kwargs):
    with pytest.raises(ValueError):
        bootstrap_wer([(5, 1), (5, 2)], **kwargs)


def test_count_errors():
    for bad in ([], [(-1, 0)], [(5, -1)], [(5.0, 1)], [(5, True)]):
        with pytest.raises(ValueError):
            bootstrap_wer(bad)


def test_interval_errors():
    with pytest.raises(ValueError):
        interval([1.0], 0.05)
    with pytest.raises(ValueError):
        interval([1.0, 2.0], 0.5)


def test_interval_floor_with_a_fraction_above_one_half():
    # alpha*B = 2.7 -> k = floor(2.7) = 2: r[2], r[9]. Rounding would give k = 3.
    reps = [float(i) for i in range(1, 11)]
    assert interval(reps, 0.27) == (2.0, 9.0)


@pytest.mark.parametrize("counts", [[(5, 1, 9)], [(5,)], [5]])
def test_a_count_must_be_a_pair(counts):
    with pytest.raises(ValueError, match="pair"):
        bootstrap_wer(counts, B=10)


@pytest.mark.parametrize("reps", [[], [1.0]])
def test_mean_and_se_needs_two_replications(reps):
    with pytest.raises(ValueError, match="at least 2"):
        mean_and_se(reps)


def test_the_index_is_the_floor_of_the_exact_product():
    # decimal alphas n/1000, Bonferroni alphas 0.05/m and quotients p/q, each against the exact fraction
    cases = [(n / 1000, Fraction(n, 1000)) for n in range(1, 500)]
    cases += [(0.05 / m, Fraction(1, 20 * m)) for m in range(1, 101)]
    cases += [(p / q, Fraction(p, q)) for q in range(3, 41) for p in range(1, q) if 2 * p < q]
    for B in (2, 7, 100, 200, 300, 700, 1000, 2000, 3000, 10000):
        reps = range(1, B + 1)
        for alpha, exact in cases:
            k = max(1, math.floor(exact * B))
            assert interval(reps, alpha) == (k, B - k + 1), (alpha, B)


def test_a_product_less_than_5e_10_below_an_integer_counts_as_that_integer():
    reps = range(1, 1001)
    assert interval(reps, (50 - 4e-10) / 1000) == (50, 951)
    assert interval(reps, (50 - 6e-10) / 1000) == (49, 952)


@pytest.mark.parametrize("B, k", [(1000, 25), (2000, 50), (10000, 250)])
def test_the_usual_alpha_keeps_its_index(B, k):
    assert interval(range(1, B + 1), 0.025) == (k, B - k + 1)


def test_the_default_alpha_gives_a_95_percent_interval():
    # the same draws without pyrover: with B = 1000 and alpha = 0.025, k = 25, so positions 25 and 976
    counts = [(10, 1), (20, 3), (5, 1), (7, 2), (12, 0)]
    other = [(10, 2), (20, 3), (5, 0), (7, 4), (12, 1)]
    draw = random.Random(0).choices
    samples = [draw(range(5), k=5) for _ in range(1000)]
    wer = sorted(sum(counts[i][1] for i in s) / sum(counts[i][0] for i in s) for s in samples)
    delta = sorted(sum(counts[i][1] - other[i][1] for i in s) / sum(counts[i][0] for i in s) for s in samples)
    r = bootstrap_wer(counts)
    p = paired_bootstrap(counts, other)
    assert (r.alpha, r.low, r.high) == (0.025, wer[24], wer[975])
    assert (p.alpha, p.low, p.high) == (0.025, delta[24], delta[975])
