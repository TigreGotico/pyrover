from __future__ import annotations

import functools
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import bench, close
from pyrover import AvgConfidenceROVER, Calibrate, Hypothesis, Token, catalogue
from pyrover.calibrate import HistogramBinning, PlattScaling, ece, nce, word_labels
from pyrover.bootstrap import paired_bootstrap, segment_counts
from pyrover.metrics import edit_counts
from pyrover.sim import Channel, simulate

ROOT = Path(__file__).resolve().parent.parent


# --- word_labels -------------------------------------------------------------------------------


def test_word_labels_hit_substitution_insertion_deletion():
    # ref: a b c d   hyp: a x c e d  ->  a hit, b/x substitution, c hit, e insertion, d hit
    assert word_labels("a b c d", "a x c e d") == [1, 0, 1, 0, 1]


def test_word_labels_deletion_has_no_hypothesis_word():
    # ref: a b c   hyp: a c  ->  b is deleted and gives no label
    assert word_labels("a b c", "a c") == [1, 1]
    assert word_labels("a b c", "") == []
    assert word_labels("", "x y") == [0, 0]


def test_word_labels_accepts_hypothesis_tokens_and_values():
    hyp = Hypothesis.of([Token("a", conf=0.9), Token("x", conf=0.2), Token("c")])
    assert word_labels("a b c", hyp) == [1, 0, 1]
    assert word_labels(["a", "b", "c"], [Token("a"), Token("x"), Token("c")]) == [1, 0, 1]
    assert word_labels(Hypothesis.of("a b c"), ["a", "x", "c"]) == [1, 0, 1]


def test_word_labels_tokenizer():
    assert word_labels("a,b,c", "a,x,c", tokenizer=lambda s: s.split(",")) == [1, 0, 1]


def test_word_labels_agree_with_edit_counts():
    rng = random.Random(3)
    for _ in range(30):
        ref = [rng.choice("abc") for _ in range(rng.randint(0, 9))]
        hyp = [rng.choice("abc") for _ in range(rng.randint(0, 9))]
        c = edit_counts(ref, hyp)
        labels = word_labels(ref, hyp)
        assert len(labels) == len(hyp)
        assert sum(labels) == c.hits
        assert len(labels) - sum(labels) == c.substitutions + c.insertions


# --- NCE ---------------------------------------------------------------------------------------

# 4 words, 3 correct (conf .9 .8 .6), 1 wrong (conf .3); n = 3, N = 4, p = .75.
# H(C) = -(3 log2 .75 + 1 log2 .25) = 3.2451124978365313 bits
# sums = log2 .9 + log2 .8 + log2 .6 + log2 (1 - .3) = -1.7254699553283768 bits
NCE_HAND = (3.2451124978365313 - 1.7254699553283768) / 3.2451124978365313


def test_nce_by_hand():
    h = -(3 * math.log2(0.75) + 1 * math.log2(0.25))
    s = math.log2(0.9) + math.log2(0.8) + math.log2(0.6) + math.log2(1 - 0.3)
    assert nce([0.9, 0.8, 0.6, 0.3], [1, 1, 1, 0]) == pytest.approx((h + s) / h, abs=1e-12)
    assert nce([0.9, 0.8, 0.6, 0.3], [1, 1, 1, 0]) == pytest.approx(NCE_HAND, abs=1e-12)
    assert NCE_HAND == pytest.approx(0.46828655201361363, abs=1e-15)


def test_nce_clamps_at_sclite_bounds():
    # conf 0 on a correct word is 1e-7, conf 1 on a wrong word is 1 - 1e-7 (compute_SCORE_nce)
    h = -(2 * math.log2(0.5) + 2 * math.log2(0.5))  # 4 bits
    s = math.log2(1e-7) + math.log2(0.9) + math.log2(1 - 0.9999999) + math.log2(0.2)
    assert nce([0.0, 0.9, 1.0, 0.8], [1, 1, 0, 0]) == pytest.approx((h + s) / h, abs=1e-12)


def test_nce_clamps_tiny_values_only_at_the_bounds():
    # conf 1e-9 on a hit is 1e-7; conf 1 - 1e-9 on an error is 1 - 1e-7
    h = -(1 * math.log2(0.5) + 1 * math.log2(0.5))
    s = math.log2(1e-7) + math.log2(1 - 0.9999999)
    assert nce([1e-9, 1 - 1e-9], [1, 0]) == pytest.approx((h + s) / h, abs=1e-12)


def test_nce_none_when_all_correct_or_all_wrong_or_empty():
    assert nce([0.9, 0.8], [1, 1]) is None
    assert nce([0.9, 0.8], [0, 0]) is None
    assert nce([], []) is None


def test_nce_perfect_and_constant_scores():
    # a constant confidence p = n / N gives NCE 0
    assert nce([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0.0, abs=1e-12)


def _siu(conf, label):
    """Siu, Gish and Richardson 1997, Eq. 1 to 3, in bits: M = (H(C) - H(C|X)) / H(C)."""
    n = len(conf)
    p0 = sum(label) / n
    h_c = -p0 * math.log2(p0) - (1 - p0) * math.log2(1 - p0)
    h_cx = (-1 / n) * sum(
        c * math.log2(q) + (1 - c) * math.log2(1 - q) for q, c in zip(conf, label)
    )
    return (h_c - h_cx) / h_c


def test_nce_equals_siu_equations_on_random_data():
    rng = random.Random(11)
    for _ in range(25):
        n = rng.randint(2, 40)
        label = [rng.randint(0, 1) for _ in range(n)]
        if sum(label) in (0, n):
            continue
        conf = [rng.uniform(0.001, 0.999) for _ in range(n)]
        assert nce(conf, label) == pytest.approx(_siu(conf, label), abs=1e-9)


def test_nce_refuses_bad_input():
    with pytest.raises(ValueError):
        nce([0.5, 0.5], [1])
    with pytest.raises(ValueError):
        nce([1.1, 0.5], [1, 0])
    with pytest.raises(ValueError):
        nce([-0.1, 0.5], [1, 0])
    with pytest.raises(ValueError):
        nce([float("nan"), 0.5], [1, 0])
    with pytest.raises(ValueError):
        nce([0.5, 0.5], [1, 2])


# --- ECE ---------------------------------------------------------------------------------------


def test_ece_three_bins_by_hand():
    # bins (0, 1/3], (1/3, 2/3], (2/3, 1]
    # bin 0: conf 0, .2, labels 0, 1: |.5 - .1| = .4
    # bin 1: conf .5, .6, labels 1, 0: |.5 - .55| = .05
    # bin 2: conf .9, 1, labels 1, 1: |1 - .95| = .05; each bin has weight 2/6
    value = ece([0.0, 0.2, 0.5, 0.6, 0.9, 1.0], [0, 1, 1, 0, 1, 1], bins=3)
    assert value == pytest.approx((2 / 6) * (0.4 + 0.05 + 0.05), abs=1e-12)


def test_ece_confidence_zero_is_in_the_first_bin():
    assert ece([0.0], [0], bins=3) == 0.0
    assert ece([0.0], [1], bins=3) == pytest.approx(1.0, abs=1e-12)
    # 0 shares bin 0 with .2: acc .5, mean conf .1
    assert ece([0.0, 0.2, 0.9], [1, 0, 1], bins=3) == pytest.approx(
        (2 / 3) * abs(0.5 - 0.1) + (1 / 3) * abs(1 - 0.9), abs=1e-12
    )


def test_ece_upper_bound_belongs_to_the_interval():
    # (0, .5] holds .5: bin 0 acc 0, conf .5; bin 1 acc 1, conf .9
    assert ece([0.5, 0.9], [0, 1], bins=2) == pytest.approx(0.5 * 0.5 + 0.5 * 0.1, abs=1e-12)
    assert ece([0.7, 0.65], [1, 0], bins=10) == pytest.approx(abs(0.5 - 0.675), abs=1e-12)
    # the edge is the float m / M: 0.1 is in (0, .1] although the float 0.1 is above the real .1,
    # and 0.07 is in (.06, .07] although 0.07 * 100 is 7.000000000000001
    assert ece([0.1, 0.15], [1, 0], bins=10) == pytest.approx(0.5 * 0.9 + 0.5 * 0.15, abs=1e-12)
    assert ece([0.07, 0.065], [1, 0], bins=100) == pytest.approx(abs(0.5 - 0.0675), abs=1e-12)


def test_ece_default_is_15_bins_and_perfect_is_zero():
    rng = random.Random(5)
    conf = [rng.random() for _ in range(300)]
    label = [rng.randint(0, 1) for _ in range(300)]
    assert ece(conf, label) == ece(conf, label, bins=15)
    assert ece(conf, label) != ece(conf, label, bins=10)
    assert ece([0.25, 0.25, 0.25, 0.25], [1, 0, 0, 0]) == pytest.approx(0.0, abs=1e-12)


def _guo(conf, label, m):
    """Guo et al. 2017, Eq. 3 with I_m = ((m - 1) / M, m / M], computed with fractions."""
    from fractions import Fraction

    n = len(conf)
    total = Fraction(0)
    for k in range(1, m + 1):
        low, high = Fraction(k - 1, m), Fraction(k, m)
        inside = [
            i for i, c in enumerate(conf) if (low < Fraction(c) <= high) or (k == 1 and c == 0)
        ]
        if inside:
            acc = Fraction(sum(label[i] for i in inside), len(inside))
            mean = sum(Fraction(conf[i]) for i in inside) / len(inside)
            total += Fraction(len(inside), n) * abs(acc - mean)
    return float(total)


def test_ece_equals_guo_formula_on_random_data():
    rng = random.Random(8)
    for m in (1, 2, 7, 10, 15):
        conf = [rng.choice([0.0, 1.0, 0.5, rng.random(), rng.random()]) for _ in range(60)]
        label = [rng.randint(0, 1) for _ in conf]
        assert ece(conf, label, bins=m) == pytest.approx(_guo(conf, label, m), abs=1e-12)


def test_ece_refuses_bad_input():
    with pytest.raises(ValueError):
        ece([0.5], [1, 0])
    with pytest.raises(ValueError):
        ece([1.5], [1])
    with pytest.raises(ValueError):
        ece([0.5], [1], bins=0)
    with pytest.raises(ValueError):
        ece([], [])


# --- histogram binning -------------------------------------------------------------------------

HB_CONF = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 1.0]
HB_LABEL_OF = {0.1: 0, 0.2: 0, 0.3: 1, 0.4: 0, 0.5: 1, 0.6: 0, 0.7: 1, 0.8: 0, 0.9: 0, 1.0: 1}


def test_histogram_ten_values_three_bins():
    labels = [HB_LABEL_OF[c] for c in HB_CONF]
    hb = HistogramBinning(bins=3).fit(HB_CONF, labels)
    # sorted: .1 .2 .3 .4 | .5 .6 .7 | .8 .9 1.0; sizes 4, 3, 3
    assert hb.boundaries == [0.4, 0.7, 1.0]
    assert hb.shares == [1 / 4, 2 / 3, 1 / 3]
    assert hb(0.0) == 1 / 4
    assert hb(0.4) == 1 / 4  # the boundary belongs to its bin
    assert hb(0.41) == 2 / 3
    assert hb(0.7) == 2 / 3
    assert hb(0.75) == 1 / 3
    assert hb(1.0) == 1 / 3
    assert hb(1.5) == 1 / 3  # above all boundaries: the last bin


def test_histogram_returns_self_and_default_is_ten_bins():
    hb = HistogramBinning()
    assert hb.fit([i / 20 for i in range(1, 21)], [i % 2 for i in range(20)]) is hb
    assert len(hb.boundaries) == 10


def test_histogram_never_splits_equal_confidences():
    hb = HistogramBinning(bins=2).fit([0.5, 0.5, 0.5, 0.5], [1, 0, 0, 0])
    assert hb.boundaries == [0.5]
    assert hb.shares == [0.25]
    assert hb(0.5) == 0.25 and hb(0.6) == 0.25


def test_histogram_moves_a_cut_inside_a_tie_run_to_its_end():
    # nominal cuts after 2 and 4 words; the first falls inside the run of 0.2, moves to 4, and the second is then empty
    hb = HistogramBinning(bins=3).fit([0.2, 0.1, 0.4, 0.2, 0.3, 0.2], [1, 1, 0, 0, 0, 1])
    assert hb.boundaries == [0.2, 0.4]
    assert hb.shares == [0.75, 0.0]
    assert (hb(0.2), hb(0.25), hb(0.4)) == (0.75, 0.0, 0.0)


def test_histogram_result_does_not_depend_on_the_order_of_the_words():
    confidences, labels = [0.9] * 20, [1] * 15 + [0] * 5
    forward = HistogramBinning().fit(confidences, labels)
    backward = HistogramBinning().fit(confidences, labels[::-1])
    assert forward(0.9) == backward(0.9) == 0.75
    rng = random.Random(7)
    pairs = [(round(rng.random(), 1), rng.randint(0, 1)) for _ in range(500)]
    a = HistogramBinning().fit([c for c, _ in pairs], [y for _, y in pairs])
    rng.shuffle(pairs)
    b = HistogramBinning().fit([c for c, _ in pairs], [y for _, y in pairs])
    assert (a.boundaries, a.shares) == (b.boundaries, b.shares)
    assert all(x < y for x, y in zip(a.boundaries, a.boundaries[1:]))


def test_histogram_fewer_items_than_bins_gives_one_item_per_bin():
    hb = HistogramBinning(bins=10).fit([0.3, 0.1, 0.2], [1, 0, 1])
    assert hb.boundaries == [0.1, 0.2, 0.3]
    assert hb.shares == [0.0, 1.0, 1.0]


def test_histogram_sizes_differ_by_at_most_one_and_first_groups_are_larger():
    # 11 items, 4 bins: sizes 3, 3, 3, 2
    conf = [i / 11 for i in range(1, 12)]
    label = [1] * 3 + [0] * 3 + [1] * 3 + [0] * 2
    hb = HistogramBinning(bins=4).fit(conf, label)
    assert hb.shares == [1.0, 0.0, 1.0, 0.0]
    assert hb.boundaries == [conf[2], conf[5], conf[8], conf[10]]


def test_histogram_refuses_bad_input():
    with pytest.raises(ValueError):
        HistogramBinning(bins=0)
    with pytest.raises(ValueError):
        HistogramBinning().fit([], [])
    with pytest.raises(ValueError):
        HistogramBinning().fit([0.5], [1, 0])
    with pytest.raises(ValueError):
        HistogramBinning().fit([1.5], [1])


# --- Platt scaling -----------------------------------------------------------------------------


def _objective(a, b, f, y):
    """Lin, Lin and Weng 2007, Eq. 2, written out with p and 1 - p."""
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    total = 0.0
    for fi, yi in zip(f, y):
        t = (n_pos + 1) / (n_pos + 2) if yi else 1 / (n_neg + 2)
        p = 1 / (1 + math.exp(a * fi + b))
        total -= t * math.log(p) + (1 - t) * math.log(1 - p)
    return total


def _ternary(fun, low, high, rounds=120):
    for _ in range(rounds):
        x1 = low + (high - low) / 3
        x2 = high - (high - low) / 3
        if fun(x1) < fun(x2):
            high = x2
        else:
            low = x1
    return (low + high) / 2


def _minimise(f, y):
    """A convex function of two variables: nested ternary search, no Newton step."""

    def inner(a):
        b = _ternary(lambda b: _objective(a, b, f, y), -8, 8)
        return b, _objective(a, b, f, y)

    a = _ternary(lambda a: inner(a)[1], -8, 8)
    return a, inner(a)[0]


def test_platt_fit_equals_independent_minimisation():
    conf = [0.95, 0.9, 0.85, 0.8, 0.7, 0.65, 0.6, 0.5, 0.4, 0.35, 0.3, 0.2, 0.1, 0.05]
    label = [1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
    for on, f in (
        ("conf", conf),
        ("logit", [math.log(c / (1 - c)) for c in conf]),
    ):
        platt = PlattScaling(on=on).fit(conf, label)
        a, b = _minimise(f, label)
        assert platt.a == pytest.approx(a, abs=1e-6)
        assert platt.b == pytest.approx(b, abs=1e-6)
        assert platt(0.7) == pytest.approx(1 / (1 + math.exp(a * f[4] + b)), abs=1e-6)


def test_platt_uses_the_targets_of_lin_lin_weng():
    # two items, one of each class, f = -1 and 1: N+ = N- = 1, targets 2/3 and 1/3
    platt = PlattScaling(on="conf").fit([0.0, 1.0], [0, 1])
    a, b = _minimise([0.0, 1.0], [0, 1])
    assert platt.a == pytest.approx(a, abs=1e-6)
    # the minimum has p = t, so P(1) = 2/3 and P(0) = 1/3
    assert platt(1.0) == pytest.approx(2 / 3, abs=1e-6)
    assert platt(0.0) == pytest.approx(1 / 3, abs=1e-6)


def test_platt_logit_is_identity_for_calibrated_data():
    rng = random.Random(1)
    seen = []
    for seed in range(5):
        rng = random.Random(seed)
        conf = [rng.uniform(0.02, 0.98) for _ in range(20000)]
        label = [int(rng.random() < c) for c in conf]
        platt = PlattScaling(on="logit").fit(conf, label)
        seen.append((platt.a, platt.b))
        assert abs(platt.a + 1) < 0.1
        assert abs(platt.b) < 0.1
        assert abs(platt(0.3) - 0.3) < 0.02
    # measured over these five seeds: |A + 1| up to .025, |B| up to .028, |P(.3) - .3| up to .008
    assert max(abs(a + 1) for a, _ in seen) < 0.05
    assert max(abs(b) for _, b in seen) < 0.05


def test_platt_objective_never_goes_up():
    rng = random.Random(4)
    conf = [rng.random() for _ in range(300)]
    label = [int(rng.random() < c**3) for c in conf]
    platt = PlattScaling(on="logit").fit(conf, label)
    hist = platt.history
    assert len(hist) >= 3
    assert all(later <= earlier for earlier, later in zip(hist, hist[1:]))
    assert hist[-1] == pytest.approx(
        _objective(platt.a, platt.b, [math.log(c / (1 - c)) for c in conf], label), abs=1e-9
    )


def test_platt_clamps_logit_at_the_sclite_bounds():
    platt = PlattScaling(on="logit").fit([0.0, 1.0, 0.3, 0.8], [0, 1, 0, 1])
    assert math.isfinite(platt(0.0)) and math.isfinite(platt(1.0))
    assert platt(0.0) == platt(1e-7)
    assert platt(1.0) == platt(0.9999999)


def test_platt_refuses_bad_input():
    with pytest.raises(ValueError):
        PlattScaling(on="probit")
    with pytest.raises(ValueError):
        PlattScaling().fit([0.5], [1, 0])
    with pytest.raises(ValueError):
        PlattScaling().fit([], [])


# --- Calibrate ---------------------------------------------------------------------------------


def src(words, confs, source=""):
    return Hypothesis(tuple(Token(w, conf=c) for w, c in zip(words.split(), confs)), source=source)


def test_calibrate_apply_keeps_tokens_without_conf_and_sources_without_calibrator():
    items = []
    refs = []
    for j in range(40):
        refs.append("a b c d")
        items.append(
            [
                src("a b c d", [0.9, 0.8, 0.7, 0.6 if j % 2 else 0.1]),  # source 0 has confidences
                Hypothesis.of("a b c d", source="plain"),  # source 1 has none
            ]
        )
    cal = Calibrate(HistogramBinning(2)).fit(items, refs)
    assert cal.calibrators[1] is None
    assert cal.calibrators[0] is not None
    hyps = [
        Hypothesis((Token("a", conf=0.9), Token("zz"), Token("c", 1.0, 2.0, 0.1, meta="m")), source="s0", weight=2.0),
        Hypothesis.of("a b", source="plain"),
    ]
    out = cal.apply(hyps)
    assert out[1] is hyps[1] or out[1] == hyps[1]
    assert out[0].tokens[1] == Token("zz")
    assert out[0].source == "s0" and out[0].weight == 2.0
    assert out[0].tokens[0].value == "a" and out[0].tokens[0].conf == cal.calibrators[0](0.9)
    t = out[0].tokens[2]
    assert (t.value, t.start, t.end, t.meta) == ("c", 1.0, 2.0, "m")
    assert t.conf == cal.calibrators[0](0.1)
    assert hyps[0].tokens[0].conf == 0.9  # the input is not changed


def test_calibrate_source_index_decides_the_calibrator():
    # source 0 is always right with conf .9; source 1 is always wrong with conf .9
    items = [[src("a b", [0.9, 0.9]), src("x y", [0.9, 0.9])] for _ in range(10)]
    cal = Calibrate(HistogramBinning(2)).fit(items, ["a b"] * 10)
    out = cal.apply([src("a b", [0.9, 0.9]), src("a b", [0.9, 0.9])])
    assert [t.conf for t in out[0].tokens] == [1.0, 1.0]
    assert [t.conf for t in out[1].tokens] == [0.0, 0.0]
    # a source with no confidence has no calibrator but the others keep their index
    items = [[Hypothesis.of("a b"), src("x y", [0.9, 0.9])] for _ in range(10)]
    cal = Calibrate(HistogramBinning(2)).fit(items, ["a b"] * 10)
    assert cal.calibrators[0] is None
    assert cal.calibrators[1](0.9) == 0.0


def test_calibrate_default_is_histogram_with_ten_bins():
    items = [[src("a b c d e f", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])] for _ in range(5)]
    cal = Calibrate().fit(items, ["a b c d e f"] * 5)
    assert isinstance(cal.calibrators[0], HistogramBinning)
    assert cal.calibrators[0].bins == 10
    # 30 words with 6 distinct confidences: ties stay together, so 6 groups
    assert cal.calibrators[0].boundaries == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert len(Calibrate(HistogramBinning(3)).fit(items, ["a b c d e f"] * 5).calibrators[0].boundaries) == 3
    platt = Calibrate(PlattScaling()).fit(items, ["a b c d e f"] * 5).calibrators[0]
    assert isinstance(platt, PlattScaling) and platt.on == "logit"


def test_calibrate_wrong_number_of_sources_raises():
    items = [[src("a b", [0.9, 0.9]), src("a b", [0.9, 0.8])] for _ in range(4)]
    cal = Calibrate().fit(items, ["a b"] * 4)
    with pytest.raises(ValueError):
        cal.apply([src("a b", [0.9, 0.9])])
    with pytest.raises(ValueError):
        Calibrate().fit(items + [[src("a b", [0.9, 0.9])]], ["a b"] * 5)
    with pytest.raises(ValueError):
        Calibrate().fit(items, ["a b"] * 3)
    with pytest.raises(ValueError):
        Calibrate().apply([src("a b", [0.9, 0.9])])


def test_calibrate_fits_a_copy_of_its_calibrator_for_each_source():
    given = HistogramBinning(1)
    items = [[src("a b", [0.9, 0.9]), src("a x", [0.9, 0.9])] for _ in range(4)]
    cal = Calibrate(given).fit(items, ["a b"] * 4)
    assert [c.shares for c in cal.calibrators] == [[1.0], [0.5]]
    assert cal.calibrator is given and given.shares == []
    first = cal.calibrators
    cal.fit(items, ["z z"] * 4)
    assert [c.shares for c in cal.calibrators] == [[0.0], [0.0]]
    assert [c.shares for c in first] == [[1.0], [0.5]]


class Constant:
    """A calibrator of the caller: the share of hits, whatever the confidence."""

    def fit(self, confidences, labels):
        self.share = sum(labels) / len(labels)
        return self

    def __call__(self, conf):
        return self.share


@pytest.mark.parametrize("bad", ["platt", PlattScaling])
def test_calibrate_refuses_a_name_and_a_class(bad):
    with pytest.raises(TypeError, match=r"HistogramBinning\(\) or PlattScaling\(\)"):
        Calibrate(bad)


def test_calibrate_takes_a_calibrator_of_the_caller():
    cal = Calibrate(Constant()).fit([[src("a b c d", [0.1, 0.2, 0.3, 0.4])]], ["a b c x"])
    assert [t.conf for t in cal.apply([src("p q", [0.9, 0.0])])[0].tokens] == [0.75, 0.75]


def test_calibrate_fits_on_labels_from_the_alignment():
    # the word "b" is wrong in every item; its confidence .5 is as high as a hit's
    items = [[src("a b", [0.5, 0.5])] for _ in range(6)]
    cal = Calibrate(HistogramBinning(1)).fit(items, ["a c"] * 6)
    assert cal.calibrators[0](0.5) == 0.5
    items = [[src("a b e", [0.5, 0.5, 0.2])] for _ in range(6)]  # e is an insertion
    cal = Calibrate(HistogramBinning(3)).fit(items, ["a b"] * 6)
    # six insertions at .2, then twelve hits at .5; the cut after 12 words falls inside the run of .5
    assert (cal.calibrators[0].boundaries, cal.calibrators[0].shares) == ([0.2, 0.5], [0.0, 1.0])


def test_calibrate_report_is_in_sample():
    items = []
    refs = []
    rng = random.Random(2)
    for _ in range(60):
        words = [rng.choice("abcdef") for _ in range(8)]
        refs.append(" ".join(words))
        out = [w if rng.random() < 0.7 else "z" for w in words]
        items.append([src(" ".join(out), [rng.uniform(0.4, 1.0) for _ in out])])
    cal = Calibrate(HistogramBinning(10)).fit(items, refs)
    rep = cal.report[0]
    labels = [l for h, r in zip(items, refs) for l in word_labels(r, h[0])]
    conf = [t.conf for h in items for t in h[0].tokens]
    assert rep["n"] == len(labels)
    assert rep["nce_before"] == pytest.approx(nce(conf, labels), abs=1e-12)
    assert rep["ece_before"] == pytest.approx(ece(conf, labels), abs=1e-12)
    after = [cal.calibrators[0](c) for c in conf]
    assert rep["nce_after"] == pytest.approx(nce(after, labels), abs=1e-12)
    assert rep["ece_after"] == pytest.approx(ece(after, labels), abs=1e-12)
    assert rep["ece_after"] < rep["ece_before"]


def test_calibrate_report_none_without_confidences():
    items = [[Hypothesis.of("a b")] for _ in range(3)]
    cal = Calibrate().fit(items, ["a b"] * 3)
    assert cal.report == [None]


# --- simulation --------------------------------------------------------------------------------

VOCAB = [f"w{i}" for i in range(30)]
CHANNELS = [
    Channel(substitution=0.15, deletion=0.03, insertion=0.03, confidence="informative"),
    Channel(substitution=0.2, deletion=0.03, insertion=0.03, confidence="informative"),
    Channel(substitution=0.25, deletion=0.03, insertion=0.03, confidence="overlap"),
]


def make_items(seed, count=150, length=20):
    """Items of three sources. Source 0 has its confidence cubed, so it is too low."""
    rng = random.Random(f"ref:{seed}")
    items, refs = [], []
    for j in range(count):
        ref = [rng.choice(VOCAB) for _ in range(length)]
        sims = simulate(ref, CHANNELS, VOCAB, seed=seed * 100000 + j)
        hyps = []
        for k, (words, confs) in enumerate(sims):
            if k == 0:
                confs = [c**3 for c in confs]
            hyps.append(Hypothesis(tuple(Token(w, conf=c) for w, c in zip(words, confs)), source=f"s{k}"))
        items.append(hyps)
        refs.append(" ".join(ref))
    return items, refs


def source_scores(items, refs, k):
    conf, label = [], []
    for hyps, ref in zip(items, refs):
        conf += [t.conf for t in hyps[k].tokens]
        label += word_labels(ref, hyps[k])
    return conf, label


CALIBRATORS = {"histogram": HistogramBinning, "platt": PlattScaling}


@functools.lru_cache(maxsize=None)
def held_out(method):
    """For each source: the raw and the calibrated ECE and NCE on 150 items that the fit did not see."""
    train, train_refs = make_items(1)
    test, test_refs = make_items(2)
    cal = Calibrate(CALIBRATORS[method]()).fit(train, train_refs)
    after = [cal.apply(h) for h in test]
    out = []
    for k in range(3):
        (raw, label), (calibrated, _) = source_scores(test, test_refs, k), source_scores(after, test_refs, k)
        out.append({"ece": [ece(raw, label), ece(calibrated, label)], "nce": [nce(raw, label), nce(calibrated, label)]})
    return out


@pytest.mark.parametrize("method", CALIBRATORS)
def test_calibrate_on_held_out_simulation_lowers_ece_and_raises_nce(method):
    first, *others = held_out(method)
    assert first["ece"][1] < first["ece"][0]
    assert first["nce"][1] > first["nce"][0]
    # the other sources are not worse in ECE by much (they are already near calibrated)
    assert all(x["ece"][1] < x["ece"][0] + 0.02 for x in others)
    assert close([first, *others], bench("results").load("calibration")["scores"][method])


@functools.lru_cache(maxsize=None)
def vote(seed):
    """The (words, errors) of each of 100 held-out items, with the raw and with the calibrated confidences."""
    train, train_refs = make_items(10 + seed)
    test, test_refs = make_items(20 + seed, count=100)
    cal = Calibrate().fit(train, train_refs)
    rover = AvgConfidenceROVER(alpha=0.2, null_conf=0.8)
    return [segment_counts(test_refs, [rover(h) for h in hyps]) for hyps in (test, [cal.apply(h) for h in test])]


@pytest.mark.parametrize("seed", range(1, 6))
def test_avg_confidence_rover_is_better_on_calibrated_confidences(seed):
    # source 0 is miscalibrated on purpose (cubed)
    raw, calibrated = vote(seed)
    assert paired_bootstrap(raw, calibrated, B=500, alpha=0.025, seed=seed).low > 0
    assert close(bench("calibration").votes(seed), bench("results").load("calibration")["votes"][str(seed)])


# --- determinism, surface ----------------------------------------------------------------------

SCRIPT = """
import random
from pyrover import Calibrate, Hypothesis, Token
from pyrover.calibrate import HistogramBinning, PlattScaling, ece, nce, word_labels
rng = random.Random(5)
items, refs = [], []
for _ in range(30):
    words = [rng.choice("abcdefg") for _ in range(10)]
    refs.append(" ".join(words))
    out = [w if rng.random() < 0.7 else rng.choice("abcdefg") for w in words]
    items.append([Hypothesis(tuple(Token(w, conf=rng.random()) for w in out)) for _ in range(2)])
for calibrator in (HistogramBinning(), PlattScaling()):
    cal = Calibrate(calibrator).fit(items, refs)
    print(type(calibrator).__name__, cal.report)
    print([[t.conf for t in h.tokens] for h in cal.apply(items[0])])
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_calibrate_is_deterministic_under_hash_seeds():
    a = run(0)
    assert a == run(1)
    assert a.count("HistogramBinning") == 1 and "PlattScaling" in a


def test_names_are_not_in_the_catalogue():
    for name in ("word_labels", "nce", "ece", "Calibrate", "HistogramBinning", "PlattScaling"):
        assert name not in catalogue()


def test_a_replacement_score_of_an_underflowed_posterior_calibrates_as_0():
    tiny, labels = [5e-324, 1e-323, 0.9, 0.8], [0, 0, 1, 0]
    zero = [0.0, 0.0, 0.9, 0.8]
    assert nce(tiny, labels) == nce(zero, labels)
    platt = PlattScaling().fit(tiny, labels)
    assert (platt.a, platt.b) == (PlattScaling().fit(zero, labels).a, PlattScaling().fit(zero, labels).b)
    assert HistogramBinning(2).fit(tiny, labels)(5e-324) == HistogramBinning(2).fit(zero, labels)(0.0)
