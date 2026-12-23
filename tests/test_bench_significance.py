"""Tests of bench/significance.py and bench/main_comparisons.py. Expected values come from hand arithmetic, from
binomial coefficients or from an enumeration of the signs that is written here."""
import itertools
import json
import math
import random

import pytest
from helpers import bench

significance = bench("significance")
main_comparisons = bench("main_comparisons")


@pytest.mark.parametrize(
    "differences, p",
    [
        ([1, 2, 3], 2 / 8),  # the sums are 6, 4, 2, 0, 0, -2, -4, -6: two are at least 6 from 0
        ([1, -1], 1.0),
        # the sums of +-3 +-3 +-3 +-1 at least 8 from 0 are 10, 8, -8 and -10
        ([3, 3, 3, -1], 4 / 16),
        ([0, 0, 5], 1.0),
        ([1] * 10, 2 / 2**10),
        ([1] * 20, 2 / 2**20),  # 20 groups are still exact
        ([0.1, 0.2, 0.3], 2 / 8),
    ],
)
def test_the_exact_sign_flip_by_hand(differences, p):
    assert significance.sign_flip(differences) == pytest.approx(p, rel=1e-12)


def enumerate_signs(differences):
    far = abs(sum(differences))
    hits = sum(
        abs(sum(s * d for s, d in zip(signs, differences))) >= far
        for signs in itertools.product((1, -1), repeat=len(differences))
    )
    return hits / 2 ** len(differences)


def test_the_exact_sign_flip_against_an_enumeration():
    rng = random.Random(1)
    for _ in range(40):
        differences = [rng.randint(-3, 4) for _ in range(rng.randint(1, 10))]
        assert significance.sign_flip(differences) == pytest.approx(enumerate_signs(differences), rel=1e-12)


def test_random_flips_above_twenty_groups_agree_with_the_binomial_sum():
    # 20 groups of size 1 (14 up, 6 down) and 10 of size 2 (6 up, 4 down), and 5 groups with no difference.
    # The sum is 8 + 4 = 12. With a and b groups up it is (2a - 20) + 2 (2b - 10).
    differences = [1] * 14 + [-1] * 6 + [2] * 6 + [-2] * 4 + [0] * 5
    exact = sum(
        math.comb(20, a) * math.comb(10, b)
        for a in range(21)
        for b in range(11)
        if abs(2 * a - 20 + 4 * b - 20) >= 12
    ) / 2**30
    p = significance.sign_flip(differences)
    assert abs(p - exact) < 4 * math.sqrt(exact * (1 - exact) / 100_000)
    assert significance.sign_flip(differences) == p  # a fixed seed
    assert significance.sign_flip(differences[::-1]) == p  # the order of the groups has no effect


def test_random_flips_are_never_0():
    # 40 groups that all differ one way: no random choice reaches the sum, and the data itself counts as one
    assert significance.sign_flip([1] * 40) == 1 / 100_001


def test_holm_by_hand():
    p = {"a": 0.001, "b": 0.04, "c": 0.02}
    assert significance.holm(p, 3) == {"a": (pytest.approx(0.003), True), "c": (pytest.approx(0.04), True),
                                       "b": (pytest.approx(0.04), True)}
    assert significance.holm(p, 18) == {"a": (pytest.approx(0.018), True), "c": (pytest.approx(0.34), False),
                                        "b": (pytest.approx(0.64), False)}
    # an adjusted value is never below the one before it
    assert significance.holm({"x": 0.03, "y": 0.031}, 2) == {"x": (pytest.approx(0.06), False),
                                                             "y": (pytest.approx(0.06), False)}
    assert significance.holm({"x": 0.9}, 18) == {"x": (1.0, False)}
    with pytest.raises(ValueError, match="family of 1"):
        significance.holm(p, 1)


def test_the_first_step_of_the_family_is_005_over_18():
    assert len(significance.MAIN) == len(set(significance.MAIN)) == 18
    assert significance.holm({"x": 0.0027}, 18)["x"][1]
    assert not significance.holm({"x": 0.0028}, 18)["x"][1]


def test_a_comparison_by_hand():
    # 12 groups of 10 words, one error against two in each: -10 points in every bootstrap sample
    record = significance.comparison("base", [(10, 1)] * 12, [(10, 2)] * 12)
    assert record == {"against": "base", "groups": 12, "delta": pytest.approx(-10), "low": pytest.approx(-10),
                      "high": pytest.approx(-10), "p": 2 / 2**12}


def write(folder, name, records):
    (folder / name).write_text(json.dumps({"main_comparisons": records}))


RECORD = {"against": "ROVER()", "groups": 30, "delta": -1.0, "low": -1.5, "high": -0.5, "p": 0.001}


def test_the_family_stays_18_when_runs_are_missing(tmp_path):
    write(tmp_path, "a.json", {"MBRDecoding": RECORD})
    write(tmp_path, "b.json", {"LMROVER": RECORD | {"p": 0.01, "delta": 2.0}})
    (tmp_path / "other.json").write_text("[1, 2]")
    text = main_comparisons.report(main_comparisons.collect(tmp_path))
    assert "over 18 main comparisons, 2 with a result" in text
    assert "NOT FINAL" in text and "16 comparisons are missing" in text
    # 0.001 * 18 = 0.018 passes; 0.01 * 17 = 0.17 does not
    assert "Holm p 0.018000: lower error" in text
    assert "Holm p 0.170000: no difference shown" in text


def test_all_18_give_a_final_decision(tmp_path):
    write(tmp_path, "a.json", {name: RECORD | {"delta": 1.0} for name in significance.MAIN})
    text = main_comparisons.report(main_comparisons.collect(tmp_path))
    assert "NOT FINAL" not in text and text.count("higher error") == 18


def test_an_unknown_or_doubled_comparison_is_an_error(tmp_path):
    write(tmp_path, "a.json", {"Other": RECORD})
    with pytest.raises(ValueError, match="not a main comparison"):
        main_comparisons.collect(tmp_path)
    write(tmp_path, "a.json", {"LMROVER": RECORD})
    write(tmp_path, "b.json", {"LMROVER": RECORD})
    with pytest.raises(ValueError, match="also in a.json"):
        main_comparisons.collect(tmp_path)


def test_dry(capsys):
    main_comparisons.main(["--dry"])
    assert "NOT FINAL" in capsys.readouterr().out


def test_the_rows_give_each_rate_and_the_signs_of_its_differences():
    counts = {"base": [(10, 2), (10, 2)], "single": [(10, 3), (10, 3)], "other": [(10, 1), (10, 1)]}
    classes, main = significance.rows(counts, "base", "single", ("other",))
    assert [classes[n]["error"] for n in ("base", "single", "other")] == pytest.approx([20, 30, 10])
    assert classes["other"]["against_base"]["delta"] == pytest.approx(-10)
    assert classes["other"]["against_single"]["delta"] == pytest.approx(-20)
    assert classes["single"]["against_base"]["delta"] == pytest.approx(10)
    assert main["other"]["delta"] == pytest.approx(-10) and main["other"]["against"] == "base()"
