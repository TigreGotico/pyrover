"""Tests of bench/cross.py and the table of docs/cross-scoring.md."""
import importlib.util
import json
import math
import random
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_cross", ROOT / "bench" / "cross.py")
cross = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cross)

DATA = json.loads((ROOT / "docs" / "data" / "cross.json").read_text())
PAGE = (ROOT / "docs" / "cross-scoring.md").read_text()


def test_model_scores_by_hand(monkeypatch):
    monkeypatch.setattr(cross, "NOISE", 0.0)
    # -0.5 * 4 = -2 and -0.5 * 2 - 3 * 1 = -4, then the bias of 10 on the diagonal
    assert cross.model_scores([0, 1], [4, 2], 3.0, 10.0, random.Random(0)) == [[8.0, -4.0], [-2.0, 6.0]]


def test_the_arm_without_the_own_score():
    scores = [[5.0, 0.0], [0.0, 5.0]]  # without the diagonal, each model has one score
    assert cross.arm_weights("mean, T=0.1, own score None", scores, [1, 1]) == [0.5, 0.5]
    right = 1 / (1 + math.exp(-50))
    assert cross.arm_weights("mean, T=0.1", [[5.0, 0.0], [5.0, 0.0]], [1, 1]) == pytest.approx([right, 1 - right])
    assert scores == [[5.0, 0.0], [0.0, 5.0]]


def test_a_scenario_by_hand(monkeypatch):
    monkeypatch.setattr(cross, "NOISE", 0.0)
    ref = ["a", "b", "c"]
    hyps = [ref, ["a", "b", "x"], ["a", "b", "x"], ["a", "b", "y"], ["a", "b", "x"]]
    out = cross.scenario([(ref, hyps)] * 2, link=300.0, bias=0.0, seed=0, b=50)
    for method in ("MBRSelect", "ROVER"):
        assert out[method]["uniform"]["wer"] == pytest.approx(100 / 3)  # both choose "a b x"
        for arm in ("mean, T=1", "mean, T=0.1", "product, T=0.1"):
            x = out[method][arm]
            assert (x["wer"], x["delta"], x["low"], x["high"]) == pytest.approx((0, -100 / 3, -100 / 3, -100 / 3))


def test_the_json_design():
    assert DATA["seeds"] == [0, 1, 2]
    assert (DATA["utterances"], DATA["B"], len(DATA["system_wer"])) == (1500, 2000, 5)
    assert [(r["link"], r["bias"]) for r in DATA["scenarios"]] == [
        (link, bias) for link in ("strong", "weak", "none") for bias in (0.0, 4.0)]


def test_the_table_of_the_page_is_the_file():
    assert cross.table(DATA) in PAGE


def test_the_numbers_in_the_text_come_from_the_json():
    rows = {(r["link"], r["bias"]): r for r in DATA["scenarios"]}

    def deltas(link, method, *arms, biases=(0.0, 4.0)):
        return [rows[link, b][method][a]["delta"] for b in biases for a in arms]

    def clear(x):
        return x["low"] > 0 or x["high"] < 0

    assert f"word error rate of {min(DATA['system_wer']):.2f} %" in PAGE
    for method in ("MBRSelect", "ROVER"):
        assert f"`{method}` has {rows['strong', 0.0][method]['uniform']['wer']:.2f} %" in PAGE

    mbr = [-x for x in deltas("strong", "MBRSelect", *cross.ARMS)]
    assert f"`MBRSelect` gains {min(mbr):.2f} to {max(mbr):.2f} points" in PAGE
    rover = [-x for x in deltas("strong", "ROVER", "mean, T=1")]
    assert f"`ROVER` gains {min(rover):.2f} to {max(rover):.2f} points with `T=1`" in PAGE
    assert not clear(rows["strong", 0.0]["ROVER"]["mean, T=0.1"])
    product = deltas("strong", "ROVER", "product, T=0.1")
    assert f"worse by {min(product):.2f} to {max(product):.2f} points" in PAGE

    weak = [rows["weak", b] for b in (0.0, 4.0)]
    assert not any(clear(r["MBRSelect"][a]) for r in weak for a in cross.ARMS)
    assert not any(r["ROVER"][a]["high"] < 0 for r in weak for a in cross.ARMS)
    assert {a for r in weak for a in cross.ARMS if r["ROVER"][a]["low"] > 0} == {
        "product, T=0.1", "mean, T=0.1, own score None"}

    low = [a for a in cross.ARMS if a != "mean, T=1"]
    at_1 = deltas("none", "MBRSelect", "mean, T=1") + deltas("none", "ROVER", "mean, T=1")
    sharp = deltas("none", "MBRSelect", *low) + deltas("none", "ROVER", *low)
    assert min(at_1 + sharp) > 0
    none_rows = {(b, m, a): rows["none", b][m][a] for b in (0.0, 4.0) for m in ("MBRSelect", "ROVER") for a in cross.ARMS}
    assert [k for k, x in none_rows.items() if not clear(x)] == [(0.0, "ROVER", "mean, T=1")]
    assert f"`ROVER` without bias ({none_rows[0.0, 'ROVER', 'mean, T=1']['delta']:+.2f}), has an interval" in PAGE
    assert f"at most {max(at_1):.2f} points with `T=1`" in PAGE
    assert f"by {min(sharp):.2f} to {max(sharp):.2f} points with `T=0.1`" in PAGE

    none, biased = (deltas("strong", "MBRSelect", arm, biases=(4.0,))[0]
                    for arm in ("mean, T=0.1, own score None", "mean, T=0.1"))
    assert f"changes `MBRSelect` by {none:.2f} points, against {biased:.2f} for the biased scores" in PAGE
    none, biased = (deltas("strong", "ROVER", arm, biases=(4.0,))[0]
                    for arm in ("mean, T=0.1, own score None", "mean, T=0.1"))
    assert f"changes `ROVER` by {none:.2f} points, against {biased:.2f}" in PAGE


def test_the_examples_of_the_page(capsys):
    examples = re.findall(r"```python\n([^`]*)```\n\n```text\n([^`]*)```", PAGE)
    assert len(examples) == 2
    for example, output in examples:
        exec(example, {})
        assert capsys.readouterr().out == output


def test_the_number_of_comparisons():
    count = len(DATA["scenarios"]) * len(cross.METHODS) * len(cross.ARMS)
    assert f"The table holds {count} comparisons" in PAGE


def test_the_temperature_claim():
    for row in DATA["scenarios"]:
        for method in cross.METHODS:
            flat, sharp = (row[method][a]["delta"] for a in ("mean, T=1", "mean, T=0.1"))
            if row["link"] == "strong" and method == "ROVER":
                assert flat < sharp  # the larger gain is at T=1
            else:
                assert abs(sharp) > abs(flat)
