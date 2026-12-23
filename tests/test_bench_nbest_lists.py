"""Tests of bench/nbest_lists.py on invented lists."""
from __future__ import annotations

import json

import pytest

from helpers import bench

nbest = bench("nbest_lists")


def item(first, other, ref, scores=(-0.1, -0.2, -0.3, -0.4, -0.5)):
    return {"input": [first] + [other] * 4, "output": ref, "score": list(scores)}


def write(tmp_path, name, items):
    (tmp_path / name).write_text(json.dumps(items))


def test_a_list_holds_the_hypotheses_and_the_scores_and_nothing_else(tmp_path):
    write(tmp_path, "a.json", [item("a", "b", "c")])
    write(tmp_path, "b.json", [item("a", "b", "gold")])
    one, two = (nbest.read(tmp_path / n, 1) for n in ("a.json", "b.json"))
    assert one[0] == two[0] == [(["a", "b", "b", "b", "b"], [-0.1, -0.2, -0.3, -0.4, -0.5])]
    assert (one[1], two[1]) == (["c"], ["gold"])


@pytest.mark.parametrize("change", [{"score": [-1.0]}, {"speaker": "s"}, {"input": ["a"]}])
def test_an_item_that_is_not_as_described_stops(tmp_path, change):
    write(tmp_path, "a.json", [item("a", "b", "c") | change])
    with pytest.raises(SystemExit, match="utterance 0 is not"):
        nbest.read(tmp_path / "a.json", 1)


def test_the_counts_are_the_published_ones(tmp_path):
    assert nbest.PUBLISHED == {nbest.TEST: 836, nbest.TRAIN: 37514}
    write(tmp_path, "a.json", [item("a", "b", "c")])
    with pytest.raises(SystemExit, match="1 utterances, expected 836"):
        nbest.read(tmp_path / "a.json", 836)


def test_the_downloads_are_pinned():
    assert nbest.FILES[nbest.TEST][1:] == (632156, "git:3dfa3f4cbe689d7c5be7e27c1a2863324c1ae6b9")
    assert nbest.FILES[nbest.TRAIN][1] == 29248058 and nbest.FILES[nbest.TRAIN][2].startswith("sha256:37d6b338")
    assert all("/9c896c358dd3bcd7e856af879b31e4353d2a0294/" in url for url, *_ in nbest.FILES.values())


def test_the_factor_is_chosen_on_the_training_lists_and_the_bound_is_the_best_hypothesis(tmp_path):
    """On the training lists the first hypothesis is right and has a much higher score, so a high factor is best.
    On the test lists it is wrong."""
    scores = (0.0, -1.0, -1.0, -1.0, -1.0)
    write(tmp_path, nbest.TRAIN, [item("x y", "x z", "x y", scores)] * 6)
    write(tmp_path, nbest.TEST, [item(f"x{n} y", f"x{n} z", f"x{n} z", scores) for n in range(12)])
    got = nbest.execute(tmp_path, tmp_path / "w", tmp_path / "out.json", 1, {nbest.TEST: 12, nbest.TRAIN: 6}, tuning=4)
    # at factor f the first hypothesis has exp(0) and the 4 others exp(-f) each: it wins when f > ln 4 = 1.386
    assert got["lambda"] == 2.0 and got["tuning_errors"] == [4, 4, 4, 0, 0, 0, 0, 0]
    assert got["lambda_at_grid_edge"] is False and got["test_lists_not_sorted"] == 0
    errors = {name: r["error"] for name, r in got["classes"].items()}
    assert errors["best hypothesis of the list"] == 0 and errors["the first hypothesis"] == pytest.approx(50)
    # MBRSelect and MBRDecoding take the factor 2 too: with the factor 1 the 4 others would win
    assert errors["NBestROVER"] == errors["MBRSelect"] == errors["MBRDecoding"] == pytest.approx(50)
    main = got["main_comparisons"]["NBestROVER"]
    assert main["delta"] == pytest.approx(0) and main["against"] == "the first hypothesis"
    assert got["groups"] == got["utterances"] == 12 and got["group_unit"] == "reference text"


def test_the_sign_is_nbest_rover_minus_the_first_hypothesis(tmp_path):
    nbest.invent(tmp_path, test=20, train=10)
    got = nbest.execute(tmp_path, tmp_path / "w", tmp_path / "out.json", 1, {nbest.TEST: 20, nbest.TRAIN: 10}, tuning=5)
    assert got["main_comparisons"]["NBestROVER"]["delta"] == pytest.approx(-100 / 6)
    assert got["lambda_at_grid_edge"] is True and got["lambda"] == 0.0


def test_the_repeats_of_a_sentence_are_one_group(tmp_path):
    write(tmp_path, nbest.TRAIN, [item("a b", "a c", "a b")] * 4)
    write(tmp_path, nbest.TEST, [item("a b", "a b", "a b"), item("a c", "a c", "a b"), item("d e", "d f", "d f")])
    got = nbest.execute(tmp_path, tmp_path / "w", tmp_path / "out.json", 1, {nbest.TEST: 3, nbest.TRAIN: 4}, tuning=2)
    assert (got["utterances"], got["groups"], got["lists_with_one_text"]) == (3, 2, 2)
    assert got["main_comparisons"]["NBestROVER"]["groups"] == 2
    # 6 reference words, and the first hypotheses have 0, 1 and 1 errors
    assert got["classes"]["the first hypothesis"]["error"] == pytest.approx(100 * 2 / 6)
