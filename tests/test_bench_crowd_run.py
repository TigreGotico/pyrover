"""bench/crowd.py on invented files: two splits with different references, values by hand."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("crowd_run", ROOT / "bench" / "crowd.py")
crowd = importlib.util.module_from_spec(spec)
sys.modules["crowd_run"] = crowd
spec.loader.exec_module(crowd)

HEAD = "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"
# dev-clean: references "the red cup" and "go home now"; answers have 2, 1, 0 and 1, 0, 1 errors
CLEAN_GT = "r1\tThe red cup.\nr2\tgo home now\n"
CLEAN_CROWD = (
    "r1\tthe bed cap\tw3\nr1\tthe red cap\tw2\nr1\tthe red cup\tw1\n"
    "r2\tgo home\tw1\nr2\tgo home now\tw2\nr2\tso home now\tw3\n"
)
# dev-other: references "one two" and "three four five six"; answers have 2, 1, 0 and 0, 1, 2 errors
OTHER_GT = "r1\tone two\nr2\tthree four five six\n"
OTHER_CROWD = (
    "r1\twon too\tw3\nr1\tone too\tw2\nr1\tone two\tw1\n"
    "r2\tthree four five six\tw1\nr2\tthree four fives six\tw3\nr2\tthree for five\tw2\n"
)


@pytest.fixture
def data(tmp_path):
    for split, gt, answers in (("dev-clean", CLEAN_GT, CLEAN_CROWD), ("dev-other", OTHER_GT, OTHER_CROWD)):
        (tmp_path / f"crowdspeech-{split}-gt.txt").write_text(gt, encoding="utf-8")
        (tmp_path / f"crowdspeech-{split}-crowd.tsv").write_text(HEAD + answers, encoding="utf-8")
    return tmp_path


def test_the_design_constants_are_in_the_output(data):
    r = crowd.split_report(data, "dev-clean", ["ROVER"])
    assert (r["B"], r["alpha"], r["seed"]) == (2000, 0.025, 0)
    assert (r["recordings"], r["answers"], r["empty_references"], r["empty_answers"]) == (2, 6, 0, 0)


def test_dev_clean_by_hand(data):
    r = crowd.split_report(data, "dev-clean", ["ROVER", "MajoritySelect"])
    assert r["Oracle"]["mean_wer"] == 0.0
    # r1: (2 + 1 + 0) / 3 / 3 = 1/3; r2: (1 + 0 + 1) / 3 / 3 = 2/9; mean 5/18
    assert r["Random"]["mean_wer"] == pytest.approx(100 * 5 / 18)
    # ROVER: r1 "the red cap" (1 error), r2 "go home now" (0)
    rover = r["classes"]["ROVER"]
    assert rover["mean_wer"] == pytest.approx(100 / 6) and rover["pooled_wer"] == pytest.approx(100 / 6)
    # MajoritySelect: all answers differ, the first wins: r1 2 errors, r2 1 error
    major = r["classes"]["MajoritySelect"]
    assert major["mean_wer"] == pytest.approx(50.0) and major["pooled_wer"] == pytest.approx(50.0)
    # pooled difference (3 - 1) / 6 points, worse than ROVER
    assert r["classes"]["MajoritySelect"]["delta_pooled_vs_ROVER"]["delta"] == pytest.approx(100 / 3)
    assert "delta_pooled_vs_ROVER" not in rover


def test_dev_other_has_its_own_reference(data):
    r = crowd.split_report(data, "dev-other", ["ROVER", "MajoritySelect"])
    assert r["Oracle"]["mean_wer"] == 0.0
    # r1: (2 + 1 + 0) / 3 / 2 = 1/2; r2: (2 + 1 + 0) / 3 / 4 = 1/4; mean 3/8
    assert r["Random"]["mean_wer"] == pytest.approx(37.5)
    # ROVER: r1 "one too" (1 of 2), r2 exact: mean 25, pooled 1/6
    rover = r["classes"]["ROVER"]
    assert rover["mean_wer"] == pytest.approx(25.0) and rover["pooled_wer"] == pytest.approx(100 / 6)
    # MajoritySelect: the first answers, 2 errors in r1 and 0 in r2: mean (1 + 0) / 2, pooled 2/6
    major = r["classes"]["MajoritySelect"]
    assert major["mean_wer"] == pytest.approx(50.0) and major["pooled_wer"] == pytest.approx(100 / 3)
    assert major["delta_pooled_vs_ROVER"]["delta"] == pytest.approx(100 / 6)


def test_the_oracle_is_the_best_answer_and_not_the_worst(data):
    r = crowd.split_report(data, "dev-clean", ["ROVER"])
    assert r["Oracle"]["pooled_wer"] == 0.0 and r["Oracle"]["mean_wer"] < r["classes"]["ROVER"]["mean_wer"]


def test_the_embedding_classes_by_hand(data):
    r = crowd.embedding_report(data, "dev-clean")
    assert list(r) == list(crowd.EMBEDDING_CLASSES)
    # r1: "the red cap" shares 10 of 12 pairs with "the red cup" and 10 with "the bed cap", which share 8, so it is the
    # centre (1 error). r2: "go home now" shares the pairs of "go home" and most of "so home now", so it is the centre (0).
    for name in crowd.EMBEDDING_CLASSES[:2]:
        assert r[name]["mean_wer"] == pytest.approx(100 / 6)
        assert r[name]["delta_pooled_vs_ROVER"]["delta"] == 0.0
    # w2 gives the centre of both recordings, so RASA collapses onto w2
    rasa = r["RASA(by=source)"]
    assert rasa["mean_wer"] == pytest.approx(100 / 6) and rasa["converged"]
    assert (rasa["workers_at_the_floor"], rasa["answers_of_the_workers_at_the_floor"], rasa["recordings_with_a_worker_at_the_floor"]) == (1, 2, 2)
