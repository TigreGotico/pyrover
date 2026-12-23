"""Tests of bench/crowd_labels.py on invented labels."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from helpers import bench
from pyrover import DawidSkeneROVER, Hypothesis

crowd = bench("crowd_labels")

HEAD = "tasksetId,taskId,workerId,answer,completeTime,truth,capability\n"


def write(tmp_path, *lines):
    path = tmp_path / "labels.csv"
    path.write_text(HEAD + "".join(line + "\n" for line in lines))
    return path


def seen(items):
    return [[(h.source, [t.value for t in h.tokens]) for h in item] for item in items]


def test_a_source_holds_the_worker_and_the_answer_and_nothing_else(tmp_path):
    one = crowd.read(write(tmp_path, "7,a,w1,2,1,0,9", "7,a,w2,1,2,0,9", "8,b,w1,0,3,1,9"))
    two = crowd.read(write(tmp_path, "7,a,w1,2,5,1,4", "7,a,w2,1,6,1,4", "8,b,w1,0,7,2,4"))
    assert seen(one[0]) == seen(two[0]) == [[("w1", ["2"]), ("w2", ["1"])], [("w1", ["0"])]]
    assert one[1:] == (["0", "1"], ["7", "8"])


@pytest.mark.parametrize("lines, message", [
    (["7,a,w1,3,1,0,9"], "outside"),
    (["7,a,w1,2,1,0,9", "7,a,w2,2,1,1,9"], "two true answers"),
    (["7,a,w1,2,1,0,9", "8,a,w2,2,1,0,9"], "two task sets"),
    (["7,a,w1,2,1,0,9", "7,a,w1,2,2,0,9"], "two answers of worker w1"),
])
def test_a_file_that_is_not_as_described_stops(tmp_path, lines, message):
    with pytest.raises(SystemExit, match=message):
        crowd.read(write(tmp_path, *lines))


def test_the_download_is_the_pinned_file():
    url, size, checksum = crowd.FILES[crowd.FILE]
    assert "/2c3d461d8cfac70623da86110282876f6555121c/data/NetEaseCrowd_part_1.csv" in url
    assert (size, checksum) == (20175369, "git:0ee4ea9d40d8bbe679ec9fe765960938a4c17557")


def test_fewer_than_ten_task_sets_stop(tmp_path):
    with pytest.raises(SystemExit, match="9 task sets"):
        crowd.execute(crowd.invent(tmp_path, sets=9, tasks=4), tmp_path / "w", tmp_path / "out.json", 1)


class Always:
    def __init__(self, answer):
        self.answer = answer

    def combine(self, item):
        return SimpleNamespace(text=self.answer)


def test_the_sign_is_the_class_minus_one_coin_and_the_groups_are_the_task_sets(tmp_path, monkeypatch):
    """12 task sets of 2 tasks with 2 answers or 3. DawidSkeneROVER is put to fail on every task whose answer is
    not 0, OneCoinROVER on every task whose answer is not 0 or 1."""
    lines = []
    for s in range(12):
        for task, truth, answers in ((f"a{s}", 1, (1, 1)), (f"b{s}", 2, (2, 0, 0))):
            lines += [f"{s},{task},w{k},{a},1,{truth},9" for k, a in enumerate(answers)]

    monkeypatch.setitem(crowd.CLASSES, "DawidSkeneROVER", lambda items: Always("0"))
    monkeypatch.setitem(crowd.CLASSES, "OneCoinROVER(labels=3)", lambda items: Always("1"))
    monkeypatch.setitem(crowd.CLASSES, "OneCoinROVER(labels=10)", lambda items: Always("0"))
    got = crowd.execute(write(tmp_path, *lines), tmp_path / "w", tmp_path / "out.json", 1)
    errors = {name: r["error"] for name, r in got["classes"].items()}
    assert errors["DawidSkeneROVER"] == pytest.approx(100) and errors["OneCoinROVER(labels=3)"] == pytest.approx(50)
    # by hand: a task with 2 right answers has 0 wrong, a task with 1 right answer of 3 has 2 of 3 wrong
    assert errors["mean worker"] == pytest.approx(100 / 3)
    main = got["main_comparisons"]["DawidSkeneROVER"]
    assert main["delta"] == pytest.approx(50) and main["against"] == "OneCoinROVER(labels=3)"
    default = got["classes"]["OneCoinROVER(labels=10)"]
    assert default["against_base"]["delta"] == pytest.approx(50)
    assert got["groups"] == 12 and got["group_unit"] == "task set" and got["answers"] == 60
    assert main["p"] == pytest.approx(2 / 2 ** 12)


def test_the_classes_are_fitted_by_worker():
    items = [[Hypothesis.of("1", source=f"w{k}") for k in ids] for ids in ((0, 1), (2, 3))]
    for name in ("DawidSkeneROVER", "OneCoinROVER(labels=3)", "OneCoinROVER(labels=10)", "AgreementROVER"):
        assert crowd.CLASSES[name](items).by == "source", name
    assert crowd.CLASSES["OneCoinROVER(labels=3)"](items).labels == 3
    assert crowd.CLASSES["OneCoinROVER(labels=10)"](items).labels == 10


def test_a_fit_that_stops_at_its_limit_of_rounds_is_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(crowd.CLASSES, "DawidSkeneROVER",
                        lambda items: DawidSkeneROVER(by="source", max_iter=1).fit(items))
    got = crowd.execute(crowd.invent(tmp_path), tmp_path / "w", tmp_path / "out.json", 1)
    assert got["fits_at_the_limit_of_rounds"] == ["DawidSkeneROVER"]
    assert "DawidSkeneROVER: the fit stopped at its limit of rounds" in capsys.readouterr().out
