"""Tests of bench/crowd_lm.py and bench/crowd_lm_data.py on invented data."""
import gzip
import hashlib
import json
import os

import pytest
from helpers import bench

from pyrover import ROVER, ArpaLM

crowd_lm = bench("crowd_lm")
data_files = bench("crowd_lm_data")
download = bench("download")
results = bench("results")


def test_the_grid_is_that_of_the_plan():
    settings = crowd_lm.grid()
    assert len(settings) == 40  # 5 + 5 penalties, and 5 penalties with 6 weights
    assert sorted({p["null_penalty"] for _, p in settings}) == [0, 0.5, 1, 2, 4]
    assert sorted({p["lm_weight"] for n, p in settings if n == "LMSearchROVER"}) == [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]


def test_the_choice_takes_the_fewest_errors_and_then_the_first_of_the_grid():
    settings = [("a", {"x": 1}), ("a", {"x": 2}), ("a", {"x": 3}), ("b", {"x": 1}), ("b", {"x": 2}), ("c", {})]
    assert crowd_lm.choose(settings, [5, 3, 3, None, 4, None]) == {"a": 1, "b": 4}


def test_the_group_is_a_block_of_100_recording_numbers_inside_one_split():
    keys = [f"test-clean/https://x/test-clean/{n}.mp3" for n in (0, 9, 99, 100, 1000)] + ["test-other/https://x/test-other/99.mp3"]
    group = crowd_lm.groups_of(keys)
    # as numbers: 1000 is in block 10, not next to 100 as in the order of the texts
    assert [group[k] for k in keys] == ["test-clean/0", "test-clean/0", "test-clean/0", "test-clean/1",
                                        "test-clean/10", "test-other/0"]


@pytest.mark.parametrize("name", ["https://x/test-clean/abc.mp3", "https://x/test-clean/a12.mp3", "r1b"])
def test_a_name_without_a_number_is_an_error(name):
    with pytest.raises(SystemExit, match="no number"):
        crowd_lm.groups_of([f"test-clean/{name}"])


def test_group_sums_by_hand():
    counts = {"u1": (5, 1), "u2": (3, 0), "u3": (4, 2)}
    assert crowd_lm.group_sums(counts, {"u1": "x", "u2": "a", "u3": "x"}) == [(3, 0), (9, 3)]


ARPA = """\\data\\
ngram 1=4

\\1-grams:
-99\t<s>
-1.0\tCAT
-0.5\tDOG
-2.0\t<UNK>

\\end\\
"""


def test_the_model_reads_lower_case_words_and_the_unknown_word(tmp_path):
    path = tmp_path / "m.arpa"
    path.write_text(ARPA)
    lm = crowd_lm.load_lm(path)
    assert lm.logprob(("<s>",), "dog") == -0.5
    assert lm.logprob(("cat",), "cat") == -1.0
    assert lm.logprob((), "bird") == -2.0


def test_the_vote_on_the_shared_network_and_the_tie_that_the_model_breaks(tmp_path, monkeypatch):
    path = tmp_path / "m.arpa"
    path.write_text(ARPA)
    monkeypatch.setattr(crowd_lm, "_LM", crowd_lm.load_lm(path))
    # one slot, "cat" and "dog" tie: ROVER takes the first source, and the model prefers "dog", the reference
    items = [("k", [("w1", ["cat"]), ("w2", ["dog"])], ["dog"])]
    out = crowd_lm._run_chunk(([("ROVER", {}), ("LMROVER", {"null_penalty": 0})], items))
    assert out == [["k", 1, [1, 0], [None, None]]]
    # sharing the network does not change a vote
    hyps = ["a cat sat on", "the dog sat", "a dog sat down", "cat sat on"]
    network = ROVER().align(hyps)
    for name, params in crowd_lm.grid():
        engine, shared = crowd_lm.make(name, params)
        assert shared and engine.vote(network).text == engine(hyps)


def test_the_test_part_cannot_change_a_choice(tmp_path, monkeypatch):
    model = crowd_lm.invent(tmp_path)
    first = crowd_lm.execute(tmp_path, model, tmp_path / "work1", tmp_path / "1.json", 1)
    for split in crowd_lm.TEST:  # other references: every test error count changes
        path = tmp_path / f"crowdspeech-{split}-gt.txt"
        path.write_text("".join(line.split("\t")[0] + "\tbread wine\n" for line in path.read_text().splitlines()))
    ran = []
    run = crowd_lm.run
    monkeypatch.setattr(crowd_lm, "run", lambda path, settings, *a: ran.append(settings) or run(path, settings, *a))
    second = crowd_lm.execute(tmp_path, model, tmp_path / "work2", tmp_path / "2.json", 1)
    assert second["dev_wer_by_setting"] == first["dev_wer_by_setting"]
    for name in crowd_lm.LM_CLASSES:
        assert second["classes"][name]["setting"] == first["classes"][name]["setting"]
    assert second["classes"]["ROVER"]["test_wer"] != first["classes"]["ROVER"]["test_wer"]
    # only the chosen settings run on the test part
    assert len(ran[0]) == 41 and [n for n, _ in ran[1]] == ["ROVER", *crowd_lm.LM_CLASSES, *crowd_lm.OTHERS]


def test_the_development_errors_are_those_of_the_two_development_splits(tmp_path):
    model = crowd_lm.invent(tmp_path, recordings=4)
    result = crowd_lm.execute(tmp_path, model, tmp_path / "work", tmp_path / "out.json", 1)
    words = errors = 0
    for split in ("dev-clean", "dev-other"):
        crowd, truth = crowd_lm.read_split(tmp_path, split)
        for name, hyps in crowd.items():
            words += len(truth[name])
            errors += crowd_lm.edit_counts(truth[name], ROVER()(hyps).split()).errors
    assert words == 40 and result["rover_dev_wer"] == pytest.approx(100 * errors / words)
    # numbers 0, 25, 50 and 75 in each test split: one block for each
    assert result["groups"] == 2 and result["group_size"] == 100
    assert result["group_unit"] == "block of 100 consecutive recording numbers inside one test set"
    assert result["model_has_unk"] is True
    # each main comparison is the class minus ROVER(), and the model on the whole network is the worse one here
    rover_wer = result["classes"]["ROVER"]["test_wer"]
    for name, record in result["main_comparisons"].items():
        assert record["delta"] == pytest.approx(result["classes"][name]["test_wer"] - rover_wer)
    assert result["main_comparisons"]["LMNetworkROVER"]["delta"] > 0
    assert set(result["main_comparisons"]) == set(crowd_lm.LM_CLASSES)
    assert json.loads((tmp_path / "out.json").read_text()) == result


def test_a_second_start_repeats_nothing_and_a_cut_line_runs_again(tmp_path, monkeypatch):
    model = crowd_lm.invent(tmp_path)
    monkeypatch.setattr(crowd_lm, "_LM", crowd_lm.load_lm(model))
    items, _ = crowd_lm.read_part(tmp_path, ["dev-clean"])
    settings = [("ROVER", {})]
    first = crowd_lm.run(tmp_path / "w" / "x", settings, items, "digest", 1)
    (cache,) = (tmp_path / "w").iterdir()
    lines = cache.read_text().splitlines(keepends=True)
    cache.write_text("".join(lines[:-1]) + lines[-1][:7])  # a stop in the middle of the last line
    done = []
    chunk = crowd_lm._run_chunk
    monkeypatch.setattr(crowd_lm, "_run_chunk", lambda a: done.extend(a[1]) or chunk(a))
    assert crowd_lm.run(tmp_path / "w" / "x", settings, items, "digest", 1) == first
    assert [key for key, *_ in done] == [items[-1][0]]
    assert cache.read_text() == "".join(lines)


def test_read_jsonl_drops_a_cut_line_from_the_file(tmp_path):
    path = tmp_path / "a.jsonl"
    assert results.read_jsonl(path) == []
    path.write_text('[1]\n[2]\n[3')
    assert results.read_jsonl(path) == [[1], [2]]
    assert path.read_text() == "[1]\n[2]\n"


def test_dry_with_two_processes(capsys):
    crowd_lm.main(["--dry"])
    out = capsys.readouterr().out
    assert "main comparison LMSearchROVER" in out and "NOT FINAL" in out


def test_the_files_are_the_nine_of_the_plan():
    assert len(data_files.FILES) == 9
    assert sum(size for _, size, _ in data_files.FILES.values()) == 29_253_239


def test_fetch_checks_each_file_and_keeps_a_right_one(tmp_path, capsys):
    source = tmp_path / "source"
    source.write_bytes(b"abc")
    digest = "md5:" + hashlib.md5(b"abc").hexdigest()
    files = {"a": (source.as_uri(), 3, digest)}
    download.fetch(tmp_path / "out", files)
    assert (tmp_path / "out" / "a").read_bytes() == b"abc"
    source.unlink()
    download.fetch(tmp_path / "out", files)  # no download
    source.write_bytes(b"abd")
    with pytest.raises(SystemExit, match="not the published file"):
        download.fetch(tmp_path / "other", files)
    assert not (tmp_path / "other" / "a").exists()


def test_the_data_step_runs_dry(capsys):
    data_files.main(["--dry"])
    assert "there" in capsys.readouterr().out


def test_the_result_says_when_the_model_has_no_unknown_word(tmp_path):
    model = crowd_lm.invent(tmp_path, recordings=4)
    with gzip.open(model, "rt") as f:
        text = f.read().replace("-2.0\t<UNK>\n", "")
    count = int(text.split("ngram 1=")[1].split("\n")[0])
    with gzip.open(model, "wt") as f:
        f.write(text.replace(f"ngram 1={count}", f"ngram 1={count - 1}"))
    result = crowd_lm.execute(tmp_path, model, tmp_path / "work", tmp_path / "out.json", 1)
    assert result["model_has_unk"] is False


def test_other_code_or_other_settings_do_not_reuse_partial_results(tmp_path, monkeypatch):
    model = crowd_lm.invent(tmp_path, recordings=4)
    monkeypatch.setattr(crowd_lm, "_LM", crowd_lm.load_lm(model))
    items, _ = crowd_lm.read_part(tmp_path, ["dev-clean"])
    for code, settings in (("a", [("ROVER", {})]), ("b", [("ROVER", {})]), ("b", [("LMROVER", {"null_penalty": 1})])):
        monkeypatch.setattr(crowd_lm, "code_digest", lambda *scripts: code)
        crowd_lm.run(tmp_path / "w" / "x", settings, items, "digest", 1)
    assert len(list((tmp_path / "w").iterdir())) == 3


def test_the_code_digest_changes_with_a_file_of_pyrover(tmp_path, monkeypatch):
    package = tmp_path / "pyrover"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.setattr(results.pyrover, "__file__", str(package / "__init__.py"))
    before = results.code_digest()
    assert results.code_digest() == before
    (package / "vote.py").write_text("x = 1\n")
    assert results.code_digest() != before


def test_a_killed_worker_stops_the_run():
    # os._exit ends the worker process at once, as a kill does
    with pytest.raises(SystemExit, match="worker process died"):
        list(results.in_order(os._exit, [1, 1], 2))


def test_in_order_gives_the_results_in_the_order_of_the_tasks():
    assert list(results.in_order(abs, range(0, -50, -1), 2)) == list(range(50))
    assert list(results.in_order(abs, [-1, -2], 1)) == [1, 2]


def test_the_sign_of_each_difference_is_the_class_minus_rover(tmp_path):
    model = crowd_lm.invent(tmp_path)
    result = crowd_lm.execute(tmp_path, model, tmp_path / "work", tmp_path / "out.json", 1)
    rover = result["classes"]["ROVER"]["test_wer"]
    records = {name: r for name, r in result["classes"].items() if "against_rover" in r}
    for name, r in records.items():
        assert r["against_rover"]["delta"] == pytest.approx(r["test_wer"] - rover, abs=1e-9), name
    for name, r in result["main_comparisons"].items():
        assert r["delta"] == pytest.approx(result["classes"][name]["test_wer"] - rover, abs=1e-9), name
    assert any(abs(r["against_rover"]["delta"]) > 0.1 for r in records.values())
