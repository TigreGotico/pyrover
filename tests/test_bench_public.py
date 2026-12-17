"""Tests of bench/public.py on invented data."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


public = load_script("public")
report_public = load_script("report_public")


def identity(text):
    return text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Ciao, Mondo!", "ciao mondo"),
        ("L\u2019ora  e l\u2018altra", "l'ora e l'altra"),
        ("a_b -- c\td\n", "a b c d"),
        ("ventitr\u00e9 e tr\u00e9", "ventitre e tre"),
        ("il 5 per cento", "il 5 percento"),
        ("venti tre", "ventitre"),
        ("venti uno", "ventuno"),
        ("trenta otto cani", "trentotto cani"),
        ("novanta nove venti", "novantanove venti"),
        ("tre venti", "tre venti"),
        ("venti due tre", "ventidue tre"),
        ("", ""),
    ],
)
def test_tidy(raw, expected):
    assert public.tidy(raw) == expected


def test_clean_counts_a_failure_and_keeps_the_text():
    def boom(text):
        raise ValueError("no")

    assert public.clean_one("Ciao!", boom) == ("ciao", True)
    assert public.clean_one("Ciao!", identity) == ("ciao", False)


def test_clean_with_text2spoken():
    pytest.importorskip("text2spoken")
    assert public.clean("costa 3,5 euro") == "costa tre virgola cinque euro"


@pytest.mark.parametrize(
    "name, uid, group",
    [
        ("mls", "13211_11418_000000", "13211"),
        ("mtedx", "7TqiEZn5uBE_0001", "7TqiEZn5uBE"),
        ("minds14", "CAe4_x_2", "CAe4_x"),
        ("voxpopuli", "20170403-0900-PLENARY-17-it_20170403-20:18:14_4", "20170403-0900-PLENARY-17"),
        ("fleurs", "123", "123"),
    ],
)
def test_group_of(name, uid, group):
    assert public.group_of(name, uid) == group


def test_group_of_commonvoice_uses_the_client_id():
    assert public.group_of("commonvoice", "u1", {"u1": "client"}) == "client"


def test_split_is_the_sha256_order_with_half_rounded_down():
    names = ["a", "b", "c", "d", "e"]
    dev, test = public.split_groups(names + ["a"])
    order = sorted(names, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    assert dev == order[:2] and test == order[2:]


def test_rank_ties_go_by_name():
    assert public.rank_systems({"b": 3, "a": 3, "c": 1}) == ["c", "a", "b"]


def test_choose_k_lowest_errors_then_smaller_k():
    assert public.choose_k({3: 10, 5: 8, 7: 8, 9: 9}) == 5
    assert public.choose_k({3: None, 5: 7}) == 5
    assert public.choose_k({3: None}) is None


def test_group_sums_in_group_order():
    counts = {"u1": (5, 1), "u2": (3, 0), "u3": (4, 2)}
    group = {"u1": "x", "u2": "y", "u3": "x"}
    assert public.group_sums(counts, group, ["y", "x"]) == [(3, 0), (9, 3)]
    assert public.group_sums(counts, group, ["x", "y"]) == [(9, 3), (3, 0)]


def test_shared_errors_by_hand():
    refs = {"u": "a b c"}
    hyps = {"A": {"u": "a x c"}, "B": {"u": "a x d"}, "C": {"u": "a c"}}
    r = public.shared_errors(refs, hyps, ["u"], ["A", "B", "C"])
    assert r["words"] == 3 and r["pairs"] == 3
    assert r["same_output_share"] == {"median": 0.0, "min": 0.0, "max": 1.0}
    assert r["joint_error_rate_ratio"] == {"median": 1.5, "min": 1.5, "max": 3.0}


def test_two_deletions_are_the_same_wrong_output():
    r = public.shared_errors({"u": "a b"}, {"C": {"u": "a"}, "D": {"u": "a"}}, ["u"], ["C", "D"])
    assert r["same_output_share"]["median"] == 1.0


def make_set(root, name, texts, systems):
    """texts: uid -> (reference, {system: hypothesis})."""
    (root / "refs").mkdir(exist_ok=True)
    (root / "out" / name).mkdir(parents=True, exist_ok=True)
    with open(root / "refs" / f"{name}.tsv", "w", newline="\n") as f:
        for uid, (ref, _) in texts.items():
            f.write(f"{uid}\tpath\t-1\t-1\t{ref}\n")
    for s in systems:
        with open(root / "out" / name / f"{s}.hyp", "w", newline="\n") as f:
            for uid, (_, hyps) in texts.items():
                f.write(f"{uid}\t-1.0\t-1.0\t{hyps[s]}\n")


def test_end_to_end_on_two_invented_sets(tmp_path, monkeypatch):
    systems = ["s1", "s2", "s3", "s4", "s5"]
    monkeypatch.setattr(public, "KS", (3, 5))
    monkeypatch.setattr(public, "B", 200)
    sets = {
        "fleurs": {},
        "mls": {},
    }
    # fleurs: one group for each utterance. s1 is always right, s2 one word off, s3 two words off, s4 and s5 empty.
    for i in range(6):
        ref = f"la casa {i}0 rossa"
        sets["fleurs"][f"f{i}"] = (ref, {"s1": ref, "s2": f"la casa {i}0", "s3": "la rossa", "s4": "", "s5": "x y z w"})
    for sp in range(4):
        for j in range(2):
            ref = "il cane corre veloce"
            sets["mls"][f"{sp}_{j}_00"] = (ref, {"s1": ref, "s2": ref, "s3": "il cane", "s4": "cane", "s5": ""})
    for name, texts in sets.items():
        make_set(tmp_path, name, texts, systems)
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "public.json"
    for name in sets:
        monkeypatch.setattr(public, "read_client_ids", lambda d: {})
        res = public.run_set(tmp_path / "refs", tmp_path / "out", work, name, 1, systems, identity)
        assert res["rank"][0] == "s1"
        assert res["best_single"]["test_wer"] == 0.0
        assert res["split"]["dev"]["groups"] + res["split"]["test"]["groups"] == (6 if name == "fleurs" else 4)
        rover = res["classes"]["ROVER"]
        assert rover["k"] in (3, 5) and rover["dev_wer"] == 0.0 and rover["test_wer"] == 0.0
        assert res["bounds"]["rover_oracle_wer"] == 0.0 and res["bounds"]["oracle_select_wer"] == 0.0
        assert res["shared_errors"]["pairs"] > 0
    json.dumps(res)
    # a second run reads every result from the cache
    first = public.run_set(tmp_path / "refs", tmp_path / "out", work, "fleurs", 1, systems, identity)

    def no_work(args):
        raise AssertionError("a cached result was computed again")

    monkeypatch.setattr(public, "_run_chunk", no_work)
    assert public.run_set(tmp_path / "refs", tmp_path / "out", work, "fleurs", 1, systems, identity) == first
    # other words with the same error rates do not read the old results
    def other(text):
        return text.replace("casa", "cosa")

    make_set(tmp_path, "fleurs", {u: (other(r), {s: other(h) for s, h in hyps.items()}) for u, (r, hyps) in sets["fleurs"].items()}, systems)
    with pytest.raises(AssertionError, match="computed again"):
        public.run_set(tmp_path / "refs", tmp_path / "out", work, "fleurs", 1, systems, identity)


def halves(names):
    """The split rule, written again: the first half by sha256 is the development part."""
    order = sorted(names, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    return order[: len(order) // 2], order[len(order) // 2 :]


def test_every_choice_uses_the_development_part(tmp_path, monkeypatch):
    # s1 is the best system on the development part, s2 on the test part. One utterance of 5 words for each speaker.
    monkeypatch.setattr(public, "KS", (3,))
    monkeypatch.setattr(public, "B", 200)
    dev, test = halves([f"{i}" for i in range(5)])
    ref = "a b c d e"
    texts = {}
    for n, g in enumerate(dev):  # errors: s1 1 and 0, s2 1 and 1, s3 2 and 2
        texts[f"{g}_0_00"] = (ref, {"s1": "x b c d e" if n == 0 else ref, "s2": "a y c d e", "s3": "a b c z z"})
    for g in test:  # errors in each utterance: s1 1, s2 0, s3 2
        texts[f"{g}_0_00"] = (ref, {"s1": "x b c d e", "s2": ref, "s3": "a b c z z"})
    make_set(tmp_path, "mls", texts, ["s3", "s2", "s1"])
    seen = []
    weighted = public.WeightedROVER
    monkeypatch.setattr(public, "WeightedROVER", lambda w: seen.append(w) or weighted(w))
    res = public.run_set(tmp_path / "refs", tmp_path / "out", tmp_path / "work", "mls", 1, ["s3", "s2", "s1"], identity)
    assert res["split"] == {"dev": {"groups": 2, "utterances": 2, "words": 10}, "test": {"groups": 3, "utterances": 3, "words": 15}}
    assert res["rank"] == ["s1", "s2", "s3"]
    assert res["dev_wer"] == pytest.approx({"s1": 10, "s2": 20, "s3": 40})
    assert res["test_wer_single"] == pytest.approx({"s1": 20, "s2": 0, "s3": 40})
    assert res["best_single"]["system"] == "s1" and res["best_single"]["test_wer"] == pytest.approx(20)
    assert res["oracle_single_saw_test_part"] == {"system": "s2", "test_wer": 0.0}
    assert seen and all(w == pytest.approx([0.9, 0.8, 0.6]) for w in seen)
    # two of three sources are right in every slot, so the vote has no error: 0 minus 20 points in every sample
    for name in ("ROVER", "WeightedROVER"):
        c = res["classes"][name]
        assert (c["dev_wer"], c["test_wer"]) == (0.0, 0.0)
        assert [c["delta"], c["delta_low"], c["delta_high"], c["poi"]] == pytest.approx([-20, -20, -20, 1])
    assert res["weak_intervals"]


@pytest.mark.parametrize("utterances, weak", [(18, True), (20, False)])  # 9 and 10 groups in the test part
def test_weak_intervals_have_fewer_than_ten_test_groups(tmp_path, monkeypatch, utterances, weak):
    monkeypatch.setattr(public, "KS", (3,))
    monkeypatch.setattr(public, "B", 50)
    systems = ["s1", "s2", "s3"]
    make_set(tmp_path, "fleurs", {f"12{i}": ("a b", {s: "a b" for s in systems}) for i in range(utterances)}, systems)
    res = public.run_set(tmp_path / "refs", tmp_path / "out", tmp_path / "work", "fleurs", 1, systems, identity)
    assert res["split"]["test"]["groups"] == utterances // 2
    assert res["weak_intervals"] is weak


def test_the_protocol_constants():
    # alpha is cut on each side, so 0.025 gives a 95 % interval
    assert (public.KS, public.B, public.ALPHA, public.SEED) == ((3, 5, 7, 9, 11, 13), 10000, 0.025, 0)


def test_the_tables_of_the_docs_page_are_those_of_the_stored_numbers():
    page = (ROOT / "docs" / "benchmark.md").read_text()
    for name, text in report_public.tables(report_public.load()).items():
        assert text in page, name
