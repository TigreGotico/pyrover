"""Tests of bench/public.py on invented data."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pyrover import OneCoinROVER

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
    # the accuracies count the development part: 9, 8 and 6 hits in 10 slots, add-one smoothing
    bayes = res["classes"]["BayesROVER"]
    assert bayes["accuracies"] == pytest.approx([10 / 12, 9 / 12, 7 / 12])
    em = res["classes"]["OneCoinROVER"]
    sources = [[texts[f"{g}_0_00"][1][s] for s in ("s1", "s2", "s3")] for g in sorted(dev)]
    assert em["accuracies"] == pytest.approx(OneCoinROVER(labels=em["labels"]).fit(sources).accuracies)
    assert bayes["labels"] == 3  # every value gives the same text, so the smallest one wins
    for c in (bayes, em):
        assert (c["k"], c["dev_wer"], c["test_wer"]) == (3, 0.0, 0.0)
        assert c["against_rover"]["delta"] == 0.0


def test_the_development_part_chooses_labels(tmp_path, monkeypatch):
    # s1 is always right; s2 and s3 share an error in one word of four. Few labels: s1 wins that slot. Many: s2 and s3 win.
    monkeypatch.setattr(public, "KS", (3,))
    monkeypatch.setattr(public, "LABELS", (100, 2))
    monkeypatch.setattr(public, "B", 50)
    names = [f"u{i}" for i in range(20)]
    texts = {u: ("a b c d", {"s1": "a b c d", "s2": "a b c x", "s3": "a b c x"}) for u in names}
    make_set(tmp_path, "fleurs", texts, ["s1", "s2", "s3"])
    res = public.run_set(tmp_path / "refs", tmp_path / "out", tmp_path / "work", "fleurs", 1, ["s1", "s2", "s3"], identity)
    c = res["classes"]["BayesROVER"]
    # 40 slots of the development part: 40, 30 and 30 hits
    assert c["accuracies"] == pytest.approx([41 / 42, 31 / 42, 31 / 42])
    assert c["dev_wer_by_k"] == {"3": {"100": 25.0, "2": 0.0}}
    assert (c["labels"], c["test_wer"]) == (2, 0.0)
    assert c["against_rover"]["delta"] == -25.0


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
    assert public.LABELS == (3, 10, 100)


def test_the_tables_of_the_docs_page_are_those_of_the_stored_numbers():
    page = (ROOT / "docs" / "benchmark.md").read_text()
    for name, text in report_public.tables(report_public.load()).items():
        assert text in page, name


# ---------------------------------------------------------------- the choice of the learned classes


class FakeLearned:
    """Stands in for a learned class: the fit has fixed accuracies; the vote has a set number of errors."""

    def __init__(self, labels):
        self.labels = labels
        self.accuracies = [0.5, 0.5, 0.5]
        self.converged = True


def patch_learned(monkeypatch, learn=lambda engine, items: engine, combine=None, errors=None):
    """Every learned class becomes FakeLearned. `errors[len(ref), k, labels]` words of the vote are wrong."""

    def vote(w):
        def f(srcs, ref):
            n = errors[len(ref.split())][len(srcs), w["labels"]]
            return " ".join(["x"] * n + ref.split()[n:]), None

        return f

    monkeypatch.setattr(public, "GRID", {})  # every fake class chooses `labels`
    for name in public.LEARNED:
        monkeypatch.setitem(public.LEARNED, name, (FakeLearned, learn))
        monkeypatch.setitem(public.EXTRA, name, combine or (lambda w: vote(w)))


def learned_set(tmp_path, monkeypatch, errors):
    """Five systems that all give the reference. Development part: 2 utterances of 4 words. Test part: 3 of 6."""
    monkeypatch.setattr(public, "KS", (3, 5))
    monkeypatch.setattr(public, "LABELS", (3, 10))
    monkeypatch.setattr(public, "B", 50)
    systems = ["s1", "s2", "s3", "s4", "s5"]
    dev, test = halves([f"{i}" for i in range(5)])
    texts = {f"{g}_0_00": ("a b c d", {s: "a b c d" for s in systems}) for g in dev}
    texts |= {f"{g}_0_00": ("e f g h i j", {s: "e f g h i j" for s in systems}) for g in test}
    make_set(tmp_path, "mls", texts, systems)
    patch_learned(monkeypatch, errors=errors)
    return public.run_set(tmp_path / "refs", tmp_path / "out", tmp_path / "work", "mls", 1, systems, identity)


TEST_ERRORS = {(3, 3): 1, (3, 10): 2, (5, 3): 0, (5, 10): 1}  # words wrong in a 6-word utterance


def test_the_learned_choice_uses_the_development_part_and_breaks_ties_to_the_smaller_k(tmp_path, monkeypatch):
    # Words wrong in a 4-word utterance of the development part, 2 utterances, 8 words:
    #   (k, labels) = (3, 3): 2 each, 4 in all, 50 %; (3, 10): 1 each, 2 in all, 25 %; (5, 3): 25 %; (5, 10): 50 %.
    # (3, 10) and (5, 3) tie at 2 errors: the smaller k wins, so (3, 10). With the test part (the cells 1, 2, 0 and 1
    # words wrong in each of 3 utterances) the choice would be (5, 3), which has no error.
    dev_errors = {(3, 3): 2, (3, 10): 1, (5, 3): 1, (5, 10): 2}
    res = learned_set(tmp_path, monkeypatch, {4: dev_errors, 6: TEST_ERRORS})
    assert res["split"] == {"dev": {"groups": 2, "utterances": 2, "words": 8}, "test": {"groups": 3, "utterances": 3, "words": 18}}
    for name in public.LEARNED:
        c = res["classes"][name]
        assert c["dev_wer_by_k"] == {"3": {"3": 50.0, "10": 25.0}, "5": {"3": 25.0, "10": 50.0}}
        assert (c["k"], c["labels"], c["dev_wer"]) == (3, 10, 25.0)
        # test part at (3, 10): 2 wrong words in each of 3 utterances, 6 of 18
        assert c["test_wer"] == pytest.approx(100 * 6 / 18)


def test_the_learned_choice_of_four_equal_cells_is_the_smallest_k_then_the_smallest_labels(tmp_path, monkeypatch):
    res = learned_set(tmp_path, monkeypatch, {4: {cell: 1 for cell in TEST_ERRORS}, 6: TEST_ERRORS})
    for name in public.LEARNED:
        c = res["classes"][name]
        assert c["dev_wer_by_k"] == {"3": {"3": 25.0, "10": 25.0}, "5": {"3": 25.0, "10": 25.0}}
        assert (c["k"], c["labels"], c["dev_wer"]) == (3, 3, 25.0)
        assert c["test_wer"] == pytest.approx(100 * 3 / 18)  # 1 wrong word in each of 3 utterances


def test_choose_k_with_pairs_of_k_and_labels():
    assert public.choose_k({(3, 10): 2, (5, 3): 2, (3, 3): 4, (5, 10): 4}) == (3, 10)
    assert public.choose_k({(5, 3): 1, (3, 10): 1, (3, 3): 1, (5, 10): 1}) == (3, 3)
    assert public.choose_k({(3, 3): None, (5, 10): 7}) == (5, 10)


# ---------------------------------------------------------------- the fit


def em_by_hand(items, labels):
    """One-coin EM of Zhang et al. 2016 (Eq. 14 and 15) on items of one word each: the accuracy of each source.

    Start from the vote shares, M step first, clip to [1e-6, 1 - 1e-6], stop when the largest change is at most
    1e-6 or after 100 rounds. A slot has max(labels, distinct words) labels; unused labels were given by nobody."""
    m = len(items[0])
    q = [{w: row.count(w) / m for w in set(row)} for row in items]
    previous = None
    for _ in range(100):
        p = [min(max(sum(qj[row[i]] for row, qj in zip(items, q)) / len(items), 1e-6), 1 - 1e-6) for i in range(m)]
        q = []
        for row in items:
            k = max(labels, len(set(row)))
            weight = {}
            for w in set(row):
                weight[w] = 1.0
                for i in range(m):
                    weight[w] *= p[i] if row[i] == w else (1 - p[i]) / (k - 1)
            nobody = 1.0
            for i in range(m):
                nobody *= (1 - p[i]) / (k - 1)
            total = sum(weight.values()) + (k - len(set(row))) * nobody
            q.append({w: x / total for w, x in weight.items()})
        if previous is not None and max(abs(a - b) for a, b in zip(p, previous)) <= 1e-6:
            break
        previous = p
    return p


def test_the_fit_of_one_coin_uses_the_labels_of_the_search(tmp_path):
    rows = [("x", "x", "x")] * 8 + [("x", "x", "y")] * 3 + [("x", "y", "x")] * 2 + [("y", "x", "x")] * 2 + [("x", "y", "z")] * 3
    items = [(f"u{i}", list(row), "x", None) for i, row in enumerate(rows)]
    by_labels = {n: em_by_hand(rows, n) for n in (3, 10)}
    assert max(abs(a - b) for a, b in zip(*by_labels.values())) > 1e-3  # the two values of labels give other accuracies
    for n, want in by_labels.items():
        got = public.fit(tmp_path / f"d{n}.json", "OneCoinROVER", n, items)
        assert got["accuracies"] == pytest.approx(want, abs=1e-9)
        assert got["converged"] is True


def test_the_fit_of_bayes_pairs_each_reference_with_its_sources(tmp_path):
    # (hits + 1) / (slots + 2) with 6 slots in each source; hits of s1, s2, s3: 2 + 1 + 2, 1 + 2 + 0, 0 + 1 + 1
    data = [("a b", ["a b", "a c", "x y"]), ("c d", ["c x", "c d", "x d"]), ("e f", ["e f", "x x", "e x"])]
    items = [(f"u{i}", srcs, ref, None) for i, (ref, srcs) in enumerate(data)]
    got = public.fit(tmp_path / "b.json", "BayesROVER", 10, items)
    assert got == {"accuracies": pytest.approx([6 / 8, 4 / 8, 3 / 8])}


# ---------------------------------------------------------------- the paired difference


def test_the_difference_is_the_paired_interval_with_the_protocol_seed(monkeypatch):
    from pyrover import paired_bootstrap

    monkeypatch.setattr(public, "B", 200)
    sums = [(10, 1), (10, 3), (10, 0), (10, 2), (10, 4)]
    base = [(10, 2), (10, 2), (10, 2), (10, 2), (10, 1)]
    got = public.difference(sums, base)
    pi = paired_bootstrap(sums, base, B=200, alpha=0.025, seed=0)
    assert got == {"delta": 100 * pi.delta, "delta_low": 100 * pi.low, "delta_high": 100 * pi.high, "poi": pi.poi}
    assert got["delta"] == pytest.approx(100 * (10 - 9) / 50)  # 10 errors against 9 in 50 words
    assert got["delta_low"] < got["delta_high"]
    other = paired_bootstrap(sums, base, B=200, alpha=0.025, seed=1)
    assert (100 * other.low, 100 * other.high) != (got["delta_low"], got["delta_high"])


# ---------------------------------------------------------------- a learned class that raises


def raising_set(tmp_path, monkeypatch, **patch):
    monkeypatch.setattr(public, "KS", (3,))
    monkeypatch.setattr(public, "LABELS", (3, 10))
    monkeypatch.setattr(public, "B", 50)
    systems = ["s1", "s2", "s3"]
    make_set(tmp_path, "fleurs", {f"u{i}": ("a b", {s: "a b" for s in systems}) for i in range(6)}, systems)
    patch_learned(monkeypatch, **patch)
    return public.run_set(tmp_path / "refs", tmp_path / "out", tmp_path / "work", "fleurs", 1, systems, identity)


def refuse_labels(labels):
    def learn(engine, items):
        if engine.labels in labels:
            raise ValueError(f"labels {engine.labels}")
        return engine

    return learn


def test_a_fit_that_raises_for_one_value_of_labels_is_recorded_and_the_other_value_wins(tmp_path, monkeypatch):
    res = raising_set(tmp_path, monkeypatch, learn=refuse_labels({3}), errors={2: {(3, 10): 0}})
    for name in public.LEARNED:
        c = res["classes"][name]
        assert c["dev_wer_by_k"] == {"3": {"3": None, "10": 0.0}}
        assert c["errors_on_dev"] == {"3/3": {"ValueError: labels 3": 1}}
        assert (c["k"], c["labels"], c["test_wer"]) == (3, 10, 0.0)


def test_a_fit_that_raises_everywhere_leaves_a_record_without_a_choice(tmp_path, monkeypatch):
    res = raising_set(tmp_path, monkeypatch, learn=refuse_labels({3, 10}))
    for name in public.LEARNED:
        assert res["classes"][name] == {
            "dev_wer_by_k": {"3": {"3": None, "10": None}},
            "errors_on_dev": {"3/3": {"ValueError: labels 3": 1}, "3/10": {"ValueError: labels 10": 1}},
        }
    assert res["classes"]["ROVER"]["test_wer"] == 0.0


def test_a_vote_that_raises_is_recorded_for_each_utterance(tmp_path, monkeypatch):
    def broken(w):
        def f(srcs, ref):
            raise RuntimeError("bad")

        return f

    res = raising_set(tmp_path, monkeypatch, combine=broken)
    for name in public.LEARNED:  # 3 groups in the development part, one utterance each
        assert res["classes"][name] == {
            "dev_wer_by_k": {"3": {"3": None, "10": None}},
            "errors_on_dev": {"3/3": {"RuntimeError: bad": 3}, "3/10": {"RuntimeError: bad": 3}},
        }


# ---------------------------------------------------------------- the classes of words and the shrinkage


def test_the_classes_of_a_speech_text(monkeypatch):
    pytest.importorskip("text2spoken")
    numbers = public.number_words()
    assert {"zero", "tre", "venti", "ventuno", "cento", "mille", "milione", "miliardo"} <= numbers
    assert "casa" not in numbers
    classes = public.speech_classes()
    assert list(classes) == ["number", "short"]
    assert [classes["number"](w) for w in ("tre", "ventuno", "3", "casa", "e")] == [True, True, True, False, False]
    assert [classes["short"](w) for w in ("e", "tre", "casa")] == [True, True, False]
    rover = public.ClassAwareROVER(classes)
    assert [rover.class_of(w) for w in ("tre", "e", "casa", "mille")] == ["number", "short", "other", "number"]


def test_the_shrinkage_is_the_setting_of_the_class_aware_vote(tmp_path):
    assert public.GRID == {"ClassAwareROVER": ("shrinkage", (1, 10, 100))}
    items = [("u0", ["tre", "tre"], "tre", None), ("u1", ["casa", "cosa"], "casa", None), ("u2", ["e", "e"], "e", None)]
    for k in (1, 100):
        got = public.fit(tmp_path / f"c{k}.json", "ClassAwareROVER", k, items)
        want = public.ClassAwareROVER(public.speech_classes(), k=k).fit([i[1] for i in items], [i[2] for i in items])
        assert got["accuracies"] == [dict(a) for a in want.accuracies]
    one = public.fit(tmp_path / "c1.json", "ClassAwareROVER", 1, items)["accuracies"]
    many = public.fit(tmp_path / "c100.json", "ClassAwareROVER", 100, items)["accuracies"]
    assert one != many
    engine = public.EXTRA["ClassAwareROVER"]({"accuracies": one, "shrinkage": 1})
    assert engine(["tre", "tre"], "tre") == ("tre", None)


def test_agreement_is_fitted_without_references_and_reports_convergence(tmp_path):
    items = [(f"u{i}", rows, "x", None) for i, rows in enumerate(([["a", "a", "a"]] * 1 + [["b", "b", "c"], ["d", "e", "d"], ["f", "f", "g"]]))]
    got = public.fit(tmp_path / "a.json", "AgreementROVER", 10, items)
    assert got["accuracies"] == pytest.approx([5 / 6, 4 / 6, 3 / 6]) and got["converged"] is True


# ---------------------------------------------------------------- --add: the classes of the plan

FIVE = ["s1", "s2", "s3", "s4", "s5"]


def common_voice(root, test_outputs=None):
    """24 speakers with one utterance "a b c d e" each. s1 is right, s2 and s3 have each an error of their own, and
    s4 and s5 share one. `test_outputs` replaces the outputs of the test speakers."""
    ref = "a b c d e"
    outputs = {"s1": ref, "s2": "y b c d e", "s3": "a y c d e", "s4": "a b c d x", "s5": "a b c d x"}
    dev, test = halves([f"c{i}" for i in range(24)])
    texts = {g: (ref, outputs) for g in dev} | {g: (ref, test_outputs or outputs) for g in test}
    make_set(root, "commonvoice", texts, FIVE)
    (root / "refs" / "commonvoice-client-ids.tsv").write_text("client_id\tpath\n" + "".join(f"{g}\t{g}.mp3\n" for g in texts))


def add_to_base(root, monkeypatch, out_name="public.json", change=None, version="v1", ks=(3, 5)):
    """A base record with the two comparators, then --add. Returns the file."""
    monkeypatch.setattr(public, "KS", ks)
    monkeypatch.setattr(public, "B", 50)
    monkeypatch.setattr(public, "SYSTEMS", FIVE)
    run_set = public.run_set
    monkeypatch.setattr(public, "run_set", lambda *a, **kw: run_set(*a, systems=FIVE, **kw))
    base = {"text2spoken": "v1", "sets": {"commonvoice": run_set(
        root / "refs", root / "out", root / "base-work", "commonvoice", 1, FIVE, identity,
        only=("ROVER", "MajoritySelect"))}}
    base["sets"]["commonvoice"].pop("main_comparisons", None)
    if change:
        change(base["sets"]["commonvoice"])
    out = root / out_name
    out.write_text(json.dumps(base, indent=1))
    public.execute(root / "refs", root / "out", root / "work", ["commonvoice"], 1, out, True, identity, version)
    return json.loads(out.read_text())


def holds(new, old):
    """Every value of `old` is in `new`, at the same place."""
    if isinstance(old, dict):
        return all(k in new and holds(new[k], v) for k, v in old.items())
    return new == old


def test_add_computes_the_new_classes_and_keeps_every_stored_number(tmp_path, monkeypatch):
    common_voice(tmp_path)
    stored = {}
    # 5 sources only: with 3 the three texts differ and MajoritySelect takes the first, so it has no error
    result = add_to_base(tmp_path, monkeypatch, change=lambda r: stored.update(json.loads(json.dumps(r))), ks=(5,))
    new = result["sets"]["commonvoice"]
    assert set(stored["classes"]) == {"ROVER", "MajoritySelect"}
    assert holds(new, stored)
    assert set(new["classes"]) - set(stored["classes"]) == set(public.ADDED)
    assert new["bounds"]["rover_oracle_class"] == "OracleROVER"
    # the grid of WeightedWordVote starts at 5 sources
    assert list(new["classes"]["WeightedWordVote"]["dev_wer_by_k"]) == ["5"]
    assert list(new["classes"]["WeightedCharVote"]["dev_wer_by_k"]) == ["5"]
    # s1 is the only source with every reference right; the others tie and keep their rank order
    assert new["classes"]["WeightedWordVote"]["ranking"] == [0, 1, 2, 3, 4]
    main = result["main_comparisons"]
    assert set(main) == {"MBRDecoding", "WeightedWordVote"}
    # MajoritySelect takes the text of s4 and s5, 1 error in 5 words. s1 has 5 points and they have 3, so
    # WeightedWordVote takes s1. 12 test speakers.
    assert main["WeightedWordVote"] == {"against": "MajoritySelect", "groups": 12, "delta": pytest.approx(-20),
                                        "low": pytest.approx(-20), "high": pytest.approx(-20), "p": 2 / 2**12}
    # every slot has 3 right sources or more, so both votes are right
    assert main["MBRDecoding"]["delta"] == 0 and main["MBRDecoding"]["p"] == 1


def test_the_test_part_cannot_change_what_the_added_classes_choose(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    common_voice(tmp_path / "a")
    ref = "a b c d e"
    common_voice(tmp_path / "b", {"s1": "x x x x x", "s2": "x x x x x", "s3": "x x x x x", "s4": ref, "s5": ref})
    got = []
    for folder in ("a", "b"):
        with monkeypatch.context() as m:
            got.append(add_to_base(tmp_path / folder, m)["sets"]["commonvoice"])
    first, second = got
    assert first["classes"]["ROVER"]["test_wer"] != second["classes"]["ROVER"]["test_wer"]
    for name in public.ADDED:
        a, b = first["classes"][name], second["classes"][name]
        assert (a["k"], a["dev_wer_by_k"], a.get("ranking")) == (b["k"], b["dev_wer_by_k"], b.get("ranking"))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["classes"]["ROVER"].update(test_wer=1.0), "ROVER gives a test WER"),
        (lambda r: r["classes"]["MajoritySelect"].update(test_wer=1.0), "MajoritySelect gives a test WER"),
        (lambda r: r["dev_wer"].update(s2=1.0), "dev_wer is not the stored one"),
        (lambda r: r["rank"].reverse(), "rank is not the stored one"),
    ],
)
def test_add_stops_when_the_data_does_not_give_the_stored_numbers(tmp_path, monkeypatch, change, message):
    common_voice(tmp_path)
    with pytest.raises(SystemExit, match=message):
        add_to_base(tmp_path, monkeypatch, change=change)


def test_add_needs_the_text2spoken_version_of_the_record(tmp_path, monkeypatch):
    common_voice(tmp_path)
    with pytest.raises(SystemExit, match="--add needs text2spoken v1"):
        add_to_base(tmp_path, monkeypatch, version="v2")


def test_the_ranked_fit_counts_the_exact_predictions(tmp_path):
    # exact hits of the three sources: 0, 2 and 1
    items = [("u1", ["a x", "a b", "a b"], "a b", None), ("u2", ["c", "c d", "d c"], "c d", None)]
    assert public.fit(tmp_path / "r.json", "WeightedWordVote", None, items) == {"ranking": [1, 2, 0]}


def test_the_run_goes_on_after_a_stop_in_a_line(tmp_path):
    items = [(f"u{i}", ["a b", "a b"], "a b", None) for i in range(3)]
    first = public.run(tmp_path / "x.jsonl", "ROVER", None, items, 1)
    (cache,) = tmp_path.glob("x.*.jsonl")
    whole = cache.read_text()
    cache.write_text(whole[:-5])
    assert public.run(tmp_path / "x.jsonl", "ROVER", None, items, 1) == first
    assert cache.read_text() == whole


def test_the_dry_run(capsys):
    public.main(["--dry", "--jobs", "1"])
    out = capsys.readouterr().out
    assert "main comparison MBRDecoding against ROVER()" in out
    assert "main comparison WeightedWordVote against MajoritySelect" in out
    assert "NOT FINAL" in out


def test_the_grid_of_the_ranked_word_vote_starts_at_5_sources(tmp_path, monkeypatch):
    common_voice(tmp_path)
    classes = add_to_base(tmp_path, monkeypatch)["sets"]["commonvoice"]["classes"]
    assert list(classes["WeightedWordVote"]["dev_wer_by_k"]) == ["5"]
    assert list(classes["WeightedCharVote"]["dev_wer_by_k"]) == ["3", "5"]


@pytest.mark.parametrize("system", ["s4", "s5"])
def test_add_stops_when_the_test_outputs_of_any_system_change(tmp_path, monkeypatch, system):
    # the two comparators vote with s1, s2 and s3 only, so only the stored test WER of the system can show it
    common_voice(tmp_path)
    _, test = halves([f"c{i}" for i in range(24)])

    def change_outputs(record):
        path = tmp_path / "out" / "commonvoice" / f"{system}.hyp"
        rows = [line.split("\t") for line in path.read_text().splitlines()]
        path.write_text("".join("\t".join([*r[:3], "a a" if r[0] in test else r[3]]) + "\n" for r in rows))

    with pytest.raises(SystemExit, match="test_wer_single is not the stored one"):
        add_to_base(tmp_path, monkeypatch, change=change_outputs, ks=(3,))
