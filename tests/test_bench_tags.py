"""Tests of bench/tags.py on invented data."""
from __future__ import annotations

import hashlib
import io
import tarfile

import pytest

from helpers import bench

tags = bench("tags")

WORDS = [f"w{i}" for i in range(6)]
DOCUMENTS = [f"invented-doc{d}" for d in range(8)]
# the halves, from the SHA-256 of the names, not from the script
ORDERED = sorted(DOCUMENTS, key=lambda name: hashlib.sha256(name.encode()).digest())
DEV, TEST = ORDERED[:4], ORDERED[4:]


def line(number, form, tag="_"):
    return "\t".join([str(number), form, "_", tag, *["_"] * 6])


def conllu(tag_of, sentences=lambda doc: 1) -> bytes:
    """`sentences(document)` equal sentences of six tokens. `tag_of(document, i)` is the tag of token i."""
    out = []
    for doc in DOCUMENTS:
        for n in range(sentences(doc)):
            out += [f"# sent_id = {doc}-000{n + 1}", *(line(i + 1, WORDS[i], tag_of(doc, i)) for i in range(6)), ""]
    return ("\n".join(out) + "\n").encode()


def gold(doc, i):
    return "NOUN" if i % 2 else "VERB"


def wrong_at(dev, test):
    """A system with the first `dev` tokens of each development document wrong, and `test` of each test document."""
    return conllu(lambda doc, i: f"X{dev}" if i < (dev if doc in DEV else test) else gold(doc, i))


def archive(path, systems):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in systems.items():
            info = tarfile.TarInfo(f"official-submissions/{name}/en_ewt.conllu")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def run(tmp_path, systems, reference=gold):
    published = ("100.00", tuple(f"{100 * (48 - 4 * d - 4 * t) / 48:.2f}" for d, t in systems.values()))
    (tmp_path / "ref").write_bytes(conllu(reference))
    archive(tmp_path / "a.tgz", {name: wrong_at(*counts) for name, counts in systems.items()})
    if reference is not gold:
        published = (published[0], published[1] + tuple(f"{v / 100:.2f}" for v in range(10001)))
    return tags.execute(tmp_path / "a.tgz", tmp_path / "ref", tmp_path / "work", tmp_path / "out.json", 1, published)


# (wrong tokens in each development document, in each test document): the best of the test half are the worst of the
# development half
CROSSED = {"A": (0, 6), "B": (1, 6), "C": (2, 5), "D": (3, 1), "E": (4, 0), "F": (5, 0), "G": (6, 0)}


def test_the_halves_are_the_documents_in_the_order_of_their_hash():
    assert tags.development(DOCUMENTS) == set(DEV)


def test_the_test_half_cannot_change_the_choice_of_the_systems(tmp_path):
    result = run(tmp_path, CROSSED)
    assert result["systems"] == ["A", "B", "C", "D", "E"]
    # the best tagger is the first of the development half: every tag wrong on the test half
    assert result["classes"]["best tagger"]["error"] == 100


def test_the_test_half_is_not_training_data(tmp_path):
    # the systems give the same tags in both halves, where the reference says NOUN in the development half and VERB
    # in the test half. The test half has two sentences for one, so training on both halves learns VERB
    def reference(doc, i):
        return "NOUN" if doc in DEV else "VERB"

    def sentences(doc):
        return 1 if doc in DEV else 2

    (tmp_path / "ref").write_bytes(conllu(reference, sentences))
    data = {name: conllu(lambda doc, i, k=k: "X" if i != k else f"Y{k}", sentences) for k, name in enumerate("ABCDE")}
    archive(tmp_path / "a.tgz", data)
    scores = tuple(f"{100 * 0:.2f}" for _ in data)
    result = tags.execute(tmp_path / "a.tgz", tmp_path / "ref", tmp_path / "w", tmp_path / "o", 1, ("100.00", scores))
    # WPDVROVER learns NOUN from the development half, which is wrong at every test token
    assert result["classes"]["WPDVROVER"]["error"] == 100
    assert result["tokens"] == {"dev": 24, "test": 48}


def test_the_reference_in_the_archive_is_not_a_system(tmp_path, capsys):
    (tmp_path / "ref").write_bytes(conllu(gold))
    archive(tmp_path / "a.tgz", {"00-gold-standard": conllu(gold)} | {n: wrong_at(*c) for n, c in CROSSED.items()})
    # 100.00 is also a published score, so the scores do not stop the run
    published = ("100.00", ("100.00", *(f"{100 * (48 - 4 * d - 4 * t) / 48:.2f}" for d, t in CROSSED.values())))
    result = tags.execute(tmp_path / "a.tgz", tmp_path / "ref", tmp_path / "w", tmp_path / "o", 1, published)
    assert result["systems"] == ["A", "B", "C", "D", "E"]
    assert result["systems_with_baseline_tokens"] == 7
    assert "7 of 7 systems have the tokens of the baseline" in capsys.readouterr().out


def test_an_archive_of_another_text_stops_the_run(tmp_path):
    archive(tmp_path / "a.tgz", {"A": conllu(gold)})
    with pytest.raises(SystemExit, match="a.tgz: no system has the characters of the reference"):
        tags.read_systems(tmp_path / "a.tgz", "another text")


def test_a_copy_counts_once_and_a_tie_goes_to_the_first_name():
    reference = [["N", "V", "N"]]
    named = {"f": [["N", "V", "N"]], "b": [["N", "V", "X"]], "a": [["N", "V", "X"]], "c": [["X", "V", "N"]]}
    assert tags.choose(named, reference, 3) == ["f", "a", "c"]
    with pytest.raises(SystemExit, match="different tags"):
        tags.choose(named, reference, 4)


def test_the_tokens_and_their_positions():
    lines = ["# sent_id = d-0001", line("1-2", "don't"), line(1, "do", "AUX"), line(2, "n't", "PART"),
             line("2.1", "gone", "VERB"), line(3, "1\u00a0000", "NUM"), "", "# sent_id = d-0002",
             line(1, "go", "VERB")]
    chars, sentences = tags.read_conllu(lines)
    assert chars == "don't1000go"
    assert sentences == [
        ("d-0001", [(0, 5, "don't", ["AUX", "PART"]), (5, 9, "1000", ["NUM"])]),
        ("d-0002", [(9, 11, "go", ["VERB"])]),
    ]


def test_the_scores_of_the_shared_task():
    truth = {(0, 2): ["N"], (2, 3): ["V"], (3, 5): ["N"]}
    system = {(0, 2): ["N"], (2, 3): ["N"], (3, 4): ["N"], (4, 5): ["N"]}
    # 2 tokens of 4 and 3, so 4 / 7; 1 tag right, so 2 / 7
    assert tags.scores(system, truth) == ("57.14", "28.57")


def test_a_score_that_is_not_published_stops_the_run():
    truth = {(0, 1): ["N"], (1, 2): ["V"]}
    other = {(0, 2): ["N"]}
    systems = {"a": truth, "b": {(0, 1): ["N"], (1, 2): ["N"]}, "c": other}
    assert tags.with_baseline_tokens(systems, truth, ("100.00", ("100.00", "50.00"))) == ["a", "b"]
    for published in (("99.00", ("100.00", "50.00")), ("100.00", ("100.00", "100.00"))):
        with pytest.raises(SystemExit, match="not the published ones"):
            tags.with_baseline_tokens(systems, truth, published)


def test_a_sentence_with_other_tokens_than_the_reference_is_left_out(tmp_path):
    def system(k):
        """The reference, with one wrong tag of its own and with two tokens of one test sentence joined."""
        out = []
        for doc in DOCUMENTS:
            rows = [line(i + 1, WORDS[i], "X" if (doc, i) == (DEV[0], k) else gold(doc, i)) for i in range(6)]
            if doc == TEST[0]:
                rows[:2] = [line(1, "w0w1", "NOUN")]
            out += [f"# sent_id = {doc}-0001", *rows, ""]
        return ("\n".join(out) + "\n").encode()

    (tmp_path / "ref").write_bytes(conllu(gold))
    archive(tmp_path / "a.tgz", {name: system(k) for k, name in enumerate("ABCDE")})
    # 46 tokens match, of 47 and 48: F1 96.84. 45 of the 46 also have the right tag: 2 * 45 / 95 = 94.74
    result = tags.execute(tmp_path / "a.tgz", tmp_path / "ref", tmp_path / "w", tmp_path / "o", 1,
                          ("96.84", ("94.74",) * 5))
    assert result["sentences"] == {"in": 8, "left_out": 1, "dev": 4, "test": 3}
    assert result["groups"] == 3


def test_the_sign_of_each_difference_is_the_class_minus_the_other(tmp_path, monkeypatch):
    # in place of MemoryBasedROVER a class with more errors than WPDVROVER on these data, so that one sign is positive
    monkeypatch.setitem(tags.LABEL, "MemoryBasedROVER", tags.TotPrecisionROVER)
    result = run(tmp_path, {"A": (1, 3), "B": (2, 3), "C": (3, 3), "D": (4, 0), "E": (5, 0)})
    errors = {name: r["error"] for name, r in result["classes"].items()}
    for name, r in result["classes"].items():
        assert r["against_base"]["delta"] == pytest.approx(errors[name] - errors["WPDVROVER"]), name
        assert r["against_single"]["delta"] == pytest.approx(errors[name] - errors["best tagger"]), name
    for name, r in result["main_comparisons"].items():
        assert r["delta"] == pytest.approx(errors[name] - errors["WPDVROVER"]), name
        assert r["against"] == "WPDVROVER()"
    assert result["main_comparisons"]["MemoryBasedROVER"]["delta"] > 0
