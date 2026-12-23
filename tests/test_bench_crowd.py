"""Tests of bench/crowd.py on invented data, and of the stored results against the page."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pyrover import Hypothesis

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
spec = importlib.util.spec_from_file_location("crowd", ROOT / "bench" / "crowd.py")
crowd = importlib.util.module_from_spec(spec)
sys.modules["crowd"] = crowd
spec.loader.exec_module(crowd)


def test_normalize_is_the_rule_of_the_crowdspeech_code():
    # a run of two or more spaces is deleted, so the words on both sides join
    assert crowd.normalize("  Hello,  World!  It's ЁЖ. ") == "helloworldit's еж"
    assert crowd.normalize("a--b") == "ab"
    assert crowd.tokens("Mr. Smith's  cat; no!") == ["mr", "smith'scat", "no"]


@pytest.mark.parametrize("ref, hyp, distance", [
    ("a b c", "a b c", 0),
    ("a b c", "a x c", 1),
    ("a b c", "a c", 1),
    ("a c", "a b c", 1),
    ("a b c d", "d c b a", 4),
    ("", "x y", 2),
    ("x y z", "", 3),
])
def test_levenshtein_by_hand(ref, hyp, distance):
    assert crowd.levenshtein(ref.split(), hyp.split()) == distance
    assert crowd.errors(ref.split(), hyp.split()) == distance


def test_score_is_the_mean_of_the_recordings_and_the_pooled_wer():
    # recording 1: 1 error in 2 words (0.5); recording 2: 0 in 8 words. mean 25 percent, pooled 10 percent.
    assert crowd.score([(2, 1), (8, 0)]) == (25.0, 10.0)


def test_a_recording_with_no_reference_word_counts_one_when_the_output_has_words():
    assert crowd.score([(0, 1), (4, 0)])[0] == 50.0 and crowd.score([(0, 3), (4, 0)])[0] == 50.0
    assert crowd.score([(0, 0), (4, 0)])[0] == 0.0


def page_tables():
    """The tables of the page after the table of classes, as {first header: [{label: [cells]}]} in page order."""
    tables, current = [], []
    for line in (ROOT / "docs" / "domains" / "crowd.md").read_text().splitlines() + [""]:
        if line.startswith("|"):
            current.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    tables = [t for t in tables if t[0][0] != "Applies"]
    return [(t[0], {row[0].strip("`"): row[1:] for row in t[2:]}) for t in tables]


def label(name):
    return "ROVER()" if name == "ROVER" else name


def test_the_stored_counts_are_those_of_table_2():
    data = json.loads((ROOT / "docs" / "data" / "crowd.json").read_text())
    assert list(data["splits"]) == list(crowd.SPLITS)
    assert [(c["recordings"], c["answers"]) for c in data["splits"].values()] == [
        (2703, 18921), (2864, 20048), (2620, 18340), (2939, 20573)]
    assert [c["empty_answers"] for c in data["splits"].values()] == [11, 10, 1, 4]
    assert all((c["B"], c["alpha"], c["seed"]) == (2000, 0.025, 0) for c in data["splits"].values())


def test_every_cell_of_every_page_table_is_the_stored_value():
    splits = json.loads((ROOT / "docs" / "data" / "crowd.json").read_text())["splits"]
    names = list(crowd.SPLITS)
    tables = page_tables()[:4]
    assert [t[0][0] for t in tables] == ["System", "Class", "Class", "Class"]
    assert all(t[0][1:] == names for t in tables)
    results, pooled, delta, seconds = (t[1] for t in tables)

    def cells(f):
        return [f(splits[n]) for n in names]

    assert results["Oracle (pyrover)"] == cells(lambda c: f"{c['Oracle']['mean_wer']:.2f}")
    assert results["Random, expected value (pyrover)"] == cells(lambda c: f"{c['Random']['mean_wer']:.2f}")
    published = [crowd.PUBLISHED[n] for n in names]
    for row, key in (("Oracle (published)", "Oracle"), ("Random, one draw (published)", "Random"),
                     ("ROVER (published)", "ROVER"), ("RASA (published)", "RASA"), ("HRRASA (published)", "HRRASA")):
        assert results[row] == [f"{p[key]:.2f}" for p in published]
    classes = list(crowd.CLASSES)
    assert [k for k in results if k in map(label, classes)] == [label(n) for n in classes]
    assert list(pooled) == list(seconds) == [label(n) for n in classes]
    assert list(delta) == [label(n) for n in classes[1:]]
    for n in classes:
        assert results[label(n)] == cells(lambda c: f"{c['classes'][n]['mean_wer']:.2f}")
        assert pooled[label(n)] == cells(lambda c: f"{c['classes'][n]['pooled_wer']:.2f}")
        # the times come from one run; the page shows them rounded to a tenth of a second
        assert seconds[label(n)] == cells(lambda c: f"{c['classes'][n]['seconds']:.1f}")
    for n in classes[1:]:
        def interval(c):
            d = c["classes"][n]["delta_pooled_vs_ROVER"]
            return f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"
        assert delta[label(n)] == cells(interval)


def worker_tables():
    return page_tables()[4:9]


def test_the_tables_of_the_worker_keyed_classes_are_the_stored_values():
    data = json.loads((ROOT / "docs" / "data" / "crowd.json").read_text())
    splits = data["splits"]
    names = list(crowd.SPLITS)
    tables = worker_tables()
    assert [t[0][0] for t in tables] == ["Worker-keyed class", "Worker-keyed class", "Worker-keyed class", "Workers", "Prior k"]
    results, vs_rover, vs_kit = (t[1] for t in tables[:3])
    assert all(t[0][1:] == names for t in tables[:4])
    for name in crowd.WORKER_CLASSES:
        label = name.replace("=source", '="source"')
        stored = [splits[n]["worker_classes"].get(name) for n in names]
        assert results[label] == [f"{c['mean_wer']:.2f}" if c else "-" for c in stored]
        for rows, key in ((vs_rover, "ROVER"), (vs_kit, "CrowdKitROVER")):
            cells = []
            for c in stored:
                d = c and c[f"delta_pooled_vs_{key}"]
                cells.append(f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]" if c else "-")
            assert rows[label] == cells
    sweep = data["prior_sweep_dev_clean"]
    assert tables[4][0][1:] == ["`" + n.replace("=source", '="source"') + "`" for n in crowd.WORKER_CLASSES]
    assert list(tables[4][1]) == [str(k) for k in crowd.PRIORS]
    assert set(sweep) == set(tables[4][1])
    for k, cells in tables[4][1].items():
        assert cells == [f"{sweep[k][n]['mean_wer']:.2f}" for n in crowd.WORKER_CLASSES]
    stats = tables[3][1]
    assert data["prior"] == crowd.PRIOR
    assert stats["Workers"] == [str(splits[n]["workers"]["workers"]) for n in names]
    apw = [splits[n]["workers"]["answers_per_worker"] for n in names]
    assert stats["Answers per worker, median [Q1, Q3]"] == [f"{a['median']:g} [{a['q1']:g}, {a['q3']:g}]" for a in apw]
    share = [splits[n]["workers"].get("share_of_answers_by_workers_of_dev_clean") for n in names]
    assert stats["Share of answers by workers of dev-clean, in percent"] == ["-" if x is None else f"{100 * x:.1f}" for x in share]


def test_the_tables_of_the_embedding_classes_are_the_stored_values():
    splits = json.loads((ROOT / "docs" / "data" / "crowd.json").read_text())["splits"]
    tables = page_tables()[9:13]  # the table of docs/data/crowd-lm.json follows them
    assert [t[0] for t in tables] == [["Embedding class", *crowd.SPLITS]] * 3 + [["RASA", *crowd.SPLITS]]
    stored = [splits[n]["embedding_classes"] for n in crowd.SPLITS]
    results, vs_rover, vs_mean = (t[1] for t in tables[:3])
    assert len(results) == 3 + 1 and len(vs_rover) == 3 and len(vs_mean) == 2
    assert results["RASA (published)"] == [f"{crowd.PUBLISHED[n]['RASA']:.2f}" for n in crowd.SPLITS]
    for name in crowd.EMBEDDING_CLASSES:
        label = name.replace("=source", '="source"')
        assert results[label] == [f"{c[name]['mean_wer']:.2f}" for c in stored]
        for rows, base in ((vs_rover, "ROVER"), (vs_mean, "SequenceMajorityVoting")):
            if name != base:
                deltas = [c[name][f"delta_pooled_vs_{base}"] for c in stored]
                assert rows[label] == [f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]" for d in deltas]
    rasa = [c["RASA(by=source)"] for c in stored]
    facts = tables[3][1]
    assert facts["Rounds"] == [str(c["iterations"]) for c in rasa] and all(c["converged"] for c in rasa)
    assert facts["Workers at the floor"] == [str(c["workers_at_the_floor"]) for c in rasa]
    assert facts["Their answers"] == [str(c["answers_of_the_workers_at_the_floor"]) for c in rasa]
    assert facts["Recordings with one of them"] == [str(c["recordings_with_a_worker_at_the_floor"]) for c in rasa]


def test_the_embedding_is_the_unit_vector_of_the_bigram_counts():
    # " aab ": the pairs " a", "aa", "ab" and "b "; " 1é ": " ?", "??" and "? ", with ? the symbol of other characters
    a, b, other, size = 2, 3, 28, 29
    vector = crowd.embed(Hypothesis.of("aab"))
    assert len(vector) == size * size
    assert {i: x for i, x in enumerate(vector) if x} == {a: 0.5, a * size + a: 0.5, a * size + b: 0.5, b * size: 0.5}
    vector = crowd.embed(Hypothesis.of("1é"))
    assert {i for i, x in enumerate(vector) if x} == {other, other * size + other, other * size}
    assert crowd.embed(Hypothesis.of([]))[0] == 1.0  # two spaces


def test_worker_statistics_by_hand():
    items = {"r1": [H("w1"), H("w2")], "r2": [H("w1"), H("w3")], "r3": [H("w1"), H("w2")], "r4": [H("w4")]}
    # answers per worker: w1 3, w2 2, w3 1, w4 1; sorted 1 1 2 3: inclusive quartiles 1, 1.5, 2.25
    stats = crowd.worker_statistics(items, seen={"w1", "w2"})
    assert stats["workers"] == 4
    assert stats["answers_per_worker"] == {"median": 1.5, "q1": 1.0, "q3": 2.25}
    assert stats["share_of_answers_by_workers_of_dev_clean"] == 5 / 7
    assert "share_of_answers_by_workers_of_dev_clean" not in crowd.worker_statistics(items)


def H(source):
    return Hypothesis.of("x", source=source)
