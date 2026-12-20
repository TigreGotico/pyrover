"""Tests of bench/crowd.py on invented data, and of the stored results against the page."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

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
    tables = page_tables()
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
