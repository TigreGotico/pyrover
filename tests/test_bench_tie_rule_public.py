"""Tests of bench/tie_rule_public.py on invented data."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import bench

public = bench("tie_rule_public")
ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "docs" / "data" / "tie-rule-public.json").read_text())
PAGE = (ROOT / "docs" / "order.md").read_text()

# docs/order.md: the default gives "cold wet day" and most_equal gives "cold day"
TIE = ("a", "cold day", ["cold wet day", "cold day again", "again day"])
SAME = ("b", "one two three", ["one two three", "one two three", "one two"])


def test_the_scores_of_a_tie_and_of_equal_sources():
    assert public.score(("ROVER", 3, [TIE, SAME])) == [["a", 2, 1, 0, 1], ["b", 3, 0, 0, 0]]


def test_only_the_first_sources_vote():
    assert public.score(("ROVER", 1, [TIE])) == [["a", 2, 1, 1, 0]]


def test_the_counts_are_summed_for_each_group(tmp_path):
    items = [TIE, SAME, TIE] * 9  # 27 items are two chunks
    rows = list(public.measure("commonvoice", items, [3], tmp_path, 1))
    assert [r["rover"] for r in rows] == ["ROVER", "CrowdKitROVER"]
    assert rows[0] == {
        "data": "commonvoice", "rover": "ROVER", "sources": 3, "items": 27, "changed": 18,
        "words": [36, 27], "errors": {"default": [18, 0], "most_equal": [0, 0]},
    }
    assert list(public.measure("commonvoice", items, [3], tmp_path, 1)) == rows  # from the disk


def invented(name, default, most_equal, rover="ROVER", chosen=True):
    return {"data": name, "rover": rover, "sources": 7, "items": 12, "changed": 12, "chosen": chosen,
            "words": [100] * 12, "errors": {"default": default, "most_equal": most_equal}}


def test_the_main_comparisons_and_their_correction():
    rows = [
        invented("commonvoice", [5] * 12, [4] * 12),
        invented("commonvoice", [5] * 12, [9] * 12, chosen=False),
        invented("crowdspeech", [5] * 12, [4, 6] * 6),
        invented("crowdspeech", [5] * 12, [9] * 12, rover="CrowdKitROVER"),
        invented("fleurs", [5] * 12, [9] * 12),
    ]
    main = public.main_comparisons(rows)
    assert list(main) == ["commonvoice", "crowdspeech"]
    # 12 groups with one sign: 2 of the 2 ** 12 choices of signs are as far from 0
    assert main["commonvoice"]["p"] == 2 / 2**12 and main["commonvoice"]["holm_p"] == 4 / 2**12
    assert main["commonvoice"]["delta"] == pytest.approx(-1) and main["commonvoice"]["rejected"]
    assert main["crowdspeech"]["p"] == 1 and not main["crowdspeech"]["rejected"]
    text = public.tables({"rows": rows, "main": main})
    assert "| Common Voice | 12 | -1.000 [-1.000, -1.000] | 0.00049 | 0.00098 | lower error |" in text["Main"]
    assert "| Common Voice, main comparison | `ROVER` | 7 | 12 | 12 of 12 | 5.00 | 4.00 | -1.000 [-1.000, -1.000] |" in text["All"]
    assert text["All"].count("\n| Common Voice") == 1  # the row with another number of sources is not in the table


def test_another_word_error_rate_stops_the_run():
    r = invented("fleurs", [5] * 12, [4] * 12)
    public.check(r, 5.0)
    with pytest.raises(SystemExit, match="fleurs: the default rule gives 5.0, the stored word error rate is 5.1"):
        public.check(r, 5.1)


def points(r):
    return 100 * (sum(r["errors"]["most_equal"]) - sum(r["errors"]["default"])) / sum(r["words"])


def test_the_file_has_the_records_of_its_counts():
    assert public.main_comparisons(DATA["rows"]) == DATA["main"]


def test_the_default_rule_has_the_stored_word_error_rates():
    speech = json.loads((ROOT / "docs" / "data" / "public.json").read_text())["sets"]
    stored = {name: speech[name]["classes"]["ROVER"]["test_wer"] for name in speech}
    stored["crowdspeech"] = json.loads((ROOT / "docs" / "data" / "crowd-lm.json").read_text())["classes"]["ROVER"]["test_wer"]
    found = {r["data"]: public.rate(r, "default") for r in DATA["rows"] if r["rover"] == "ROVER" and r["chosen"]}
    assert found == pytest.approx(stored)


def test_the_groups_are_those_of_the_benchmark():
    speech = json.loads((ROOT / "docs" / "data" / "public.json").read_text())["sets"]
    crowd = json.loads((ROOT / "docs" / "data" / "crowd-lm.json").read_text())
    parts = {name: speech[name]["split"]["test"] for name in speech}
    parts["crowdspeech"] = {"groups": crowd["groups"], "utterances": crowd["recordings"]["test"], "words": 104919}
    for r in DATA["rows"]:
        assert {"groups": len(r["words"]), "utterances": r["items"], "words": sum(r["words"])} == parts[r["data"]]
    assert f"a block of {crowd['group_size']} consecutive recordings of CrowdSpeech" in PAGE


def test_the_cache_depends_on_the_script_of_the_classes(tmp_path, monkeypatch):
    named = []
    monkeypatch.setattr(public, "code_digest", lambda *scripts: named.extend(Path(s).name for s in scripts) or "")
    next(public.measure("fleurs", [TIE], [3], tmp_path, 1))
    assert named == ["tie_rule_public.py", "tie_rule.py"]


def test_the_tables_of_the_page():
    for text in public.tables(DATA).values():
        assert text in PAGE


def test_the_ranges_of_the_page():
    speech = [r for r in DATA["rows"] if r["data"] != "crowdspeech"]
    crowd = [r for r in DATA["rows"] if r["data"] == "crowdspeech"]
    assert (len(speech), len(crowd)) == (28, 6)
    low, high = min(map(points, speech)), max(map(points, speech))
    assert f"from {low:+.2f} to {high:+.2f} points in the 28 speech rows" in PAGE
    assert f"from {min(map(points, crowd)):+.2f} to {max(map(points, crowd)):+.2f} points in the 6 crowd rows" in PAGE
    share = max(r["changed"] / r["items"] for r in speech)
    assert f"at most {100 * share:.1f} % of the outputs of a speech set" in PAGE
    shares = [r["changed"] / r["items"] for r in crowd]
    assert f"{100 * min(shares):.1f} to {100 * max(shares):.1f} % of the outputs of CrowdSpeech" in PAGE
    assert f"by {-DATA['main']['crowdspeech']['delta']:.2f} points with `ROVER()` and seven answers" in PAGE
    assert "speech rows, with 3 and 5 sources included. The interval of each one holds 0." in PAGE
    assert "crowd rows. The interval of each one is below 0." in PAGE
    # no row of ROVER is above 0, and the interval of every speech row holds 0, and that of every crowd row is below 0
    intervals = [public.interval(c["most_equal"], c["default"]) for c in map(public.counts, DATA["rows"])]
    assert all(i["low"] <= 0 <= i["high"] for i in intervals[:28])
    assert all(i["high"] < 0 for i in intervals[28:])
