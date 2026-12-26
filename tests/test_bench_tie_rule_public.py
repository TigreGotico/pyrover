"""Tests of bench/tie_rule_public.py on invented data."""
from __future__ import annotations

import pytest

from helpers import bench

public = bench("tie_rule_public")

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
    assert "| Common Voice, main comparison | `ROVER` | 7 | 12 | 12 of 12 | 5.00 | 4.00 | -1.00 [-1.00, -1.00] |" in text["All"]


def test_another_word_error_rate_stops_the_run():
    r = invented("fleurs", [5] * 12, [4] * 12)
    public.check(r, 5.0)
    with pytest.raises(SystemExit, match="fleurs: the default rule gives 5.0, the stored word error rate is 5.1"):
        public.check(r, 5.1)
