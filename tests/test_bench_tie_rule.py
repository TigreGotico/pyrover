"""Tests of bench/tie_rule.py and its table in docs/order.md."""
from __future__ import annotations

import json
from pathlib import Path

from helpers import bench

tie_rule = bench("tie_rule")
ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "docs" / "data" / "tie-rule.json").read_text())


def test_the_first_cases_give_the_result_file():
    fresh = tie_rule.run(4)
    assert len(fresh) == len(DATA) == 24
    for new, stored in zip(fresh, DATA):
        assert [new[k] for k in ("data", "rover", "sources")] == [stored[k] for k in ("data", "rover", "sources")]
        assert new["words"][:4] == stored["words"][:4] and new["changed"][:4] == stored["changed"][:4]
        assert {k: v[:4] for k, v in new["errors"].items()} == {k: v[:4] for k, v in stored["errors"].items()}


def test_the_table_of_the_page():
    assert tie_rule.tables(DATA)["WER"] in (ROOT / "docs" / "order.md").read_text()
