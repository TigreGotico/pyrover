from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyrover import Hypothesis, SplitMergeROVER

DATA = Path(__file__).parent / "data" / "wanted_cases.tsv"
KINDS = {"split-merge", "number-date"}
# The note of sm-03: the table that maps both forms to the canonical one.
TABLES = {"sm-03": {"sopra tutto": "soprattutto", "sopratutto": "soprattutto"}}


def rows():
    with DATA.open(newline="") as handle:
        return [r for r in csv.DictReader(handle, delimiter="\t") if r["kind"] in KINDS]


def test_row_count():
    assert len(rows()) == 14


# nd-02 and nd-05 describe a normaliser of the consumer that runs before the vote. They give the wanted
# text without one, so this test runs them without one.
@pytest.mark.parametrize("row", rows(), ids=lambda r: r["id"])
def test_wanted_output(row):
    hyps = [
        Hypothesis.of(m["text"], source=m["system"], weight=m["weight"]) for m in json.loads(row["members"])
    ]
    rover = SplitMergeROVER(mbr=0.5, null_penalty=0.8, convention=TABLES.get(row["id"]))
    result = rover.combine(hyps)
    assert result.text == row["wanted_output"]
    # `join`, `alt` and `normalised` are flag names of the consumer; pyrover sets only `convention`.
    wanted = sorted(int(f.split(":")[1]) for f in row["wanted_flags"].split(";") if f.startswith("convention:"))
    assert [d.index for d in result.decisions if "convention" in d.flags] == wanted
