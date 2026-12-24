"""`ter` gives the edits, the shifts and the shifted hypothesis of tercom 0.10.0 on 3,004 recorded pairs.

`tests/data/tercom_golden.jsonl` comes from `bench/tercom_golden.py`: tercom (jhclark/tercom, commit e413d07) with
`-s` and no tokenization, run with a beam of 20 and a beam of 1000, and with a beam of 1000 and `-d 1` and `-d 3`. pyrover
searches without a beam, so it is held to the beam of 1000.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import slow
from pyrover.mt import Shift, ter

ROWS = [json.loads(line) for line in (Path(__file__).parent / "data" / "tercom_golden.jsonl").read_text().splitlines()]


def test_the_golden_file_holds_3004_pairs_and_the_beam_cuts_one():
    assert len(ROWS) == 3004
    assert sum(r["beam20"] != r["beam1000"] for r in ROWS) == 1
    assert sum(len(r["refs"]) == 2 for r in ROWS) > 500
    assert sum(r["beam1000"]["reference"] == 1 for r in ROWS) > 20


def shifted(hyp, shifts):
    """`hyp` after the shifts: `to` is the position of the block in the hypothesis without it (docs/ter.md)."""
    words = hyp.split()
    for s in shifts:
        block = words[s.start : s.start + s.length]
        del words[s.start : s.start + s.length]
        assert 0 <= s.to <= len(words), (hyp, s)
        words[s.to : s.to] = block
    return " ".join(words)


@pytest.mark.parametrize("step", [15, slow(1)])  # every 15th pair, or every pair
def test_ter_equals_tercom_with_a_wide_beam(step):
    wrong = []
    for index, row in enumerate(ROWS[::step]):
        want = row["beam1000"]
        got = ter(row["hyp"], row["refs"])
        if (got.reference, got.edits, len(got.shifts), " ".join(got.shifted)) != (
            want["reference"], want["edits"], want["shifts"], want["shifted"]
        ) or shifted(row["hyp"], got.shifts) != want["shifted"]:
            wrong.append((index, row["hyp"], row["refs"], want, got))
    assert not wrong, f"{len(wrong)} pairs differ; first: {wrong[0]}"


@pytest.mark.parametrize("step", [15, slow(1)])
@pytest.mark.parametrize("distance", [1, 3])
def test_ter_equals_tercom_with_a_short_shift_distance(distance, step):
    wrong = []
    for index, row in enumerate(ROWS[::step]):
        want = row[f"beam1000_d{distance}"]
        got = ter(row["hyp"], row["refs"], max_distance=distance)
        if (got.edits, len(got.shifts), " ".join(got.shifted)) != (want["edits"], want["shifts"], want["shifted"]):
            wrong.append((index, row["hyp"], row["refs"], want, got))
    assert not wrong, f"{len(wrong)} pairs differ; first: {wrong[0]}"


def test_the_pair_where_the_beam_of_20_cuts_follows_the_wide_beam():
    (row,) = (r for r in ROWS if r["beam20"] != r["beam1000"])
    got = ter(row["hyp"], row["refs"])
    assert got.edits == row["beam1000"]["edits"]
    assert got.edits != row["beam20"]["edits"]


@pytest.mark.parametrize(
    "ref, hyp, edits",
    [
        ("c c b c a b", "a c c c b c", 2),  # the block "c c b c" moves to the front: 1 shift and 1 substitution
        ("c c a b b b c a", "c a c a b c c", 4),
        ("c c c b b a c b", "c c a c b b b a", 3),
        ("b c c c c a c b", "b b c b c a c c c", 3),
        ("c b b a c c c", "c c b c b a c", 3),
    ],
)
def test_pairs_where_the_alignment_of_the_pair_decides_the_shift(ref, hyp, edits):
    assert ter(hyp, ref).edits == edits


def test_the_distance_test_looks_at_the_target_word_only():
    # With max_distance=1 the block moves three positions: the test compares the start of the block with the
    # position that the alignment gives to the target word, and the block lands behind a word that can be farther.
    # The values come from tercom 0.10.0 with -d 1 (the row of this pair in the golden file).
    hyp, ref = "b e e a f f f c e a a c f", "f e f b"
    (row,) = (r for r in ROWS if r["hyp"] == hyp)
    got = ter(hyp, ref, max_distance=1)
    assert got.shifts == (Shift(start=12, length=1, to=9),)
    assert " ".join(got.shifted) == row["beam1000_d1"]["shifted"]
    assert got.edits == row["beam1000_d1"]["edits"] == 11
