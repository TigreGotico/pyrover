"""Tests of bench/speakers.py on invented data."""
from __future__ import annotations

import pytest

from helpers import bench
from pyrover.intervals import Interval, Labelling

speakers = bench("speakers")


def test_intervals_of_one_speaker_that_overlap_become_one():
    got = speakers.union([Interval(3, 5, "a"), Interval(0, 4, "a"), Interval(1, 2, "b")])
    assert [(i.start, i.end, i.label) for i in got.intervals] == [(0, 5, "a"), (1, 2, "b")]


def test_each_file_holds_the_same_meetings(tmp_path):
    speakers.invent(tmp_path)
    reference, sources = speakers.read(tmp_path)
    assert len(reference) == len(sources) == 16
    path = tmp_path / "rttm_test_sc"
    path.write_text(path.read_text().replace(" m15 ", " other "))
    with pytest.raises(SystemExit, match="SC: 16 meetings"):
        speakers.read(tmp_path)


def test_an_error_that_is_not_published_stops_the_run():
    sums = {"VB": [(100.0, 21.5)], "SC": [(50.0, 11.78), (50.0, 11.78)], "RPN": [(100.0, 25.43)]}
    assert speakers.check_published(sums)["SC"] == pytest.approx(23.56)
    with pytest.raises(SystemExit, match="VB"):
        speakers.check_published(sums | {"VB": [(100.0, 21.52)]})


def test_the_best_source_is_the_first_of_the_readme():
    assert min(speakers.SOURCES, key=speakers.PUBLISHED.get) == "VB"


class FirstSource:
    """A combiner that gives the first source."""

    def combine(self, sources):
        return Labelling.of(sources[0])


def test_the_sign_of_each_difference_is_the_class_minus_the_other(tmp_path, monkeypatch):
    monkeypatch.setitem(speakers.CLASSES, "MultiAnchorDOVER", FirstSource)
    speakers.invent(tmp_path)
    result = speakers.execute(tmp_path, tmp_path / "w", tmp_path / "out.json", 1)
    errors = {name: r["error"] for name, r in result["classes"].items()}
    # the errors of the sources are those that `invent` puts in; the milliseconds keep them
    assert errors["VB"] == pytest.approx(21.5, abs=0.001)
    assert errors["SC"] == pytest.approx(23.56, abs=0.001)
    for name, r in result["classes"].items():
        assert r["against_base"]["delta"] == pytest.approx(errors[name] - errors["DOVER"]), name
        assert r["against_single"]["delta"] == pytest.approx(errors[name] - errors["VB"]), name
    main = result["main_comparisons"]
    assert main["MultiAnchorDOVER"]["delta"] == pytest.approx(errors["VB"] - errors["DOVER"])
    assert main["MultiAnchorDOVER"]["delta"] > 0
    assert main["GlobalMappingDOVER"]["against"] == "DOVER()"
    assert result["groups"] == 16 and result["reference_ms"] == 16 * 310_000
