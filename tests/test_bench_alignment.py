"""The alignment comparison page, its data files and its scripts agree."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


public = load_script("public")
report_public = load_script("report_public")
bench = load_script("alignment_compared")
bench_public = load_script("alignment_public")
report = load_script("report_alignment_compared")
DATA = json.loads(report.DATA.read_text(encoding="utf-8"))
PUBLIC = json.loads(report.PUBLIC.read_text(encoding="utf-8"))
BENCHMARK = json.loads(public.OUT.read_text(encoding="utf-8"))["sets"]
PAGE = report.PAGE.read_text(encoding="utf-8")


def test_the_page_is_the_rendered_data():
    assert report.render(DATA, PUBLIC) == PAGE


@pytest.mark.parametrize("channel", bench.CHANNELS)
def test_the_table_of_the_page_equals_the_counts_of_the_file(channel):
    row = DATA[channel]
    words = sum(row["words"])
    section = PAGE.split(f"<!-- table:{channel} -->\n")[1].split(f"<!-- end:{channel} -->")[0]
    lines = [[cell.strip() for cell in line.strip("|\n").split("|")] for line in section.splitlines()[2:]]
    assert len(row["words"]) == 300 and [line[0] for line in lines] == list(report.LABELS.values())
    base = sum(row["progressive"]["errors"])
    for name, (_, errors, wer, delta, interval, pairs, changed) in zip(report.LABELS, lines):
        x = row[name]
        assert len(x["errors"]) == len(x["sum_of_pairs"]) == len(x["changed"]) == 300
        assert int(errors) == sum(x["errors"])
        assert float(wer) == pytest.approx(100 * sum(x["errors"]) / words, abs=0.0051)
        assert float(pairs) == pytest.approx(sum(x["sum_of_pairs"]) / 300, abs=0.0051)
        assert float(changed) == pytest.approx(sum(x["changed"]) / 3, abs=0.051)
        if name == "progressive":
            assert delta == interval == ""
        else:
            low, high = map(float, re.findall(r"[-+][\d.]+", interval))
            assert float(delta) == pytest.approx(100 * (sum(x["errors"]) - base) / words, abs=0.0051)
            assert low <= float(delta) <= high


@pytest.mark.parametrize("channel", bench.CHANNELS)
def test_the_script_gives_the_first_items_of_the_file(channel):
    for i, (reference, sources, order) in zip(range(8), bench.items(channel)):
        assert len(reference) == DATA[channel]["words"][i]
        for name, engine in bench.ENGINES.items():
            x = DATA[channel][name]
            assert bench.measure(engine, reference, sources, order) == (x["errors"][i], x["sum_of_pairs"][i], x["changed"][i])


@pytest.mark.parametrize("name, data", [("alignment-compared", DATA), ("alignment-public", PUBLIC)])
def test_the_plot_data_are_the_intervals_of_the_file(name, data):
    plotted = json.loads((ROOT / "docs" / "img" / f"{name}.json").read_text(encoding="utf-8"))
    assert plotted == {channel: {name: list(report.difference(row, name)) for name in report.LABELS if name != "progressive"}
                       for channel, row in data.items()}


def test_the_public_table_equals_the_counts_of_the_file():
    section = PAGE.split("<!-- table:public -->\n")[1].split("<!-- end:public -->")[0]
    lines = [[cell.strip() for cell in line.strip("|\n").split("|")] for line in section.splitlines()[2:]]
    keys = [(s, name) for s in report_public.NAMES for name in report.LABELS]
    assert len(lines) == len(keys) == 30
    for (s, name), (title, sources, label, errors, wer, delta, interval, pairs, changed) in zip(keys, lines):
        row, x = PUBLIC[s], PUBLIC[s][name]
        words, base = sum(row["words"]), sum(row["progressive"]["errors"])
        assert (title, label, int(sources)) == (report_public.NAMES[s], report.LABELS[name], row["sources"])
        assert int(errors) == sum(x["errors"])
        assert float(wer) == pytest.approx(100 * sum(x["errors"]) / words, abs=0.0051)
        assert float(pairs) == pytest.approx(sum(x["sum_of_pairs"]) / row["utterances"], abs=0.0051)
        assert float(changed) == pytest.approx(sum(x["changed"]) / 3, abs=0.051)  # a sample of 300 utterances
        if name == "progressive":
            assert delta == interval == ""
        else:
            assert float(delta) == pytest.approx(100 * (sum(x["errors"]) - base) / words, abs=0.0051)
            assert [float(delta), *map(float, re.findall(r"[-+][\d.]+", interval))] == pytest.approx(x["difference"], abs=0.0051)


@pytest.mark.parametrize("name", public.SETS)
def test_the_public_counts_are_those_of_the_benchmark(name):
    row, known = PUBLIC[name], BENCHMARK[name]
    assert row["sources"] == known["classes"]["ROVER"]["k"] and row["sampled"] == 300
    for engine in report.LABELS:
        assert all(len(row[engine][field]) == len(row["words"]) for field in bench_public.FIELDS)
    if name == "commonvoice":  # a sample, so its totals are not those of the benchmark
        assert row["utterances"] == 2000
        return
    test = known["split"]["test"]
    assert (len(row["words"]), row["utterances"], sum(row["words"])) == (test["groups"], test["utterances"], test["words"])
    assert 100 * sum(row["progressive"]["errors"]) / test["words"] == pytest.approx(known["classes"]["ROVER"]["test_wer"])


@pytest.mark.parametrize("name", public.SETS)
def test_the_public_intervals_come_from_the_counts(name):
    row = PUBLIC[name]
    for engine in ("iterative", "star", "poa", "poa_vote") if name in ("mls", "mtedx", "voxpopuli") else ("poa",):
        pair = public.difference(*(list(zip(row["words"], row[e]["errors"])) for e in (engine, "progressive")))
        assert row[engine]["difference"] == pytest.approx([pair["delta"], pair["delta_low"], pair["delta_high"]])


def test_the_public_script_sums_the_counts_of_each_group(monkeypatch):
    monkeypatch.setattr(public, "B", 50)
    items = [
        ("g1", ["a", "b", "c"], [["a", "b", "c"], ["a", "x", "c"], ["a", "b"]]),  # pairs that differ: 1 + 1 + 2
        ("g2", ["d", "e"], [["d", "z"], ["d"], ["d", "z"]]),  # one error; 1 + 0 + 1
        ("g1", ["q"], [["q"], ["q"], ["z"]]),  # 0 + 1 + 1
    ]
    row = bench_public.count("invented", items)
    assert (row["utterances"], row["sampled"], row["words"]) == (3, 3, [4, 2])
    for engine in report.LABELS:
        assert (row[engine]["errors"], row[engine]["sum_of_pairs"]) == ([0, 1], [6, 2])
    assert row["poa"]["difference"] == [0, 0, 0]


def test_the_public_intervals_that_the_page_calls_better_or_worse():
    signs = {(s, name): (low > 0) - (high < 0) for s, row in PUBLIC.items() for name in report.LABELS if name != "progressive"
             for _, low, high in [row[name]["difference"]]}
    assert {cell: sign for cell, sign in signs.items() if sign} == {
        ("minds14", "poa"): 1, ("voxpopuli", "poa"): 1, ("voxpopuli", "star"): 1, ("mtedx", "star"): -1}


def test_the_numbers_in_the_text_are_those_of_the_file():
    poa_page = (report.PAGE.parent / "POAROVER.md").read_text(encoding="utf-8")
    points = {}
    for s in ("minds14", "voxpopuli"):
        row = PUBLIC[s]
        extra = sum(row["poa"]["errors"]) - sum(row["progressive"]["errors"])
        points[s] = f"{100 * extra / sum(row['words']):.1f} points higher on {report_public.NAMES[s]}"
        assert points[s] in PAGE and points[s] in poa_page
    calls = PUBLIC["minds14"]
    more, words, rover, poa = max((p - r, w, r, p) for w, r, p in zip(calls["words"], calls["progressive"]["errors"], calls["poa"]["errors"]))
    total = sum(calls["poa"]["errors"]) - sum(calls["progressive"]["errors"])
    assert f"one call of {words} words gives {more} of the {total} extra errors" in PAGE
    assert f"one call has {rover} errors with `ROVER` and {poa} with `POAROVER`" in PAGE
    talks = PUBLIC["mtedx"]
    fewer = sum(talks["progressive"]["errors"]) - sum(talks["star"]["errors"])
    assert f"it has {fewer} fewer errors in {len(talks['words'])} talks" in PAGE
    voice = PUBLIC["commonvoice"]
    size = f"{voice['utterances']:,} of the {BENCHMARK['commonvoice']['split']['test']['utterances']:,}"
    assert PAGE.count(size) == 2 and f"has {len(voice['words']):,} speakers" in PAGE
