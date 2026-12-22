"""The alignment comparison page, its data file and its script agree."""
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


bench = load_script("alignment_compared")
report = load_script("report_alignment_compared")
DATA = json.loads(report.DATA.read_text(encoding="utf-8"))
PAGE = report.PAGE.read_text(encoding="utf-8")


def test_the_page_is_the_rendered_data():
    assert report.render(DATA) == PAGE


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


def test_the_plot_data_are_the_intervals_of_the_file():
    plotted = json.loads((ROOT / "docs" / "img" / "alignment-compared.json").read_text(encoding="utf-8"))
    assert plotted == {channel: {name: list(report.difference(row, name)) for name in report.LABELS if name != "progressive"}
                       for channel, row in DATA.items()}
