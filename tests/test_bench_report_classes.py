"""The pages show the tables of the measured classes, and the files hold what the text of the pages says about them."""
from __future__ import annotations

import json
from pathlib import Path

from helpers import bench

report = bench("report_classes")
DOCS = Path(__file__).resolve().parent.parent / "docs"


def test_each_page_shows_its_tables_of_the_files():
    for page, texts in report.tables(report.load(), report.crowd_lm()).items():
        content = (DOCS / f"{page}.md").read_text(encoding="utf-8")
        for text in texts:
            assert text in content, f"{page}: run bench/report_classes.py and copy the table that it prints"


def test_a_row_by_hand():
    crowd = {"classes": {"LMROVER": {
        "setting": {"null_penalty": 4}, "test_wer_by_split": {"test-clean": 6.497, "test-other": 11.904},
        "test_wer": 9.195, "test_low": 8.226, "test_high": 10.26,
        "against_rover": {"delta": -0.257, "low": -0.336, "high": -0.182}}}}
    assert report.crowd_table(crowd, ["LMROVER"]).splitlines()[2] == (
        "| `LMROVER` | main | `null_penalty` 4 | 6.50 | 11.90 | 9.20 [8.23, 10.26] | -0.26 [-0.34, -0.18] |")


def test_the_statements_about_the_crowd_classes():
    data = report.crowd_lm()
    classes = data["classes"]
    for name in report.LM:
        chosen = classes[name]["setting"]
        assert chosen["null_penalty"] == max(r["null_penalty"] for r in data["dev_wer_by_setting"] if r["class"] == name)
    assert classes["LMSearchROVER"]["setting"]["lm_weight"] == min(
        r["lm_weight"] for r in data["dev_wer_by_setting"] if r["class"] == "LMSearchROVER")
    lowest = min(classes[name]["test_wer"] for name in report.LM)
    assert max(classes[name]["test_wer"] for name in ("OneCoinROVER", "CrowdKitROVER")) < lowest


def test_the_statements_about_the_speech_classes():
    sets = report.load()
    assert all(r["classes"]["WeightedCharVote"]["k"] == 3 for r in sets.values())
    assert all(r["classes"]["WeightedCharVote"]["delta"] == 0 for r in sets.values())
    assert all(r["classes"]["CharVote"]["against_rover"]["delta_low"] > 0 for r in sets.values())
    decoding = {s: r["classes"]["MBRDecoding"]["against_rover"] for s, r in sets.items()}
    assert [s for s, d in decoding.items() if d["delta_high"] < 0] == ["mtedx", "voxpopuli"]
    assert not any(d["delta_low"] > 0 for d in decoding.values())
    vote = {s: r["classes"]["WeightedWordVote"]["against_rover"] for s, r in sets.items()}
    assert [s for s, d in vote.items() if d["delta_low"] > 0] == ["commonvoice", "minds14", "mls"]
    assert [s for s, d in vote.items() if d["delta_high"] < 0] == ["mtedx"]


def test_the_planned_comparisons_are_those_of_the_file():
    main = json.loads((DOCS / "data" / "public.json").read_text(encoding="utf-8"))["main_comparisons"]
    benchmark = (DOCS / "benchmark.md").read_text(encoding="utf-8")
    section = benchmark.split("\n## Planned comparisons\n")[1].split("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    assert rows == [f"| `{name}` | `{r['against']}` | {report.interval(r)} |" for name, r in main.items()]

    def page(name):
        return (DOCS / "algorithms" / f"{name}.md").read_text(encoding="utf-8")

    d = main["MBRDecoding"]
    assert f"{d['delta']:+.2f} points [{d['low']:+.2f}, {d['high']:+.2f}]" in page("MBRDecoding")
    d = main["WeightedWordVote"]
    assert f"{d['delta']:.2f} points more errors than `MajoritySelect` [{d['low']:+.2f}, {d['high']:+.2f}]" in page("WeightedWordVote")
    for name, d in report.crowd_lm()["main_comparisons"].items():
        side = "fewer" if d["delta"] < 0 else "more"
        assert f"{abs(d['delta']):.2f} points {side} errors than `ROVER()`" in page(name)
