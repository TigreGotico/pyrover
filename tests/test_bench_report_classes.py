"""The pages show the tables of the measured classes, and the files hold what the text of the pages says about them."""
from __future__ import annotations

import json
import re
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


# ---- the label classes (docs/data/tags.json) and the speaker classes (docs/data/speakers.json) ---------------

SECTIONS = {
    "benchmark": "Tags and speaker labels", "algorithms/WPDVROVER": "Run on real tags",
    "algorithms/LabelROVER": "Which class to choose", "algorithms/DOVER": "Run on AMI", "algorithms/DOVERLap": "Run on AMI",
}


def measured():
    return report.measured(report.result("tags"), report.result("speakers"))


def section(page):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    return text.split(f"\n## {SECTIONS.get(page, 'Measurement')}\n")[1].split("\n## ")[0]


def test_each_measured_page_shows_the_tables_and_sentences_of_the_files():
    pages = measured()
    assert len(pages) == 14
    for page, texts in pages.items():
        content = section(page)
        for text in texts:
            assert text in content, f"{page}: {text}"


def test_no_number_of_a_measured_section_is_typed_by_hand():
    for page, texts in measured().items():
        rest = re.sub(r"!\[.*", "", section(page))  # tests/test_results.py holds each alt text to the file
        for text in texts:
            rest = rest.replace(text, "")
        assert set(re.findall(r"\d+\.\d{2,}|\d+,\d{3}", rest)) <= {"0.01"}, page  # 0.01: the tolerance of the script


def test_a_label_row_and_a_reading_by_hand():
    row = {"error": 2.8335, "low": 2.3999, "high": 3.4045, "against_base": {"delta": 0.1505, "low": 0.0213, "high": 0.2811}}
    assert report.error_cell(row) == "2.83 [2.40, 3.40]"
    assert report.difference_cell(row["against_base"]) == "+0.150 [+0.021, +0.281]"
    assert report.reading({"delta": 0.0, "low": 0.0, "high": 0.0}) == "No difference is shown. This is not proof of equality."
    assert report.main_reading("MemoryBasedROVER", row["against_base"] | {"p": 0.0323}) == (
        ". The interval does not hold 0, but the sign-flip test decides, and its p value is 0.032. No difference is shown.")
    assert report.main_reading("WPDVWordROVER", {"low": 0.0, "high": 0.057, "p": 0.25}) == (
        ", p = 0.250. No difference is shown. This is not proof of equality.")
    assert report.reading(row["against_base"]) == "The interval does not hold 0."


def test_the_statements_about_the_label_and_speaker_classes():
    tags, speakers = report.result("tags"), report.result("speakers")
    classes = tags["classes"]
    assert all(classes[n]["against_single"]["high"] < 0 for n in classes if n != tags["single"])
    for name in ("LabelROVER", "TotPrecisionROVER", "PrecisionRecallROVER", "TagPairROVER"):
        assert classes[name]["against_base"]["low"] <= 0 <= classes[name]["against_base"]["high"]
    records = tags["main_comparisons"] | speakers["main_comparisons"]
    assert all(r["delta"] >= 0 for r in records.values())
    four = {n: classes[n]["error"] for n in report.FOUR}
    assert min(four, key=four.get) == "PrecisionRecallROVER" and max(four, key=four.get) == "TagPrecisionROVER"
    rows = speakers["classes"]
    for name in ("VB", "SC", "RPN"):
        assert rows[name + " one label"]["error"] > rows[name]["error"]
        assert abs(rows[name]["error"] - speakers["published"][name]) <= 0.01
        assert rows[name + " one label"]["against_base"]["low"] > 0
    assert rows["DOVER"]["against_single"]["low"] > 0
    assert rows["DOVERLap"]["against_base"]["high"] < 0 and rows["DOVERLap"]["against_single"]["high"] < 0
    assert speakers["main_comparisons"]["GlobalMappingDOVER"]["low"] == speakers["main_comparisons"]["GlobalMappingDOVER"]["high"] == 0
