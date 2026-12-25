"""The pages show the tables of the measured classes, and the files hold what the text of the pages says about them."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from helpers import bench, flat, missing

report = bench("report_classes")
main_comparisons = bench("main_comparisons")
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


def test_the_crowd_and_speech_pages_state_the_main_differences():
    def page(name):
        return (DOCS / "algorithms" / f"{name}.md").read_text(encoding="utf-8")

    main = report.result("public")["main_comparisons"]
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
            assert missing(text, content) is None, f"{page}: {missing(text, content)}"


def test_no_number_of_a_measured_section_is_typed_by_hand():
    for page, texts in measured().items():
        rest = re.sub(r"!\[.*", "", section(page))  # tests/test_results.py holds each alt text to the file
        for table in (text for text in texts if text.startswith("|")):
            rest = rest.replace(table, "")
        rest = flat(rest)
        for text in sorted((flat(text) for text in texts if not text.startswith("|")), key=len, reverse=True):
            rest = rest.replace(text, "")
        assert set(re.findall(r"\d+\.\d{2,}|\d+,\d{3}", rest)) <= {"0.01"}, page  # 0.01: the tolerance of the script


def test_a_label_row_and_a_reading_by_hand():
    row = {"error": 2.8335, "low": 2.3999, "high": 3.4045, "against_base": {"delta": 0.1505, "low": 0.0213, "high": 0.2811}}
    assert report.error_cell(row) == "2.83 [2.40, 3.40]"
    assert report.difference_cell(row["against_base"]) == "+0.150 [+0.021, +0.281]"
    assert report.reading({"delta": 0.0, "low": 0.0, "high": 0.0}) == "No difference is shown. This is not proof of equality."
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


# ---- simulations, crowd labels, N-best lists and the Holm decisions ----------------------------------------

def part(page, heading):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    return text.split(f"\n## {heading}\n")[1].split("\n## ")[0]


def test_each_planned_section_shows_the_tables_and_sentences_of_the_files():
    planned = report.planned()
    assert len(planned) == 35
    for (page, heading), texts in planned.items():
        content = part(page, heading)
        for text in texts:
            assert missing(text, content) is None, f"{page}: {missing(text, content)}"


def test_the_holm_table_has_the_numbers_that_the_script_prints():
    printed = main_comparisons.report(main_comparisons.collect(DOCS / "data")).splitlines()
    assert printed[0] == "Holm at 0.05 over 18 main comparisons, 18 with a result" and len(printed) == 19
    rows = {r.split("`")[1]: [c.strip() for c in r.strip("|").split("|")]
            for r in part("benchmark", "Planned comparisons").splitlines() if r.startswith("| `")}
    assert len(rows) == 18
    for line in printed[1:]:
        name, rest = line.split(" against ", 1)
        head, decision = rest.rsplit(": ", 1)
        numbers = head.split(": ", 1)[1]
        difference = numbers.split("]")[0] + "]"
        p, holm = numbers.split(", p ")[1].split(", Holm p ")
        assert rows[name][3:] == [difference, p, holm, decision], name


def test_the_decisions_by_hand():
    """Holm step-down over 18: the smallest p times 18. Five simulated comparisons have p 1.9e-06 (2 / 2^20)."""
    d = report.decisions()
    assert d["CharVote"]["holm"] == 18 * d["CharVote"]["p"] and d["CharVote"]["decision"] == "higher error"
    assert [n for n, r in d.items() if r["decision"] == "lower error"] == [
        "LMROVER", "LMSearchROVER", "IntervalVote", "SCTKROVER", "ConfidenceSelect"]
    assert [n for n, r in d.items() if r["decision"] == "higher error"] == [
        "LMNetworkROVER", "WeightedWordVote", "CharVote", "WeightedCharVote", "MaxPosteriorCombination", "DawidSkeneROVER"]


def test_the_test_decides_and_not_the_interval():
    assert report.verdict("MultiAnchorDOVER").startswith(
        "The interval does not hold 0, but the sign-flip test with the Holm correction decides. ")
    assert report.verdict("MBRDecoding").startswith("After the Holm correction")
    assert report.verdict("LMROVER").endswith("the error of `LMROVER` is lower.")


def test_the_correction_is_for_all_the_planned_comparisons(monkeypatch):
    """Two invented results. Holm steps down: the second smallest p is times 17, 0.068, which does not pass. With a family of the 2 present results it would."""
    record = {"against": "ROVER()", "delta": 0.1, "low": 0.02, "high": 0.2, "file": "tags.json"}
    found = {"MemoryBasedROVER": record | {"p": 0.004}, "LMROVER": record | {"p": 0.00001}}
    monkeypatch.setattr(report, "collect", lambda data: found)
    decisions = report.decisions()
    assert decisions["MemoryBasedROVER"]["holm"] == pytest.approx(0.068)
    assert decisions["MemoryBasedROVER"]["decision"] == "no difference shown"
    assert decisions["LMROVER"]["decision"] == "higher error"
    assert "p = 0.004 before the correction does not pass. " in report.verdict("MemoryBasedROVER")
    assert report.verdict("MemoryBasedROVER").endswith("no difference is shown. This is not proof of equality.")
    assert report.verdict("LMROVER").endswith("the error of `LMROVER` is higher.")


def test_the_counts_of_the_wsj_file_and_the_favoured_class_are_on_the_pages():
    tokens, marks, hyphens = bench("nbest_lists").TEST_TOKENS
    assert (f"Of the {tokens:,} tokens of the first hypotheses of the test file, {marks} hold a comma, a point or a dollar "
            f"sign, and {hyphens} hold one of these or a hyphen.") in part("algorithms/NBestROVER", "Run on N-best lists")
    words = report.result("simulations")["tables"]["words/independent"]["classes"]
    assert words["CharROVER"]["error"] < words["CharVote"]["error"]
    assert "- `CharVote` against `CharROVER` favours `CharROVER`." in part("algorithms/CharVote", "Run on simulated data")


def test_each_simulated_section_marks_its_main_comparisons():
    for (page, heading), texts in report.planned().items():
        if heading == "Run on simulated data":
            marks = [t for t in texts if t.endswith("exploratory.") and ("rows of this section" in t or "All other rows" in t)]
            assert len(marks) == 1, page


def test_the_smallest_p_values_by_hand():
    """2 / 2^20 for five comparisons with 20 seeds, 1 / 100,001 for four with random flips."""
    assert ("Of the p values, 9 are the smallest that the test can give: 5 are 2 / 2^20 (the exact test), and 4 are "
            "1 / 100,001 (random flips).") in report.test_sentence()


def test_each_simulated_sentence_with_a_number_says_so():
    for (page, heading), texts in report.planned().items():
        if heading == "Run on simulated data":
            for text in texts:
                for sentence in re.split(r"(?<=[.]) (?=[A-Z`])", text):
                    if "points" in sentence and not sentence.startswith("|"):
                        assert "simulated" in sentence, (page, sentence)


def test_the_statements_about_the_simulations_crowd_labels_and_lists():
    sim, crowd, nbest = (report.result(n) for n in ("simulations", "crowd-labels", "nbest"))
    edges = sim["tables"]["confidence/equal"]["seeds_at_grid_edge"]["SCTKROVER"]
    assert edges == {"alpha": 16, "null_conf": 6} and len(sim["test_seeds"]) == 20
    assert crowd["fits_at_the_limit_of_rounds"] == ["DawidSkeneROVER"]
    assert crowd["em"]["DawidSkeneROVER"] == {"iterations": 100, "converged": False}
    assert nbest["lambda"] == max(nbest["lambdas"]) and nbest["lambda_at_grid_edge"]
    section = part("algorithms/NBestROVER", "Run on N-best lists")
    for number in (nbest["utterances"], nbest["groups"], nbest["lists_with_one_text"]):
        assert str(number) in section


def test_a_page_can_break_a_generated_text_but_not_change_it():
    text = "`A` had 1.5 points more errors. The interval holds 0. This is exploratory."
    assert missing(text, "`A` had 1.5 points more errors.\n\nThe interval\nholds 0.\n\n- This is exploratory.") is None
    assert missing(text, text.replace("1.5", "1.4")) == text
    assert missing(text, text.replace("The interval", "But `A` is worse. The interval")) == text
    assert missing(text, "The interval holds 0. `A` had 1.5 points more errors. This is exploratory.") == text
    assert missing("| a |\n| 1 |", "| a |\n\n| 1 |") == "| a |\n| 1 |"
