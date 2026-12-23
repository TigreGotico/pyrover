"""Lists and tables of the docs against the code and the result files."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from helpers import public_objects

import pyrover
from pyrover.voting import FrequencyVoter

ROOT = Path(__file__).resolve().parents[1]


def read(page):
    return (ROOT / "docs" / page).read_text()


def bench(name):
    sys.path.insert(0, str(ROOT / "bench"))  # bench scripts import one another by name
    try:
        spec = importlib.util.spec_from_file_location(f"bench_{name}", ROOT / "bench" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return module


def names(text):
    """The class names of the backticked items of `text`, without arguments."""
    return {name for name in re.findall(r"`(\w+)(?:\([^`]*\))?`", text)}


# --- contract.md: the classes that take or refuse voter= ----------------------------------------

ARGUMENTS = {
    "ClassAwareROVER": ({"digit": str.isdigit},),
    "WeightedROVER": ([1, 1],),
    "SystemWeightedConfidenceROVER": ([1, 1], 0.5, 0.5),
    "AcousticROVER": (lambda candidate: {},),
    "LMROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "LMNetworkROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "LMSearchROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "SequenceMajorityVoting": (lambda text: [1.0],),
    "SequenceMaximumSimilarity": (lambda text: [1.0],),
    "RASA": (lambda text: [1.0],),
}


def listed(start, end):
    text = read("contract.md")
    return names(text.split(start, 1)[1].split(end, 1)[0])


def test_the_voter_lists_of_the_contract():
    takes = listed("**Classes that take `voter=`.**", ". `CrowdKitROVER` and")
    refuses = listed("**Classes that refuse `voter=`.**", "raise `TypeError(")
    for name in sorted({*pyrover.catalogue(), "StackedROVER"}):
        cls, args = public_objects()[name], ARGUMENTS.get(name, ())
        voter = FrequencyVoter()
        if name in takes:
            assert cls(*args, voter=voter).voter is voter, name
            continue
        with pytest.raises(TypeError) as error:
            cls(*args, voter=voter)
        if name in refuses:
            assert str(error.value) == f"{name} sets its own voter; use ROVER(voter=...) for another voter"
        else:
            assert "unexpected keyword argument 'voter'" in str(error.value), name
    assert takes | refuses <= {*pyrover.catalogue(), "StackedROVER"}
    assert not takes & refuses


# --- robustness.md: the classes that the fuzz does not run --------------------------------------


def test_the_classes_that_the_fuzz_does_not_run():
    fuzz = bench("fuzz")
    sentence = read("robustness.md").split("the catalogue classes that it does not run:", 1)[1].split(". `tests/", 1)[0]
    assert names(sentence) == set(pyrover.catalogue()) - set(fuzz.CLASSES) - set(fuzz.FIT_CLASSES)


# --- the anchor tables against docs/data/anchors.json (bench/anchor_tables.py) ------------------


def anchors():
    return json.loads(read("data/anchors.json"))


def exact(excess):
    return f"{sum(e <= 0 for e in excess)} of {len(excess)}"


def test_the_anchor_file_holds_what_the_code_gives():
    """The first 8 inputs of each table, computed again; 3 for `gap_60`, whose `CharCost` inputs are slow."""
    script, data = bench("anchor_tables"), anchors()

    def check(fresh, stored):
        if isinstance(fresh, dict):
            assert fresh.keys() == stored.keys()
            for key in fresh:
                check(fresh[key], stored[key])
        else:
            assert fresh == stored[: len(fresh)]

    for key, (make, _) in script.TABLES.items():
        check(make(3 if key == "gap_60" else 8), data[key])


def test_the_anchor_tables_of_performance():
    data, page = anchors(), read("performance.md")
    size = data["alphabet_size"]
    for anchor, excess in size["4_letters"].items():
        label = f'`"auto"` (n = {size["auto_sizes_4"][0]})' if anchor == "auto" else anchor
        assert f"| {label} | {sum(e <= 0 for e in excess)} |\n" in page
    optimal = sum(e <= 0 for e in size["26_letters_auto"])
    assert f'`anchor="auto"` (n = {size["auto_sizes_26"][0]}) gives {optimal} of 100' in page
    assert len(size["auto_sizes_4"]) == len(size["auto_sizes_26"]) == 1
    gap, four = data["gap_200"]["letters"]["ZeroOne"], data["four_sources"]["letters"]["ZeroOne"]
    assert f"| {exact(gap)} | {max(gap):.0f} edits |" in page
    assert f"| {exact(four)} | {max(four):.0f} edit |" in page
    assert f"the second row is {exact(data['four_sources']['words']['ZeroOne'])}" in page


def test_the_anchor_table_of_costs():
    data, page = anchors()["gap_60"], read("costs.md")
    for name, label in (("letters", "26 letters"), ("words", "300 words")):
        assert f"| {label} | {exact(data[name]['ZeroOne'])} | {exact(data[name]['CharCost'])} |" in page
    worst = {(n, c): float(max(data[n][c])) for n in data for c in data[n]}
    assert (f"is {worst['letters', 'ZeroOne']} for `ZeroOne` and {worst['letters', 'CharCost']} for `CharCost` "
            f"with letters, and {worst['words', 'ZeroOne']} and {worst['words', 'CharCost']} with words") in page


# --- costs.md: WER of CharCost against ZeroOne (bench/costs.py, docs/data/costs.json) -----------


def test_the_wer_table_of_costs():
    """The table comes from the result file; the first 15 cases of each row are computed again."""
    script, page = bench("costs"), read("costs.md")
    stored = json.loads(read("data/costs.json"))
    for fresh, row in zip(script.wer_cases(15), stored, strict=True):
        assert (fresh["variant"], fresh["rate"]) == (row["variant"], row["rate"])
        assert fresh["errors"] == {name: errors[:15] for name, errors in row["errors"].items()}
    labels = {"simulator": "`pyrover.sim`, random substitutions", "close spellings": "One-letter substitutions"}
    assert len(stored) == 4
    for variant, rate, zero, char, char_better, zero_better, interval in script.wer_table(stored):
        assert (
            f"| {labels[variant]} | {rate * 100:.0f} % | {zero:.4f} | {char:.4f} | {char_better} | {zero_better} "
            f"| {interval.delta:+.4f} [{interval.low:+.4f}, {interval.high:+.4f}] |"
        ) in page


def test_each_class_with_no_measurement_says_so_in_one_form():
    names = ("SCTKROVER", "AcousticROVER", "MaxPosteriorCombination", "NBestROVER", "DawidSkeneROVER", "WPDVWordROVER",
             "WPDVContextROVER", "MemoryBasedROVER", "ConfidenceSelect", "IntervalVote", "MultiAnchorDOVER",
             "GlobalMappingDOVER")
    for name in names:
        page = (ROOT / "docs" / "algorithms" / f"{name}.md").read_text(encoding="utf-8")
        assert "No measurement of this class exists." in page, name
