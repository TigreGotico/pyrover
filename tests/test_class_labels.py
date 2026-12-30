"""The labels of the classes: docs/data/class-labels.json against the pages and the result tables."""

import json
import re
from pathlib import Path

import pytest
from helpers import bench

from pyrover import ROVER, CharROVER, catalogue

frames = bench("frames")
DOCS = Path(__file__).parent.parent / "docs"
LABELS = json.loads((DOCS / "data/class-labels.json").read_text())
NAMES = {"recommended", "special case", "alternative"}
NOT_MEASURED = "not measured"
FINDINGS = {"higher error", "higher error (exploratory)", "higher error (simulation)", "no difference shown"}
HOLM = "benchmark.md#planned-comparisons"


def page_line(name):
    """The label line that the file gives for the page of ``name``."""
    row = LABELS[name]
    finding = f"{row['finding'].capitalize()}: " if "finding" in row else ""
    origin = " The class is original to pyrover." if row["original"] else ""
    return f"**Label: {row['label']}.** {finding}{row['sentence']}{origin} [The three labels](../labels.md)."


def section(key):
    """The text under the heading that ``page#anchor`` names, with its subsections."""
    page, anchor = key.split("#")
    lines = (DOCS / page).read_text().split("\n")
    for start, line in enumerate(lines):
        heading = re.match(r"(#+) (.+)", line)
        if heading and re.sub(r"[^\w\- ]", "", heading[2].lower()).replace(" ", "-") == anchor:
            level = len(heading[1])
            end = next((i for i in range(start + 1, len(lines)) if re.match(rf"#{{1,{level}}} ", lines[i])), len(lines))
            return lines[start + 1:end]
    raise AssertionError(f"no heading for {key}")


def table_rows(key, name):
    """The table rows of the section that have a cell for ``name``."""
    cell = re.compile(rf"`{re.escape(name)}\b|^{re.escape(name)}\b|\(`{re.escape(name)}`\)")
    return [cells for line in section(key) if line.startswith("|")
            for cells in [[c.strip() for c in line.strip("|").split("|")]] if any(cell.search(c) for c in cells)]


def holm_rows(name):
    """The planned comparisons of which ``name`` is the class, not the comparator."""
    return [cells for cells in table_rows(HOLM, name) if cells[0] == f"`{name}`"]


def test_each_class_of_the_catalogue_has_a_label():
    assert set(LABELS) == set(catalogue())
    assert {row["label"] for row in LABELS.values()} == NAMES


@pytest.mark.parametrize("name", sorted(LABELS))
def test_the_page_of_a_class_has_the_label_of_the_file(name):
    lines = [line for line in (DOCS / f"algorithms/{name}.md").read_text().split("\n") if line.startswith("**Label:")]
    assert lines == [page_line(name)]


@pytest.mark.parametrize("name", sorted(LABELS))
def test_only_an_alternative_class_has_a_finding_and_it_is_that_of_the_planned_comparisons(name):
    row = LABELS[name]
    assert ("finding" in row) == (row["label"] == "alternative")
    if "finding" in row:
        assert row["finding"] in FINDINGS
        for cells in holm_rows(name):
            kind = " (simulation)" if "simulated" in cells[2] else ""
            assert row["finding"] == cells[-1] + (kind if cells[-1] == "higher error" else "")


DIRECTION = {"lower error": "(lower error|fewer errors)", "higher error": "(higher error|more errors)"}


@pytest.mark.parametrize("name", sorted(name for name in LABELS if holm_rows(name)))
def test_the_sentence_of_a_planned_comparison_has_its_direction(name):
    (decision,) = {cells[-1] for cells in holm_rows(name)}
    line = page_line(name)
    if decision == "no difference shown":
        assert re.search(r"(?i)no (difference|gain)|shows none", line)
        return
    said = {d for d, words in DIRECTION.items() if re.search(rf"`{name}` had (?:[\d.]+ points )?{words}", line)}
    assert said == {decision}


@pytest.mark.parametrize("name", sorted(LABELS))
def test_a_class_that_is_original_to_pyrover_says_so(name):
    assert LABELS[name]["original"] == (catalogue()[name].source == "original")
    if LABELS[name]["original"]:
        text = (DOCS / f"algorithms/{name}.md").read_text().replace(page_line(name), "")
        assert "original to pyrover" in text.lower()


@pytest.mark.parametrize("name", sorted(LABELS))
def test_the_evidence_of_a_label_exists(name):
    key, sentence = LABELS[name]["evidence"], LABELS[name]["sentence"]
    if key == NOT_MEASURED:
        assert NOT_MEASURED in page_line(name).lower()
        return
    where, _, row = key.partition("|")
    assert section(where)
    assert f"](../{where})" in sentence
    if row:
        assert table_rows(where, row), key
    if where == HOLM:
        found = [cells for cells in table_rows(where, row)]
        if any("simulated" in cells[2] for cells in found if cells[0] == f"`{row}`"):
            assert "in a simulation" in sentence.lower()


def test_no_recommended_class_has_a_higher_error_in_a_planned_comparison():
    higher = {name for name in LABELS for cells in holm_rows(name) if cells[-1] == "higher error"}
    assert {"CharVote", "LMNetworkROVER", "DawidSkeneROVER"} <= higher
    assert not {name for name in higher if LABELS[name]["label"] == "recommended"}


def test_each_row_of_the_start_table_names_a_recommended_class():
    rows = [line.strip("|").split("|") for line in (DOCS / "choose.md").read_text().split("\n") if line.startswith("| ")]
    checked = 0
    for cells in rows[2:]:
        names = [name for name in re.findall(r"`(\w+)`", cells[1]) if name in LABELS]
        label = cells[-1].strip()
        assert label == (LABELS[names[-1]]["label"] if names else "—"), cells[0]
        if names:
            assert label == "recommended", cells[0]
            checked += 1
    assert checked == len(rows) - 3
    start = {name for cells in rows[2:] for name in re.findall(r"`(\w+)`", cells[1]) if name in LABELS}
    assert start == {name for name, row in LABELS.items() if row["label"] == "recommended"}


def test_the_table_of_the_label_page_is_that_of_the_file():
    text = (DOCS / "labels.md").read_text()
    rows = re.findall(r"^\| \[`(\w+)`\]\(algorithms/\1\.md\) \| (.+?) \| (.+?) \| (.+?) \|$", text, re.M)
    assert {name: (label, finding) for name, label, finding, _ in rows} == {
        name: (row["label"], row.get("finding", "-")) for name, row in LABELS.items()}
    for name, _, _, evidence in rows:
        key = LABELS[name]["evidence"]
        assert evidence == key if key == NOT_MEASURED else evidence.endswith(f"]({key.split('|')[0]})")
    counts = [sum(row["label"] == label for row in LABELS.values()) for label in ("recommended", "special case", "alternative")]
    assert "There are {} recommended classes, {} special cases and {} alternative classes.".format(*counts) in text


WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def data(name):
    return json.loads((DOCS / f"data/{name}.json").read_text())


def side(low, high):
    return "below" if high < 0 else "above" if low > 0 else "none"


def public(name, against="against_rover"):
    """The side of the interval of a class on each public speech set."""
    rows = [s["classes"][name] for s in data("public")["sets"].values()]
    if against == "best single":
        return [side(r["delta_low"], r["delta_high"]) for r in rows]
    return [side(r[against]["delta_low"], r[against]["delta_high"]) for r in rows]


def crowd(group, name):
    """The difference to ROVER of a class on each crowd split that has it."""
    rows = [split[group].get(name, {}).get("delta_pooled_vs_ROVER") for split in data("crowd")["splits"].values()]
    return [r for r in rows if r]


def crowd_count(group, name, where):
    sides = [side(r["low"], r["high"]) for r in crowd(group, name)]
    return WORDS[sides.count(where)], WORDS[len(sides)]


def llm(method):
    rows = [run[method] for setting in data("llm").values() for runs in setting.values() for run in runs]
    return [side(r["low"], r["high"]) for r in rows]


def llm_setting(setting, method):
    return [side(r[method]["low"], r[method]["high"]) for runs in data("llm")[setting].values() for r in runs]


def embedding(name):
    above, total = crowd_count("embedding_classes", name, "above")
    assert crowd_count("embedding_classes", name, "below")[0] == "zero"
    return [f"on {above} of {total} splits"]


def whole_crowd(group, name):
    below, total = crowd_count(group, name, "below")
    assert below == total
    return [f"all {total} splits"]


def rover():
    sides = public("ROVER", "best single")
    assert sides == ["below"] * len(sides)
    return [f"all {WORDS[len(sides)]} public speech sets", f"on {WORDS[len(sides) - 1]} of them"]


def better_than_rover(name):
    sides = public(name)
    text = f"on {WORDS[sides.count('above')]} of {WORDS[len(sides)]} public speech sets"
    return [text, f"fewer on {WORDS[sides.count('below')] if 'below' in sides else 'none'}"]


def time_rover():
    rows = [r for r in data("frames")["evaluation"] if r["sources"] == 3]
    fewer = {r["noise"] for r in rows if sum(r["errors"]["TimeROVER"]) < sum(r["errors"]["ROVER"])}
    always = max(n for n in {r["noise"] for r in rows} if all(
        sum(r["errors"]["TimeROVER"]) < sum(r["errors"]["ROVER"]) for r in rows if r["noise"] <= n))
    never = min(n for n in {r["noise"] for r in rows} - fewer)

    def sides(noises):
        found = [frames.intervals(r, ["TimeROVER"])["TimeROVER"] for r in rows if r["noise"] in noises]
        return [side(d["low"], d["high"]) for d in found]

    little, much = sides({r["noise"] for r in rows if r["noise"] <= always}), sides({never})
    assert set(much) == {"above"}
    return [f"with three sources, `TimeROVER` had fewer errors than `ROVER` with noise up to {always * 1000:.0f} ms "
            f"(interval below 0 in {little.count('below')} of {len(little)} rows), and more with {never * 1000:.0f} ms"]


def frame_rover():
    sides = [side(r["against"]["0.02"]["low"], r["against"]["0.02"]["high"])
             for r in data("frames")["evaluation"] if r["sources"] == 3]
    return [f"in {sides.count('below')} of {len(sides)} rows and more in {sides.count('above')}"]


def weighted_sum():
    informed = llm_setting("informative", "sum normalized") + llm_setting("long-correct", "sum normalized")
    flat = llm_setting("flat", "sum normalized")
    worse = [llm_setting(s, "sum unnormalized") for s in ("flat", "long-correct")]
    other = llm_setting("informative", "sum unnormalized")
    assert all(set(w) == {"below"} for w in worse) and "below" not in other
    return [f"in {informed.count('above')} of {len(informed)} runs", f"in {flat.count('above')} of {len(flat)} runs",
            f"below 0 in {sum(map(len, worse))} of {sum(map(len, worse)) + len(other)} runs"]


def weighted_average():
    normalized, other = llm("mean normalized"), llm("mean unnormalized")
    return [f"in {normalized.count('below')} of {len(normalized)} runs",
            f"in {other.count('below')} of {len(other)} with",
            f"above 0 in {normalized.count('above') + other.count('above')} runs"]


def confidence_select():
    tables = [t["classes"]["ConfidenceSelect"] for k, t in data("simulations")["tables"].items()
              if k.startswith("confidence/")]
    against = [t["against_base"]["delta"] for t in tables]
    worst = max(t["against_single"]["delta"] for t in tables)
    return [f"{min(against):.1f} to {max(against):.1f} points", f"all {WORDS[len(against)]} scenarios",
            f"{worst:.1f} points more than the best source"]


def crowd_loss(name):
    """The range of the errors that a class has more than ROVER on the crowd splits."""
    deltas = [r["delta"] for r in crowd("classes", name)]
    assert min(deltas) > 0
    return f"had {min(deltas):.2f} to {max(deltas):.2f} points more errors than `ROVER", WORDS[len(deltas)]


def two_level():
    loss, splits = crowd_loss("TwoLevelROVER")
    runs = [run["methods"]["TwoLevelROVER"] for setting in data("ocr").values() for run in setting]
    holds = [side(r["low"], r["high"]) for r in runs].count("none")
    assert [side(r["low"], r["high"]) for r in runs].count("above") == 1 == len(runs) - holds
    return [loss, f"the {splits} crowd splits", f"{holds} of {len(runs)} intervals hold 0, and one shows more errors"]


def mbr_select():
    loss, splits = crowd_loss("MajoritySelect")
    below, total = crowd_count("classes", "MBRSelect", "below")
    assert total == splits and crowd_count("classes", "MBRSelect", "above")[0] == "zero"
    return [loss, f"on {below} of {total} splits and more on none"]


def consensus_mt():
    ends = [run["ConsensusMT"]["TER"][1:] for setting in data("consensus-mt").values() for run in setting]
    return [f"below 0 in {[side(*e) for e in ends].count('below')} of {len(ends)} runs"]


def char_rover():
    gains = [-t["classes"]["CharROVER"]["against_single"]["delta"]
             for t in data("simulations")["tables"].values() if "CharROVER" in t["classes"]]
    loss, splits = crowd_loss("CharROVER")
    return [f"had {min(gains):.1f} to {max(gains):.1f} points fewer character errors", f"in {WORDS[len(gains)]} settings",
            loss.replace("more errors", "more word errors"), f"all {splits} splits"]


def dover():
    classes = data("speakers")["classes"]
    reduced = [v for k, v in classes.items() if k.endswith(" one label")]
    assert all(r["against_base"]["low"] > 0 for r in reduced)
    return [f"each of {WORDS[len(reduced)]} outputs", f"{classes['DOVER']['against_single']['delta']:.2f} points"]


def all_seeds(rows):
    return [f"all {WORDS[len(rows)]} seeds"]


def system_weights():
    scenarios = data("system-weights")["scenarios"]
    lower = [c for c, cell in scenarios["one good"].items() if cell["against"]["unit weights"]["high"] < 0]
    return [f"correlations {' and '.join(lower)}", "with two noisy sources"]


def nbest():
    d = data("nbest")["classes"]["NBestROVER"]["against_base"]
    return [f"{d['delta']:.3f} points more errors", f"[{d['low']:+.3f}, {d['high']:+.3f}]"]


def majority():
    sides = public("MajoritySelect", "best single")
    return [f"On {WORDS[len(sides)]} public speech sets", f"on {WORDS[sides.count('below')]} (exploratory"]


def star():
    ends = [v["star"]["difference"] for v in data("alignment-public").values()]
    sides = [side(low, high) for _, low, high in ends]
    return [f"above 0 against `ROVER` on {WORDS[sides.count('above')]} of {WORDS[len(sides)]} public speech sets",
            f"below 0 on {WORDS[sides.count('below')]}"]


def poa():
    sides = [side(*v["poa"]["difference"][1:]) for v in data("alignment-public").values()]
    return [f"on {WORDS[sides.count('above')]} public speech sets"]


# For each sentence with a number: the parts of it, made from the files in docs/data.
NUMBERS = {
    "ROVER": rover,
    "MinRiskROVER": lambda: better_than_rover("MinRiskROVER"),
    "LVROVER": lambda: better_than_rover("LVROVER"),
    "WeightedROVER": lambda: [f"the {WORDS[len(public('WeightedROVER'))]} public speech sets"],
    "HybridSelect": lambda: [f"the {WORDS[len(public('HybridSelect'))]} public speech sets"],
    "SplitMergeROVER": lambda: [f"on {WORDS[len(data('public')['sets'])]} public speech sets"],
    "StarROVER": star,
    "POAROVER": poa,
    "TimeROVER": time_rover,
    "FrameROVER": frame_rover,
    "SystemWeightedConfidenceROVER": system_weights,
    "CrowdKitROVER": lambda: whole_crowd("classes", "CrowdKitROVER"),
    "AgreementROVER": lambda: whole_crowd("worker_classes", "AgreementROVER(by=source)"),
    "OneCoinROVER": lambda: whole_crowd("worker_classes", "OneCoinROVER(by=source)"),
    "BayesROVER": lambda: [f"on {crowd_count('worker_classes', 'BayesROVER(by=source)', 'below')[0]} splits"],
    "SequenceMajorityVoting": lambda: embedding("SequenceMajorityVoting"),
    "SequenceMaximumSimilarity": lambda: embedding("SequenceMaximumSimilarity"),
    "RASA": lambda: embedding("RASA(by=source)"),
    "LMNetworkROVER": lambda: [f"{float(holm_rows('LMNetworkROVER')[0][3].split()[0]):.1f} points"],
    "MaxConfidenceROVER": lambda: [f"all {sum(len(c) for c in data('shared')['scenarios'].values())} cases"],
    "NBestROVER": nbest,
    "TotPrecisionROVER": lambda: all_seeds(data("labels")["weights"]),
    "ISRIVote": lambda: isri_vote(),
    "CharROVER": char_rover,
    "TwoLevelROVER": two_level,
    "MBRSelect": mbr_select,
    "ConsensusMT": consensus_mt,
    "MajoritySelect": majority,
    "WeightedSumSelect": weighted_sum,
    "WeightedAverageSelect": weighted_average,
    "ConfidenceSelect": confidence_select,
    "DOVER": dover,
}


def isri_vote():
    deltas = [data("simulations")["tables"][f"{kind}/independent"]["classes"]["ISRIVote"]["against_base"]
              for kind in ("words", "lines")]
    assert all_seeds(data("chars")["independent"])[0] in (DOCS / "algorithms/ISRIVote.md").read_text()
    return [f"{d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]" for d in deltas]


def numbers_of(sentence):
    prose = re.sub(r"`[^`]*`|\]\([^)]*\)|Common Voice 17|95 %|(?:above|below|excludes) 0(?![.\d])", "", sentence)
    return re.findall(r"\d+(?:\.\d+)?|\b(?:two|three|four|five|six)\b", prose)


def test_each_sentence_with_a_number_is_held_against_a_file():
    assert {name for name, row in LABELS.items() if numbers_of(row["sentence"])} <= set(NUMBERS)


@pytest.mark.parametrize("name", sorted(NUMBERS))
def test_the_numbers_of_a_sentence_are_those_of_the_files(name):
    sentence = LABELS[name]["sentence"]
    parts = NUMBERS[name]()
    for part in parts:
        assert part in sentence
    assert set(numbers_of(sentence)) <= {n for part in parts for n in numbers_of(part)}


def rule(sets, kind="exploratory"):
    """The finding from the sides of the intervals of each data set. "above" means more errors."""
    worse = sum("above" in s for s in sets)
    better = sum("below" in s for s in sets)
    return f"higher error ({kind})" if worse >= 2 and worse > better else "no difference shown"


def tags(name):
    d = data("tags")["classes"][name]["against_base"]
    return [{side(d["low"], d["high"])}]


def splits(group, name):
    return [{side(r["low"], r["high"])} for r in crowd(group, name)]


def answers():
    """The settings of the simulation of sampled answers; a higher accuracy is "below", as it means fewer errors."""
    flip = {"above": "below", "below": "above", "none": "none"}
    return [{flip[x] for method in ("mean normalized", "mean unnormalized") for x in llm_setting(setting, method)}
            for setting in data("llm")]


# For each alternative class with no planned comparison: the finding by the rule of docs/labels.md.
UNPLANNED = {
    **{name: lambda name=name: rule([{s} for s in public(name)])
       for name in ("WeightedROVER", "MinRiskROVER", "LVROVER", "HybridSelect")},
    **{name: lambda name=name: rule(tags(name))
       for name in ("TotPrecisionROVER", "TagPrecisionROVER", "TagPairROVER")},
    **{name: lambda name=name: rule(splits("embedding_classes", name))
       for name in ("SequenceMajorityVoting", "SequenceMaximumSimilarity")},
    "RASA": lambda: rule(splits("embedding_classes", "RASA(by=source)")),
    "HRRASA": lambda: rule([]),  # not measured
    "StarROVER": lambda: rule([{side(*v["star"]["difference"][1:])} for v in data("alignment-public").values()]),
    "SplitMergeROVER": lambda: rule(split_merge()),
    "ISRIVote": lambda: rule(isri_settings(), "simulation"),
    "WeightedAverageSelect": lambda: rule(answers(), "simulation"),
    "CATD": lambda: rule([]),  # not measured: no file has a run of the class
}


def split_merge():
    """No file has an interval of SplitMergeROVER against CrowdKitROVER, its class: only against ROVER and the best source."""
    for s in data("public")["sets"].values():
        assert {k for k in s["classes"]["SplitMergeROVER"] if k.startswith("against")} == {"against_rover"}
    assert not [t for t in data("simulations")["tables"].values() if "SplitMergeROVER" in t["classes"]]
    return []


def isri_settings():
    """The sides of ISRIVote against ROVER on characters, which gives the output of CharROVER on strings: one for each setting."""
    tables = [t for t in data("simulations")["tables"].values() if "ISRIVote" in t["classes"]]
    assert all(t["base"] == "ROVER" for t in tables)
    sets = [{side(t["classes"]["ISRIVote"]["against_base"]["low"], t["classes"]["ISRIVote"]["against_base"]["high"])}
            for t in tables]
    ocr = [{side(row["methods"]["ISRIVote"]["low"], row["methods"]["ISRIVote"]["high"]) for row in rows}
           for setting, rows in data("ocr").items() if setting in ("independent", "shared")]
    assert len(sets) == 4 and len(ocr) == 2
    return sets + ocr


def test_rover_on_characters_gives_the_output_of_char_rover():
    lines = ["the 1ong road", "tha long road", "the long r0ad"]
    assert ROVER(tokenizer=list, detokenizer="".join)(lines) == CharROVER()(lines) == "the long road"


def test_each_alternative_class_has_a_planned_comparison_or_a_rule():
    alternative = {name for name, row in LABELS.items() if row["label"] == "alternative"}
    assert set(UNPLANNED) == {name for name in alternative if not holm_rows(name)}


@pytest.mark.parametrize("name", sorted(UNPLANNED))
def test_the_finding_without_a_planned_comparison_follows_the_rule(name):
    assert LABELS[name]["finding"] == UNPLANNED[name]()


# The classes whose label line states an exploratory result.
EXPLORATORY = set("""
AgreementROVER
AvgConfidenceROVER
BayesROVER
CharROVER
ConfidenceSelect
CrowdKitROVER
DOVER
DOVERLap
HybridSelect
LVROVER
LabelROVER
MBRDecoding
MBRSelect
MajoritySelect
MinRiskROVER
OneCoinROVER
POAROVER
RASA
ROVER
SequenceMajorityVoting
SequenceMaximumSimilarity
SplitMergeROVER
StarROVER
TagPairROVER
TagPrecisionROVER
TotPrecisionROVER
TwoLevelROVER
WeightedROVER
WeightedSumSelect
""".split())


def test_an_exploratory_result_says_that_it_is_exploratory():
    assert {name for name in LABELS if "exploratory" in page_line(name).lower()} == EXPLORATORY


def test_the_time_class_states_the_need_that_leads_to_it():
    # word times alone do not lead to TimeROVER: its row of Choose a class and its label name the need
    (row,) = [line for line in (DOCS / "choose.md").read_text().splitlines() if line.startswith("|") and "[`TimeROVER`]" in line]
    for text in (row, LABELS["TimeROVER"]["sentence"]):
        assert "in order" in text and "whole parts" in text, text


@pytest.mark.parametrize("name", sorted(catalogue()))
def test_the_page_of_a_class_goes_from_plain_words_to_detail(name):
    lines = (DOCS / f"algorithms/{name}.md").read_text().split("\n")
    levels = ["**In short.**", "## Example", "## When to use it", "**Label:", "## Details"]
    found = [[i for i, line in enumerate(lines) if line.startswith(level)] for level in levels]
    assert [len(at) for at in found] == [1] * len(levels), dict(zip(levels, found))
    assert found == sorted(found)
    assert lines[found[0][0] - 1] in ("", "-->")
