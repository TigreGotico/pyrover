"""The table of `pyrover.algorithms` against the classes, the command line and the docs."""
from __future__ import annotations

import inspect
import re
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import pytest
from helpers import public_objects

import pyrover
from pyrover import (
    ROVER, Abstain, ArpaLM, HybridSelect, Hypothesis, Interval, Labelling, MemberGaps, NBestList,
    ProgressiveAligner, Token, ZeroOne,
)
from pyrover.io import write_ctm
from pyrover.algorithms import FAMILIES, NEEDS, catalogue
from pyrover.selection import Select
from pyrover.voting import FrequencyVoter

DOCS = Path(__file__).resolve().parent.parent / "docs"

EXPECTED = {
    "ROVER": "fiscus1997",
    "SCTKROVER": "sctk_rover",
    "WeightedROVER": "matusov2006",
    "MinRiskROVER": "original",
    "CrowdKitROVER": "pavlichenko2021",
    "SplitMergeROVER": "original",
    "LVROVER": "stuner2017",
    "StarROVER": "shamir_lec05",
    "IterativeROVER": "barton1987",
    "POAROVER": "lee2002",
    "TimeROVER": "sctk_time_distance",
    "AvgConfidenceROVER": "fiscus1997",
    "MaxConfidenceROVER": "fiscus1997",
    "SystemWeightedConfidenceROVER": "hoffmeister2006",
    "PriorityROVER": "kheang2015",
    "FrameROVER": "hoffmeister2006",
    "AcousticROVER": "original",
    "ConfusionNetworkCombination": "hoffmeister2006",
    "MaxPosteriorCombination": "original",
    "NBestROVER": "stolcke2000",
    "MBRDecoding": "xu2011",
    "LMROVER": "schwenk2000",
    "LMNetworkROVER": "schwenk2000",
    "LMSearchROVER": "original",
    "OracleROVER": "sctk_rover",
    "BayesROVER": "original",
    "ClassAwareROVER": "original",
    "NaiveBayesROVER": "boschetti2009",
    "IROVER": "hillard2007",
    "AgreementROVER": "original",
    "OneCoinROVER": "zhang2016",
    "DawidSkeneROVER": "dawid1979",
    "CATD": "li2014",
    "LabelROVER": "vanhalteren2001",
    "TotPrecisionROVER": "vanhalteren2001",
    "TagPrecisionROVER": "vanhalteren2001",
    "PrecisionRecallROVER": "vanhalteren2001",
    "TagPairROVER": "vanhalteren2001",
    "WPDVROVER": "vanhalteren2001",
    "WPDVWordROVER": "vanhalteren2001",
    "WPDVContextROVER": "vanhalteren2001",
    "MemoryBasedROVER": "vanhalteren2001",
    "CharROVER": "wemhoener2013",
    "ISRIVote": "rice1996",
    "CharVote": "preiss2022",
    "WeightedCharVote": "preiss2022",
    "TwoLevelROVER": "correia2022",
    "ConsensusMT": "rosti2007",
    "MultiSkeletonMT": "matusov2006",
    "MajoritySelect": "wang2022",
    "WeightedSumSelect": "wang2022",
    "WeightedAverageSelect": "wang2022",
    "MBRSelect": "xu2011",
    "ConfidenceSelect": "preiss2022",
    "WeightedWordVote": "preiss2022",
    "BAYCOM": "lecouteux2008",
    "SequenceMajorityVoting": "li2019",
    "SequenceMaximumSimilarity": "li2019",
    "RASA": "li2019",
    "HRRASA": "li2020",
    "HybridSelect": "original",
    "OracleSelect": "matusov2006",
    "IntervalVote": "stolcke2019",
    "DOVER": "stolcke2019",
    "MultiAnchorDOVER": "stolcke2019",
    "GlobalMappingDOVER": "raj2021",
    "DOVERLap": "raj2021",
}
BASES = {"Select", "StackedROVER"}  # public, and no algorithm of their own
ENGINES = (pyrover.ROVER, Select, pyrover.IntervalVote, pyrover.DOVER, pyrover.MultiAnchorDOVER, pyrover.DOVERLap)


def test_sources_and_order():
    assert [(name, a.source) for name, a in catalogue().items()] == list(EXPECTED.items())


def test_the_table_holds_every_public_engine():
    engines = {name for name, cls in public_objects().items() if isinstance(cls, type) and issubclass(cls, ENGINES)}
    assert set(catalogue()) == engines - BASES
    for name, algorithm in catalogue().items():
        assert algorithm.cls is getattr(pyrover, name)


def test_families_and_needs_are_known_and_in_use():
    rows = catalogue().values()
    assert [family for family, _ in groupby(rows, key=lambda a: a.family)] == list(FAMILIES)
    assert frozenset().union(*(a.needs for a in rows)) == set(NEEDS)


# --- the declared needs against a run of each class ----------------------------------------------

ARGUMENTS = {
    "weights": {"weights": [1.0, 1.0]},
    "system_weights": {"system_weights": [1.0, 2.0], "alpha": 0.5, "null_conf": 0.5},
    "classes": {"classes": {"cat": lambda token: token == "cat"}},
    "lm": {"lm": ArpaLM({("the",): -1.0, ("cat",): -1.0, ("sat",): -1.0}, {}, 1)},
    "embed": {"embed": lambda hypothesis: [float(len(hypothesis.tokens)), 1.0]},
    "scorer": {"scorer": lambda candidates, slot, network: [0.0] * len(candidates)},
}
TRAIN = [["the cat sat", "the cat sad"], ["a b c", "a x c"]]
REFERENCES = ["the cat sat", "a b c"]


def inputs(given):
    """Two sources with what `given` names and nothing more."""
    if "intervals" in given:
        return [Labelling((Interval(0.0, 1.0, "a"),)), Labelling((Interval(0.0, 2.0, "a"),))]

    def tokens(text):
        return Hypothesis(tuple(
            Token(word, *((i / 2, i / 2 + 0.5) if "times" in given else (None, None)), 0.9 if "confidences" in given else None)
            for i, word in enumerate(text.split())
        ))

    sources = [tokens("the cat sat"), tokens("the cat sad")]
    return [NBestList([h], [[0.0]]) for h in sources] if "nbest" in given else sources


def required(given):
    return {name: value for need in ARGUMENTS if need in given for name, value in ARGUMENTS[need].items()}


def attempt(cls, given, **options):
    engine = cls(**required(given))
    if "fit" in given:
        engine.fit(TRAIN, REFERENCES, **({"words": REFERENCES} if "words" in given else {}))
    if "fit-unlabelled" in given:
        engine.fit(TRAIN)
    if "reference" in given:
        options["reference"] = "the cat sat"
    if "words" in given:
        options["words"] = "the cat sat"
    return engine.combine(inputs(given), **options)


def works(action):
    try:
        action()
    except Exception:
        return False
    return True


def wrong_facts(algorithm, path):
    """What the row says and a run of the class contradicts."""
    cls, needs = algorithm.cls, algorithm.needs
    timed = needs | {"confidences", "times"}
    wrong = [] if works(lambda: attempt(cls, needs)) else ["does not run with its needs"]
    wrong += [f"runs without {need}" for need in sorted(needs) if works(lambda: attempt(cls, needs - {need}))]
    if works(lambda: attempt(cls, needs, weights=[1.0, 2.0])) != algorithm.takes_weights:
        wrong.append("takes_weights")
    if works(lambda: write_ctm(path, {("item", "1"): attempt(cls, timed).tokens})) != algorithm.writes_ctm:
        wrong.append("writes_ctm")
    return wrong


@pytest.mark.parametrize("name", catalogue())
def test_each_class_needs_what_its_row_says(name, tmp_path):
    assert wrong_facts(catalogue()[name], tmp_path / "out.ctm") == []


@pytest.mark.parametrize("name, change, found", [
    ("ROVER", {"needs": {"weights"}}, "runs without weights"),
    ("ROVER", {"needs": {"confidences"}}, "runs without confidences"),
    ("ROVER", {"needs": {"nbest"}}, "does not run with its needs"),
    ("TimeROVER", {"needs": {"times", "confidences"}}, "runs without confidences"),
    ("MaxConfidenceROVER", {"needs": set()}, "does not run with its needs"),
    ("FrameROVER", {"needs": {"confidences"}}, "does not run with its needs"),
    ("LabelROVER", {"needs": {"fit"}}, "runs without fit"),
    ("AgreementROVER", {"needs": {"fit"}}, "does not run with its needs"),
    ("BayesROVER", {"needs": {"fit-unlabelled"}}, "does not run with its needs"),
    ("RASA", {"needs": {"embed"}}, "does not run with its needs"),
    ("SystemWeightedConfidenceROVER", {"needs": {"confidences"}}, "does not run with its needs"),
    ("WPDVWordROVER", {"needs": {"fit"}}, "does not run with its needs"),
    ("OracleSelect", {"needs": set()}, "does not run with its needs"),
    ("LabelROVER", {"takes_weights": True}, "takes_weights"),
    ("ROVER", {"takes_weights": False}, "takes_weights"),
    ("CharROVER", {"writes_ctm": True}, "writes_ctm"),
    ("ROVER", {"writes_ctm": False}, "writes_ctm"),
])
def test_a_wrong_row_is_found(name, change, found, tmp_path):
    assert found in wrong_facts(replace(catalogue()[name], **change), tmp_path / "out.ctm")


# --- the arguments that a class does not take ---------------------------------------------------

VALUES = {
    "voter": FrequencyVoter(), "aligner": ProgressiveAligner(), "order": "given", "cost": ZeroOne(),
    "policies": [Abstain()], "weights": [1.0, 1.0], "gaps": MemberGaps(), "segment_bounds": True,
    "tokenizer": list, "detokenizer": "".join, "normalizer": str.lower,
}
NO_VOTE_ON_SLOTS = "voter aligner order cost policies gaps segment_bounds"
LABELS = "voter aligner order cost weights gaps"
INTERVALS = NO_VOTE_ON_SLOTS + " tokenizer detokenizer normalizer"
NOT_TAKEN = {
    **dict.fromkeys(("SCTKROVER", "WeightedROVER", "MinRiskROVER", "AvgConfidenceROVER", "MaxConfidenceROVER",
                     "SystemWeightedConfidenceROVER", "PriorityROVER", "AcousticROVER", "NBestROVER", "IROVER"), "voter"),
    **dict.fromkeys(("BayesROVER", "ClassAwareROVER", "AgreementROVER", "OneCoinROVER", "DawidSkeneROVER", "CATD"), "voter weights"),
    **dict.fromkeys(("CrowdKitROVER", "SplitMergeROVER", "IterativeROVER"), "aligner"),
    **dict.fromkeys(("LVROVER", "MBRDecoding"), "voter aligner order cost gaps"),
    **dict.fromkeys(("LabelROVER", "TotPrecisionROVER", "TagPrecisionROVER", "PrecisionRecallROVER", "TagPairROVER",
                     "WPDVROVER", "WPDVWordROVER", "WPDVContextROVER", "MemoryBasedROVER"), LABELS),
    **dict.fromkeys(("ConsensusMT", "MultiSkeletonMT"), "aligner order cost tokenizer"),
    **dict.fromkeys(("ConfusionNetworkCombination", "MaxPosteriorCombination"),
                    "voter aligner cost gaps segment_bounds normalizer"),
    **dict.fromkeys(("FrameROVER", "WeightedSumSelect", "WeightedAverageSelect", "MBRSelect", "ConfidenceSelect",
                     "SequenceMajorityVoting", "SequenceMaximumSimilarity", "OracleSelect"), NO_VOTE_ON_SLOTS),
    **dict.fromkeys(("MajoritySelect", "WeightedWordVote", "BAYCOM", "RASA", "HRRASA"), NO_VOTE_ON_SLOTS + " weights"),
    **dict.fromkeys(("CharVote", "WeightedCharVote"), NO_VOTE_ON_SLOTS + " weights tokenizer detokenizer"),
    **dict.fromkeys(("IntervalVote", "MultiAnchorDOVER", "DOVERLap"), INTERVALS),
    **dict.fromkeys(("DOVER", "GlobalMappingDOVER"), INTERVALS.replace(" order", "")),
    "HybridSelect": INTERVALS + " weights",
    "StarROVER": "aligner order",
    "POAROVER": "aligner order gaps",
    "TimeROVER": "cost",
    "NaiveBayesROVER": "voter weights gaps",
    "OracleROVER": "voter policies",
    "CharROVER": "tokenizer detokenizer",
    "ISRIVote": "voter tokenizer detokenizer gaps",
}
ORDER_AND_COST = {"TimeROVER", "NaiveBayesROVER"}  # these give `ROVER` an order or a cost, and it takes no aligner with them


def test_the_values_are_all_the_arguments_of_rover():
    assert VALUES.keys() == inspect.signature(ROVER).parameters.keys()


@pytest.mark.parametrize("name", catalogue())
def test_an_argument_that_a_class_does_not_take_raises_type_error(name):
    algorithm = catalogue()[name]
    refused = set()
    for argument, value in VALUES.items():
        if argument == "aligner" and name in ORDER_AND_COST:
            with pytest.raises(ValueError, match="give order and cost to the aligner, or give no aligner"):
                algorithm.cls(aligner=value)
            continue
        try:
            algorithm.cls(**{**required(algorithm.needs), argument: value})
        except TypeError as error:
            assert re.search(rf"\b{argument}\b", str(error))
            refused.add(argument)
    assert refused == set(NOT_TAKEN.get(name, "").split())


NO_WORD_VOTE = {
    "FrameROVER", "ConfusionNetworkCombination", "MaxPosteriorCombination", "OracleROVER", "WPDVWordROVER",
    "CharVote", "WeightedCharVote",
    *(name for name, a in catalogue().items() if a.family in ("selection", "intervals")),
}


@pytest.mark.parametrize("name", catalogue())
def test_hybrid_select_takes_a_rover_that_combines_or_refuses_it_at_construction(name):
    algorithm = catalogue()[name]
    rover = algorithm.cls(**required(algorithm.needs))
    if name in NO_WORD_VOTE:
        with pytest.raises(TypeError):
            HybridSelect(rover)
        return
    if "fit" in algorithm.needs:
        rover.fit(TRAIN, REFERENCES)
    if "fit-unlabelled" in algorithm.needs:
        rover.fit(TRAIN)
    assert HybridSelect(rover, min_agreement=0).combine(inputs(algorithm.needs)).result is not None


# --- the docs index ------------------------------------------------------------------------------


def test_the_index_has_the_groups_of_the_table():
    text = (DOCS / "pages.md").read_text().split("## Classes by family\n")[1].split("\n## ")[0]
    shown = {}
    for part in text.split("\n### ")[1:]:
        rows = re.findall(r"^\| \[(\w+)\]\(algorithms/(\w+)\.md\) \| (.+) \| (.*) \|$", part, re.M)
        assert len(rows) == part.count("\n| [")
        shown[part.split("\n")[0]] = [(name, page, summary.replace("`", ""), needs) for name, page, summary, needs in rows]
    expected = {title: [] for title in FAMILIES.values()}
    for name, a in catalogue().items():
        needs = ", ".join(f"`{need}`" for need in NEEDS if need in a.needs) or "—"
        expected[FAMILIES[a.family]].append((name, name, a.summary, needs))
    assert list(shown.items()) == list(expected.items())


def test_the_docs_explain_each_need():
    for page in ("pages.md", "cli.md"):
        rows = re.findall(r"^\| `([\w-]+)` \| (.+?) \|", (DOCS / page).read_text().split("| Need |")[1].split("\n\n")[0], re.M)
        assert rows == list(NEEDS.items()), page


# --- the sources ---------------------------------------------------------------------------------

USES = ("Rule of `", "Background of `", "Tool `", "Format of `", "Metric `")
ISSUES = {"li2020": 1, "kheang2015": 3}


def source_rows():
    """Key -> the cell "Used for" of each row of docs/sources.md."""
    return dict(re.findall(r"^\| `(\w+)` \| ([^|]+) \|", (DOCS / "sources.md").read_text(), re.M))


def test_each_source_is_the_source_of_a_class_or_says_what_it_is_for():
    rows = source_rows()
    classes = {}
    for name, a in catalogue().items():
        classes.setdefault(a.source, []).append(name)
    assert classes.keys() <= rows.keys()
    for key, cell in rows.items():
        named = re.findall(r"`(\w+)`", cell)
        if key in classes:
            assert named == classes[key] and cell == ", ".join(f"`{name}`" for name in named), key
        elif key in ISSUES:
            assert cell == f"No class: issue [#{ISSUES[key]}](https://github.com/TigreGotico/pyrover/issues/{ISSUES[key]})", key
        else:
            assert cell.startswith(USES) or cell == "Data", (key, cell)
            assert set(named) <= public_objects().keys(), (key, cell)


def test_a_page_uses_each_source_as_its_row_says():
    pages = {page.stem: page.read_text() for page in DOCS.rglob("*.md") if page.name != "sources.md"}
    for key, cell in source_rows().items():
        if key in ISSUES:
            continue
        using = {name for name, text in pages.items() if f"`{key}`" in text}
        assert using or key == "original", key
        if cell.startswith(("Rule of ", "Background of ")):
            for name in re.findall(r"`(\w+)`", cell):
                assert name in using if name in pages else any(f"`{name}`" in pages[page] for page in using), (key, name)


def test_the_summaries_are_plain_text():
    assert [name for name, a in catalogue().items() if "`" in a.summary] == []


def test_no_row_of_the_sources_is_missed():
    lines = [line for line in (DOCS / "sources.md").read_text().splitlines() if line.startswith("| `")]
    assert len(lines) == len(source_rows()) > 0
