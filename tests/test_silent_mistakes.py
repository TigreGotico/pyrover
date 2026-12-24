"""Inputs that gave a wrong result with no error, or an error about the inside of the library."""
from __future__ import annotations

from pathlib import Path

import pytest

from pyrover import (
    DOVER, IROVER, ROVER, Abstain, AgreementROVER, Arbitrate, BayesROVER, Blend, CharROVER, ClassAwareROVER, CrowdKitROVER,
    CATD, DawidSkeneROVER, DOVERLap, GlobalMappingDOVER, Hypothesis, Interval, IntervalVote, Labelling, LabelROVER, LMNetworkROVER,
    LMROVER, LMSearchROVER, MajoritySelect, MBRDecoding, MBRSelect, MinRiskROVER, MultiAnchorDOVER, NaiveBayesROVER,
    OneCoinROVER, Protect, SplitMergeROVER,
)
from pyrover.calibrate import Calibrate, word_labels
from pyrover.diagnostics import agreement, error_overlap
from pyrover.intervals import interval_error
from pyrover.io import read_ctm, read_hocr, union_segments
from pyrover.metrics import class_counts, edit_counts, wer
from pyrover.mt import ter
from pyrover.selection import BAYCOM, WeightedWordVote


@pytest.mark.parametrize("engine", [ROVER, MinRiskROVER, LabelROVER])
def test_a_policy_class_is_not_a_policy(engine):
    with pytest.raises(TypeError, match=r"write Abstain\(\)"):
        engine(policies=[Abstain])


@pytest.mark.parametrize(
    "make",
    [
        lambda classes: Protect(classes),
        lambda classes: Blend(lambda decision, network: {}, protect=classes),
        lambda classes: ClassAwareROVER(classes),
        lambda classes: class_counts("a b", "a b", classes),
    ],
)
@pytest.mark.parametrize("classes", [{"negation": "not"}, ["not"]])
def test_a_string_is_not_the_values_of_a_class(make, classes):
    with pytest.raises(TypeError, match="a list of values"):
        make(classes)


def test_a_list_and_a_predicate_are_the_values_of_a_class():
    counts = class_counts("do not go", "do not go", {"list": ["not"], "predicate": str.isalpha})
    assert (counts["list"].ref, counts["predicate"].ref) == (1, 3)


@pytest.mark.parametrize("text", ["page.hocr", "", "<html><body><p>cat</p></body></html>"])
def test_read_hocr_refuses_text_with_no_hocr(text):
    with pytest.raises(ValueError, match="not its path"):
        read_hocr(text)


def test_read_hocr_takes_a_page_with_no_word():
    assert read_hocr("<div class='ocr_page'></div>") == []


@pytest.mark.parametrize("engine", [BayesROVER, ClassAwareROVER, NaiveBayesROVER, LabelROVER, WeightedWordVote, BAYCOM, IROVER, Calibrate])
def test_a_string_is_not_the_list_of_references(engine):
    made = engine({"negation": ["not"]}) if engine is ClassAwareROVER else engine()
    with pytest.raises(TypeError, match="expected a list of references, got the str 'a'"):
        made.fit([["a", "b"]], "a")


def test_a_result_is_not_a_source():
    result = ROVER().combine(["a", "b"])
    with pytest.raises(TypeError, match=r"got a Result: pass result\.text"):
        ROVER().combine([result, "a"])


@pytest.mark.parametrize("engine", [LMROVER, LMNetworkROVER, LMSearchROVER])
@pytest.mark.parametrize("path", ["lm.arpa", Path("lm.arpa")])
def test_a_path_is_not_a_language_model(engine, path):
    with pytest.raises(TypeError, match=r"ArpaLM\.read\('lm\.arpa'\)"):
        engine(path)


NAMED = {"whisper": "turn on the light", "vosk": "turn on a light", "canary": "turn the light"}


@pytest.mark.parametrize("make", [ROVER, MajoritySelect, MBRSelect, MBRDecoding, CrowdKitROVER, SplitMergeROVER, DawidSkeneROVER, CharROVER])
def test_a_mapping_or_a_set_is_not_a_list_of_sources(make):
    with pytest.raises(TypeError, match="read as its keys"):
        make().combine(NAMED)
    with pytest.raises(TypeError, match="has no order"):
        make().combine(set(NAMED.values()))


@pytest.mark.parametrize("make", [ROVER, MajoritySelect, MBRSelect])
def test_a_mapping_or_a_set_is_not_a_source(make):
    with pytest.raises(TypeError, match=r"sources\[0\] is a dict"):
        make().combine([{"text": "a b"}, "a c"])
    with pytest.raises(TypeError, match=r"sources\[1\] is a set"):
        make().combine(["a c", {"a", "b"}])


def test_a_mapping_or_a_set_is_not_a_hypothesis():
    for data in ({"text": "a b"}, {"a", "b"}, frozenset("ab")):
        with pytest.raises(TypeError, match="the source is a"):
            Hypothesis.of(data)


def test_a_mapping_is_not_scored_by_its_keys():
    with pytest.raises(TypeError, match="read as its keys"):
        wer({"u1": "a b"}, {"u1": "a c"})
    with pytest.raises(TypeError, match="read as its keys"):
        edit_counts({"a": 1}, "a")


def test_the_values_of_a_mapping_are_a_list_of_sources():
    assert ROVER().combine(NAMED.values()).text == "turn on the light"
    assert ROVER().combine([Hypothesis.of(t, source=n) for n, t in NAMED.items()]).text == "turn on the light"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0.5", True])
def test_the_limits_of_a_contested_slot_are_finite_numbers(value):
    for make in (Abstain, lambda **limits: Arbitrate(lambda span: None, **limits)):
        with pytest.raises(ValueError, match="min_margin must be a finite number"):
            make(min_margin=value)
        with pytest.raises(ValueError, match="min_agreement must be None or a finite number"):
            make(min_agreement=value)


def test_the_threshold_of_blend_is_a_number():
    for value in (float("nan"), float("-inf"), "5"):
        with pytest.raises(ValueError, match="threshold must be"):
            Blend(lambda decision, network: {}, threshold=value)
    scorer = lambda decision, network: {"a": 0.0, "b": 1e300}  # noqa: E731
    for threshold, output in ((5.0, "b"), (float("inf"), "a")):
        assert ROVER(policies=[Blend(scorer, threshold=threshold)]).combine(["a", "a", "b"]).text == output


@pytest.mark.parametrize("make", [IntervalVote, DOVER, MultiAnchorDOVER, GlobalMappingDOVER, DOVERLap])
def test_a_weight_sum_too_large_for_a_float_in_the_interval_classes(make):
    sources = [[Interval(0, 1, "A")], [Interval(0, 1, "B")]]
    with pytest.raises(ValueError, match="too large for a float"):
        make(weights=[1e308, 1e308]).combine(sources)


@pytest.fixture
def ctm_items(tmp_path):
    """Two items of two systems, as `union_segments` gives them: the keys are tuples of two strings."""
    paths = [tmp_path / "a.ctm", tmp_path / "b.ctm"]
    for path, words in zip(paths, (("cat", "sat"), ("cat", "hat"))):
        path.write_text("".join(f"utt{i} 1 0.0 0.5 {word}\n" for i, word in enumerate(words)))
    return union_segments([read_ctm(path) for path in paths])


FITTED = [
    BayesROVER, NaiveBayesROVER, IROVER, LabelROVER, WeightedWordVote, BAYCOM, Calibrate,
    lambda: ClassAwareROVER({"negation": ["not"]}),
]


@pytest.mark.parametrize("make", [AgreementROVER, OneCoinROVER, DawidSkeneROVER, CATD])
def test_fit_refuses_the_mapping_of_a_reader(make, ctm_items):
    with pytest.raises(TypeError, match="hyps_list is a dict"):
        make().fit(ctm_items)
    make().fit(ctm_items.values())


@pytest.mark.parametrize("make", FITTED)
def test_fit_with_references_refuses_the_mapping_of_a_reader(make, ctm_items):
    with pytest.raises(TypeError, match="hyps_list is a dict"):
        make().fit(ctm_items, ["cat", "sat"])
    make().fit(ctm_items.values(), ["cat", "sat"])


@pytest.mark.parametrize(
    "call",
    [
        lambda: error_overlap({"u1": "a b"}, [["a b", "a c"]]),
        lambda: error_overlap(["a b"], {"u1": ["a b", "a c"]}),
        lambda: agreement([{"x": "a b", "y": "a c"}]),
        lambda: ter("a b", {"u1": "a c"}),
        lambda: ter({"u1": "a b"}, ["u1"]),
        lambda: word_labels({"u1": "a b"}, "a b"),
        lambda: word_labels("a b", {"u1": "a b"}),
        lambda: interval_error({(0, 1, "A"): 0.5}, [(0, 1, "x")]),
        lambda: interval_error([(0, 1, "x")], {(0, 1, "A"): 0.5}),
    ],
)
def test_a_measure_refuses_a_mapping(call):
    with pytest.raises(TypeError, match="read as its keys"):
        call()


@pytest.mark.parametrize("make", [IntervalVote, DOVER, MultiAnchorDOVER, GlobalMappingDOVER, DOVERLap])
def test_a_set_of_intervals_is_a_source(make):
    as_list = [Interval(0, 1, "A"), Interval(1, 2, "B")]
    assert make().combine([set(as_list), as_list, as_list]) == make().combine([as_list, as_list, as_list])
    with pytest.raises(TypeError, match=r"sources\[0\] is a dict"):
        make().combine([{(0, 1, "A"): 0.5}, as_list])


def test_the_product_of_two_int_weights_too_large_for_a_float():
    source = Labelling.of([Interval(0, 1, "A")], weight=10**200)
    with pytest.raises(ValueError, match="too large for a float"):
        IntervalVote(weights=[10**200] * 2).combine([source] * 2)


@pytest.mark.parametrize("make", [IntervalVote, DOVER, MultiAnchorDOVER, GlobalMappingDOVER, DOVERLap])
def test_the_product_of_two_weights_too_small_for_a_float(make):
    sources = [Labelling.of([Interval(0, 1, "A")], weight=1e-200)] * 2
    with pytest.raises(ValueError, match="too small for a float"):
        make(weights=[1e-200] * 2).combine(sources)
    assert len(make(weights=[1e-100] * 2).combine(sources).intervals) == 1
