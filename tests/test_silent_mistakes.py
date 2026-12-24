"""Inputs that gave a wrong result with no error, or an error about the inside of the library."""
from __future__ import annotations

from pathlib import Path

import pytest

from pyrover import (
    IROVER, ROVER, Abstain, BayesROVER, Blend, ClassAwareROVER, LabelROVER, LMNetworkROVER, LMROVER, LMSearchROVER,
    MinRiskROVER, NaiveBayesROVER, Protect,
)
from pyrover.calibrate import Calibrate
from pyrover.io import read_hocr
from pyrover.metrics import class_counts
from pyrover.selection import WeightedWordVote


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


@pytest.mark.parametrize("engine", [BayesROVER, ClassAwareROVER, NaiveBayesROVER, LabelROVER, WeightedWordVote, IROVER, Calibrate])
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
