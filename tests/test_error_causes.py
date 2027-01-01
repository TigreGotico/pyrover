"""A wrong argument raises an error that names the argument and what it takes."""
from fractions import Fraction

import pytest

from pyrover import DOVER, ROVER, DOVERLap, GlobalMappingDOVER, Interval, IntervalVote, Labelling, MaxConfidenceROVER
from pyrover import MemberGaps, MultiAnchorDOVER, tune
from pyrover.cn import ConfusionNetworkCombination
from pyrover.cross import cross_posteriors
from pyrover.io import read_alto, read_crowd, read_hocr
from pyrover.lm import ArpaLM
from pyrover.mt import ConsensusMT
from pyrover.nbest import NBestList, NBestROVER


@pytest.mark.parametrize("name, value, takes", [
    ("voter", "x", "a Voter object"),
    ("voter", 0, "a Voter object"),
    ("aligner", "x", "an object with a build method"),
    ("aligner", 0, "an object with a build method"),
    ("gaps", 5, "a MemberGaps object"),
    ("gaps", MemberGaps, "a MemberGaps object"),
])
def test_an_argument_of_rover_that_is_not_its_object(name, value, takes):
    with pytest.raises(TypeError, match=f"^{name} takes {takes}"):
        ROVER(**{name: value})


@pytest.mark.parametrize("returned", ["a", None])
def test_a_normalizer_that_does_not_return_a_token(returned):
    with pytest.raises(TypeError, match=f"^normalizer .* returns a Token, not {returned!r}"):
        ROVER(normalizer=lambda token: returned).combine(["a b", "a c"])


WEIGHTS = [{"a": 1, "b": 2}, {0: 1, 1: 2}, (w for w in (1, 2)), 5, {1.0, 2.0}, "12", {"a": 1, "b": 2}.values()]
NBEST = [NBestList(["a b", "a c"], [[-1.0], [-2.0]]), NBestList(["a b"], [[-1.0]])]


@pytest.mark.parametrize("weights", WEIGHTS, ids=lambda w: type(w).__name__)
@pytest.mark.parametrize("make, sources", [
    (ROVER, ["a b", "a c"]),
    (ConfusionNetworkCombination, ["a b", "a c"]),
    (NBestROVER, NBEST),
    (IntervalVote, [[(0, 1, "A")], [(0, 1, "A")]]),
    (DOVERLap, [[(0, 1, "A")], [(0, 1, "A")]]),
], ids=lambda x: getattr(x, "__name__", ""))
def test_weights_that_are_not_a_list(make, sources, weights):
    with pytest.raises(TypeError, match="^weights takes a list with one number for each (source|system)"):
        make(weights=weights).combine(sources)


def test_weights_of_an_nbest_translation_vote_that_are_not_a_list():
    with pytest.raises(TypeError, match="^weights takes a list"):
        ConsensusMT().combine_nbest([["a b"], ["a c"]], {"a": 1, "b": 2})


@pytest.mark.parametrize("weights", WEIGHTS, ids=lambda w: type(w).__name__)
def test_model_weights_that_are_not_a_list(weights):
    with pytest.raises(TypeError, match="^model_weights takes a list with one number for each model"):
        cross_posteriors([[-1.0], [-2.0]], [1], model_weights=weights)


def test_model_weights_of_another_length():
    with pytest.raises(ValueError, match="^3 model weights for 2 models"):
        cross_posteriors([[-1.0], [-2.0]], [1], model_weights=[1, 2, 3])


def test_weights_as_a_tuple():
    assert ROVER(weights=(1, 2))(["a", "b"]) == "b"


def test_a_misspelt_argument_is_named():
    with pytest.raises(TypeError, match="unexpected keyword argument 'alfa'"):
        MaxConfidenceROVER(alfa=1)


@pytest.mark.parametrize("lines", [b"\\data\\\n", [b"\n", b"\\data\\\n"], bytearray(b"\\data\\")])
def test_arpa_bytes(lines):
    with pytest.raises(TypeError, match=r"^ArpaLM.parse takes the lines of the file as str"):
        ArpaLM.parse(lines)


ARPA_LINES = "\\data\\\nngram 1=1\n\n\\1-grams:\n-1 a\n\n\\end\\\n".splitlines()


def with_bytes_line(index, value):
    lines = list(ARPA_LINES)
    lines[index] = value
    return lines


@pytest.mark.parametrize("lines", [
    with_bytes_line(4, b"-1 a"),
    with_bytes_line(1, b"ngram 1=1"),
    with_bytes_line(3, b"\\1-grams:"),
    with_bytes_line(6, b"\\end\\"),
])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/pyrover#34")
def test_every_non_empty_bytes_line_gets_the_documented_refusal(lines):
    try:
        ArpaLM.parse(lines)
    except TypeError as error:
        assert str(error).startswith(
            "ArpaLM.parse takes the lines of the file as str, not bytes"
        ), str(error)
    else:
        raise AssertionError("a bytes line was accepted")


def test_arpa_str_lines_still_parse():
    assert ArpaLM.parse(ARPA_LINES).order == 1


def test_a_bytes_line_before_the_header_gets_the_refusal():
    with pytest.raises(TypeError, match="^ArpaLM.parse takes the lines of the file as str"):
        ArpaLM.parse([b"prefix"] + ARPA_LINES)


ADVICE = r'not its path, for example Path\(p\)\.read_text\(encoding="utf-8"\)'


@pytest.mark.parametrize("path", [r"C:\a\p.xml", "a/p.xml", "p.xml", "/a/p.xml", b"a/p.xml"])
def test_read_alto_of_a_path_gets_the_advice(path):
    with pytest.raises(ValueError, match=ADVICE):
        read_alto(path)


def test_read_alto_of_broken_xml_gets_no_advice():
    with pytest.raises(ValueError) as e:
        read_alto("<alto><Layout></alto>")
    assert "not its path" not in str(e.value)


@pytest.mark.parametrize("read", [read_hocr, read_crowd])
def test_the_advice_names_the_encoding(read):
    with pytest.raises(ValueError, match=ADVICE):
        read("a/p.html")


@pytest.mark.parametrize("sources", [(s for s in ("a", "b", "c")), {"a": 1}.values(), 5])
def test_tune_sources_that_are_not_a_list(sources):
    items = [tune.Item(sources, "a", 1), tune.Item(["a", "b", "c"], "a", 2)]
    with pytest.raises(TypeError, match=r"^items\[0\]\.sources takes a list with one entry for each source"):
        tune.select(ROVER, items)


INTERVAL_CLASSES = [IntervalVote, DOVER, MultiAnchorDOVER, GlobalMappingDOVER, DOVERLap]


@pytest.mark.parametrize("make", INTERVAL_CLASSES)
def test_a_weight_that_is_0_as_a_float(make):
    sources = [Labelling.of([Interval(0, 1, "A")], weight=Fraction(1, 10**400))] * 3
    with pytest.raises(ValueError, match="too small for a float"):
        make().combine(sources)


@pytest.mark.parametrize("make", INTERVAL_CLASSES)
def test_a_product_of_fractions_that_is_0_as_a_float(make):
    sources = [Labelling.of([Interval(0, 1, "A")], weight=Fraction(1, 10**200))] * 3
    with pytest.raises(ValueError, match="too small for a float"):
        make(weights=[Fraction(1, 10**200)] * 3).combine(sources)


@pytest.mark.parametrize("weights", [
    [5e-324] * 3,  # each times a rank weight of about 1/3 is 0
    [5e-324] * 2,  # one of the two is 0
    [1e300, 1e-300],  # 0 after the division by the sum
])
def test_doverlap_weights_that_become_0(weights):
    sources = [[(0, 1, "A")]] * len(weights)
    with pytest.raises(ValueError, match="its share of the votes is 0"):
        DOVERLap(weights=weights).combine(sources)


def test_doverlap_weights_that_become_0_without_rank_weights():
    with pytest.raises(ValueError, match="its share of the votes is 0"):
        DOVERLap(rank="none", weights=[1e300, 1e-300]).combine([[(0, 1, "A")]] * 2)


def test_doverlap_small_weights_vote():
    assert DOVERLap(weights=[1e-300] * 3).combine([[(0, 1, "A")]] * 3).intervals == (Interval(0, 1, "0:A"),)
