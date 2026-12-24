from pathlib import Path

import pytest

from pyrover import ROVER, Abstain
from pyrover.io import read_alto, read_crowd, read_hocr
from pyrover.lm import ArpaLM

HINT = r'Path\(p\)\.read_text\(encoding="utf-8"\)'


@pytest.mark.parametrize("value", ["page.hocr", Path("page.hocr"), b"page.hocr"])
def test_read_hocr_says_that_it_takes_the_text(value):
    with pytest.raises((TypeError, ValueError), match=HINT):
        read_hocr(value)


@pytest.mark.parametrize("value", ["page.xml", "/data/page.xml", Path("page.xml"), b"page.xml"])
def test_read_alto_says_that_it_takes_the_text(value):
    with pytest.raises((TypeError, ValueError), match=HINT):
        read_alto(value)


def test_read_alto_takes_bytes():
    text = '<alto><Layout><Page><TextLine><String CONTENT="a"/></TextLine></Page></Layout></alto>'
    assert [t.value for t in read_alto(text.encode())[0].tokens] == ["a"]


def test_a_broken_alto_file_gives_no_path_advice():
    with pytest.raises(ValueError, match="invalid ALTO XML") as error:
        read_alto("<alto><Layout>")
    assert "read_text" not in str(error.value)


@pytest.mark.parametrize("value", ["answers.tsv", Path("answers.tsv"), b"answers.tsv"])
def test_read_crowd_says_that_it_takes_the_text(value):
    with pytest.raises((TypeError, ValueError), match=HINT):
        read_crowd(value)


@pytest.mark.parametrize("value", ["lm.arpa", Path("lm.arpa")])
def test_arpa_parse_names_read_for_a_path(value):
    with pytest.raises(TypeError, match=r"ArpaLM\.read\(path\)"):
        ArpaLM.parse(value)


@pytest.mark.parametrize("value", [Abstain, Abstain()])
def test_one_policy_without_a_list(value):
    with pytest.raises(TypeError, match="takes a list of objects"):
        ROVER(policies=value)
