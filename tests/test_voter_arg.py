from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest

from pyrover import (
    ROVER, AvgConfidenceROVER, CrowdKitROVER, Hypothesis, LVROVER, MaxConfidenceROVER, MinRiskROVER, SCTKROVER,
    SplitMergeROVER, TimeROVER, Token, WeightedROVER,
)
from pyrover.align import ProgressiveAligner
from pyrover.cn import MaxPosteriorVoter, PosteriorVoter
from pyrover.labels import LabelVoter
from pyrover.voting import FrequencyVoter, MinRiskVoter


class Favour(MinRiskVoter):
    """Minimum risk, with the weight of the words in `words` doubled."""

    def __init__(self, words, **kwargs):
        super().__init__(**kwargs)
        self.words = set(words)

    def vote_weight(self, candidate, slot, net):
        weight = super().vote_weight(candidate, slot, net)
        return 2 * weight if candidate.key in self.words else weight


# Slot 1: "cat" has weight 3, "cot" has weight 2. Doubled, "cot" has 4.
# Risk of "cat" = 4 * (0.5 + 0.5 * 1) = 4, risk of "cot" = 3 * 1 = 3, so "cot" wins.
TEXTS = ["the cat sat"] * 3 + ["the cot sat"] * 2


def timed(text):
    return Hypothesis(tuple(Token(w, i, i + 1) for i, w in enumerate(text.split())))


@pytest.mark.parametrize("make", [ROVER, CrowdKitROVER, SplitMergeROVER])
def test_given_voter_decides(make):
    assert make()(TEXTS) == "the cat sat"
    assert make(voter=Favour({"cot"}))(TEXTS) == "the cot sat"


def test_time_rover_uses_given_voter():
    sources = [timed(t) for t in TEXTS]
    assert TimeROVER()(sources) == "the cat sat"
    assert TimeROVER(voter=Favour({"cot"}))(sources) == "the cot sat"


def test_crowdkit_voter_replaces_its_own_tie_break():
    assert CrowdKitROVER(voter=Favour({"cot"})).voter.tie_break == MinRiskVoter.tie_break


@pytest.mark.parametrize("kwargs", [{"mbr": 0.5}, {"null_penalty": 0.5}])
@pytest.mark.parametrize("make", [CrowdKitROVER, SplitMergeROVER])
def test_voter_with_mbr_or_null_penalty_is_refused(make, kwargs):
    with pytest.raises(ValueError, match="give mbr and null_penalty to the voter, or give no voter"):
        make(voter=Favour(()), **kwargs)


@pytest.mark.parametrize(
    "make",
    [AvgConfidenceROVER, MaxConfidenceROVER, SCTKROVER, MinRiskROVER, LVROVER,
     lambda **kw: WeightedROVER([1, 1], **kw)],
)
def test_preset_refuses_voter(make):
    name = "WeightedROVER" if make.__name__ == "<lambda>" else make.__name__
    with pytest.raises(TypeError, match=f"^{name} sets its own voter; use ROVER\\(voter=...\\) for another voter$"):
        make(voter=Favour(()))


@pytest.mark.parametrize("make", [LVROVER, CrowdKitROVER, SplitMergeROVER])
def test_class_with_a_cited_aligner_refuses_an_aligner(make):
    message = f"^{make.__name__} takes no aligner: its aligner is part of the cited method$"
    with pytest.raises(TypeError, match=message):
        make(aligner=ProgressiveAligner())


def test_docs_example_runs_and_prints_what_the_docs_say():
    text = (Path(__file__).parent.parent / "docs" / "contract.md").read_text()
    section = text.split("### 5.5 A custom voter", 1)[1]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    shown = re.search(r"```text\n(.*?)```", section, re.S).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})
    assert out.getvalue() == shown


GOLDEN = [
    json.loads(line)
    for line in (Path(__file__).parent / "data" / "golden_split_merge.jsonl").read_text().splitlines()
]


def test_same_voter_as_the_arguments_gives_the_golden_output():
    class Same(MinRiskVoter):
        pass

    rows = [r for r in GOLDEN if r["params"] == {"mbr": 0.5, "null_penalty": 0.8}]
    assert rows
    for row in rows:
        texts = [m["text"] for m in row["members"]]
        w = [m["weight"] for m in row["members"]]
        given = SplitMergeROVER(weights=w, voter=Same(0.5, 0.8))
        built = SplitMergeROVER(weights=w, mbr=0.5, null_penalty=0.8)
        assert given(texts) == built(texts), row["id"]


@pytest.mark.parametrize("make", [PosteriorVoter, MaxPosteriorVoter, lambda t: LabelVoter(tie_break=t), lambda t: FrequencyVoter(1, t), lambda t: MinRiskVoter(tie_break=t)])
def test_a_text_is_not_a_chain_of_tie_break_keys(make):
    for text in ("max", "sum", "score"):
        with pytest.raises(TypeError, match=f"tie_break is a sequence of keys, got the text '{text}'"):
            make(text)
    assert make(["score"]).tie_break == ("score",)
