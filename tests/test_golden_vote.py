from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyrover import CrowdKitROVER, MinRiskVoter, SplitMergeROVER
from pyrover.voting import form

GOLDEN = [
    json.loads(line)
    for line in (Path(__file__).parent / "data" / "golden_vote.jsonl").read_text().splitlines()
]
IDS = [row["id"] for row in GOLDEN]


class TrustLexiconVoter(MinRiskVoter):
    """Minimum risk over vote weights scaled by a trust factor per source and word category, and a lexicon bonus."""

    def __init__(self, mbr, null_penalty, trust, cat_of, lex, bonus):
        super().__init__(mbr, null_penalty, tie_break=("score", "vote_weight", "length", "text"))
        self.trust = trust
        self.cat_of = cat_of
        self.lex = set(lex)
        self.bonus = bonus
        self.slots = []

    def vote_weight(self, candidate, slot, net):
        if candidate.key is None:
            return candidate.weight * self.null_penalty
        word = form(candidate.key)
        category = self.cat_of.get(word)
        total = 0.0
        for s in candidate.sources:
            total += net.weight(s) * self.trust[s].get(category, 1.0)
        return total * (1 + self.bonus) if word in self.lex else total

    def score(self, candidates, slot, net):
        super().score(candidates, slot, net)
        self.slots.append({form(c.key): c.vote_weight for c in candidates})


def voter(row, **override):
    args = {k: row[k] for k in ("trust", "cat_of", "lex", "bonus")}
    args.update(override)
    return TrustLexiconVoter(row["params"]["mbr"], row["params"]["null_penalty"], **args)


def texts(row):
    return [m["text"] for m in row["members"]]


def weights(row):
    return [m["weight"] for m in row["members"]]


def test_golden_file_size():
    assert len(GOLDEN) == 23


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_output_and_slots(row):
    v = voter(row)
    result = CrowdKitROVER(weights=weights(row), keep_empty=True, voter=v).combine(texts(row))
    assert result.text == row["output"]
    assert result.text.split() == row["output_tokens"]
    assert len(v.slots) == len(row["slots"])
    for got, want in zip(v.slots, row["slots"]):
        assert got.keys() == want.keys()
        for word in want:
            assert got[word] == pytest.approx(want[word], abs=1e-12, rel=0)


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_splitmerge(row):
    rover = SplitMergeROVER(weights=weights(row), voter=voter(row))
    assert rover(texts(row)) == row["output_splitmerge"]


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_trust_only(row):
    rover = CrowdKitROVER(weights=weights(row), keep_empty=True, voter=voter(row, bonus=0))
    assert rover(texts(row)) == row["output_trust_only"]


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_bonus_only(row):
    rover = CrowdKitROVER(weights=weights(row), keep_empty=True, voter=voter(row, trust=[{} for _ in row["members"]]))
    assert rover(texts(row)) == row["output_bonus_only"]


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_stock(row):
    rover = CrowdKitROVER(
        weights=weights(row),
        keep_empty=True,
        mbr=row["params"]["mbr"],
        null_penalty=row["params"]["null_penalty"],
    )
    assert rover(texts(row)) == row["output_stock"]
