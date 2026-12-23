from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from pyrover import (
    ROVER,
    Abstain,
    CrowdKitROVER,
    Hypothesis,
    LabelROVER,
    Protect,
    SplitMergeROVER,
    Token,
    describe,
)
from pyrover.voting import _add

T = Token
ROOT = Path(__file__).resolve().parent.parent


def case():
    """Slots: a | x | null | b. The network is "a x *" / "a x *" / "a x c" over "b b e" at the end."""
    return ROVER().combine(
        [
            Hypothesis.of([T("a", 0.0, 1.0), T("x"), T("b")], source="s0"),
            Hypothesis.of([T("a", 0.0, 2.0), T("x"), T("b")], source="s1", weight=2.0),
            Hypothesis.of([T("a"), T("x"), T("c", 4.0, 5.0), T("e", 6.0, 7.0)], source="s2"),
        ]
    )


def cand(form, weight, score, sources):
    return {"form": form, "weight": weight, "vote_weight": weight, "score": score, "sources": sources}


def tok(value, start, end):
    return {"value": value, "start": start, "end": end, "conf": None}


SUPPORT_ALL = [{"source": 0, "share": 0.25}, {"source": 1, "share": 0.5}, {"source": 2, "share": 0.25}]
SUPPORT_01 = [{"source": 0, "share": 0.25}, {"source": 1, "share": 0.5}]


def test_to_dict_of_a_hand_built_case():
    assert case().to_dict() == {
        "text": "a x b",
        "sources": [
            {"index": 0, "name": "s0", "weight": 1.0},
            {"index": 1, "name": "s1", "weight": 2.0},
            {"index": 2, "name": "s2", "weight": 1.0},
        ],
        "decisions": [
            {
                "index": 0, "form": "a", "tokens": [tok("a", 0.0, 2.0)],
                "time_source": 1, "time_kind": "own",
                "score": 1.0, "margin": None, "agreement": 1.0, "weight": 1.0,
                "flags": [], "supporters": SUPPORT_ALL,
                "candidates": [cand("a", 4.0, 1.0, [0, 1, 2])],
            },
            {
                "index": 1, "form": "x", "tokens": [tok("x", 2.0, 6.0)],
                "time_source": None, "time_kind": "interpolated",
                "score": 1.0, "margin": None, "agreement": 1.0, "weight": 1.0,
                "flags": ["time_interpolated"], "supporters": SUPPORT_ALL,
                "candidates": [cand("x", 4.0, 1.0, [0, 1, 2])],
            },
            {
                "index": 2, "form": None, "tokens": [],
                "time_source": None, "time_kind": None,
                "score": 0.75, "margin": 0.5, "agreement": 0.75, "weight": 1.0,
                "flags": [], "supporters": SUPPORT_01,
                "candidates": [cand(None, 3.0, 0.75, [0, 1]), cand("c", 1.0, 0.25, [2])],
            },
            {
                "index": 3, "form": "b", "tokens": [tok("b", 6.0, 7.0)],
                "time_source": 2, "time_kind": "borrowed",
                "score": 0.75, "margin": 0.5, "agreement": 0.75, "weight": 1.0,
                "flags": ["time_borrowed"], "supporters": SUPPORT_01,
                "candidates": [cand("b", 3.0, 0.75, [0, 1]), cand("e", 1.0, 0.25, [2])],
            },
        ],
        "gaps": [],
        "span": None,
        "dropped": [],
        "lost_words": [],
    }


def test_to_dict_round_trips_through_json():
    record = case().to_dict()
    assert json.loads(json.dumps(record)) == record


def test_shares_add_up_to_the_agreement_exactly():
    for d in case().to_dict()["decisions"]:
        assert _add(s["share"] for s in d["supporters"]) == d["agreement"]


def test_time_kind_own_without_flags_and_none_without_times():
    r = ROVER().combine([[T("a", 1.0, 2.0)], [T("b")]])
    assert [d["time_kind"] for d in r.to_dict()["decisions"]] == ["own"]
    r = ROVER().combine([[T("a")], [T("a")]])
    assert [d["time_kind"] for d in r.to_dict()["decisions"]] == [None]


def test_to_dict_span_gaps_and_dropped_of_a_chunk_and_of_lvrover():
    r = ROVER().combine(["a b p c d", "a b q c d", "a b p c d"])
    assert [c.to_dict()["span"] for c in r.chunks(2)] == [[0, 1, None, None], [1, 4, None, None], [4, 5, None, None]]
    from pyrover import LVROVER

    lv = LVROVER().combine([Hypothesis.of(["a", "b"], source="long"), Hypothesis.of(["c"], source="s1"), Hypothesis.of(["c"], source="s2")])
    assert lv.to_dict()["dropped"] == ["long"]


def test_to_dict_of_a_policy_mask_has_no_supporters():
    r = ROVER(policies=[Abstain()]).combine([[T("a", 1.0, 2.0)], [T("b", 3.0, 4.0)]])
    d = r.to_dict()["decisions"][0]
    assert (d["form"], d["supporters"], d["flags"], d["time_source"], d["time_kind"]) == (
        "<?>", [], ["abstained", "tie"], None, "span",
    )
    assert d["tokens"] == [{"value": "<?>", "start": 1.0, "end": 4.0, "conf": None}]


def test_to_dict_form_of_a_span_key():
    # No source wrote "portabagagli", so nothing is pre-joined: the 2:1 move puts "porta" "bagagli"
    # of sources 1 and 2 in the slot of "portabagagi".
    r = SplitMergeROVER(align21=True).combine(["la portabagagi", "la porta bagagli", "la porta bagagli"])
    d = r.to_dict()["decisions"][1]
    assert (d["form"], [c["form"] for c in d["candidates"]]) == ("porta bagagli", ["porta bagagli", "portabagagi"])
    assert [t["value"] for t in d["tokens"]] == ["porta", "bagagli"]


def test_describe_of_a_crowdkit_rover():
    assert describe(CrowdKitROVER(mbr=0.5, null_penalty=0.8)) == {
        "class": "pyrover.crowdkit.CrowdKitROVER",
        "version": importlib.metadata.version("pyrover"),
        "settings": {
            "aligner": {
                "class": "pyrover.align.ProgressiveAligner",
                "settings": {
                    "anchor": 0,
                    "boundary": "unit",
                    "cost": {"class": "pyrover.costs.ZeroOne", "settings": {}},
                    "exact_cells": 4000000,
                    "key": "pyrover.network.default_key",
                    "order": "given",
                    "prefer": ["pair", "delete", "insert", "merge", "split"],
                },
            },
            "detokenizer": "builtins.str.join",
            "gaps": None,
            "keep_empty": False,
            "normalizer": None,
            "policies": [],
            "segment_bounds": False,
            "tokenizer": "builtins.str.split",
            "voter": {
                "class": "pyrover.voting.MinRiskVoter",
                "settings": {
                    "distance": "pyrover.edits.edit_distance",
                    "join": " ",
                    "mbr": 0.5,
                    "null_penalty": 0.8,
                    "tie_break": ["score", "vote_weight", "length", "text"],
                },
            },
            "weights": None,
        },
    }


def test_describe_of_a_split_merge_rover_with_a_table_and_policies():
    engine = SplitMergeROVER(
        convention={"new york": "ny"},
        policies=[Abstain(min_margin=0.1), Protect({"w": {"b"}}, action="keep_anchor")],
        weights=[2, 1],
    )
    out = describe(engine)
    settings = out["settings"]
    assert out["class"] == "pyrover.splitmerge.SplitMergeROVER"
    assert settings["joiner"] == {
        "class": "pyrover.splitmerge.JoinSplits",
        "settings": {"convention": {"new york": "ny"}, "max_n": 3},
    }
    assert settings["weights"] == [2, 1]
    assert settings["policies"] == [
        {
            "class": "pyrover.policies.Abstain",
            "settings": {"anchor": 0, "mask": "<?>", "min_agreement": None, "min_margin": 0.1, "outcome": "mask"},
        },
        {
            "class": "pyrover.policies.Protect",
            "settings": {"action": "keep_anchor", "anchor": "heaviest", "classes": {"w": ["b"]}, "mask": "<?>"},
        },
    ]
    assert list(settings) == sorted(settings)
    assert json.loads(json.dumps(out)) == out


def test_describe_names_a_function_and_reprs_the_rest():
    def tokenizer(text):
        return text.split()

    out = describe(ROVER(tokenizer=tokenizer, weights=(1, 2)))["settings"]
    assert out["tokenizer"].endswith("test_describe_names_a_function_and_reprs_the_rest.<locals>.tokenizer")
    assert out["weights"] == [1, 2]


def test_describe_gives_a_fraction_as_a_float():
    assert describe(ROVER(weights=(Fraction(1, 2), 1)))["settings"]["weights"] == [0.5, 1]


def test_describe_of_a_dict_with_other_keys_is_the_text_with_the_values_by_the_same_rule():
    rover = LabelROVER().fit([[[1, 2, 2, 2]]], [[1, 2, 2, 1]])
    qualities = describe(rover)["settings"]["voter"]["settings"]["qualities"]["settings"]
    assert qualities["precision"] == ["{1: 1.0, 2: 0.6666666666666666}"]
    assert qualities["recall"] == ["{1: 0.5, 2: 1.0}"]


def test_describe_cuts_a_cycle_at_the_second_visit():
    engine = ROVER()
    engine.voter.owner = engine
    assert describe(engine)["settings"]["voter"]["settings"]["owner"] == "pyrover.rover.ROVER"


def test_describe_does_not_depend_on_the_hash_seed():
    code = (
        "import json; from pyrover import *;"
        "e = SplitMergeROVER(convention={'new york': 'ny', 'a b': 'ab'}, policies=[Protect({'w': {'b', 'c', 'd', 'e'}})]);"
        "print(json.dumps(describe(e)))"
    )
    outs = [
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("0", "1")
    ]
    assert outs[0] == outs[1]
    assert json.loads(outs[0])["settings"]["policies"][0]["settings"]["classes"] == {"w": ["b", "c", "d", "e"]}


def test_describe_of_a_partial_keeps_its_arguments():
    comma = describe(ROVER(tokenizer=functools.partial(str.split, sep=",")))["settings"]["tokenizer"]
    assert comma == {"function": "builtins.str.split", "args": [], "keywords": {"sep": ","}}
    assert describe(ROVER(tokenizer=functools.partial(str.split, sep=" ")))["settings"]["tokenizer"] != comma


def test_describe_of_a_slots_stage_reads_its_fields():
    class Slotted:
        __slots__ = ("limit", "_cache")

        def __init__(self):
            self.limit = 3
            self._cache = {}

        def __call__(self, result):
            pass

    entry = describe(ROVER(policies=[Slotted()]))["settings"]["policies"][0]
    assert entry == {"class": f"{__name__}.test_describe_of_a_slots_stage_reads_its_fields.<locals>.Slotted", "settings": {"limit": 3}}
