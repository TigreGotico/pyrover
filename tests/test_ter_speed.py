"""The fast `ter`, `ConsensusMT` and `MultiSkeletonMT` give the same results as the plain search in `ter_reference`."""
from __future__ import annotations

import importlib.util
import random
import sys
import time
from pathlib import Path

import pytest

import pyrover.mt
from pyrover import ConsensusMT, Hypothesis, MultiSkeletonMT
from pyrover.mt import ter

sys.path.insert(0, str(Path(__file__).parent))
import ter_reference  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("fuzz_for_ter", ROOT / "bench" / "fuzz.py")
fuzz = importlib.util.module_from_spec(_spec)
sys.modules["fuzz_for_ter"] = fuzz
_spec.loader.exec_module(fuzz)

# The text that the search gives for the fuzz case of seed 3033492396141239609.
FUZZ_SEED = 3033492396141239609
FUZZ_TEXT = (
    "é é é é é é é é é Val(x=2) é é Val(x=2) é é Val(x=2) Val(x=2) Val(x=2) Val(x=2) é é Val(x=2) Val(x=2) "
    "é é é Val(x=2) é é Val(x=2) é Val(x=2) é é é é é Val(x=2) Val(x=2) Val(x=2) Val(x=2) Val(x=2)"
)


def _sequence(rng, size):
    return [rng.choice("abcdefgh"[:size]) for _ in range(rng.randint(0, 30))]


def test_ter_equals_the_plain_search_on_2000_random_pairs():
    rng = random.Random(20260101)
    shifted = 0
    for _ in range(2000):
        size = rng.choice((2, 4, 8))
        hyp, ref = _sequence(rng, size), _sequence(rng, size)
        refs = [ref] if rng.random() < 0.8 else [ref, _sequence(rng, size)]
        limits = {"max_shift": rng.randint(1, 10), "max_distance": rng.choice((1, 5, 50))}
        want = ter_reference.ter(hyp, refs, **limits)
        got = ter(hyp, refs, **limits)
        assert got == want, (hyp, refs, limits)
        shifted += bool(want.shifts)
    assert shifted > 500


def test_ter_equals_the_plain_search_with_a_key():
    rng = random.Random(7)
    for _ in range(200):
        hyp = [rng.choice(["a", "A", "b", "B"]) for _ in range(rng.randint(0, 12))]
        ref = [rng.choice(["a", "A", "b", "B"]) for _ in range(rng.randint(0, 12))]
        assert ter(hyp, ref, key=str.lower) == ter_reference.ter(hyp, ref, key=str.lower)


def _sources(rng):
    size = rng.choice((2, 4))
    return [Hypothesis.of(" ".join(_sequence(rng, size)[: rng.randint(0, 14)])) for _ in range(rng.randint(1, 5))]


def _engine(rng, sources):
    skeleton = rng.choice(("mbr", "given", None, 0, 1))  # None: MultiSkeletonMT
    bonus = rng.choice((0.0, 0.5)) if skeleton is None else 0.0
    limits = {"max_shift": rng.randint(1, 10), "max_distance": rng.choice((1, 5, 50))}
    if skeleton is None:
        return MultiSkeletonMT(primary_bonus=bonus, **limits)
    if type(skeleton) is int and skeleton >= len(sources):
        skeleton = "mbr"
    return ConsensusMT(skeleton=skeleton, **limits)


def test_consensus_mt_equals_the_build_with_the_plain_search(monkeypatch):
    rng = random.Random(99)
    for _ in range(200):
        sources = _sources(rng)
        engine = _engine(rng, sources)
        got = engine.combine(sources)
        with monkeypatch.context() as patch:
            patch.setattr(pyrover.mt, "ter", ter_reference.ter)
            want = engine.combine(sources)
        assert got.text == want.text
        assert got.decisions == want.decisions
        assert got.to_dict() == want.to_dict()


def test_the_fuzz_case_that_took_31_seconds_gives_the_same_text_in_a_few(monkeypatch):
    # the seed gives other sources for some lengths of the class list, so the list has a fixed length here
    monkeypatch.setattr(fuzz, "CLASSES", ["ConsensusMT"] * 28)
    _, hyps, _ = fuzz.generate(random.Random(FUZZ_SEED))
    start = time.process_time()  # CPU time leaves out the wait for a core
    result = ConsensusMT().combine(hyps)
    seconds = time.process_time() - start
    assert result.text == FUZZ_TEXT
    # 3.7 s of CPU on an idle laptop, about 8 s when other processes share the cores; the fuzz alarm is 20 s.
    assert seconds < 15
