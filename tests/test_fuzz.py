"""The fuzz of bench/fuzz.py on a fixed seed, and checks that its invariants catch a broken result."""
import dataclasses
import importlib.util
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pyrover import Abstain, Hypothesis, ISRIVote, Protect, ROVER, Token
from pyrover.align import Step
from pyrover.network import Network, Span

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("fuzz", ROOT / "bench" / "fuzz.py")
fuzz = importlib.util.module_from_spec(spec)
sys.modules["fuzz"] = fuzz
spec.loader.exec_module(fuzz)

CASES = fuzz.FIRST


def test_fixed_seed_cases_keep_the_invariants():
    rng = random.Random(0)
    outcomes = []
    for _ in range(CASES):
        kind, hyps, engine = fuzz.generate(random.Random(rng.randrange(2**62)))
        status, signature, message = fuzz.attempt(kind, hyps, engine)
        assert status != "fail", f"{fuzz.label(engine)}: {message}\n{fuzz.show(hyps, engine)}"
        outcomes.append(status)
    assert len(outcomes) == CASES
    assert outcomes.count("ok") >= CASES // 2
    refused = [i for i, status in enumerate(outcomes) if status == "refused"]
    assert refused == json.loads((ROOT / "docs" / "data" / "fuzz.json").read_text())["first_refused"]


def test_permutation_of_sources_gives_the_same_output():
    rng = random.Random(1)
    checked = 0
    for _ in range(CASES):
        kind, hyps, engine = fuzz.generate(random.Random(rng.randrange(2**62)))
        if len(hyps) < 2:
            continue
        for order in ("canonical", "centroid"):
            assert fuzz.permutation_check(kind, hyps, order, rng) is None, fuzz.show(hyps, ("ROVER", order))
            checked += 1
    assert checked > 100


def test_digest_is_the_same_under_two_hash_seeds():
    n, differ = fuzz.hash_seed_check(150, 0)  # a tie key of hash(str(key)) % 7 differs in 16 of these cases
    assert (n, differ) == (150, [])


def test_a_hash_seed_difference_fails_the_run(monkeypatch):
    monkeypatch.setattr(fuzz, "hash_seed_check", lambda cases, seed: (cases, ["3"]))
    assert fuzz.main(["--cases", "5", "--hash-cases", "5", "--perm-every", "0"]) == 1


PLAIN = {
    "AvgConfidenceROVER", "CharROVER", "CharVote", "ConfidenceSelect", "ConfusionNetworkCombination", "ConsensusMT", "CrowdKitROVER",
    "FrameROVER", "HybridSelect", "ISRIVote", "LVROVER", "LabelROVER", "MBRDecoding", "MBRSelect", "MajoritySelect", "MaxConfidenceROVER", "MaxPosteriorCombination", "MinRiskROVER", "MultiSkeletonMT",
    "IterativeROVER", "POAROVER", "PriorityROVER", "ROVER", "SCTKROVER", "SplitMergeROVER", "StarROVER", "TimeROVER", "TwoLevelROVER",
    "WeightedAverageSelect", "WeightedSumSelect",
}
FITTED = {
    "BayesROVER", "IROVER", "NaiveBayesROVER", "PrecisionRecallROVER", "TagPairROVER", "TagPrecisionROVER", "TotPrecisionROVER",
    "WPDVROVER", "WPDVContextROVER", "MemoryBasedROVER", "WeightedCharVote", "WeightedWordVote", "BAYCOM",
}
NOT_FUZZED = {
    "AcousticROVER", "AgreementROVER", "CATD", "ClassAwareROVER", "DOVER", "DOVERLap", "DawidSkeneROVER", "GlobalMappingDOVER", "HRRASA", "IntervalVote",
    "LMNetworkROVER", "LMROVER", "LMSearchROVER", "MultiAnchorDOVER", "NBestROVER", "OneCoinROVER", "OracleROVER", "OracleSelect", "RASA", "SequenceMajorityVoting", "SequenceMaximumSimilarity",
    "SystemWeightedConfidenceROVER", "WPDVWordROVER", "WeightedROVER",
}


def test_the_fuzzed_classes_are_pinned():
    import pyrover

    assert set(fuzz.CLASSES) == PLAIN
    assert set(fuzz.FIT_CLASSES) == FITTED
    assert set(pyrover.catalogue()) - PLAIN - FITTED == NOT_FUZZED


def test_generator_covers_every_kind_class_and_policy():
    kinds, labels, sizes = set(), set(), set()
    rng = random.Random(2)
    for _ in range(4000):
        kind, hyps, engine = fuzz.generate(random.Random(rng.randrange(2**62)))
        kinds.add(kind)
        labels.add(engine[1] if engine[0] in ("class", "fit", "kw") else fuzz.label(engine).split("[")[0].split("+")[0])
        sizes.add(len(hyps))
        assert all(isinstance(t.value, (str, int, tuple, fuzz.Val)) for h in hyps for t in h.tokens)
    assert kinds == set(fuzz.KINDS)
    assert labels == PLAIN | FITTED | {"ROVER", "MinRiskROVER"}
    assert sizes == {0, 1, 2, 3, 4, 5, 6}


def _result():
    hyps = [Hypothesis.of("a b c"), Hypothesis.of("a b d"), Hypothesis.of("a x c")]
    return ROVER().combine(hyps)


def test_check_result_accepts_a_good_result():
    fuzz.check_result(_result(), ("class", "ROVER"))


def test_check_result_catches_a_lost_token():
    result = _result()
    slot = result.network.slots[0]
    slot.cells[0] = ()
    with pytest.raises(fuzz.Violation, match="I2"):
        fuzz.check_network(result.network)


def test_check_result_catches_a_value_that_no_source_proposed():
    result = _result()
    d = result.decisions[1]
    d.tokens = (Token("zzz"),)
    with pytest.raises(fuzz.Violation, match="I4"):
        fuzz.check_result(result, ("class", "ROVER"))


def test_check_result_catches_a_missing_decision():
    result = _result()
    result.decisions.pop()
    with pytest.raises(fuzz.Violation, match="I3"):
        fuzz.check_result(result, ("class", "ROVER"))


def test_check_result_catches_a_cell_outside_the_source():
    result = _result()
    result.decisions[0].cells = {0: (99,)}
    with pytest.raises(fuzz.Violation, match="I5"):
        fuzz.check_result(result, ("class", "ROVER"))


def test_decreasing_output_times_of_equal_sources_are_a_violation():
    hyp = Hypothesis((Token("a", 5.0, 6.0), Token("b", 1.0, 2.0)))
    result = ROVER().combine([hyp, hyp])
    with pytest.raises(fuzz.Violation, match="I6"):
        fuzz.check_times("equal", [hyp, hyp], ("class", "ROVER"), result)


@pytest.mark.parametrize(
    "engine, sources",
    [
        (("class", "LabelROVER"), ["a b", "a"]),
        (("rover", "given", "positional", 2), ["a b", "a"]),
        (("class", "MBRSelect"), []),
        (("class", "FrameROVER"), []),
        (("class", "FrameROVER"), ["a b"]),
        (("class", "AvgConfidenceROVER"), ["a b"]),
    ],
)
def test_documented_refusal_is_not_a_failure(engine, sources):
    hyps = [Hypothesis.of(s) for s in sources]
    assert fuzz.attempt("random", hyps, engine) == ("refused", None, None)


ANCHORED = ("policy", "ROVER", "given", (("abstain", 0.0, None, "keep_anchor", 1),))


def test_a_refusal_of_a_valid_anchor_is_a_failure(monkeypatch):
    hyps = [Hypothesis.of("a b"), Hypothesis.of("a c")]
    assert fuzz.attempt("edits", hyps, ANCHORED) == ("ok", None, None)

    def wrong(result, anchor):
        raise ValueError(f"anchor {anchor} is not a source index")

    monkeypatch.setattr("pyrover.policies._source_index", wrong)
    status, signature, _ = fuzz.attempt("edits", hyps, ANCHORED)
    assert status == "fail" and signature.startswith("ValueError")


@pytest.mark.parametrize(
    "anchor, sources",
    [(2, ["a b", "a c"]), (-1, ["a b", "a c"]), ("zz", ["a"]), ("s0", ["a", "b"])],
)
def test_a_refusal_of_a_bad_anchor_is_accepted(anchor, sources):
    hyps = [Hypothesis.of(t, source="s0") for t in sources]
    for policy in (("abstain", 0.0, None, "keep_anchor", anchor), ("protect", ("a",), "flag", anchor)):
        engine = ("policy", "ROVER", "given", (policy,))
        assert fuzz.attempt("edits", hyps, engine)[0] == "refused", policy


def test_an_anchor_that_is_not_checked_does_not_excuse_an_error():
    hyps = [Hypothesis.of("a b")]
    assert not fuzz.anchor_refusal(hyps, ("policy", "ROVER", "given", (("abstain", 0.0, None, "mask", 9),)), ValueError("anchor 9 is not a source index"))
    assert not fuzz.anchor_refusal(hyps, ("policy", "ROVER", "given", (("protect", ("a",), "flag", 0),)), ValueError("anchor 0 is not a source index"))


def test_fit_classes_run_and_reach_unproposed_winners():
    rng = random.Random(3)
    ran, unproposed = set(), set()
    for _ in range(2500):
        kind, hyps, engine = fuzz.generate(random.Random(rng.randrange(2**62)))
        if engine[0] != "fit":
            continue
        try:
            result = fuzz.build_engine(engine, len(hyps)).combine(hyps)
        except ValueError:
            continue
        ran.add(engine[1])
        if engine[1] not in ("WeightedCharVote", "WeightedWordVote", "BAYCOM") and any("unproposed" in d.flags for d in result.decisions):  # they return a Selection
            unproposed.add(engine[1])
    assert ran == set(fuzz.FIT_CLASSES)
    assert {"TagPairROVER", "WPDVROVER", "WPDVContextROVER", "MemoryBasedROVER"} <= unproposed


def test_classes_that_need_confidences_and_times_mostly_run():
    rng = random.Random(4)
    counts = {"TimeROVER": [0, 0], "FrameROVER": [0, 0], "AvgConfidenceROVER": [0, 0], "ConfidenceSelect": [0, 0]}
    for _ in range(6000):
        kind, hyps, engine = fuzz.generate(random.Random(rng.randrange(2**62)))
        if engine[0] == "class" and engine[1] in counts:
            counts[engine[1]][fuzz.attempt(kind, hyps, engine)[0] == "ok"] += 1
    for name, (refused, ok) in counts.items():
        assert ok > 2 * refused, (name, refused, ok)


def test_fit_refusal_follows_the_training_data(monkeypatch):
    seeds = {flag: next(n for n in range(500) if fuzz.trained_disagreement(("fit", "IROVER", n, ("a", "b", "c")), 3) is flag)
             for flag in (True, False)}
    hyps = [Hypothesis.of("a b c")] * 3
    spec = ("fit", "IROVER", seeds[False], ("a", "b", "c"))
    assert fuzz.attempt("equal", hyps, spec) == ("refused", None, None)  # no slot of the training data has a disagreement
    spec = ("fit", "IROVER", seeds[True], ("a", "b", "c"))
    assert fuzz.attempt("equal", hyps, spec)[0] == "ok"

    def refuse(self, items, references):
        raise ValueError("no slot with disagreement and a reference word or a null")

    monkeypatch.setattr("pyrover.IROVER.fit", refuse)
    status, signature, _ = fuzz.attempt("equal", hyps, spec)
    assert status == "fail" and signature.startswith("ValueError")


def test_label_fit_refusal_needs_unequal_training_data(monkeypatch):
    def refuse(self, items, references):
        raise ValueError("item 0, source 0 has 3 tokens, the reference has 2")

    monkeypatch.setattr("pyrover.TagPairROVER.fit", refuse)
    spec = ("fit", "TagPairROVER", 1, ("a", "b"))
    assert not fuzz.train_unequal(spec, 2)
    status, signature, _ = fuzz.attempt("equal", [Hypothesis.of("a b")] * 2, spec)
    assert status == "fail" and signature.startswith("ValueError")


def test_a_named_anchor_works():
    hyps = [Hypothesis.of("a b", source="s0"), Hypothesis.of("a c", source="s1"), Hypothesis.of("a d", source="s2")]
    result = ROVER(policies=[Abstain(outcome="keep_anchor", anchor="s1")]).combine(hyps)
    assert result.text == "a c"
    assert [d.flags >= {"kept_anchor"} for d in result.decisions] == [False, True]
    Protect({"c": {"b"}}, "keep_anchor", anchor="s1")(result)


def test_merge_of_a_multi_item_step_and_a_multi_slot_step():
    net = Network([Hypothesis.of("a b c"), Hypothesis.of("x y z")])
    net.seed(0)
    net.merge(1, [Step((0, 2), (0, 1)), Step((2, 3), (1, 3))])
    assert [slot.cells for slot in net.slots] == [{0: (0,), 1: (0, 1)}, {0: (1, 2), 1: (2,)}]
    assert net.slots[0].weights == {"a": 1.0, Span(("x", "y")): 1.0}
    assert net.slots[1].weights == {Span(("b", "c")): 1.0, "z": 1.0}
    fuzz.check_network(net)


def test_split_step_joins_the_multi_token_cells_of_earlier_sources():
    net = Network([Hypothesis.of("a b c"), Hypothesis.of("x y z"), Hypothesis.of("d")])
    net.seed(0)
    net.merge(1, [Step((0, 2), (0, 1)), Step((2, 3), (1, 3))])
    net.merge(2, [Step((0, 1), (0, 2))])
    assert [slot.cells for slot in net.slots] == [{0: (0, 1, 2), 1: (0, 1, 2), 2: (0,)}]
    assert net.slots[0].weights == {Span(("a", "b", "c")): 1.0, Span(("x", "y", "z")): 1.0, "d": 1.0}
    fuzz.check_network(net)


def test_an_undocumented_error_is_a_failure():
    hyps = [Hypothesis.of("a b"), Hypothesis.of("a")]
    status, signature, _ = fuzz.attempt("random", hyps, ("policy", "ROVER", "given", (("abstain", 0.0, None, "keep_anchor", 9),)))
    assert status == "refused"  # an anchor outside the sources is a refusal of Abstain
    status, signature, _ = fuzz.attempt("random", [Hypothesis.of("a")], ("class", "NoSuchClass"))
    assert status == "fail" and signature.startswith("AttributeError")


def test_shrink_reduces_a_failure_to_one_source_and_one_token(monkeypatch):
    real = fuzz.attempt

    def attempt(kind, hyps, engine):
        if any(t.value == "x" for h in hyps for t in h.tokens):
            return "fail", "boom", "boom"
        return real(kind, hyps, engine)

    monkeypatch.setattr(fuzz, "attempt", attempt)
    hyps = [Hypothesis.of("a b c"), Hypothesis.of("a x c d", weight=2.0, source="q"), Hypothesis.of("b")]
    small = fuzz.shrink("random", hyps, ("class", "ROVER"), "boom")
    assert small == [Hypothesis((Token("x"),))]


def test_merge_of_a_step_with_several_items_and_several_slots():
    net = Network([Hypothesis.of("a b c"), Hypothesis.of("x y z")])
    net.seed(0)
    net.merge(1, [Step((0, 2), (0, 2)), Step((2, 3), (2, 3))])
    assert [slot.cells for slot in net.slots] == [{0: (0, 1), 1: (0, 1)}, {0: (2,), 1: (2,)}]
    fuzz.check_network(net)


ISRI = ("class", "ISRIVote")


def _rounds_of(sources):
    return ISRIVote().combine([Hypothesis.of(t) for t in sources])


def test_round_network_with_a_cut_region_is_accepted():
    result = _rounds_of(["xab", "x", "x"])  # the null candidate wins round 0 of the region: "b" is cut
    assert result.text == "x"
    assert [s.cells[0] for s in result.network.slots] == [(0,), (1,)]
    fuzz.check_result(result, ISRI)


def test_round_network_with_a_cut_at_the_end_and_in_the_middle_is_accepted():
    result = _rounds_of(["xabq", "xq", "xq"])
    assert [s.cells[0] for s in result.network.slots] == [(0,), (1,), (3,)]
    fuzz.check_result(result, ISRI)


def _emptied(monkeypatch, wanted):
    """The rounds of `ISRIVote`, with the cell of source 0 emptied in the slot `wanted(slots)` finds."""
    rounds = ISRIVote._rounds

    def plant(network):
        net, region_of = rounds(network)
        net.slots[wanted(net.slots, region_of)].cells[0] = ()
        net._reweigh()
        return net, region_of

    monkeypatch.setattr(ISRIVote, "_rounds", staticmethod(plant))


def test_an_emptied_cell_of_an_agreement_slot_is_a_violation(monkeypatch):  # plant M15
    _emptied(monkeypatch, lambda slots, region_of: 2)
    result = _rounds_of(["abcde"] * 3)
    with pytest.raises(fuzz.Violation, match="I2 cut"):
        fuzz.check_result(result, ISRI)


def test_an_emptied_cell_of_a_round_slot_is_a_violation(monkeypatch):  # plant M14
    _emptied(monkeypatch, lambda slots, region_of: next(j for j, r in enumerate(region_of) if r is not None) + 1)
    result = _rounds_of(["xazq", "xbwq", "xcvq"])
    with pytest.raises(fuzz.Violation, match="I2 cut"):
        fuzz.check_result(result, ISRI)


def test_an_emptied_cell_before_the_null_round_is_a_violation(monkeypatch):
    _emptied(monkeypatch, lambda slots, region_of: 0)
    result = _rounds_of(["xab", "x", "x"])
    with pytest.raises(fuzz.Violation, match="I2"):
        fuzz.check_result(result, ISRI)


def test_a_hang_is_shrunk_with_a_capped_number_of_attempts(monkeypatch):
    calls = []

    def always_hangs(kind, hyps, spec):
        calls.append(len(hyps))
        return "fail", "hang", "more than 20 s"

    monkeypatch.setattr(fuzz, "attempt", always_hangs)
    hyps = [Hypothesis.of("a b c") for _ in range(30)]
    small = fuzz.shrink("edits", hyps, ("policy", "ROVER", "given", ()), "hang")
    assert len(calls) == fuzz.HANG_ATTEMPTS == 8
    assert len(small) == 30 - 8


def test_another_failure_is_shrunk_without_the_cap(monkeypatch):
    calls = []

    def always_fails(kind, hyps, spec):
        calls.append(len(hyps))
        return "fail", "I1 other", "x"

    monkeypatch.setattr(fuzz, "attempt", always_fails)
    hyps = [Hypothesis.of("a b") for _ in range(20)]
    small = fuzz.shrink("edits", hyps, ("policy", "ROVER", "given", ()), "I1 other")
    assert len(calls) > fuzz.HANG_ATTEMPTS
    assert small == []


def _case():
    return "edits", [Hypothesis.of("a b"), Hypothesis.of("a c")], ("class", "ROVER")


def test_an_endless_loop_in_the_engine_is_stopped(monkeypatch):
    def loop(self, network):
        while True:
            pass

    monkeypatch.setattr(ROVER, "_decide", loop)
    monkeypatch.setattr(fuzz, "CASE_SECONDS", 1)
    assert fuzz.attempt(*_case()) == ("fail", "hang", "more than 1 s of CPU")


def test_time_that_passes_without_cpu_is_not_a_hang(monkeypatch):
    # a loaded machine gives a case more wall time than CPU time
    decide = ROVER._decide

    def waits(self, network):
        time.sleep(1.5)
        return decide(self, network)

    monkeypatch.setattr(ROVER, "_decide", waits)
    monkeypatch.setattr(fuzz, "CASE_SECONDS", 1)
    assert fuzz.attempt(*_case()) == ("ok", None, None)
