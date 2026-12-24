from __future__ import annotations

import random

import pytest

from pyrover import Hypothesis, ProgressiveAligner, ROVER, Token
from pyrover.network import Span
from pyrover.voting import (
    Candidate, ConfidenceVoter, FrequencyVoter, MinRiskVoter, build_candidates, rank, cell_conf, form,
)
from pyrover.sim import Channel, simulate
from helpers import lev


def src(words, confs, weight=1.0):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words, confs)], weight=weight)


def case_a():
    """Slot 1: b (s0, .9; s2, .5), x (s1, .4), None (s3)."""
    return ProgressiveAligner().build(
        [
            src("a b c".split(), [0.9, 0.9, 0.9]),
            src("a x c".split(), [0.9, 0.4, 0.9]),
            src("a b c".split(), [0.9, 0.5, 0.9]),
            src("a c".split(), [0.9, 0.9]),
        ]
    )


def scores(voter, net, slot=1):
    cands = build_candidates(net.slots[slot], net)
    voter.score(cands, net.slots[slot], net)
    return {c.key: c.score for c in cands}


def test_case_a_candidates_in_first_support_order():
    net = case_a()
    cands = build_candidates(net.slots[1], net)
    assert [(c.key, c.weight, c.sources) for c in cands] == [
        ("b", 2.0, (0, 2)),
        ("x", 1.0, (1,)),
        (None, 1.0, (3,)),
    ]


def test_frequency_case_a():
    s = scores(FrequencyVoter(), case_a())
    assert s == {"b": 0.5, "x": 0.25, None: 0.25}


def test_frequency_null_penalty():
    s = scores(FrequencyVoter(null_penalty=0.5), case_a())
    assert s[None] == pytest.approx(0.125, abs=1e-12)
    assert s["b"] == 0.5


@pytest.mark.parametrize("value", [0, "", False])
def test_a_falsy_value_does_not_get_the_null_penalty(value):
    (decision,) = ROVER(voter=FrequencyVoter(null_penalty=0.25)).combine([[value], [value], ["a"]]).decisions
    assert decision.tokens[0].value == value
    assert decision.score == pytest.approx(2 / 3)


def test_avg_confidence_case_a():
    s = scores(ConfidenceVoter("avg", alpha=0.2, null_conf=0.8), case_a())
    assert s["b"] == pytest.approx(0.2 * 0.5 + 0.8 * 0.7, abs=1e-12)  # 0.66
    assert s["b"] == pytest.approx(0.66, abs=1e-12)
    assert s["x"] == pytest.approx(0.37, abs=1e-12)
    assert s[None] == pytest.approx(0.69, abs=1e-12)


def test_max_confidence_case_a():
    s = scores(ConfidenceVoter("max", alpha=0.7, null_conf=0.6), case_a())
    assert s["b"] == pytest.approx(0.62, abs=1e-12)
    assert s["x"] == pytest.approx(0.295, abs=1e-12)
    assert s[None] == pytest.approx(0.355, abs=1e-12)


def test_null_conf_fraction_case_a():
    voter = ConfidenceVoter("max", alpha=0.7, null_conf_mode="fraction")
    assert scores(voter, case_a())[None] == pytest.approx(0.25, abs=1e-12)


def test_avg_confidence_is_weight_weighted():
    net = ProgressiveAligner().build(
        [src(["b"], [0.9], weight=3.0), src(["b"], [0.5], weight=1.0)]
    )
    s = scores(ConfidenceVoter("avg", alpha=0.0), net, slot=0)
    assert s["b"] == pytest.approx((3 * 0.9 + 1 * 0.5) / 4, abs=1e-12)


def test_missing_confidence_raises_unless_default():
    net = ProgressiveAligner().build([Hypothesis.of("a"), Hypothesis.of("a")])
    voter = ConfidenceVoter("avg", alpha=0.5)
    with pytest.raises(ValueError):
        scores(voter, net, slot=0)
    ok = scores(ConfidenceVoter("avg", alpha=0.5, default_conf=1.0), net, slot=0)
    assert ok["a"] == pytest.approx(0.5 * 1.0 + 0.5 * 1.0, abs=1e-12)


def test_null_cell_needs_no_confidence():
    net = ProgressiveAligner().build([Hypothesis.of("a"), Hypothesis.of("")])
    s = scores(ConfidenceVoter("avg", alpha=1.0, default_conf=0.5), net, slot=0)
    assert s == {"a": 0.5, None: 0.5}


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        ConfidenceVoter("median")
    with pytest.raises(ValueError):
        ConfidenceVoter("avg", null_conf_mode="x")


def test_min_risk_case_a():
    s = scores(MinRiskVoter(mbr=0.5, null_penalty=0.8), case_a())
    assert s["b"] == pytest.approx(-1.8, abs=1e-12)
    assert s["x"] == pytest.approx(-2.8, abs=1e-12)
    assert s[None] == pytest.approx(-3.0, abs=1e-12)


def test_min_risk_case_b():
    net = ProgressiveAligner().build(
        [Hypothesis.of(["cat"]), Hypothesis.of(["cat"]), Hypothesis.of(["cats"]), Hypothesis.of([])]
    )
    s = scores(MinRiskVoter(mbr=0.5, null_penalty=0.8), net, slot=0)
    assert s["cat"] == pytest.approx(-2.6, abs=1e-12)
    assert s["cats"] == pytest.approx(-4.0, abs=1e-12)
    assert s[None] == pytest.approx(-6.5, abs=1e-12)


def test_min_risk_custom_distance():
    net = case_a()
    voter = MinRiskVoter(mbr=1.0, null_penalty=1.0, distance=lambda a, b: 10.0)
    s = scores(voter, net)
    assert s["b"] == pytest.approx(-(1 * 10 + 1 * 10), abs=1e-12)


def test_rank_tie_chain_default_is_order():
    net = ProgressiveAligner().build([Hypothesis.of("b"), Hypothesis.of("a")])
    cands = build_candidates(net.slots[0], net)
    FrequencyVoter().score(cands, net.slots[0], net)
    assert [c.key for c in rank(cands, ("score", "weight", "order"), net)] == ["b", "a"]
    assert [c.key for c in rank(cands, ("score", "text"), net)] == ["a", "b"]


def test_rank_weight_breaks_equal_scores():
    net = ProgressiveAligner().build([Hypothesis.of("a"), Hypothesis.of("b")])
    cands = [Candidate("a", 1.0, (0,), 5.0), Candidate("b", 3.0, (1,), 5.0)]
    assert [c.key for c in rank(cands, ("score", "weight", "order"), net)] == ["b", "a"]


def test_rank_unknown_key_raises():
    net = ProgressiveAligner().build([Hypothesis.of("a")])
    with pytest.raises(ValueError):
        rank(build_candidates(net.slots[0], net), ("score", "colour"), net)


def test_tie_frequency_and_min_risk_length():
    net = ProgressiveAligner().build([Hypothesis.of("a"), Hypothesis.of("b")])
    cands = build_candidates(net.slots[0], net)
    voter = FrequencyVoter()
    voter.score(cands, net.slots[0], net)
    assert cands[0].score == cands[1].score
    assert [c.key for c in rank(cands, voter.tie_break, net)] == ["a", "b"]

    net = ProgressiveAligner().build([Hypothesis.of(["ab"]), Hypothesis.of(["c"])])
    voter = MinRiskVoter(tie_break=("score", "weight", "length", "text"))
    cands = build_candidates(net.slots[0], net)
    voter.score(cands, net.slots[0], net)
    assert [c.score for c in cands] == [-1.5, -1.5]
    assert [c.key for c in rank(cands, voter.tie_break, net)] == ["ab", "c"]
    # "c" first in merge order: the length key, not the order key, picked "ab"
    net = ProgressiveAligner().build([Hypothesis.of(["c"]), Hypothesis.of(["ab"])])
    cands = build_candidates(net.slots[0], net)
    voter.score(cands, net.slots[0], net)
    assert [c.key for c in rank(cands, voter.tie_break, net)] == ["ab", "c"]


def test_min_risk_mbr_zero_ranks_like_frequency():
    rng = random.Random(11)
    vocab = [f"w{i}" for i in range(6)]
    for _ in range(200):
        texts = [
            [rng.choice(vocab) for _ in range(rng.randint(0, 4))] for _ in range(rng.randint(2, 6))
        ]
        net = ProgressiveAligner().build([Hypothesis.of(t) for t in texts])
        for slot in net.slots:
            winners = []
            # With mbr = 0, risk(a) = W' - w'(a), so both voters order by w'(a); compare under one tie chain.
            for voter in (FrequencyVoter(0.8), MinRiskVoter(mbr=0.0, null_penalty=0.8)):
                cands = build_candidates(slot, net)
                voter.score(cands, slot, net)
                winners.append([c.key for c in rank(cands, ("score", "weight", "order"), net)])
            assert winners[0] == winners[1]


def test_min_risk_distance_is_character_edit_distance():
    rng = random.Random(5)
    words = ["".join(rng.choice("abc") for _ in range(rng.randint(0, 5))) for _ in range(60)]
    for a, b in zip(words, words[1:]):
        net = ProgressiveAligner().build([Hypothesis.of([a] if a else []), Hypothesis.of([b] if b else [])])
        # two candidates (or one): risk(a) = w'(b) * (1 - mbr + mbr * d), mbr = 1 isolates d
        slot = net.slots[0] if net.slots else None
        if slot is None or len(slot.weights) < 2:
            continue
        s = scores(MinRiskVoter(mbr=1.0, null_penalty=1.0), net, slot=0)
        assert s[a or None] == -lev(a, b)
        assert s[b or None] == -lev(a, b)


def test_property_decisions_on_simulated_cases():
    from pyrover import ROVER

    rng = random.Random(3)
    vocab = [f"w{i}" for i in range(40)]
    for case in range(200):
        n = rng.randint(3, 7)
        reference = [rng.choice(vocab) for _ in range(rng.randint(5, 25))]
        channels = []
        for _ in range(n):
            rate = rng.uniform(0.05, 0.3)
            channels.append(Channel(rate * 0.6, rate * 0.2, rate * 0.2, "informative"))
        out = simulate(reference, channels, vocab, seed=case)
        hyps = [
            Hypothesis.of([Token(v, conf=c) for v, c in zip(items, confs)])
            for items, confs in out
        ]
        result = ROVER().combine(hyps)
        for d in result.decisions:
            slot = result.network.slots[d.index]
            assert d.key in slot.weights
            assert d.candidates[0].key == d.key
            assert 0 < d.agreement <= 1
        want = [t.value for d in result.decisions for t in d.tokens]
        assert result.values == want
        assert want == [d.key for d in result.decisions if d.key is not None]


def test_min_risk_default_tie_chain():
    assert MinRiskVoter().tie_break == ("score", "vote_weight", "length", "text")


def test_min_risk_tie_uses_the_penalised_null_weight():
    # Slot 3: "nero" W 1, null W 2 -> w' 1. Both risks are 1 * (0.5 + 0.5 * 4) = 2.5, and w' ties at 1,
    # so the longer form wins. With the raw weight 2 the null would win.
    from pyrover import MinRiskROVER

    assert MinRiskROVER(mbr=0.5, null_penalty=0.5).combine(["il gatto", "il gatto nero"], weights=[2, 1]).text == "il gatto nero"


def test_confidence_voter_reads_no_confidence_at_alpha_one():
    net = ProgressiveAligner().build([Hypothesis.of("a b"), Hypothesis.of("a c")])
    cands = build_candidates(net.slots[1], net)
    ConfidenceVoter("avg", alpha=1.0).score(cands, net.slots[1], net)
    assert [c.score for c in cands] == [0.5, 0.5]


def test_form_of_a_span_joins_with_one_space():
    assert form(Span(("a", "b"))) == "a b"
    assert form(None) == "" and form(7) == "7"


def test_cell_confidence_is_the_mean_of_its_tokens():
    # A merge move puts "a b" (confs 0.2 and 0.6) into the slot of "ab": the cell confidence is 0.4, not the max 0.6.
    from helpers import SpanCost

    net = ProgressiveAligner(cost=SpanCost()).build(
        [Hypothesis.of([Token("ab", conf=1.0)]), Hypothesis.of([Token("a", conf=0.2), Token("b", conf=0.6)])]
    )
    assert net.slots[0].cells[1] == (0, 1)
    assert abs(cell_conf(net, net.slots[0], 1, 0.0, None) - 0.4) < 1e-12


def test_min_risk_scores_hand_built_candidates():
    # w' = a 1, b 3, None 0.5 * 0.8 = 0.4; every distance is 1, so risk = sum of the other w'.
    net = ProgressiveAligner().build([Hypothesis.of(t) for t in ["a", "b", "b", "b"]])
    candidates = [Candidate("a", 1.0, (0,)), Candidate("b", 3.0, (1, 2, 3)), Candidate(None, 0.5, (0,))]
    MinRiskVoter().score(candidates, net.slots[0], net)
    assert [c.score for c in candidates] == pytest.approx([-3.4, -1.4, -4.0], abs=1e-12)


def test_hand_built_candidate_vote_weight_defaults_to_weight():
    net = ProgressiveAligner().build([Hypothesis.of(t) for t in ["a", "b", "b", "b"]])
    candidates = [Candidate("a", 1.0, (0,)), Candidate("b", 3.0, (1, 2, 3))]
    FrequencyVoter().score(candidates, net.slots[0], net)
    assert [c.vote_weight for c in candidates] == [1.0, 3.0]
    assert [c.key for c in rank(candidates, ("vote_weight",), net)] == ["b", "a"]


@pytest.mark.parametrize("mbr", [-0.1, 1.5, float("nan")])
def test_min_risk_voter_rejects_mbr_outside_zero_to_one(mbr):
    with pytest.raises(ValueError, match="mbr"):
        MinRiskVoter(mbr)
