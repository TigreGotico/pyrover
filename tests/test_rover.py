from __future__ import annotations

import random

import pytest

from pyrover import (
    ROVER, AvgConfidenceROVER, Hypothesis, MaxConfidenceROVER, MinRiskROVER, ProgressiveAligner, SCTKROVER, Token,
    WeightedROVER, wer,
)
from pyrover.voting import ConfidenceVoter, FrequencyVoter
from pyrover.sim import Channel, simulate


def case_a_sources():
    return [
        Hypothesis.of([Token(w, conf=c) for w, c in zip(ws.split(), cs)])
        for ws, cs in [
            ("a b c", [0.9, 0.9, 0.9]),
            ("a x c", [0.9, 0.4, 0.9]),
            ("a b c", [0.9, 0.5, 0.9]),
            ("a c", [0.9, 0.9]),
        ]
    ]


def test_case_d_majority():
    assert ROVER()(["the cat sat", "the cat sad", "a cat sat"]) == "the cat sat"


def test_frequency_decision_case_a():
    result = ROVER().combine(case_a_sources())
    d = result.decisions[1]
    assert d.key == "b"
    assert d.score == 0.5
    assert d.margin == pytest.approx(0.25, abs=1e-12)
    assert d.agreement == 0.5
    assert [c.key for c in d.candidates] == ["b", "x", None]
    assert d.cells == {0: (1,), 1: (1,), 2: (1,), 3: ()}
    assert d.flags == set()
    assert result.values == ["a", "b", "c"]
    assert result.text == "a b c"


def test_avg_confidence_class_picks_null():
    result = AvgConfidenceROVER().combine(case_a_sources())
    d = result.decisions[1]
    assert d.key is None and d.tokens == ()
    assert d.score == pytest.approx(0.69, abs=1e-12)
    assert d.margin == pytest.approx(0.69 - 0.66, abs=1e-12)
    assert len(result.decisions) == 3
    assert result.values == ["a", "c"]


def test_max_confidence_class():
    d = MaxConfidenceROVER().combine(case_a_sources()).decisions[1]
    assert d.key == "b"
    assert d.score == pytest.approx(0.62, abs=1e-12)


def test_sctk_methods():
    # meth1: the mean of b is .7, so b = .1 + .56 = .66 and null = .05 + .64 = .69
    meth1 = SCTKROVER(method="meth1", alpha=0.2, null_conf=0.8)
    assert meth1.combine(case_a_sources()).decisions[1].key is None
    d = SCTKROVER(method="maxconf", alpha=0.7, null_conf=0.6).combine(case_a_sources()).decisions[1]
    assert d.key == "b" and d.score == pytest.approx(0.62, abs=1e-12)
    # maxconfa: null confidence is the null fraction 0.25; b = 0.7*.5 + .3*.9 = .62
    result = SCTKROVER(method="maxconfa", alpha=0.7).combine(case_a_sources())
    cands = {c.key: c.score for c in result.decisions[1].candidates}
    assert cands[None] == pytest.approx(0.25, abs=1e-12)
    assert cands["b"] == pytest.approx(0.62, abs=1e-12)


def test_sctk_defaults_alpha_one_is_frequency():
    # alpha 1.0 and null_conf 0.0: the score is the vote share; the confidences enter with weight 0
    result = SCTKROVER().combine(case_a_sources())
    assert [round(c.score, 12) for c in result.decisions[1].candidates] == [0.5, 0.25, 0.25]
    assert result.text == "a b c"


def test_sctk_unknown_method_names_allowed():
    with pytest.raises(ValueError) as err:
        SCTKROVER(method="oracle")
    for name in ("meth1", "avgconf", "maxconf", "maxconfa"):
        assert name in str(err.value)


def test_min_risk_class_case_a():
    d = MinRiskROVER().combine(case_a_sources()).decisions[1]
    assert d.key == "b"
    assert d.score == pytest.approx(-1.8, abs=1e-12)
    assert d.margin == pytest.approx(1.0, abs=1e-12)


def test_weighted_rover_weights_decide():
    out = WeightedROVER([1, 1, 3])(["a", "a", "b"])
    assert out == "b"
    assert WeightedROVER([1, 1, 1])(["a", "a", "b"]) == "a"


def test_weighted_rover_null_penalty():
    assert WeightedROVER([1, 1], null_penalty=0.5)(["a", ""]) == "a"
    assert WeightedROVER([1, 1], null_penalty=1.0)(["a", ""]) == "a"  # tie: first in merge order
    assert WeightedROVER([1, 1], null_penalty=1.0)(["", "a"]) == ""


def test_tie_flag_and_winner():
    d = ROVER().combine(["a", "b"]).decisions[0]
    assert d.key == "a" and "tie" in d.flags and d.margin == 0.0


def test_single_candidate_has_no_margin():
    d = ROVER().combine(["a", "a"]).decisions[0]
    assert d.margin is None and d.agreement == 1.0 and "tie" not in d.flags


def test_case_e_tokens_from_supporter_with_times():
    plain = Hypothesis.of("a b")
    timed = Hypothesis.of([Token("a", 0.0, 0.5), Token("b", 0.5, 1.0)])
    result = ROVER().combine([plain, timed])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [
        ("a", 0.0, 0.5),
        ("b", 0.5, 1.0),
    ]


def test_tokens_by_weight_then_merge_order_without_times():
    heavy = Hypothesis.of([Token("a", conf=0.1)], weight=2.0)
    light = Hypothesis.of([Token("a", conf=0.9)], weight=1.0)
    assert ROVER().combine([light, heavy]).tokens[0].conf == 0.1
    assert ROVER().combine([light, light]).tokens[0].conf == 0.9


def test_case_f_weight_levels():
    hyps = [Hypothesis.of("a", weight=1.0), Hypothesis.of("b", weight=2.0)]
    assert ROVER()(hyps) == "b"  # Hypothesis.weight
    assert ROVER(weights=[3, 1])(hyps) == "a"  # constructor over Hypothesis.weight
    assert ROVER(weights=[3, 1])(hyps, weights=[1, 4]) == "b"  # combine over constructor
    assert ROVER(weights=[3, 1]).combine(hyps, weights=[1, 4]).decisions[0].agreement == 0.8


def test_case_g_normalizer():
    def lower(t):
        return Token(t.value.lower(), t.start, t.end, t.conf)

    assert ROVER(normalizer=lower)(["A b", "a B"]) == "a b"
    assert ROVER()(["A b", "a B"]) == "A b"
    # given forms are kept without a normalizer: the candidates differ
    assert len(ROVER().combine(["A b", "a B"]).decisions[0].candidates) == 2
    assert len(ROVER(normalizer=lower).combine(["A b", "a B"]).decisions[0].candidates) == 1


def test_case_h_missing_confidence():
    with pytest.raises(ValueError):
        AvgConfidenceROVER()(["a b", "a b"])
    assert AvgConfidenceROVER(default_conf=1.0)(["a b", "a b"]) == "a b"


def test_detokenizer_and_tokenizer():
    r = ROVER(tokenizer=list, detokenizer="".join)
    assert r(["abc", "abd", "abc"]) == "abc"


def test_result_text_uses_str_of_values():
    assert ROVER()([[1, 2], [1, 2]]) == "1 2"


def test_policies_run_in_order_on_the_result():
    seen = []

    def first(result):
        seen.append(("first", len(result.decisions)))
        result.decisions[0].flags.add("guarded")

    def second(result):
        seen.append(("second", "guarded" in result.decisions[0].flags))

    result = ROVER(policies=[first, second]).combine(["a b", "a b"])
    assert seen == [("first", 2), ("second", True)]
    assert "guarded" in result.decisions[0].flags


def test_align_and_vote_are_the_two_halves_of_combine():
    r = ROVER()
    net = r.align(["a b", "a c", "a b"])
    assert r.vote(net).text == r.combine(["a b", "a c", "a b"]).text == "a b"


def test_empty_sources():
    assert ROVER()(["", ""]) == ""


def test_custom_voter_and_aligner_are_used():
    from pyrover import ProgressiveAligner

    aligner = ProgressiveAligner(order="weight")
    r = ROVER(voter=ConfidenceVoter("avg", alpha=1.0), aligner=aligner)
    assert r.voter.alpha == 1.0 and r.aligner is aligner
    assert isinstance(ROVER().voter, FrequencyVoter)


def test_approximate_flag_follows_network():
    result = ROVER().combine(["a", "b"])
    assert not result.network.approximate
    assert all("approximate" not in d.flags for d in result.decisions)


@pytest.mark.parametrize("seeds", [4, pytest.param(20, marks=pytest.mark.slow)])
def test_rover_beats_mean_source_wer_in_every_seed(seeds):
    # 500 reference tokens per seed, voted as 20 segments of 25 tokens, scored at corpus level.
    vocab = [f"w{i}" for i in range(60)]
    channel = Channel(substitution=0.06, deletion=0.02, insertion=0.02, confidence="informative")
    numbers = []
    for seed in range(seeds):
        rng = random.Random(seed)
        references, combined, by_source = [], [], [[] for _ in range(5)]
        for segment in range(20):
            reference = [rng.choice(vocab) for _ in range(25)]
            out = simulate(reference, [channel] * 5, vocab, seed=seed * 100 + segment)
            references.append(reference)
            combined.append(ROVER().combine([items for items, _ in out]).values)
            for k, (items, _) in enumerate(out):
                by_source[k].append(items)
        mean_source = sum(wer(references, s) for s in by_source) / len(by_source)
        numbers.append((wer(references, combined), mean_source))
    assert all(r < m for r, m in numbers), numbers


def test_weighted_rover_null_penalty_decides_a_tie():
    # One empty source and one "a": W(None) = W(a) = 1. With penalty 1 the tie goes to the first source (null).
    assert WeightedROVER([1, 1], null_penalty=1.0)(["", "a"]) == ""
    assert WeightedROVER([1, 1], null_penalty=0.5)(["", "a"]) == "a"


def test_frequency_penalty_is_applied_before_the_division():
    # Slot 1: x has W 3, None has W 2; with penalty 1.5 both score exactly 3/10, so x wins on weight and the slot is a tie.
    texts = ["a x c"] * 3 + ["a c"] * 2 + [f"a y{i} c" for i in range(5)]
    result = ROVER(voter=FrequencyVoter(null_penalty=1.5)).combine(texts)
    assert result.text == "a x c"
    assert "tie" in result.decisions[1].flags


def test_max_confidence_rover_defaults():
    # Fiscus 1997 section 2.2.3: alpha 0.7, Conf(@) 0.6. Case A: None scores 0.7 * 0.25 + 0.3 * 0.6 = 0.355.
    sources = [
        Hypothesis.of([Token(w, conf=c) for w, c in zip(ws.split(), cs)])
        for ws, cs in [("a b c", [0.9] * 3), ("a x c", [0.9, 0.4, 0.9]), ("a b c", [0.9, 0.5, 0.9]), ("a c", [0.9] * 2)]
    ]
    scores = {c.key: c.score for c in MaxConfidenceROVER().combine(sources).decisions[1].candidates}
    assert abs(scores[None] - 0.355) < 1e-12


def test_min_risk_rover_default_mbr():
    # mbr 0.5, null_penalty 0.8 on "cat" (W 2), "cats" (W 1), None (W 1): risks 2.6, 4.0, 6.5.
    result = MinRiskROVER().combine(["cat", "cat", "cats", ""])
    scores = {c.key: c.score for c in result.decisions[0].candidates}
    assert [scores["cat"], scores["cats"], scores[None]] == pytest.approx([-2.6, -4.0, -6.5], abs=1e-12)


def test_output_tokens_need_times_on_every_token_of_the_cell():
    # Source 0 has a time on one of its two merged tokens only, so its form ("a", "b") has no times:
    # the tokens stay and the span of source 1 is shared between them.
    from helpers import SpanCost

    partial = Hypothesis.of([Token("a", 0.0, 0.5), Token("b")])
    full = Hypothesis.of([Token("ab", 1.0, 2.0)])
    rover = ROVER(aligner=ProgressiveAligner(cost=SpanCost(), key=lambda v: "".join(v) if v else None))
    d = rover.combine([partial, full]).decisions[0]
    assert d.tokens == (Token("a", 1.0, 1.5), Token("b", 1.5, 2.0))
    assert d.flags == {"time_borrowed"}


def test_output_tokens_need_an_end_time_too():
    # Source 0 has a start but no end, so it is not timed: source 1 gives the tokens.
    d = ROVER().combine([Hypothesis.of([Token("a", 0.0, None)]), Hypothesis.of([Token("a", 1.0, 2.0)])]).decisions[0]
    assert d.tokens == (Token("a", 1.0, 2.0),)
