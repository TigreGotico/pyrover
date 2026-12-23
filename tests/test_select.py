from __future__ import annotations

import itertools
import math
import os
import random
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

import pyrover
from pyrover import (
    ConfidenceSelect, ConfusionNetworkCombination, ConsensusMT, MultiSkeletonMT, Hypothesis, HybridSelect,
    MajoritySelect, MBRSelect, NBestList, NBestROVER, OracleROVER, OracleSelect, ProgressiveAligner, ROVER, Selection, WeightedAverageSelect,
    WeightedSumSelect, SequenceMajorityVoting, SequenceMaximumSimilarity, SplitMergeROVER, Token, WeightedROVER,
    WPDVWordROVER, describe,
)
from pyrover.selection import Select
from pyrover.voting import FrequencyVoter

ROOT = Path(__file__).resolve().parent.parent

FIG1 = ["A B C", "A D X", "A D Y"]  # Figure 1 of xu2011, with the probabilities 0.4, 0.3, 0.3
FIG1_WEIGHTS = [4, 3, 3]


def levenshtein(a, b):
    """Two-row edit distance of the test, independent of pyrover.metrics."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# --- MBRSelect, xu2011 Eq. (3) and (4) ---


def test_mbr_figure_1_scores_and_choice():
    # Risks, weights 4/10, 3/10, 3/10; every pair of different words differs as written:
    #   L(ABC, ADX) = L(ABC, ADY) = 2, L(ADX, ADY) = 1.
    #   R(ABC) = (3*2 + 3*2) / 10 = 1.2;  R(ADX) = (4*2 + 3*1) / 10 = 1.1;  R(ADY) = 1.1.
    sel = MBRSelect().combine(FIG1, weights=FIG1_WEIGHTS)
    assert sel.scores == pytest.approx((-1.2, -1.1, -1.1), abs=1e-12)
    assert sel.index == 1  # the tie of ADX and ADY goes to the first source
    assert sel.text == "A D X"
    assert sel.score == sel.scores[1]


def test_mbr_figure_1_the_best_word_string_is_in_no_source():
    # Expected word errors of "A D C" (no source): 0.4*1 + 0.3*1 + 0.3*1 = 1.0, below 1.1.
    # WeightedROVER builds it; a selection can only return one of the sources.
    assert WeightedROVER(weights=FIG1_WEIGHTS)(FIG1) == "A D C"
    assert MBRSelect()(FIG1, weights=FIG1_WEIGHTS) in FIG1


def test_mbr_the_weights_change_the_choice():
    # a = "x y", b = "x z", c = "q r"; L(a,b) = 1, L(a,c) = L(b,c) = 2.
    # Weights 1, 1, 1: R(a) = (1 + 2)/3 = 1, R(b) = 1, R(c) = 4/3 -> tie a, b -> first, a.
    # Weights 1, 3, 1: R(a) = (3*1 + 2)/5 = 1.0, R(b) = (1 + 2)/5 = 0.6 -> b.
    texts = ["x y", "x z", "q r"]
    assert MBRSelect()(texts) == "x y"
    assert MBRSelect()(texts, weights=[1, 3, 1]) == "x z"


def test_mbr_a_caller_distance_is_called_with_the_hypothesis_first():
    # L(a, b) = number of tokens of a (so L(a, b) != L(b, a)); sources "x", "y y", "z z z", weights 1.
    # R("x") = 2 + 3 = ... values: R(W) = (L(W,W1) + L(W,W2) + L(W,W3)) / 3 with L(W, W) = 0 and L = len(W) otherwise:
    #   R("x") = (0 + 1 + 1)/3 = 2/3, R("y y") = (2 + 0 + 2)/3 = 4/3, R("z z z") = 6/3 = 2.
    calls = []

    def distance(a, b):
        calls.append((tuple(a), tuple(b)))
        return len(a)

    sel = MBRSelect(distance=distance).combine(["x", "y y", "z z z"])
    assert sel.scores == pytest.approx((-2 / 3, -4 / 3, -2.0), abs=1e-12)
    assert sel.index == 0
    assert len(calls) == 6 and len(set(calls)) == 6  # each ordered pair of different sources once
    assert (("x",), ("y", "y")) in calls and (("y", "y"), ("x",)) in calls


def test_mbr_the_default_distance_is_computed_once_for_each_pair(monkeypatch):
    import pyrover.selection as module

    calls = []
    real = module.edit_counts

    def counting(a, b, **kwargs):
        calls.append((tuple(a), tuple(b)))
        return real(a, b, **kwargs)

    monkeypatch.setattr(module, "edit_counts", counting)
    MBRSelect()(["a b", "a c", "d", "a b"])
    assert len(calls) == 6  # 4 sources: 6 unordered pairs


def test_mbr_random_cases_match_a_brute_force_risk():
    rng = random.Random(11)
    for _ in range(300):
        n = rng.randint(1, 5)
        words = [[rng.choice("abc") for _ in range(rng.randint(0, 8))] for _ in range(n)]
        weights = [rng.randint(1, 3) for _ in range(n)]
        risk = [
            Fraction(sum(w * levenshtein(a, b) for b, w in zip(words, weights)), sum(weights)) for a in words
        ]
        want = min(range(n), key=lambda i: (risk[i], -weights[i], i))
        sel = MBRSelect().combine(words, weights=weights)
        assert sel.index == want, (words, weights)
        assert sel.scores == pytest.approx([-float(r) for r in risk], abs=1e-12)


# --- MajoritySelect, wang2022 ---


def test_majority_planted_majority():
    # Answers 42, 42, 17, 42, 9 with weights 1: the score of 42 is 3/5 = 0.6, of 17 and 9 1/5 = 0.2.
    sel = MajoritySelect().combine(["42", "42", "17", "42", "9"])
    assert sel.scores == pytest.approx((0.6, 0.6, 0.2, 0.6, 0.2), abs=1e-12)
    assert sel.index == 0 and sel.text == "42"


def test_weighted_sum_reverses_the_majority():
    # 42 (x3) has weight 1 + 1 + 1 = 3; 17 has 5; total 8: 3/8 against 5/8.
    sel = WeightedSumSelect().combine(["42", "42", "17", "42"], weights=[1, 1, 5, 1])
    assert sel.scores == pytest.approx((3 / 8, 3 / 8, 5 / 8, 3 / 8), abs=1e-12)
    assert sel.text == "17" and sel.index == 2


def test_majority_key_parses_the_last_token():
    # keys: 4, 4, 5, 4 ("so 4", "four 4"...) -> 4 has 3/4.
    def last(h):
        return h.tokens[-1].value

    sel = MajoritySelect(key=last).combine(["so 4", "that is 4", "5", "it is 4 ok 4"])
    assert sel.scores == (0.75, 0.75, 0.25, 0.75)
    assert sel.index == 0


def test_majority_a_none_key_takes_no_part_and_stays_in_the_divisor():
    # keys "4", None, "4", "5": weights 1 each, divisor 4: 2/4 = 0.5, None, 0.5, 1/4.
    def number(h):
        v = h.tokens[-1].value if h.tokens else None
        return v if v.isdigit() else None

    sel = MajoritySelect(key=number).combine(["4", "no idea", "4", "5"])
    assert sel.scores == (0.5, None, 0.5, 0.25)
    assert sel.index == 0


def test_weighted_sum_a_none_key_with_a_big_weight_never_wins():
    sel = WeightedSumSelect(key=lambda h: None if h.tokens[0].value == "x" else h.tokens[0].value).combine(
        ["x", "a", "b"], weights=[100, 1, 1]
    )
    assert sel.index == 1  # a and b tie at 1/102; the weights are equal; the first wins
    assert sel.scores[0] is None


def test_majority_all_none_raises():
    with pytest.raises(ValueError):
        MajoritySelect(key=lambda h: None).combine(["a", "b"])


def test_the_majority_gives_each_source_one_vote():
    for vote in (lambda: MajoritySelect(weights=[1, 2]), lambda: MajoritySelect().combine(["a", "b"], weights=[1, 2])):
        with pytest.raises(TypeError, match="MajoritySelect takes no weights: each source has one vote"):
            vote()
    sel = MajoritySelect().combine([Hypothesis.of("a"), Hypothesis.of("b", weight=9), Hypothesis.of("a")])
    assert (sel.text, sel.scores) == ("a", pytest.approx((2 / 3, 1 / 3, 2 / 3)))


def test_the_majority_matches_the_word_vote_of_the_thesis():
    # preiss2022, p. 15: the prediction that occurs most often, and the first maximum on a tie
    rng = random.Random(12)
    for _ in range(500):
        texts = [rng.choice(["a", "b", "a b", ""]) for _ in range(rng.randint(1, 7))]
        most = max(texts.count(text) for text in texts)
        want = next(i for i, text in enumerate(texts) if texts.count(text) == most)
        sel = MajoritySelect().combine(texts)
        assert (sel.index, sel.score) == (want, pytest.approx(most / len(texts)))


def test_the_average_matches_avgprob_of_the_thesis():
    # preiss2022, p. 16: the mean confidence of the equal predictions, and the best mean wins
    rng = random.Random(13)
    differs = 0
    for _ in range(1000):
        texts = [rng.choice(["a", "b", "a b"]) for _ in range(rng.randint(1, 7))]
        confidences = [Fraction(rng.randint(1, 1000), 1000) for _ in texts]
        mean = {}
        for text in texts:
            own = [c for other, c in zip(texts, confidences) if other == text]
            mean[text] = sum(own) / len(own)
        best = max(mean.values())
        if list(mean.values()).count(best) > 1:
            continue  # the tie rule has its own test in test_llm.py
        sel = WeightedAverageSelect().combine(texts, weights=[float(c) for c in confidences])
        assert mean[sel.text] == best
        assert sel.scores == pytest.approx([float(mean[text]) for text in texts])
        differs += sel.text != texts[confidences.index(max(confidences))]  # MaxProb
    assert differs > 50


# --- SequenceMajorityVoting and SequenceMaximumSimilarity, li2019 sections 3.1 and 3.2 ---

VEC = {"a": (1.0, 0.0), "b": (0.0, 1.0), "c": (2.0, 1.0), "d": (-1.0, 1.0)}


def embed(h):
    return VEC[h.tokens[0].value]


def test_embedding_mean_and_sum_choose_different_answers():
    # Vectors a=(1,0) b=(0,1) c=(2,1) d=(-1,1); the weights are 1.
    # mean = (2, 3)/4 = (0.5, 0.75), |mean| = sqrt(0.8125) = 0.90139.
    #   cos(a,mean) = 0.5/0.90139 = 0.5547; cos(b,mean) = 0.75/0.90139 = 0.8321;
    #   cos(c,mean) = 1.75/(2.23607*0.90139) = 0.8682; cos(d,mean) = 0.25/(1.41421*0.90139) = 0.1961 -> c.
    # sum of cos with the others: a: 0 + 2/sqrt5 - 1/sqrt2 = 0.8944 - 0.7071 = 0.1873;
    #   b: 0 + 1/sqrt5 + 1/sqrt2 = 0.4472 + 0.7071 = 1.1543;
    #   c: 0.8944 + 0.4472 + (-2+1)/(sqrt5*sqrt2) = 1.3416 - 0.3162 = 1.0254;
    #   d: -0.7071 + 0.7071 - 0.3162 = -0.3162 -> b.
    mean = SequenceMajorityVoting(embed).combine(["a", "b", "c", "d"])
    total = SequenceMaximumSimilarity(embed).combine(["a", "b", "c", "d"])
    assert mean.scores == pytest.approx((0.5547, 0.8321, 0.8682, 0.1961), abs=1e-4)
    assert total.scores == pytest.approx((0.1873, 1.1543, 1.0254, -0.3162), abs=1e-4)
    assert (mean.text, total.text) == ("c", "b")


def test_with_vectors_of_length_1_the_two_embedding_classes_choose_the_same_source():
    # v . (u1 + ... + un) / (n |mean|) is the cosine to the mean, and v . (u1 + ... + un) - 1 is the sum over the others
    rng = random.Random(4)
    for _ in range(300):
        n = rng.randint(2, 6)
        vectors = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(n)]
        vectors = [[x / math.hypot(*v) for x in v] for v in vectors]
        mean, total = (cls(lambda h: vectors[h.tokens[0].value]).combine([[i] for i in range(n)])
                       for cls in (SequenceMajorityVoting, SequenceMaximumSimilarity))
        length = math.hypot(*(sum(column) for column in zip(*vectors)))
        assert mean.index == total.index
        assert mean.scores == pytest.approx([(s + 1) / length for s in total.scores])


def test_embedding_mean_is_weighted_by_the_source_weights():
    # Weights 1, 1, 1, 20: mean = (1 + 0 + 2 - 20, 0 + 1 + 1 + 20)/23 = (-17, 22)/23, |(-17, 22)| = sqrt(773).
    # cos(b, mean) = 22/sqrt(773) = 0.7913 (b is the choice with weights 1); cos(d, mean) = 39/(sqrt2*sqrt(773)) = 0.9918.
    sel = SequenceMajorityVoting(embed).combine(["a", "b", "c", "d"], weights=[1, 1, 1, 20])
    assert sel.text == "d"
    assert sel.scores[1] == pytest.approx(22 / math.sqrt(773), abs=1e-12)
    assert sel.scores[3] == pytest.approx(39 / math.sqrt(1546), abs=1e-12)


def test_embedding_sum_is_weighted_by_the_other_source():
    # Two vectors a=(1,0), b=(0,1), c=(1,1): weights 1, 1, 4.
    # a: 1*0 + 4*cos(a,c) = 4*0.70711 = 2.8284; b: 2.8284; c: 1*0.70711 + 1*0.70711 = 1.4142 -> a (first of the tie).
    # Then weights 1, 2, 4: b gets 4*0.70711 = 2.8284 and a gets 2.8284, but c: 0.70711 + 2*0.70711 = 2.1213.
    vec = {"a": (1, 0), "b": (0, 1), "c": (1, 1)}
    sel = SequenceMaximumSimilarity(lambda h: vec[h.tokens[0].value]).combine(["a", "b", "c"], weights=[1, 1, 4])
    assert sel.scores == pytest.approx((4 / math.sqrt(2), 4 / math.sqrt(2), 2 / math.sqrt(2)), abs=1e-12)
    assert sel.text == "a"
    sel = SequenceMaximumSimilarity(lambda h: vec[h.tokens[0].value]).combine(["a", "b", "c"], weights=[1, 2, 4])
    assert sel.scores == pytest.approx((4 / math.sqrt(2), 4 / math.sqrt(2), 3 / math.sqrt(2)), abs=1e-12)


def test_embedding_a_zero_vector_has_similarity_zero_with_everything():
    vec = {"z": (0.0, 0.0), "a": (1.0, 0.0), "b": (1.0, 0.0)}
    sel = SequenceMaximumSimilarity(lambda h: vec[h.tokens[0].value]).combine(["z", "a", "b"])
    # z: 0 + 0; a: 0 (with z) + 1 (with b); b: 1.
    assert sel.scores == (0.0, 1.0, 1.0)
    sel = SequenceMajorityVoting(lambda h: vec[h.tokens[0].value]).combine(["z", "z"])
    assert sel.scores == (0.0, 0.0)  # the mean is a zero vector too


def test_embedding_unequal_lengths_and_bad_values_raise():
    for cls in (SequenceMajorityVoting, SequenceMaximumSimilarity):
        with pytest.raises(ValueError, match="embedding of source 1 has 2 values, source 0 has 1"):
            cls(lambda h: (1.0,) if h.tokens[0].value == "a" else (1.0, 0.0)).combine(["a", "b"])
        with pytest.raises(ValueError, match="embedding of source 0 has a value that is not a finite number"):
            cls(lambda h: (math.nan, 1.0)).combine(["a", "b"])


def test_embedding_one_source_sum_score_is_zero():
    assert SequenceMaximumSimilarity(embed).combine(["a"]).scores == (0.0,)


# --- ConfidenceSelect ---


def conf_source(pairs, **kwargs):
    return Hypothesis.of([Token(w, conf=c) for w, c in pairs], **kwargs)


def test_confidence_mean_confidence_times_weight():
    # (0.9 + 0.5)/2 = 0.7; (0.8 + 0.8)/2 = 0.8; weights 1 -> second.
    a = conf_source([("x", 0.9), ("y", 0.5)])
    b = conf_source([("x", 0.8), ("z", 0.8)])
    sel = ConfidenceSelect().combine([a, b])
    assert sel.scores == pytest.approx((0.7, 0.8), abs=1e-12)
    assert sel.index == 1
    # weights 2 and 1: 1.4 against 0.8 -> first.
    sel = ConfidenceSelect().combine([a, b], weights=[2, 1])
    assert sel.scores == pytest.approx((1.4, 0.8), abs=1e-12)
    assert sel.index == 0


def test_confidence_default_conf_and_the_error_that_names_the_source():
    a = Hypothesis.of([Token("x", conf=0.9), Token("y")], source="sysA")
    b = conf_source([("x", 0.6)], source="sysB")
    with pytest.raises(ValueError, match="sysA"):
        ConfidenceSelect().combine([a, b])
    # default 0.3 for y: (0.9 + 0.3)/2 = 0.6, against 0.6: tie, equal weights -> first.
    sel = ConfidenceSelect(default_conf=0.3).combine([a, b])
    assert sel.scores == pytest.approx((0.6, 0.6), abs=1e-12)
    assert sel.index == 0
    sel = ConfidenceSelect(default_conf=0.2).combine([a, b])
    assert sel.scores == pytest.approx((0.55, 0.6), abs=1e-12)
    assert sel.index == 1


def test_confidence_an_empty_hypothesis_scores_zero_even_without_default_conf():
    a = Hypothesis.of([])
    b = conf_source([("x", 0.1)])
    sel = ConfidenceSelect().combine([a, b])
    assert sel.scores == (0.0, 0.1)
    assert sel.index == 1


# --- OracleSelect ---


def test_oracle_picks_the_fewest_word_errors_against_the_reference():
    # reference "a b c d": "a b x d" 1 error, "a b" 2 errors, "a x y z" 3 errors.
    sel = OracleSelect().combine(["a x y z", "a b", "a b x d"], "a b c d")
    assert sel.scores == (-3.0, -2.0, -1.0)
    assert sel.index == 2
    assert OracleSelect()(["a x y z", "a b", "a b x d"], "a b c d") == "a b x d"


def test_oracle_a_reference_that_is_a_list_and_a_tie_with_weights():
    # both are 1 error away; the heavier source wins.
    sel = OracleSelect().combine(["a b", "a c"], ["a", "d"], weights=[1, 2])
    assert sel.scores == (-1.0, -1.0)
    assert sel.index == 1


def test_oracle_the_normalizer_and_the_tokenizer_apply_to_the_reference_too():
    # "A B" is "a b" after the normalizer: 0 errors for the first source, 1 for the second.
    sel = OracleSelect(normalizer=lambda t: Token(t.value.lower())).combine(["a b", "a c"], "A B")
    assert sel.scores == (0.0, -1.0)
    sel = OracleSelect(tokenizer=list).combine(["ab", "ac"], "ab")
    assert sel.scores == (0.0, -1.0)


# --- HybridSelect ---


def test_hybrid_on_the_threshold_and_on_both_sides_of_it():
    # "a b" and "a c": slot 0 agreement 1.0; slot 1 is a tie of b and c with agreement 0.5.
    # mean = (1.0 + 0.5)/2 = 0.75.
    texts = ["a b", "a c"]
    on = HybridSelect(min_agreement=0.75).combine(texts)
    assert on.index is None and on.score == 0.75 and on.scores == ()
    assert on.result is not None and on.text == on.result.text
    above = HybridSelect(min_agreement=0.76).combine(texts)
    assert above.index == 0 and above.text == "a b"
    assert above.result is not None  # the result of the vote is kept
    below = HybridSelect(min_agreement=0.74).combine(texts)
    assert below.index is None


def test_hybrid_vote_output_is_the_rover_text_and_select_output_is_a_source():
    # Figure 1 with weights 4, 3, 3: agreement 1.0, 0.6, 0.4, mean 2.0/3 = 0.667; the vote is "A D C".
    h = HybridSelect(rover=WeightedROVER(weights=FIG1_WEIGHTS))
    vote = h.combine(FIG1)
    assert vote.text == "A D C" and vote.index is None
    assert vote.score == pytest.approx(2 / 3, abs=1e-12)
    # With a higher threshold the select (MBR with the same weights) takes over.
    h = HybridSelect(rover=WeightedROVER(weights=FIG1_WEIGHTS), select=MBRSelect(weights=FIG1_WEIGHTS), min_agreement=0.7)
    pick = h.combine(FIG1)
    assert pick.text == "A D X" and pick.index == 1
    assert pick.scores == pytest.approx((-1.2, -1.1, -1.1), abs=1e-12)
    assert pick.result.text == "A D C"


def test_hybrid_a_network_without_slots_has_agreement_one():
    sel = HybridSelect(min_agreement=1.0).combine(["", ""])
    assert sel.index is None and sel.score == 1.0 and sel.text == ""


def test_hybrid_refuses_a_threshold_outside_0_to_1():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            HybridSelect(min_agreement=bad)
    HybridSelect(min_agreement=0.0)
    HybridSelect(min_agreement=1.0)


def test_hybrid_the_vote_keeps_the_times_of_the_result():
    a = Hypothesis.of([Token("a", 0.0, 0.5), Token("b", 0.5, 1.0)])
    sel = HybridSelect().combine([a, a])
    assert [(t.value, t.start, t.end) for t in sel.tokens] == [("a", 0.0, 0.5), ("b", 0.5, 1.0)]


# --- the base class: input, tie chain, edge cases ---

ALL = [
    lambda: MBRSelect(),
    lambda: ConfidenceSelect(default_conf=0.5),
    lambda: MajoritySelect(),
    lambda: WeightedSumSelect(),
    lambda: WeightedAverageSelect(),
    lambda: SequenceMajorityVoting(lambda h: (float(len(h.tokens)), 1.0)),
    lambda: SequenceMaximumSimilarity(lambda h: (float(len(h.tokens)), 1.0)),
    lambda: HybridSelect(),
]


def test_the_tie_chain_equal_scores_then_the_higher_weight_then_the_first():
    # Majority with keys that make every score equal: three different answers, weights 1 each -> first.
    assert MajoritySelect().combine(["a", "b", "c"]).index == 0
    # Same scores 1/4 each (not the weights): the key groups put a (1) b (1)... use equal sums with unequal weights:
    # sources a(w 1), b(w 2), c(w 2) with key = last letter group: b and c share a key, a has its own.
    sel = WeightedSumSelect(key=lambda h: "x" if h.tokens[0].value in "bc" else "y").combine(
        ["a", "b", "c"], weights=[4, 1, 1]
    )
    # scores: a -> 4/6, b -> 2/6, c -> 2/6: a wins by score.
    assert sel.index == 0
    # Equal scores, different weights: 'a' (w 1) and 'b' (w 3) have the keys 'x' and 'y', each with summed weight 1 and 3
    # -> use ConfidenceSelect: a 0.5*1 = 0.5; b 0.25*2 = 0.5 (exact in binary) -> the weights differ, the heavier wins.
    a = conf_source([("a", 0.5)])
    b = conf_source([("b", 0.25)])
    sel = ConfidenceSelect().combine([a, b], weights=[1, 2])
    assert sel.scores == (0.5, 0.5)
    assert sel.index == 1
    # Equal scores, equal weights: the first.
    sel = ConfidenceSelect().combine([conf_source([("a", 0.4)]), conf_source([("b", 0.4)])])
    assert sel.index == 0


def test_no_source_raises():
    for make in ALL:
        with pytest.raises(ValueError):
            make().combine([])
    with pytest.raises(ValueError):
        OracleSelect().combine([], "a")


def test_one_source_is_chosen():
    for make in ALL:
        sel = make().combine(["a b c"])
        assert sel.text == "a b c"
        assert sel.index == 0 or sel.index is None


def test_an_empty_hypothesis_can_be_the_choice():
    # "" is the centre of "", "" and "a": R("") = 1/3, R("a") = 2/3.
    sel = MBRSelect().combine(["", "", "a"])
    assert sel.index == 0 and sel.text == "" and sel.tokens == []
    assert MBRSelect()(["", ""]) == ""


def test_the_chosen_tokens_keep_their_times_and_meta_and_the_sources_stay_unchanged():
    a = Hypothesis.of([Token("a", 0.0, 0.4, 0.9, meta={"id": 1}), Token("b", 0.4, 1.0, 0.8, meta="m")], source="A")
    b = Hypothesis.of([Token("a", 0.0, 0.4, 0.9), Token("c", 0.4, 1.0, 0.7)], source="B", weight=0.5)
    c = Hypothesis.of("a b", source="C")
    before = [(h.tokens, h.source, h.weight, h.meta) for h in (a, b, c)]
    sel = MBRSelect().combine([a, b, c])
    assert sel.index == 0
    assert sel.hypothesis is a  # the very object of the caller: nothing was copied or changed
    assert sel.tokens[0].meta == {"id": 1} and sel.tokens[1].meta == "m"
    assert (sel.tokens[1].start, sel.tokens[1].end) == (0.4, 1.0)
    assert sel.values == ["a", "b"]
    assert [(h.tokens, h.source, h.weight, h.meta) for h in (a, b, c)] == before
    assert sel.sources == (a, b, c)


def test_input_rules_are_those_of_rover():
    # R("a b") = 5*2/7, R("x y") = (1*2 + 1*2)/7: the constructor weights make "x y" the centre.
    assert MBRSelect(weights=[1, 1, 5]).combine(["a b", "a b", "x y"]).text == "x y"
    assert MBRSelect().combine(["a b", "a b", "x y"]).text == "a b"
    # the weights of combine win over the constructor
    assert WeightedSumSelect(weights=[1, 1, 5]).combine(["a", "a", "b"], weights=[1, 1, 1]).text == "a"
    assert WeightedSumSelect(weights=[1, 1, 5]).combine(["a", "a", "b"]).text == "b"
    with pytest.raises(ValueError):
        MBRSelect().combine(["a", "b"], weights=[1.0])
    with pytest.raises(ValueError):
        MBRSelect().combine(["a", "b"], weights=[1.0, 0.0])
    # an iterable of values and a Hypothesis
    assert MajoritySelect().combine([["a", 1], ("a", 1), Hypothesis.of("b")]).values == ["a", 1]
    # a tokenizer, a detokenizer and a normalizer
    sel = MajoritySelect(tokenizer=list, detokenizer="".join, normalizer=lambda t: Token(t.value.lower())).combine(
        ["AB", "ab", "xy"]
    )
    assert sel.text == "ab" and sel.index == 0


def test_a_call_gives_the_text():
    assert MBRSelect()(["a b", "a b", "c"]) == "a b"


def test_select_is_abstract():
    with pytest.raises(NotImplementedError):
        Select().combine(["a"])


def test_selection_is_frozen():
    sel = MBRSelect().combine(["a"])
    assert isinstance(sel, Selection)
    with pytest.raises(AttributeError):
        sel.index = 1


# --- permutation and determinism ---

# Edit distances: risks 8, 6, 5, 7 (no tie); errors against "a b c": 4, 2, 3, 1; mean confidences 0.75, 0.55, 0.45, 0.5833.
NO_TIE = [
    conf_source([("c", 0.9), ("c", 0.6), ("x", 0.8), ("a", 0.7)]),
    conf_source([("c", 0.55)]),
    conf_source([("c", 0.5), ("x", 0.4)]),
    conf_source([("a", 0.85), ("c", 0.5), ("c", 0.4)]),
]


def test_the_chosen_text_is_the_same_for_every_order_of_four_sources():
    makers = [
        lambda: MBRSelect(),
        lambda: ConfidenceSelect(),
        lambda: SequenceMajorityVoting(lambda h: (float(len(h.tokens)), 1.0)),
        lambda: SequenceMaximumSimilarity(lambda h: (float(len(h.tokens)), 1.0)),
        lambda: OracleSelect(),
    ]
    for make in makers:
        texts = set()
        for order in itertools.permutations(range(4)):
            hyps = [NO_TIE[i] for i in order]
            sel = make().combine(hyps, "a b c") if isinstance(make(), OracleSelect) else make().combine(hyps)
            texts.add(sel.text)
        assert len(texts) == 1, (make(), texts)
    votes = {MajoritySelect().combine(list(p)).text for p in itertools.permutations(["a b", "c", "a b", "d"])}
    assert votes == {"a b"}


SCRIPT = """
import random
from pyrover import (ConfidenceSelect, HybridSelect, MajoritySelect, MBRSelect, OracleSelect, SequenceMajorityVoting,
                     SequenceMaximumSimilarity, WeightedAverageSelect, WeightedSumSelect, Hypothesis, Token)
rng = random.Random(5)
for _ in range(60):
    n = rng.randint(1, 5)
    hyps = [Hypothesis.of([Token(rng.choice("abcd"), conf=rng.random()) for _ in range(rng.randint(0, 6))],
                          weight=rng.choice([1, 2, 0.5])) for _ in range(n)]
    for sel in (MBRSelect(), ConfidenceSelect(), MajoritySelect(), WeightedSumSelect(), WeightedAverageSelect(), HybridSelect(),
                SequenceMajorityVoting(lambda h: (len(h.tokens) + 1.0, sum(t.conf for t in h.tokens))),
                SequenceMaximumSimilarity(lambda h: (len(h.tokens) + 1.0, sum(t.conf for t in h.tokens)))):
        out = sel.combine(hyps)
        print(out.index, out.score, out.scores, out.text)
    out = OracleSelect().combine(hyps, "a b c")
    print(out.index, out.scores, out.text)
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_output_is_identical_for_two_hash_seeds():
    first, second = run(0), run(1)
    assert len(first.splitlines()) == 60 * 9
    assert first == second


def test_a_perfect_score_is_zero_and_not_minus_zero():
    assert repr(MBRSelect().combine(["a b", "a b"]).scores) == "(0.0, 0.0)"
    assert repr(OracleSelect().combine(["a b"], "a b").score) == "0.0"


def test_a_tie_of_rounded_sums_goes_to_the_higher_weight():
    # .1 + .2 == .3 for the caller, but not in floats
    assert WeightedSumSelect()(["x", "x", "y"], weights=[0.1, 0.2, 0.3]) == "y"
    assert WeightedSumSelect()(["y", "x", "x"], weights=[0.3, 0.1, 0.2]) == "y"
    # both risks are .9: .1 * 2 + .7 * 1 and .1 * 3 + .6 * 1
    assert MBRSelect().combine(["", "a b", "a b c"], weights=[0.1, 0.6, 0.7]).index == 2


def test_a_real_difference_is_not_a_tie():
    assert WeightedSumSelect()(["x", "x", "y"], weights=[0.1, 0.2 + 1e-9, 0.3]) == "x"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_score_that_is_not_finite_is_refused(bad):
    with pytest.raises(ValueError, match="source 0 is not a finite"):
        MBRSelect(distance=lambda a, b: bad)(["a", "b"])


def test_huge_and_tiny_vectors_keep_their_cosine():
    vectors = {"a": [1e200, 1e200], "b": [1e200, 1e200], "c": [-1e-200, 0.0]}
    for cls in (SequenceMajorityVoting, SequenceMaximumSimilarity):
        scores = cls(lambda h: vectors[h.tokens[0].value]).combine(["a", "b"]).scores
        assert scores == pytest.approx((1.0, 1.0))
    # cos(a, c) = -1 / sqrt(2)
    scores = SequenceMaximumSimilarity(lambda h: vectors[h.tokens[0].value]).combine(["a", "c"]).scores
    assert scores == pytest.approx((-(0.5**0.5), -(0.5**0.5)))


def test_scores_of_the_wrong_length_are_refused():
    class Short(Select):
        def scores(self, sources):
            return [1.0]

    with pytest.raises(ValueError):
        Short()(["a", "b"])


def test_the_majority_key_keeps_the_type_of_the_values():
    assert MajoritySelect().combine([["1"], [1], [1]]).scores == pytest.approx((1 / 3, 2 / 3, 2 / 3))


def test_the_text_of_values_that_are_not_strings():
    assert MajoritySelect(detokenizer="-".join)([[1, 2], [1, 2]]) == "1-2"


def test_hybrid_gives_the_weights_and_the_input_settings_of_the_rover_to_both_engines():
    texts = ["a b c", "a b c", "a d e"]
    assert HybridSelect()(texts, weights=[1, 1, 5]) == "a d e"  # the vote: 5 of 7 in two slots
    for hybrid, weights in ((HybridSelect(min_agreement=1), [1, 1, 5]), (HybridSelect(WeightedROVER([1, 1, 5]), min_agreement=1), None)):
        chosen = hybrid.combine(texts, weights=weights)
        assert (chosen.index, chosen.text) == (2, "a d e")
        assert [h.weight for h in chosen.sources] == [1, 1, 5]
    lower = ROVER(normalizer=lambda t: replace(t, value=t.value.lower()), detokenizer="_".join)
    chosen = HybridSelect(lower, min_agreement=1).combine(["A B", "a b", "c d"])
    assert chosen.text == "a_b" and chosen.scores == pytest.approx((-2 / 3, -2 / 3, -4 / 3))


def test_hybrid_vote_selection():
    chosen = HybridSelect().combine(["a b", "a b"], weights=[1, 2])
    assert (chosen.index, chosen.hypothesis.source, chosen.scores) == (None, "vote", ())
    assert [h.weight for h in chosen.sources] == [1, 2]


def test_hybrid_with_nbest_lists_chooses_among_all_hypotheses():
    a = NBestList(["a b", "a c"], [[math.log(0.6)], [math.log(0.4)]], source="A")
    b = NBestList(["a c", "d c"], [[math.log(0.7)], [math.log(0.3)]], source="B")
    chosen = HybridSelect(NBestROVER(), min_agreement=1).combine([a, b])
    # "a c" has .4 and .7 of 2: risk (.6 * 1 + .3 * 1) / 2; B#1 has the higher weight
    assert chosen.hypothesis.source == "B#1" and chosen.score == pytest.approx(-0.45)


def test_hybrid_refuses_engines_that_cannot_share_the_sources():
    with pytest.raises(TypeError, match="OracleSelect"):
        HybridSelect(select=OracleSelect())
    with pytest.raises(TypeError, match="ConfusionNetworkCombination"):
        HybridSelect(rover=ConfusionNetworkCombination())
    with pytest.raises(TypeError, match="no words to give to WPDVWordROVER"):
        HybridSelect(rover=WPDVWordROVER(threshold=1).fit([["a b"]], ["P Q"], ["u v"]))
    with pytest.raises(TypeError, match="^OracleROVER needs a reference: give a rover that votes$"):
        HybridSelect(rover=OracleROVER())


@pytest.mark.parametrize("rover", [5, 0, "ROVER", ROVER, FrequencyVoter(), ProgressiveAligner(), [ROVER()]])
def test_hybrid_refuses_an_object_that_is_not_a_rover(rover):
    with pytest.raises(TypeError, match="^rover must be a ROVER, got "):
        HybridSelect(rover=rover)


def test_describe_hybrid_lists_only_its_own_settings():
    assert set(describe(HybridSelect())["settings"]) == {"rover", "select", "min_agreement"}


def test_no_module_hides_a_module_of_the_standard_library():
    names = {p.stem for p in (Path(pyrover.__file__).parent).glob("*.py")} - {"__init__", "io"}  # io is built in
    assert not names & set(sys.stdlib_module_names)


@pytest.mark.parametrize("min_agreement", [0, 1])
def test_hybrid_with_split_merge_keeps_the_sources_as_written(min_agreement):
    texts = ["new york is big", "newyork is big", "new york is bigg", "doctor who"]
    rover = SplitMergeROVER(convention={"doctor": "dr"})
    chosen = HybridSelect(rover, min_agreement=min_agreement).combine(texts)
    assert [" ".join(t.value for t in h.tokens) for h in chosen.sources] == texts
    assert {type(t) for h in chosen.sources for t in h.tokens} == {Token}
    if min_agreement:
        assert (chosen.index, chosen.text) == (0, "new york is big")
        assert chosen.scores == MBRSelect().combine(texts).scores


MOVED = ["we met last night at the park", "we met at the park last night", "last night we met at a park"]


@pytest.mark.parametrize(
    "rover", [ConsensusMT(), ConsensusMT(skeleton="given"), ConsensusMT(skeleton=2), MultiSkeletonMT(primary_bonus=1.0)],
    ids=["mbr", "given", "index", "multi"],
)
@pytest.mark.parametrize("index, weights", [(0, [3, 1, 1]), (1, [1, 3, 1]), (2, [1, 1, 3])])
def test_hybrid_with_consensus_mt_returns_a_source_as_written(rover, index, weights):
    # ConsensusMT moves the words of the sources to the order of its skeleton. 3 of 5 votes make the MBR choice.
    chosen = HybridSelect(rover, min_agreement=1).combine(MOVED, weights)
    assert (chosen.index, chosen.text) == (index, MOVED[index])
    assert [" ".join(t.value for t in h.tokens) for h in chosen.sources] == MOVED
    assert [h.weight for h in chosen.sources] == weights
    vote = HybridSelect(rover, min_agreement=0).combine(MOVED, weights)
    assert (vote.index, vote.text) == (None, rover(MOVED, weights))


def test_hybrid_with_consensus_mt_keeps_the_normalizer():
    rover = ConsensusMT(normalizer=lambda t: replace(t, value=t.value.lower()))
    chosen = HybridSelect(rover, min_agreement=1).combine([MOVED[0], MOVED[1], MOVED[2].upper()], [1, 1, 3])
    assert (chosen.index, chosen.text) == (2, MOVED[2])


def test_hybrid_reads_the_sources_as_written_for_a_subclass_of_consensus_mt():
    class Mine(ConsensusMT):
        pass

    chosen = HybridSelect(Mine(), min_agreement=1).combine(MOVED, [1, 1, 3])
    assert (chosen.index, chosen.text) == (2, MOVED[2])


def test_the_network_of_consensus_mt_has_its_originals_without_sources():
    network = ConsensusMT().combine([]).network
    assert (network.skeleton, network.originals) == (None, ())
