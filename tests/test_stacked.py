from __future__ import annotations

import copy
import itertools
import math
import os
import random
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

import pyrover
from helpers import assert_prints_its_comments, bench, close, docs_section, fenced, slow
from pyrover import (
    ROVER, Abstain, ArpaLM, Blend, LMNetworkROVER, MemberGaps, MemoryBasedROVER, PositionalAligner, ProgressiveAligner,
    Protect, TagPairROVER, Token, WPDVContextROVER, WPDVROVER, WPDVWordROVER, describe,
    paired_bootstrap,
)
from pyrover.dawid_skene import DawidSkeneVoter
from pyrover.diagnostics import contested
from pyrover.stacked import StackedVoter

ROOT = Path(__file__).resolve().parent.parent


generators = bench("generators")
TAGS, noisy, sample, counts = generators.TAGS, generators.noisy, generators.sample, generators.counts
SEGMENT = generators.SEGMENT


def scores(result, j):
    return {c.key: c.score for c in result.decisions[j].candidates}


def winners(rover, hyps):
    return [d.key for d in rover.combine(hyps).decisions]


def fit(cls, columns, reference, **kw):
    """One training item: `columns` is one tag list per source."""
    return cls(**kw).fit([columns], [reference])


# ---------------------------------------------------------------- the worked example of van Halteren et al. 2001, p. 203

def test_worked_example_tagpair():
    # MXPOST says DT, TnT says CS. The paper gives the probabilities only. The counts are ours, made to reproduce
    # them: the pair occurs 10000 times, with these reference counts.
    refs = ["CS"] * 4623 + ["CS22"] * 171 + ["DT"] * 4966 + ["QL"] * 103 + ["WPR"] * 137
    assert len(refs) == 10000
    rover = fit(TagPairROVER, [["DT"] * 10000, ["CS"] * 10000], refs)
    r = rover.combine([["DT"], ["CS"]])
    want = {"CS": 0.4623, "CS22": 0.0171, "DT": 0.4966, "QL": 0.0103, "WPR": 0.0137}
    assert scores(r, 0) == pytest.approx(want, abs=1e-12)
    assert [c.key for c in r.decisions[0].candidates] == ["DT", "CS", "CS22", "WPR", "QL"]
    d = r.decisions[0]
    assert d.key == "DT" and d.score == pytest.approx(0.4966, abs=1e-12)
    assert d.margin == pytest.approx(0.4966 - 0.4623, abs=1e-12)
    assert d.flags == set()


# ---------------------------------------------------------------- TagPair, by hand

# Seven training tokens (source 0, source 1, reference):
#   A Y A | A Y A | A Z C | A Z C | Q B B | R B C | R B C
# Pair counts: (A,Y): A 2.  (A,Z): C 2.  (Q,B): B 1.  (R,B): C 2.
# Single counts: S0=A (4 tokens): A 2, C 2.  S1=B (3 tokens): B 1, C 2.
UNSEEN = (
    [list("AAAAQRR"), list("YYZZBBB")],
    list("AACCBCC"),
)


def test_tagpair_pair_seen():
    r = fit(TagPairROVER, *UNSEEN).combine([["A"], ["Y"]])
    assert scores(r, 0) == {"A": 1.0}
    assert r.decisions[0].key == "A" and r.decisions[0].flags == set() and r.decisions[0].margin is None


def test_tagpair_else_branch_half_and_half():
    # The pair (A, B) never occurs. P(.|S0=A) = {A: 1/2, C: 1/2}, P(.|S1=B) = {B: 1/3, C: 2/3}.
    # A: 1/4, B: 1/6, C: 1/4 + 1/3 = 7/12.
    r = fit(TagPairROVER, *UNSEEN).combine([["A"], ["B"]])
    assert scores(r, 0) == pytest.approx({"A": 1 / 4, "B": 1 / 6, "C": 7 / 12}, abs=1e-12)
    assert [c.key for c in r.decisions[0].candidates] == ["C", "A", "B"]


def test_a_tag_that_no_source_proposed_wins():
    # The pair (A, B) has the reference C in 8 of 10 tokens and A in 2.
    rover = fit(TagPairROVER, [["A"] * 10, ["B"] * 10], ["C"] * 8 + ["A"] * 2)
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert d.key == "C" and d.flags == {"unproposed"} and d.agreement == 0.0
    assert d.candidates[0].sources == () and d.candidates[0].weight == 0.0
    assert d.candidates[1].key == "A" and d.candidates[1].sources == (0,)
    assert [c.key for c in d.candidates] == ["C", "A"]  # B has the score 0 and is not a candidate
    assert d.score == pytest.approx(0.8, abs=1e-12) and d.margin == pytest.approx(0.6, abs=1e-12)
    assert d.tokens == (Token("C"),)


def test_unproposed_winner_borrows_the_times_of_the_cell_with_the_largest_weight():
    rover = fit(TagPairROVER, [["A"] * 10, ["B"] * 10], ["C"] * 8 + ["A"] * 2)
    hyps = [[Token("A", start=0.0, end=1.0)], [Token("B", start=2.0, end=3.0)]]
    r = rover.combine(hyps)
    d = r.decisions[0]
    assert d.flags == {"unproposed", "time_borrowed"} and d.time_source == 0
    assert d.tokens == (Token("C", start=0.0, end=1.0),)
    # the heavier source is the donor; the Hypothesis weight is not a rover weight, so set it on the Hypothesis
    heavy = [
        pyrover.Hypothesis((Token("A", start=0.0, end=1.0),), weight=1.0),
        pyrover.Hypothesis((Token("B", start=2.0, end=3.0),), weight=2.0),
    ]
    d = rover.combine(heavy).decisions[0]
    assert d.time_source == 1 and d.tokens == (Token("C", start=2.0, end=3.0),)
    # a source without times is never the donor
    d = rover.combine([[Token("A")], [Token("B", start=2.0, end=3.0)]]).decisions[0]
    assert d.time_source == 1 and d.tokens == (Token("C", start=2.0, end=3.0),)
    # no times anywhere: no flag, no times
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert d.flags == {"unproposed"} and d.time_source is None and d.tokens[0].start is None


def test_unproposed_winner_in_an_untimed_slot_is_interpolated_between_timed_neighbours():
    rover = fit(TagPairROVER, [["A"] * 10, ["B"] * 10], ["C"] * 8 + ["A"] * 2)
    hyps = [
        [Token("A", start=0.0, end=1.0), Token("A"), Token("A", start=2.0, end=3.0)],
        [Token("B", start=0.0, end=1.0), Token("B"), Token("B", start=2.0, end=3.0)],
    ]
    r = rover.combine(hyps)
    assert r.values == ["C", "C", "C"]
    assert [(t.start, t.end) for t in r.tokens] == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert r.decisions[1].flags == {"unproposed", "time_interpolated"}


def test_tagpair_single_source_unseen_tag_is_the_tag_itself():
    # m = 1: P(. | S0 = a). Training: A A -> A, A -> A, A -> B, B -> B.
    rover = fit(TagPairROVER, [list("AAAB")], list("AABB"))
    r = rover.combine([list("ABZ")])
    assert scores(r, 0) == pytest.approx({"A": 2 / 3, "B": 1 / 3}, abs=1e-12)
    assert scores(r, 1) == {"B": 1.0}
    assert scores(r, 2) == {"Z": 1.0}  # the tag was never seen: 1 for the tag, 0 for the others
    assert r.decisions[2].key == "Z" and r.decisions[2].flags == set()


def test_tagpair_unseen_tag_in_the_else_branch():
    # Source 0 says Z, never seen. Source 1 says B (1/3 B, 2/3 C). V = 1/2 {Z: 1} + 1/2 {B: 1/3, C: 2/3}.
    r = fit(TagPairROVER, *UNSEEN).combine([["Z"], ["B"]])
    assert scores(r, 0) == pytest.approx({"Z": 1 / 2, "B": 1 / 6, "C": 1 / 3}, abs=1e-12)
    assert r.decisions[0].key == "Z" and r.decisions[0].flags == set()


def test_tagpair_three_sources_sums_the_pairs():
    # Tokens (S0, S1, S2 | reference): 0-2 (a,x,u | P), 3 (a,x,v | Q), 4 (a,y,u | Q), 5 (a,x,u | Q), 6-7 (b,x,u | Q).
    # Vote (a,x,u). Pair (0,1) = (a,x): tokens 0,1,2,3,5: P 3, Q 2.  Pair (0,2) = (a,u): tokens 0,1,2,4,5: P 3, Q 2.
    # Pair (1,2) = (x,u): tokens 0,1,2,5,6,7: P 3, Q 3.
    # V(P) = 3/5 + 3/5 + 3/6 = 1.7. V(Q) = 2/5 + 2/5 + 3/6 = 1.3.
    cols = [list("aaaaaabb"), list("xxxxyxxx"), list("uuuvuuuu")]
    r = fit(TagPairROVER, cols, list("PPPQQQQQ")).combine([["a"], ["x"], ["u"]])
    assert scores(r, 0) == pytest.approx({"P": 1.7, "Q": 1.3}, abs=1e-12)


# ---------------------------------------------------------------- the tie chain

def tie_training(swap=False):
    # (A, B) -> A once and B once; (C, D) -> C twice. Accuracy of S0 is 3/4, of S1 is 1/4.
    cols = [list("AACC"), list("BBDD")]
    if swap:
        cols = cols[::-1]
    return cols, list("ABCC")


def test_tie_level_2_the_most_accurate_source_that_proposed_the_tag():
    cols, ref = tie_training()
    r = fit(TagPairROVER, cols, ref).combine([["A"], ["B"]])
    assert scores(r, 0) == {"A": 0.5, "B": 0.5}
    assert r.decisions[0].key == "A" and "tie" in r.decisions[0].flags
    # the accurate source is now the second: caller order would give B
    cols, ref = tie_training(swap=True)
    r = fit(TagPairROVER, cols, ref).combine([["B"], ["A"]])
    assert r.decisions[0].key == "A" and "tie" in r.decisions[0].flags


def test_tie_level_2_equal_accuracy_keeps_caller_order():
    rover = fit(TagPairROVER, [list("AA"), list("BB")], list("AB"))  # both sources 1/2
    assert winners(rover, [["A"], ["B"]]) == ["A"]
    assert winners(rover, [["B"], ["A"]]) == ["B"]


def test_tie_level_2_a_proposed_tag_beats_an_unproposed_tag_of_the_same_score():
    # (A, B) -> A once, C once. C is the more frequent tag of the training data, and still loses.
    cols = [list("AAXXXX"), list("BBYYYY")]
    rover = fit(TagPairROVER, cols, list("ACCCCC"))
    r = rover.combine([["A"], ["B"]])
    assert scores(r, 0) == {"A": 0.5, "C": 0.5}
    assert r.decisions[0].key == "A" and "tie" in r.decisions[0].flags and "unproposed" not in r.decisions[0].flags


def test_tie_level_3_training_frequency_between_unproposed_tags():
    # (A, B) -> C once, D once: no source proposed either. D has 3 training tokens, C has 1.
    cols = [list("AAXX"), list("BBYY")]
    rover = fit(TagPairROVER, cols, list("CDDD"))
    r = rover.combine([["A"], ["B"]])
    assert scores(r, 0) == {"C": 0.5, "D": 0.5}
    assert r.decisions[0].key == "D" and r.decisions[0].flags == {"tie", "unproposed"}


def test_tie_level_4_str_of_the_tag():
    # D is first in the counts of the pair and has the same frequency as C: the order of str decides.
    cols = [list("AAXX"), list("BBYY")]
    rover = fit(TagPairROVER, cols, list("DCDC"))
    # tokens: (A,B)->D, (A,B)->C, (X,Y)->D, (X,Y)->C
    r = rover.combine([["A"], ["B"]])
    assert [c.key for c in r.decisions[0].candidates] == ["C", "D"]
    assert r.decisions[0].key == "C"


def test_tie_flag_only_when_the_top_two_scores_are_equal():
    rover = fit(TagPairROVER, [list("AAA"), list("BBB")], list("AAB"))
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert d.key == "A" and "tie" not in d.flags and d.margin == pytest.approx(1 / 3, abs=1e-12)


def test_the_score_beats_the_accuracy():
    # (A, B) -> B twice and A once. S0 has the accuracy 4/6 and S1 2/6. S0 proposes A, and B wins with 2/3.
    rover = fit(TagPairROVER, [list("AAACCC"), list("BBBDDD")], list("BBACCC"))
    assert scores(rover.combine([["A"], ["B"]]), 0) == pytest.approx({"B": 2 / 3, "A": 1 / 3}, abs=1e-12)
    assert winners(rover, [["A"], ["B"]]) == ["B"]


# ---------------------------------------------------------------- WPDV, by hand

# Eight tokens, two sources (source 0, source 1 | reference):
#   1 (a,x|P)  2 (a,x|P)  3 (a,x|Q)  4 (a,y|Q)  5 (a,y|Q)  6 (b,x|P)  7 (b,y|Q)  8 (b,y|P)
# Vote (a,x). Subsets of F_case, with count and P(P | subset), P(Q | subset):
#   {}            count 8  n=0 n!=1  P 4/8      Q 4/8
#   {s0=a}        count 5  n=1 n!=1  P 2/5      Q 3/5      (tokens 1-5)
#   {s1=x}        count 4  n=1 n!=1  P 3/4      Q 1/4      (tokens 1, 2, 3, 6)
#   {s0=a,s1=x}   count 3  n=2 n!=2  P 2/3      Q 1/3      (tokens 1, 2, 3)
WPDV2 = (
    [list("aaaaabbb"), list("xxxyyxyy")],
    list("PPQQQPQP"),
)
W2 = [["a"], ["x"]]


def p_hat(rover, hyps=W2):
    return scores(rover.combine(hyps), 0)


def test_wpdv_two_sources_all_subsets():
    # threshold 2: every subset passes. W_norm = 1 + 1 + 1 + 2 = 5.
    # P: (1/2 + 2/5 + 3/4 + 2 * 2/3) / 5 = (1.65 + 4/3) / 5.  Q: (1/2 + 3/5 + 1/4 + 2 * 1/3) / 5 = (1.35 + 2/3) / 5.
    got = p_hat(fit(WPDVROVER, *WPDV2, threshold=2))
    assert got == pytest.approx({"P": (1.65 + 4 / 3) / 5, "Q": (1.35 + 2 / 3) / 5}, abs=1e-12)
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-12)


def test_wpdv_threshold_removes_the_full_subset():
    # threshold 4: {s0=a,s1=x} has count 3 and is cut. W_norm = 1 + 1 + 1 = 3. P: 1.65 / 3 = 0.55. Q: 1.35 / 3 = 0.45.
    got = p_hat(fit(WPDVROVER, *WPDV2, threshold=4))
    assert got == pytest.approx({"P": 0.55, "Q": 0.45}, abs=1e-12)


def test_wpdv_only_the_empty_subset_passes():
    # threshold 6: counts 5, 4, 3 are cut, the empty subset (count 8) stays. W_norm = 1. The prior: P 1/2, Q 1/2.
    r = fit(WPDVROVER, *WPDV2, threshold=6).combine(W2)
    assert scores(r, 0) == {"P": 0.5, "Q": 0.5}
    # a tie of two tags that no source proposed, equal accuracy and frequency: str(tag) decides
    assert r.decisions[0].key == "P" and r.decisions[0].flags == {"tie", "unproposed"}


def test_wpdv_the_empty_subset_counts_when_the_data_is_smaller_than_the_threshold():
    # Two tokens, default threshold 5: no subset with an element passes, and the empty subset answers.
    rover = fit(WPDVROVER, [["a", "b"], ["x", "y"]], ["P", "P"])
    assert rover.threshold == 5
    assert scores(rover.combine([["a"], ["x"]]), 0) == {"P": 1.0}


def test_wpdv_unseen_tags_fall_to_the_prior():
    got = p_hat(fit(WPDVROVER, *WPDV2, threshold=2), [["z"], ["z"]])
    assert got == {"P": 0.5, "Q": 0.5}


# Six tokens, three sources (source 0, 1, 2 | reference):
#   1 (a,x,u|P)  2 (a,x,v|P)  3 (a,y,u|Q)  4 (b,x,u|Q)  5 (a,x,u|Q)  6 (a,x,u|P)
# Vote (a,x,u). Subsets (count, P count, Q count):
#   {}            6  3 3
#   {0=a}         5  3 2   tokens 1,2,3,5,6
#   {1=x}         5  3 2   tokens 1,2,4,5,6
#   {2=u}         5  2 3   tokens 1,3,4,5,6
#   {0=a,1=x}     4  3 1   tokens 1,2,5,6
#   {0=a,2=u}     4  2 2   tokens 1,3,5,6
#   {1=x,2=u}     4  2 2   tokens 1,4,5,6
#   {0=a,1=x,2=u} 3  2 1   tokens 1,5,6
# n! is 1 for {} and the three singles, 2 for the three pairs, 6 for the full subset.
WPDV3 = (
    [list("aaabaa"), list("xxyxxx"), list("uvuuuu")],
    list("PPQQQP"),
)
W3 = [["a"], ["x"], ["u"]]
# Sum of P(P | subset) times n!: {} 1/2; singles 3/5 + 3/5 + 2/5 = 8/5; pairs 2 * (3/4 + 2/4 + 2/4) = 7/2; full 6 * 2/3 = 4.
# Same for Q: {} 1/2; singles 2/5 + 2/5 + 3/5 = 7/5; pairs 2 * (1/4 + 2/4 + 2/4) = 5/2; full 6 * 1/3 = 2.


@pytest.mark.parametrize(
    "threshold, p, q",
    [
        # 3: all subsets pass. W_norm = 1 + 3 + 6 + 6 = 16.
        (3, (1 / 2 + 8 / 5 + 7 / 2 + 4) / 16, (1 / 2 + 7 / 5 + 5 / 2 + 2) / 16),
        # 4: the full subset (count 3) is cut. W_norm = 1 + 3 + 6 = 10. P 5.6 / 10, Q 4.4 / 10.
        (4, 0.56, 0.44),
        # 5: the pairs (count 4) are cut too. W_norm = 1 + 3 = 4. P (1/2 + 8/5) / 4, Q (1/2 + 7/5) / 4.
        (5, 0.525, 0.475),
        # 6: only the empty subset. W_norm = 1.
        (6, 0.5, 0.5),
    ],
)
def test_wpdv_three_sources(threshold, p, q):
    got = p_hat(fit(WPDVROVER, *WPDV3, threshold=threshold), W3)
    assert got == pytest.approx({"P": p, "Q": q}, abs=1e-12)
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-12)


def test_wpdv_default_threshold_is_5_and_counts_exactly_5():
    rover = fit(WPDVROVER, *WPDV3)
    assert rover.threshold == 5
    assert p_hat(rover, W3) == pytest.approx({"P": 0.525, "Q": 0.475}, abs=1e-12)  # the singles have count 5 and pass


def test_wpdv_winner_can_be_a_proposed_tag():
    # Tags of the sources are also reference tags here: (P, P) -> P in 3 of 4 tokens.
    rover = fit(WPDVROVER, [list("PPPP"), list("PPPQ")], list("PPPQ"), threshold=1)
    # {}: P 3/4 Q 1/4. {s0=P}: same. {s1=P}: P 3/3. {both}: P 3/3 (tokens 1-3). W_norm = 1 + 1 + 1 + 2 = 5.
    got = scores(rover.combine([["P"], ["P"]]), 0)
    assert got == pytest.approx({"P": (3 / 4 + 3 / 4 + 1 + 2) / 5, "Q": (1 / 4 + 1 / 4) / 5}, abs=1e-12)
    d = rover.combine([["P"], ["P"]]).decisions[0]
    assert d.key == "P" and d.flags == set() and d.candidates[0].sources == (0, 1)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "5", None])
def test_wpdv_threshold_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError, match="threshold"):
        WPDVROVER(threshold=bad)


# ---------------------------------------------------------------- WPDV with the word or the context


def test_wpdv_word_by_hand():
    # (tag, word | reference): (a, u | P) (a, u | P) (a, v | Q) (b, v | Q). Vote (a, v), all subsets, W_norm = 1 + 1 + 1 + 2.
    # {}: P 1/2, Q 1/2.  {a}: P 2/3, Q 1/3.  {v}: Q 1.  {a, v}: Q 1, twice.
    rover = WPDVWordROVER(threshold=1).fit([["a a a b"]], ["P P Q Q"], ["u u v v"])
    assert scores(rover.combine(["a"], "v"), 0) == pytest.approx({"P": (1 / 2 + 2 / 3) / 5, "Q": (1 / 2 + 1 / 3 + 3) / 5}, abs=1e-12)
    assert rover(["a a"], "u v") == "P Q"
    # without the word, both tokens have the same case
    assert WPDVROVER(threshold=1).fit([["a a a b"]], ["P P Q Q"])(["a a"]) == "P P"


def test_wpdv_context_by_hand():
    # The tags a a b with the references P Q R. The first token has the features a, no previous token, next a.
    # {}: 1/3 each.  {a}: P 1/2, Q 1/2.  {no previous}, {next a}: P 1.  Three pairs: P 1, weight 2.  All three: P 1, weight 6.
    rover = WPDVContextROVER(threshold=1).fit([["a a b"]], ["P Q R"])
    r = rover.combine(["a a b"])
    want = {"P": (1 / 3 + 1 / 2 + 2 + 6 + 6) / 16, "Q": (1 / 3 + 1 / 2) / 16, "R": 1 / 3 / 16}
    assert scores(r, 0) == pytest.approx(want, abs=1e-12)
    assert r.text == "P Q R" and WPDVROVER(threshold=1).fit([["a a b"]], ["P Q R"])(["a a b"]) == "P P R"


def features(tags, words, level):
    """Figure 4: the features of each token by name. The previous and the next tags are one feature each."""
    n = len(words)
    out = []
    for k in range(n):
        case = {f"Tag{i}": row[k] for i, row in enumerate(tags)}
        if level == "word":
            case["Word"] = words[k]
        if level == "context":
            case["Prev"] = "+".join(row[k - 1] for row in tags) if k else "start"
            case["Next"] = "+".join(row[k + 1] for row in tags) if k + 1 < n else "end"
        out.append(case)
    return out


def figure_3(training, case, threshold):
    """P(tag) of Figure 3, with a scan of the training tokens for each subset of the features."""
    votes, norm = Counter(), 0
    for n in range(len(case) + 1):
        for subset in itertools.combinations(case, n):
            seen = [ref for other, ref in training if all(other[f] == case[f] for f in subset)]
            if n == 0 or len(seen) >= threshold:
                norm += math.factorial(n)
                for ref in seen:
                    votes[ref] += Fraction(math.factorial(n), len(seen))
    return {tag: v / norm for tag, v in votes.items()}


def random_items(rng, items, sources, tags="ABC", words="uvw"):
    """Items of (tags of each source, reference, words)."""
    out = []
    for _ in range(items):
        truth = [rng.choice(tags) for _ in range(rng.randint(1, 9))]
        rows = [[t if rng.random() < 0.6 else rng.choice(tags) for t in truth] for _ in range(sources)]
        out.append((rows, truth, [rng.choice(words) for _ in truth]))
    return out


@pytest.mark.parametrize("cls, level", [(WPDVROVER, "tags"), (WPDVWordROVER, "word"), (WPDVContextROVER, "context")])
def test_wpdv_equals_a_scan_of_the_training_tokens(cls, level):
    rng = random.Random(11)
    for trial in range(12):
        sources, threshold = 1 + trial % 3, rng.choice([1, 2, 5])
        train, test = random_items(rng, 6, sources), random_items(rng, 3, sources)
        training = [x for tags, truth, words in train for x in zip(features(tags, words, level), truth)]
        with_words = level == "word"
        rover = cls(threshold=threshold).fit(
            [tags for tags, _, _ in train], [truth for _, truth, _ in train], *([[w for _, _, w in train]] if with_words else [])
        )
        for tags, _, words in test:
            result = rover.combine(tags, *([words] if with_words else []))
            for j, case in enumerate(features(tags, words, level)):
                want = figure_3(training, case, threshold)
                assert scores(result, j) == {t: float(p) for t, p in want.items()}


def test_wpdv_word_errors_and_the_normalizer():
    fitted = WPDVWordROVER(threshold=1).fit([["a b"]], ["P Q"], ["u v"])
    with pytest.raises(ValueError, match="1 words for 2 tokens"):
        fitted.combine(["a b"], "u")
    with pytest.raises(ValueError, match="1 words for 2 tokens"):
        WPDVWordROVER().fit([["a b"]], ["P Q"], ["u"])
    with pytest.raises(ValueError, match="2 word sequences for 1 items"):
        WPDVWordROVER().fit([["a b"]], ["P Q"], ["u v", "u v"])
    with pytest.raises(ValueError, match=r"call fit\(\) first"):
        WPDVWordROVER().combine(["a"], "u")
    with pytest.raises(ValueError, match="fitted with 1 sources, 2 sources given"):
        fitted.combine(["a", "a"], "u")
    # the normalizer makes the tags lower case, and the words u and U stay two words
    lower = WPDVWordROVER(threshold=1, normalizer=lambda t: Token(t.value.lower())).fit([["A A"]], ["P Q"], ["u U"])
    assert lower(["a a"], "U u") == "q p"
    with pytest.raises(ValueError, match="needs the words of the item"):
        fitted.combine(["a b"], None)


def test_wpdv_word_splits_the_words_with_the_tokenizer_of_the_rover():
    rover = WPDVWordROVER(threshold=1, tokenizer=lambda text: text.split("|"))
    rover.fit([["a|a|a|b"]], ["P|P|Q|Q"], ["u|u|v v|v v"])  # the data of test_wpdv_word_by_hand, with "v v" for v
    assert rover.combine(["a|a"], "u|v v").values == ["P", "Q"]


# ---------------------------------------------------------------- the memory-based combination


def test_memory_based_by_hand():
    # the training tokens of WPDV2: (a,x) P P Q, (a,y) Q Q, (b,x) P, (b,y) Q P
    rover = fit(MemoryBasedROVER, *WPDV2)
    assert scores(rover.combine([["a"], ["x"]]), 0) == pytest.approx({"P": 2 / 3, "Q": 1 / 3}, abs=1e-12)  # a stored case
    assert scores(rover.combine([["a"], ["z"]]), 0) == pytest.approx({"P": 2 / 5, "Q": 3 / 5}, abs=1e-12)  # (a,x) and (a,y)
    assert scores(rover.combine([["z"], ["x"]]), 0) == pytest.approx({"P": 3 / 4, "Q": 1 / 4}, abs=1e-12)  # (a,x) and (b,x)
    d = rover.combine([["z"], ["z"]]).decisions[0]  # no tag in common: every case is as near
    assert (d.key, d.score, d.flags) == ("P", 0.5, {"tie", "unproposed"})


def test_memory_based_equals_a_scan_of_the_training_tokens():
    rng = random.Random(12)
    stored = 0
    for trial in range(40):
        sources = 1 + trial % 4
        train, test = random_items(rng, 4, sources, tags="ABCDE"), random_items(rng, 3, sources, tags="ABCDE")
        training = [(case, ref) for tags, truth, _ in train for case, ref in zip(zip(*tags), truth)]
        rover = MemoryBasedROVER().fit([tags for tags, _, _ in train], [truth for _, truth, _ in train])
        for tags, _, _ in test:
            result = rover.combine(tags)
            for j, case in enumerate(zip(*tags)):
                distance = [sum(a != b for a, b in zip(case, other)) for other, _ in training]
                nearest = [ref for (_, ref), d in zip(training, distance) if d == min(distance)]
                stored += min(distance) == 0
                want = {t: n / len(nearest) for t, n in Counter(nearest).items()}
                assert scores(result, j) == pytest.approx(want, abs=1e-12)
                assert Counter(nearest)[result.decisions[j].key] == max(Counter(nearest).values())
    assert 0 < stored < 40 * 3 * 5


# ---------------------------------------------------------------- exact ties


def figure_2(training, tags):
    """V(tag) of TagPair in fractions, with a scan of the training tokens for each pair of sources."""
    def share(match):
        seen = [ref for case, ref in training if match(case)]
        return {t: Fraction(n, len(seen)) for t, n in Counter(seen).items()}

    single = [share(lambda case: case[i] == tag) or {tag: Fraction(1)} for i, tag in enumerate(tags)]
    if len(tags) == 1:
        return single[0]
    votes = Counter()
    for i, j in itertools.combinations(range(len(tags)), 2):
        votes.update(share(lambda case: (case[i], case[j]) == (tags[i], tags[j]))
                     or {t: (single[i].get(t, 0) + single[j].get(t, 0)) / 2 for t in {**single[i], **single[j]}})
    return dict(votes)


def test_tagpair_equals_a_scan_of_the_training_tokens():
    rng = random.Random(14)
    for trial in range(40):
        sources = 1 + trial % 4
        train, test = random_items(rng, 3, sources), random_items(rng, 2, sources, tags="ABCD")
        training = [(case, ref) for tags, truth, _ in train for case, ref in zip(zip(*tags), truth)]
        rover = TagPairROVER().fit([tags for tags, _, _ in train], [truth for _, truth, _ in train])
        for tags, _, _ in test:
            result = rover.combine(tags)
            for j, case in enumerate(zip(*tags)):
                assert scores(result, j) == {t: float(v) for t, v in figure_2(training, case).items()}


# In each case the two best tags have the same exact score, and a sum of floats makes one of them a little larger.
@pytest.mark.parametrize("cls, columns, reference, tags, score, winner", [
    # B: S0 has 5 of 8 right, S2 6. C: S1 has 6. S1 is before S2, so C wins.
    (TagPairROVER, ["BCCCBBBC", "ACCCCACA", "BBCCBABA"], "BCCCBACA", "BCB", 1.5, "C"),
    # A: S0 has 7 of 10 right. C is no reference tag. No source proposes B.
    (WPDVROVER, ["AAABABBACA", "ABABBCCACB"], "ABABBBBAAA", "AC", 0.5, "A"),
    # every source proposes A
    (WPDVContextROVER, ["CBBCAB", "CABCCA", "ABBAAB", "ABBAAB"], "BBBAAB", "AAAA", 0.5, "A"),
])
def test_rounding_does_not_decide_an_exact_tie(cls, columns, reference, tags, score, winner):
    kw = {} if cls is TagPairROVER else {"threshold": 2}
    d = fit(cls, [list(c) for c in columns], list(reference), **kw).combine([[t] for t in tags]).decisions[0]
    first, second = d.candidates[:2]
    assert (first.score, second.score) == (score, score)
    assert d.key == winner and d.flags == {"tie"}


# ---------------------------------------------------------------- errors, refused arguments, the normalizer

CLASSES = [TagPairROVER, WPDVROVER, WPDVContextROVER, MemoryBasedROVER]


@pytest.mark.parametrize("cls", CLASSES)
def test_combine_before_fit_raises(cls):
    with pytest.raises(ValueError, match=r"call fit\(\) first"):
        cls().combine([["a"], ["b"]])


@pytest.mark.parametrize("cls", CLASSES)
def test_fit_returns_the_rover(cls):
    rover = cls()
    assert rover.fit([WPDV2[0]], [WPDV2[1]]) is rover


@pytest.mark.parametrize("cls", CLASSES)
def test_wrong_number_of_sources_raises(cls):
    rover = fit(cls, *WPDV2)
    with pytest.raises(ValueError, match="fitted with 2 sources, 3 sources given"):
        rover.combine([["a"], ["x"], ["x"]])
    with pytest.raises(ValueError, match="fitted with 2 sources, 1 sources given"):
        rover.combine([["a"]])


@pytest.mark.parametrize("cls", CLASSES)
def test_fit_errors(cls):
    with pytest.raises(ValueError, match="1 references for 2 items"):
        cls().fit([WPDV2[0], WPDV2[0]], [WPDV2[1]])
    with pytest.raises(ValueError, match="source 1 has 3 tokens, the reference has 4"):
        cls().fit([[list("AABB"), list("AAB")]], [list("AABB")])
    with pytest.raises(ValueError, match="item 1 has 1 sources, item 0 has 2"):
        cls().fit([WPDV2[0], WPDV2[0][:1]], [WPDV2[1], WPDV2[1]])
    with pytest.raises(ValueError, match="empty"):
        cls().fit([], [])
    with pytest.raises(ValueError, match="no token"):
        cls().fit([[[], []]], [[]])
    with pytest.raises(ValueError, match="no source"):
        cls().fit([[]], [["A"]])


@pytest.mark.parametrize("cls", CLASSES)
def test_refused_arguments(cls):
    with pytest.raises(TypeError):
        cls(voter=object())
    for name in ("aligner", "order", "cost", "gaps"):
        with pytest.raises(TypeError, match=f"^{cls.__name__} sets its own {name}$"):
            cls(**{name: None})
    with pytest.raises(TypeError, match="no weights"):
        cls(weights=[1, 2])
    with pytest.raises(TypeError, match="no weights"):
        fit(cls, *WPDV2).combine([["a"], ["x"]], weights=[1, 2])


@pytest.mark.parametrize("cls", CLASSES)
def test_unequal_lengths_raise_at_vote(cls):
    with pytest.raises(ValueError, match="differ in token count"):
        fit(cls, *WPDV2).combine([["a", "b"], ["x"]])


@pytest.mark.parametrize("cls", CLASSES)
def test_the_normalizer_applies_in_fit_and_in_vote(cls):
    lower = lambda t: Token(t.value.lower())
    cols, ref = WPDV2
    upper = [[v.upper() for v in c] for c in cols]
    kw = {"threshold": 2} if issubclass(cls, WPDVROVER) else {}
    a = cls(normalizer=lower, **kw).fit([upper], [[v.lower() for v in ref]])
    b = cls(**kw).fit([cols], [[v.lower() for v in ref]])
    got = a.combine([["A"], ["X"]])
    want = b.combine([["a"], ["x"]])
    assert [(c.key, c.score) for c in got.decisions[0].candidates] == [(c.key, c.score) for c in want.decisions[0].candidates]


# ---------------------------------------------------------------- the public voter in a ROVER

FAVOUR_C = ArpaLM({("A",): -2.0, ("B",): -3.0, ("C",): -1.0, ("<s>",): -99.0, ("</s>",): -1.0}, {}, 1)
# true key -> answer -> rate: the two sources give A or B for a true C, and mostly the third key for the others
CONFUSED = ({"A": {"A": 0.1, "B": 0.9}, "B": {"A": 0.1, "B": 0.9}, "C": {"A": 0.8, "B": 0.2}},
            {"A": {"A": 0.9, "B": 0.1}, "B": {"A": 0.9, "B": 0.1}, "C": {"A": 0.2, "B": 0.8}})

@pytest.mark.parametrize("aligner", [PositionalAligner, ProgressiveAligner])
@pytest.mark.parametrize("cls, want", [
    # TagPair: each pair of tags was seen with one reference
    (TagPairROVER, [{"P": 1.0}, {"P": 1.0}, {"R": 1.0}]),
    # WPDV, weights 1 1 1 2. Token (a, x): {} P 1/2 Q 1/4 R 1/4, {a} P 1, {x} P 1/2 R 1/2, {a, x} P 1: P 4/5, R 3/20, Q 1/20
    (WPDVROVER, [{"P": 0.8, "Q": 0.05, "R": 0.15}, {"P": 0.8, "Q": 0.15, "R": 0.05}, {"P": 0.2, "Q": 0.15, "R": 0.65}]),
])
def test_the_voter_in_a_rover_gives_the_scores_by_hand(cls, want, aligner):
    fitted = cls(**kw_for(cls)).fit([["a a b b", "x y y x"]], ["P P Q R"])
    result = ROVER(voter=StackedVoter(fitted), aligner=aligner()).combine(["a a b", "x y x"])
    # no source wrote the tag with the highest score of each token: P, P and R
    assert result.text == "P P R" and [d.flags for d in result.decisions] == [{"unproposed"}] * 3
    assert [scores(result, j) for j in range(3)] == [pytest.approx(w, abs=1e-12) for w in want]


@pytest.mark.parametrize("make, voter", [
    # every training token has the tags A and B and the reference C, so C has the probability 1
    (ROVER, lambda: StackedVoter(TagPairROVER().fit([[["A"], ["B"]]] * 2, [["C"]] * 2))),
    # Eq. 2.5 with equal marginals: A .1 * .1, B .1 * .1, C .8 * .8 for the answers A and B
    (ROVER, lambda: DawidSkeneVoter({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, CONFUSED)),
    # with .6, .399 and .001 the vote ranks A first (.006 against .00399 and .00064), and the LM takes C
    (lambda voter: LMNetworkROVER(FAVOUR_C, voter=voter), lambda: DawidSkeneVoter({"A": 0.6, "B": 0.399, "C": 0.001}, CONFUSED)),
])
def test_a_winner_that_no_source_proposed_writes_its_key(make, voter):
    d = make(voter=voter()).combine([[Token("A", 1.0, 2.0)], ["B"]]).decisions[0]
    assert (d.key, d.tokens, d.agreement) == ("C", (Token("C", 1.0, 2.0),), 0.0)
    assert d.flags >= {"unproposed", "time_borrowed"} and d.time_source == 0


@pytest.mark.parametrize("cls", CLASSES)
def test_the_voter_in_a_rover_gives_the_scores_of_the_class(cls):
    rng = random.Random(13)
    for sources in (1, 2, 3):
        train, test = random_items(rng, 6, sources), random_items(rng, 5, sources)
        fitted = cls(**kw_for(cls)).fit([tags for tags, _, _ in train], [truth for _, truth, _ in train])
        for tags, _, _ in test:
            got = ROVER(voter=StackedVoter(fitted), aligner=PositionalAligner()).combine(tags)
            want = fitted.combine(tags)
            assert [scores(got, j) for j in range(len(tags[0]))] == [scores(want, j) for j in range(len(tags[0]))]


@pytest.mark.parametrize("cls", CLASSES)
def test_the_voter_needs_a_token_of_each_source_in_every_slot(cls):
    fitted = fit(cls, *WPDV2)
    for gaps in (None, MemberGaps(1)):
        with pytest.raises(ValueError, match="one single-token cell for each source"):
            ROVER(voter=StackedVoter(fitted), gaps=gaps).combine([["a", "b"], ["x"]])


def test_the_voter_of_a_rover_with_words_says_that_they_are_missing():
    fitted = WPDVWordROVER(threshold=1).fit([["a b"]], ["P Q"], ["u v"])
    with pytest.raises(ValueError, match="needs the words of the item"):
        ROVER(voter=StackedVoter(fitted), aligner=PositionalAligner()).combine(["a b"])


@pytest.mark.parametrize("cls", [*CLASSES, WPDVWordROVER])
def test_a_vote_does_not_change_the_voter_and_describe_shows_no_cases(cls):
    words = ["u v"] if cls is WPDVWordROVER else []
    rover = cls().fit([["a b"]], ["P Q"], *([words] if words else []))
    voter, before = rover.voter, dict(vars(rover.voter))
    rover.combine(["a b"], *words)
    assert rover.voter is voter and vars(voter) == before
    assert describe(rover)["settings"]["voter"] == {
        "class": "pyrover.stacked.StackedVoter", "settings": {"rover": f"pyrover.stacked.{cls.__name__}"}}


def test_the_classes_are_rovers():
    assert issubclass(TagPairROVER, ROVER) and issubclass(WPDVROVER, ROVER)


# ---------------------------------------------------------------- determinism

SCRIPT = """
from pyrover import TagPairROVER, WPDVROVER
cols = [list("aaaaabbb"), list("xxxyyxyy"), list("uvuuvuvu")]
ref = list("PPQQQPQP")
for rover in (TagPairROVER(), WPDVROVER(threshold=2)):
    rover.fit([cols], [ref])
    for h in ([["a"], ["x"], ["u"]], [["b"], ["y"], ["z"]], [["z"], ["y"], ["u"]]):
        r = rover.combine(h)
        print(r.text, [(c.key, c.score, c.sources) for c in r.decisions[0].candidates], sorted(r.decisions[0].flags))
t = TagPairROVER().fit([cols], [ref])
print(sorted((k, sorted((a, sorted(c.items())) for a, c in v.items())) for k, v in t._pair.items()))
w = WPDVROVER(threshold=2).fit([cols], [ref])
print(sorted((k, sorted(c.items())) for k, c in w._table.items()))
"""


def run(seed):
    env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-I", "-c", SCRIPT], capture_output=True, text=True, env=env, check=True, cwd="/").stdout


def test_output_and_tables_are_identical_for_two_hash_seeds():
    a, b = run(0), run(1)
    assert a == b and a.count("\n") == 8


@pytest.mark.parametrize("cls", CLASSES)
def test_the_output_does_not_depend_on_the_order_of_the_items(cls):
    rng = random.Random(5)
    items, refs = [], []
    for _ in range(6):
        n = 8
        truth = [rng.choice("ABC") for _ in range(n)]
        items.append([[t if rng.random() < 0.7 else rng.choice("ABC") for t in truth] for _ in range(3)])
        refs.append(truth)
    kw = {"threshold": 2} if issubclass(cls, WPDVROVER) else {}
    a = cls(**kw).fit(items, refs)
    b = cls(**kw).fit(items[::-1], refs[::-1])
    test = [list("ABCABC"), list("BBCAAC"), list("ACCABB")]
    ra, rb = a.combine(test), b.combine(test)
    assert ra.values == rb.values
    for da, db in zip(ra.decisions, rb.decisions):
        assert [(c.key, c.score) for c in da.candidates] == [(c.key, c.score) for c in db.candidates]
        assert da.flags == db.flags


# ---------------------------------------------------------------- simulation


def rate(c):
    return sum(e for _, e in c) / sum(n for n, _ in c)


_labels = bench("labels")
simulate = _labels.simulate_stacked


SEEDS = [0, *map(slow, range(1, 5))]


@pytest.mark.parametrize("seed", SEEDS)
def test_simulation_stacked_voting_beats_precision_recall(seed):
    r = simulate(seed)
    for name in ("TagPairROVER", "WPDVROVER"):
        p = paired_bootstrap(r[name], r["PrecisionRecallROVER"], B=2000, alpha=0.025, seed=seed)
        assert p.high < 0, (name, p)
        assert rate(r[name]) < min(rate(r[f"tagger {i}"]) for i in range(3))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_simulation_gives_the_result_file(seed):
    assert close(bench("labels").run("stacked", seed), bench("results").load("labels")["stacked"][seed])


# ---------------------------------------------------------------- the docs

@pytest.mark.parametrize("name", ["TagPairROVER", "WPDVROVER", "WPDVWordROVER", "WPDVContextROVER", "MemoryBasedROVER"])
def test_the_example_of_the_docs_prints_the_output_that_the_page_shows(name, capsys):
    page = (ROOT / "docs" / "algorithms" / f"{name}.md").read_text()
    if name == "WPDVROVER":
        assert_prints_its_comments(fenced(docs_section("algorithms/WPDVROVER.md", "Example"))[0])
        page = docs_section("algorithms/WPDVROVER.md", "A longer example")
    code = page.split("```python\n")[1].split("```")[0]
    shown = page.split("```text\n")[1].split("```")[0]
    exec(code, {})
    assert capsys.readouterr().out == shown


def test_the_pages_are_in_the_index_and_the_sources_have_the_quotes():
    index = (ROOT / "docs" / "pages.md").read_text()
    assert "algorithms/TagPairROVER.md" in index and "algorithms/WPDVROVER.md" in index
    sources = (ROOT / "docs" / "sources.md").read_text()
    assert "we fall back on information on the individual taggers" in sources
    assert "this parameter is always set to 5" in sources
    assert "unproposed" in (ROOT / "docs" / "contract.md").read_text()


# ---------------------------------------------------------------- policies, diagnostics, copies, ties of equal str

def kw_for(cls):
    return {"threshold": 1} if issubclass(cls, WPDVROVER) else {}


def pair_rover(cls, a=8, **kw):
    """Training: the pair (A, B) has the reference C in `a` tokens of 10 and A in the others."""
    return cls(**kw_for(cls), **kw).fit([[["A"] * 10, ["B"] * 10]], [["C"] * a + ["A"] * (10 - a)])


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize(
    "policy, flags, key",
    [
        (Abstain(min_margin=1.0), {"abstained"}, "<?>"),
        (Abstain(min_margin=1.0, outcome="null"), {"abstained"}, None),
        (Abstain(min_margin=1.0, outcome="keep_anchor"), {"kept_anchor"}, "A"),
        (Protect({"x": {"A"}}, action="keep_anchor", anchor=0), {"critical_disagreement", "kept_anchor"}, "A"),
        (Protect({"x": {"A"}}, action="abstain", anchor=0), {"critical_disagreement", "critical_override", "abstained"}, "<?>"),
        (Blend(lambda d, n: {"A": 10.0, "C": 0.0}, threshold=1.0), {"scorer_override"}, "A"),
    ],
)
def test_a_policy_that_replaces_an_unproposed_winner_removes_the_flag(cls, policy, flags, key):
    d = pair_rover(cls, policies=[policy]).combine([["A"], ["B"]]).decisions[0]
    assert d.key == key and d.flags == flags


@pytest.mark.parametrize("cls", CLASSES)
def test_blend_threshold_mode_switches_to_an_unproposed_candidate(cls):
    # A wins with 0.6 against C with 0.4. C has no source.
    rover = pair_rover(cls, a=4, policies=[Blend(lambda d, n: {"C": 10.0, "A": 0.0, "B": 0.0}, threshold=1.0)])
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert d.key == "C" and d.tokens == (Token("C"),) and d.time_source is None
    assert d.flags == {"unproposed", "scorer_override"}
    timed = [[Token("A", start=0.0, end=1.0)], [Token("B", start=2.0, end=3.0)]]
    d = rover.combine(timed).decisions[0]
    assert d.tokens == (Token("C", start=0.0, end=1.0),) and d.time_source == 0
    assert d.flags == {"unproposed", "scorer_override", "time_borrowed"}


@pytest.mark.parametrize("cls", CLASSES)
def test_blend_tie_mode_keeps_the_winner_over_an_unproposed_candidate(cls):
    # A and C both score 0.5, and A wins on the tie chain. The support (vote_weight) of A and B is 1, of C 0:
    # the best candidate of the scorer, C, does not have the top support, so tie mode does not switch.
    rover = pair_rover(cls, a=5, policies=[Blend(lambda d, n: {"C": 10.0, "A": 0.0}, threshold=100.0)])
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert d.key == "A" and d.tokens == (Token("A"),)
    assert "scorer_tiebreak" not in d.flags and "unproposed" not in d.flags


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("policy", [Abstain(min_agreement=0.5), Abstain(min_margin=0.5), Abstain(min_margin=0.5, outcome="null")])
def test_abstain_measures_support_not_the_stacked_score(cls, policy):
    # 3 sources all say A; training: A 38 times, B 2 times. A has support 3 of 3 (agreement 1, margin 3 / 3 = 1),
    # although its WPDV score is 0.95 and its TagPair score 2.85.
    rover = cls(**kw_for(cls), policies=[policy]).fit([[["A"] * 40] * 3], [["A"] * 38 + ["B"] * 2])
    d = rover.combine([["A"], ["A"], ["A"]]).decisions[0]
    assert d.key == "A" and "abstained" not in d.flags


def test_rover_output_tokens_of_a_key_without_sources_needs_no_stacked_class():
    from pyrover.voting import Candidate
    heavy = [pyrover.Hypothesis((Token("a", start=0.0, end=1.0),)), pyrover.Hypothesis((Token("b", start=2.0, end=4.0),), weight=3.0)]
    net = ROVER().align(heavy)
    tokens, flag, source = ROVER._output_tokens(Candidate("z", 0.0, ()), net.slots[0], net)
    assert (tokens, flag, source) == ((Token("z", start=2.0, end=4.0),), "time_borrowed", 1)


@pytest.mark.parametrize("cls", [TagPairROVER, WPDVROVER, MemoryBasedROVER])
def test_contested_counts_an_unproposed_win_as_unmatched(cls):
    # Pair (A, B): C 8, A 2. Pair (A, Y): A 3, Y 1. Slot 0 is won by C that no source proposed. Slot 1 is won by A (source 0 alone).
    rover = cls(**kw_for(cls)).fit(
        [[["A"] * 14, ["B"] * 10 + ["Y"] * 4]], [["C"] * 8 + ["A"] * 2 + ["A"] * 3 + ["Y"]]
    )
    r = rover.combine([["A", "A"], ["B", "Y"]])
    assert [d.key for d in r.decisions] == ["C", "A"]
    c = contested([r])
    assert (c.slots, c.contested, c.ties, c.wins, c.sole_wins, c.unmatched) == (2, 2, 0, (1, 0), (1, 0), 1)


@pytest.mark.parametrize("cls", CLASSES)
def test_tags_that_share_str_are_ordered_by_type_name_then_repr_in_both_item_orders(cls):
    # The tags 1 and "1" tie in score, accuracy and frequency, and have the same str. The type name "int" is below "str".
    kw = kw_for(cls)
    for items, refs in (([[["x"]], [["x"]]], [[1], ["1"]]), ([[["x"]], [["x"]]][::-1], [["1"], [1]])):
        d = cls(**kw).fit(items, refs).combine([["x"]]).decisions[0]
        assert d.key == 1 and isinstance(d.key, int) and "tie" in d.flags
        assert [c.key for c in d.candidates] == [1, "1"]


@pytest.mark.parametrize("cls", CLASSES)
def test_a_copy_that_is_refitted_votes_with_its_own_tables(cls):
    kw = kw_for(cls)
    a = cls(**kw).fit([[["A"], ["B"]]], [["C"]])
    b = copy.copy(a)
    b.fit([[["A"], ["B"]]], [["D"]])
    assert b.combine([["A"], ["B"]]).values == ["D"]
    assert a.combine([["A"], ["B"]]).values == ["C"]
    assert b.combine([["A"], ["B"]]).values == ["D"]


from dataclasses import dataclass


@dataclass(frozen=True)
class Same:
    n: int

    def __str__(self):
        return "same"


@pytest.mark.parametrize("cls", CLASSES)
def test_tags_of_one_type_that_share_str_are_ordered_by_repr(cls):
    kw = kw_for(cls)
    for first, second in ((Same(1), Same(2)), (Same(2), Same(1))):
        d = cls(**kw).fit([[["x"]], [["x"]]], [[first], [second]]).combine([["x"]]).decisions[0]
        assert d.key == Same(1)
