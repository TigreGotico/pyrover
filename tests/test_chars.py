from __future__ import annotations

import itertools
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from helpers import assert_prints_its_comments, bench, close, docs_section, fenced, slow
from pyrover import (
    Abstain, CharROVER, ConfusionNetwork, ConfusionNetworkCombination, Hypothesis, ISRIVote, MemberGaps, POAligner,
    PositionalAligner, ProgressiveAligner, ROVER, SplitMergeROVER, StarAligner, TagPairROVER, TimeCost, Token, TwoLevelROVER,
    ZeroOne,
)
from pyrover.align import Step
from pyrover.diagnostics import contested
from pyrover.network import Network, Slot, default_key
from pyrover.stacked import StackedVoter
from pyrover.voting import Candidate, ConfidenceVoter, FrequencyVoter

ROOT = Path(__file__).resolve().parent.parent


def one_round_network(a: str, b: str, steps) -> Network:
    """Two sources, merged by hand: source 0 seeds the slots, `steps` merges source 1."""
    net = Network([Hypothesis.of(list(a)), Hypothesis.of(list(b))], default_key)
    net.seed(0)
    net.merge(1, steps)
    return net


# ---------------------------------------------------------------- Correia 2022: 23, 120, 153 give 123

def test_correia_example_right_aligned_vote_gives_123_with_the_three_flags():
    result = TwoLevelROVER(align="right").combine(["23", "120", "153"])
    (d,) = result.decisions
    # by hand: the word vote ties 1-1-1; right-aligned, the digits are (blank, 1, 1), (2, 2, 5), (3, 0, 3)
    assert result.text == "123"
    assert d.key == "123" and d.tokens == (Token("123"),)
    assert d.flags == {"tie", "unproposed", "char_vote"}
    assert [(c.key, c.weight, c.sources) for c in d.candidates] == [
        ("23", 1.0, (0,)), ("120", 1.0, (1,)), ("153", 1.0, (2,)), ("123", 0.0, ()),
    ]
    assert d.agreement == 0.0 and d.score == 0.0
    assert d.margin == pytest.approx(-1 / 3)


def test_correia_example_with_two_engines_that_agree_needs_no_character_vote():
    result = TwoLevelROVER(align="right").combine(["123", "120", "123"])
    (d,) = result.decisions
    assert result.text == "123"
    assert d.flags == set()
    assert d.candidates[0].weight == 2.0 and d.candidates[0].sources == (0, 2)


def test_character_vote_borrows_the_times_of_the_heaviest_timed_cell_for_an_unproposed_word():
    hyps = [
        Hypothesis((Token("23", 0.0, 1.0),)),
        Hypothesis((Token("120", 0.5, 1.5),)),
        Hypothesis((Token("153", 1.0, 2.0),)),
    ]
    result = TwoLevelROVER(align="right").combine(hyps, [1.0, 1.0, 1.0])
    (d,) = result.decisions
    # equal weights: the first timed cell is the donor
    assert d.tokens == (Token("123", 0.0, 1.0),)
    assert d.time_source == 0 and d.flags == {"tie", "unproposed", "char_vote", "time_borrowed"}
    heavy = TwoLevelROVER(align="right").combine(hyps, [1.0, 1.0, 1.0 + 1e-9])
    assert heavy.decisions[0].key == "153"  # a weight above the others wins the word vote: no tie, no character vote


# one voter wins each position differently in each alignment:
# X = xab, Y = ab, Z = abz, equal weights, merge order X, Y, Z
THREE = ["xab", "ab", "abz"]


@pytest.mark.parametrize(
    "align, expected, flags",
    [
        # right: (x, blank, a) tie -> x of X; (a, a, b) -> a; (b, b, z) -> b
        ("right", "xab", {"tie", "char_vote"}),
        # left: (x, a, a) -> a; (a, b, b) -> b; (b, blank, z) tie -> b of X
        ("left", "abb", {"tie", "char_vote", "unproposed"}),
        # aligned: x is in a slot of X alone, so blank wins 2-1; then a, b; z is in a slot of Z alone, so blank wins
        ("aligned", "ab", {"tie", "char_vote"}),
    ],
)
def test_the_three_alignments_of_the_character_vote_differ(align, expected, flags):
    result = TwoLevelROVER(align=align).combine(THREE)
    assert result.text == expected
    assert result.decisions[0].flags == flags


def test_left_alignment_gives_13_on_the_correia_numbers():
    # by hand: (2, 1, 1) -> 1; (3, 2, 5) tie -> 3 of the first voter; (blank, 0, 3) tie -> blank of the first voter
    assert TwoLevelROVER(align="left")(["23", "120", "153"]) == "13"


def test_aligned_character_vote_gives_123_on_the_correia_numbers():
    # by hand: "120" against "23": insert 1, pair 2-2, pair 0-3 (cost 2); "153" pairs 1-1, 5-2, 3-3 (cost 1)
    assert TwoLevelROVER(align="aligned")(["23", "120", "153"]) == "123"


def test_a_tie_in_a_column_goes_to_the_first_voter_in_merge_order():
    # centroid: all words are 1 apart, so the order is canonical: "ab", "abz", "xab". Right-aligned, the first
    # column is (blank, a, x): a 3-way tie, and blank is first.
    for perm in itertools.permutations(THREE):
        assert TwoLevelROVER(align="right", order="centroid")(list(perm)) == "ab"


def test_a_source_weight_decides_the_column_before_the_first_voter():
    # weights 1, 1, 3 on "23", "120", "153": the word vote has a winner (153), so no character vote
    result = TwoLevelROVER(align="right").combine(["23", "120", "153"], [1, 1, 3])
    assert result.text == "153" and result.decisions[0].flags == set()
    # contested="no_majority": 3 of 5 is a majority, no character vote either
    assert TwoLevelROVER(align="right", contested="no_majority").combine(["23", "120", "153"], [1, 1, 3]).decisions[0].flags == set()
    # weights 1, 1, 2: the winner has 2 of 4, which is not above half. The digits vote with the weights:
    # (blank 1, 1 1, 1 2) -> 1; (2 1, 2 1, 5 2) tie 2-2 -> 2, the digit of the first voter; (3 1, 0 1, 3 2) -> 3
    heavy = TwoLevelROVER(align="right", contested="no_majority").combine(["23", "120", "153"], [1, 1, 2])
    assert heavy.text == "123" and "char_vote" in heavy.decisions[0].flags


def test_the_character_vote_counts_the_source_weights():
    # "xa" has 2 (one source, weight 2), "yb" has 2 (two sources): the word vote ties.
    # Weighted columns: (x 2, y 1, y 1) tie -> x of the first voter; (a 2, b 1, b 1) tie -> a. Unweighted, y and b win.
    result = TwoLevelROVER(align="right").combine(["xa", "yb", "yb"], [2, 1, 1])
    assert result.text == "xa" and result.decisions[0].flags == {"tie", "char_vote"}
    assert TwoLevelROVER(align="right").combine(["xa", "yb", "yb"]).text == "yb"


def test_no_majority_contests_a_plurality_that_is_not_above_half():
    forms = ["pq", "pq", "rt", "ru", "rv"]
    plain = TwoLevelROVER(align="right").combine(forms)
    assert plain.text == "pq" and plain.decisions[0].flags == set()  # 2 of 5 wins with no tie
    result = TwoLevelROVER(align="right", contested="no_majority").combine(forms)
    # by hand: first column p 2, r 3 -> r; second column q 2, t 1, u 1, v 1 -> q
    assert result.text == "rq"
    assert result.decisions[0].flags == {"unproposed", "char_vote"}
    assert result.decisions[0].margin == pytest.approx(0.0 - 2 / 5)


def test_no_majority_does_not_contest_a_winner_above_half():
    result = TwoLevelROVER(align="right", contested="no_majority").combine(["a", "a", "a", "b"])
    assert result.decisions[0].flags == set()
    # exactly half is not above half
    half = TwoLevelROVER(align="right", contested="no_majority").combine(["a", "a", "b", "c"])
    assert half.text == "a" and half.decisions[0].flags == {"char_vote"}
    assert half.decisions[0].candidates[0].sources == (0, 1)
    assert half.decisions[0].agreement == 0.5 and half.decisions[0].score == 0.5


def test_an_empty_character_vote_is_the_null_candidate_when_a_source_proposed_it():
    # two voters have no word, two have "a"; the tie goes to the first voter, whose cell is empty
    result = TwoLevelROVER().combine([["a"], ["a"], [], []])
    assert result.text == "a"  # the "a" voters come first: "a" wins the character vote
    result = TwoLevelROVER().combine([[], [], ["a"], ["a"]])
    (d,) = result.decisions
    assert result.text == "" and d.key is None and d.tokens == ()
    assert d.flags == {"tie", "char_vote"}


def test_a_silent_source_does_not_vote_in_the_character_vote():
    # the fifth source has no word and weight 5; with a member gap it does not vote, so the others decide:
    # ab 2, cd 2 tie; (a, a, c, c) -> a, (b, b, d, d) -> b
    rover = TwoLevelROVER(align="right", gaps=MemberGaps(1))
    result = rover.combine([["ab"], ["ab"], ["cd"], ["cd"], []], [1, 1, 1, 1, 5])
    assert result.text == "ab"
    assert result.decisions[0].flags == {"tie", "member_gap", "char_vote"}


class NoSubstitution(ZeroOne):
    def match(self, tokens, slot, net):
        return 0.0 if net.key((tokens[0].value,)) in slot.weights else None

    def pair_row(self, token, slots, net):
        return [self.match((token,), s, net) for s in slots]


def test_a_character_vote_that_gives_nothing_is_a_null_decision_that_no_source_proposed():
    # three one-character words that cannot pair: every column has 1 vote for a character and 2 for blank
    rover = TwoLevelROVER(align="aligned")
    rover._char_aligner = ProgressiveAligner(cost=NoSubstitution())
    result = rover.combine(["a", "b", "c"])
    (d,) = result.decisions
    assert result.text == "" and d.key is None and d.tokens == ()
    assert d.flags == {"tie", "char_vote", "unproposed"}
    assert [(c.key, c.weight, c.sources) for c in d.candidates][-1] == (None, 0.0, ())


def test_two_level_leaves_the_slots_with_a_winner_alone():
    sources = ["the cat sat", "the cat sat", "a cat sad"]
    assert TwoLevelROVER().combine(sources).values == ROVER().combine(sources).values == ["the", "cat", "sat"]
    assert all("char_vote" not in d.flags for d in TwoLevelROVER().combine(sources).decisions)


def test_two_level_takes_a_voter_and_the_other_arguments_of_rover():
    voter = ConfidenceVoter("avg", 0.0, 0.0)
    hyps = [Hypothesis((Token("ab", conf=0.9),)), Hypothesis((Token("ac", conf=0.2),)), Hypothesis((Token("ac", conf=0.3),))]
    assert TwoLevelROVER(voter=voter)(hyps) == "ab"


# ---------------------------------------------------------------- ISRI vote: the region vote

def test_isri_null_wins_round_one_and_cuts_the_longer_voter():
    # network: a | (*,*,D) | (*,*,E) | (B,C,F) | z. The region texts are "B", "C" and "DEF".
    # round 0: B, C, D one vote each, tie, B is placed first. Round 1: blank, blank, E: blank wins 2-1, the region ends.
    result = ISRIVote().combine(["aBz", "aCz", "aDEFz"])
    assert result.text == "aBz"
    assert [d.key for d in result.decisions] == ["a", "B", None, "z"]
    first, null = result.decisions[1], result.decisions[2]
    assert first.flags == {"tie"} and first.cells == {0: (1,), 1: (1,), 2: (1,)}
    assert [(c.key, c.weight, c.sources) for c in first.candidates] == [("B", 1.0, (0,)), ("C", 1.0, (1,)), ("D", 1.0, (2,))]
    assert null.cells == {0: (), 1: (), 2: (2,)} and null.tokens == () and null.flags == set()
    assert [(c.key, c.weight) for c in null.candidates] == [(None, 2.0), ("E", 1.0)]
    # the characters after the stop round are in no slot
    assert len(result.network.slots) == 4
    assert [d.index for d in result.decisions] == [0, 1, 2, 3]
    assert [s.weights for s in result.network.slots] == [
        {"a": 3.0}, {"B": 1.0, "C": 1.0, "D": 1.0}, {None: 2.0, "E": 1.0}, {"z": 3.0},
    ]
    assert result.network.order == (0, 1, 2)


def test_isri_source_weights_are_the_votes():
    # weights 1, 1, 3: round 0 D 3 vs B 1, C 1; round 1 E 3 vs blank 2; round 2 F 3 vs blank 2; no round 3
    result = ISRIVote().combine(["aBz", "aCz", "aDEFz"], [1, 1, 3])
    assert result.text == "aDEFz"
    assert [d.key for d in result.decisions] == ["a", "D", "E", "F", "z"]


def test_isri_a_tie_goes_to_the_candidate_placed_first_not_to_the_first_in_the_alphabet():
    assert ISRIVote()(["aXz", "aBz"]) == "aXz"
    assert ISRIVote()(["aBz", "aXz"]) == "aBz"
    # the null candidate is placed by its voter too
    assert ISRIVote()(["aBz", "aBCz"]) == "aBz"
    assert ISRIVote()(["aBCz", "aBz"]) == "aBCz"


def test_isri_tie_between_two_voters_marks_the_decision_and_the_runner_up_follows():
    result = ISRIVote().combine(["aXz", "aBz"])
    d = result.decisions[1]
    assert d.key == "X" and d.flags == {"tie"} and d.margin == 0.0


def test_isri_the_vote_is_left_aligned_inside_the_region_and_can_differ_from_the_aligned_vote():
    # network: a | (p,*,*) | (q,q,r) | z. Region texts: "pq", "q", "r".
    # left: round 0 p, q, r tie -> p; round 1 q, blank, blank -> blank wins, the region ends: "apz".
    # aligned: slot 1 has blank 2-1 and slot 2 has q 2-1: "aqz".
    sources = ["apqz", "aqz", "arz"]
    assert ISRIVote()(sources) == "apz"
    assert CharROVER()(sources) == "aqz"


def test_isri_a_region_that_stops_does_not_stop_the_next_region():
    # region 1: texts "B", "C", "DF": round 0 tie -> B, round 1 blank wins and the region ends.
    # region 2: one slot (D, E, E): E has 2 votes.
    result = ISRIVote().combine(["aBcDz", "aCcEz", "aDFcEz"])
    assert result.text == "aBcEz"
    assert [d.key for d in result.decisions] == ["a", "B", None, "c", "E", "z"]


def test_isri_two_regions_vote_alone():
    result = ISRIVote().combine(["aBcDz", "aXcDz", "aXcYz"])
    assert result.text == "aXcDz"
    assert len(result.decisions) == 5 and all(d.flags == set() for d in result.decisions)


def test_isri_a_reject_character_gives_no_vote():
    # slot (?, ?, X): without a reject character "?" has 2 votes; with it, X is the only vote
    assert ISRIVote()(["a?z", "a?z", "aXz"]) == "a?z"
    result = ISRIVote(reject="?").combine(["a?z", "a?z", "aXz"])
    assert result.text == "aXz"
    d = result.decisions[1]
    assert [(c.key, c.sources) for c in d.candidates] == [("X", (2,))]
    assert d.cells == {0: (1,), 1: (1,), 2: (1,)}  # the cells keep the characters that gave no vote


def test_isri_a_reject_character_does_not_stop_the_null_candidate_from_winning():
    # region texts "?" and "": the reject gives no vote, so blank has the only vote and the region ends
    assert ISRIVote(reject="?")(["a?z", "az"]) == "az"
    # without a reject character the tie goes to "?", the first placed
    assert ISRIVote()(["a?z", "az"]) == "a?z"


def test_isri_all_voters_reject_in_one_round_and_the_output_is_the_reject_character():
    # slots: a | (blank, ?) | (?, blank) | z. The region texts are "?" and "?": both give the reject character in round 0
    net = one_round_network(
        "a?z", "a?z",
        [Step((0, 1), (0, 1)), Step((1, 2), (1, 1)), Step((2, 2), (1, 2)), Step((2, 3), (2, 3))],
    )
    assert [net.values(j, 0) for j in range(4)] == [("a",), (), ("?",), ("z",)]
    result = ISRIVote(reject="?").vote(net)
    assert result.text == "a?z"
    d = result.decisions[1]
    assert d.key == "?" and d.cells == {0: (1,), 1: (1,)}
    assert [(c.key, c.weight, c.sources) for c in d.candidates] == [("?", 2.0, (0, 1))]
    assert [x.key for x in result.decisions] == ["a", "?", "z"]


def test_isri_one_voter_rejects_and_one_gives_a_character_in_the_same_round():
    # region texts "?" and "X": the reject gives no vote, so X wins
    net = one_round_network(
        "a?z", "aXz",
        [Step((0, 1), (0, 1)), Step((1, 2), (1, 2)), Step((2, 3), (2, 3))],
    )
    result = ISRIVote(reject="?").vote(net)
    assert result.text == "aXz"


# rice1996, section 1.2 (p. 1) and section 2.8 (p. 15): the suspect marker, -w and -s

def test_isri_a_suspect_marker_is_not_a_character_of_the_text():
    # the example of section 1.2
    assert ISRIVote(suspect="^")(["Ne^vada"]) == "Nevada"
    assert ISRIVote()(["Ne^vada"]) == "Ne^vada"
    assert ISRIVote(suspect="^", suspect_weight=0)(["^ab", "xb"]) == "xb"  # on the first character
    # a marker at the end, a marked marker, and the words of a hypothesis
    assert ISRIVote(suspect="^")(["a^"]) == "a"
    assert ISRIVote(suspect="^")(["a^^"]) == "a^"
    assert ISRIVote(suspect="^")([Hypothesis((Token("N^e"), Token("^v")))]) == "Ne v"


def test_isri_a_suspect_character_has_a_fraction_of_a_vote():
    # X has 2 marked votes. With 1/2: 2 * 1/2 = 1 against 1, a tie, and X is placed first. Below 1/2, B wins.
    sources = ["a^Xz", "a^Xz", "aBz"]
    result = ISRIVote(suspect="^", suspect_weight=0.5).combine(sources)
    assert result.text == "aXz"
    assert [(c.key, c.weight, c.sources) for c in result.decisions[1].candidates] == [("X", 1.0, (0, 1)), ("B", 1.0, (2,))]
    assert result.decisions[1].flags == {"tie"}
    assert ISRIVote(suspect="^", suspect_weight=0.4)(sources) == "aBz"
    assert ISRIVote(suspect="^", suspect_weight=0)(sources) == "aBz"
    assert ISRIVote(suspect="^")(sources) == "aXz"
    # the fraction multiplies the weight of the source: 3 * 0.5 = 1.5 against 1 + 1
    assert ISRIVote(suspect="^", suspect_weight=0.5).combine(["a^Xz", "aBz", "aBz"], [3, 1, 1]).text == "aBz"
    assert ISRIVote(suspect="^").combine(["a^Xz", "aBz", "aBz"], [3, 1, 1]).text == "aXz"


def test_isri_a_character_with_no_more_than_the_limit_is_suspect():
    # "output characters that receive one-third or less of the possible number of votes": B has 1 of 3, X has 2 of 3
    limit = Fraction(1, 3)
    assert [d.flags for d in ISRIVote(suspect_limit=limit).combine(["aBz", "aCz", "aDz"]).decisions] == [set(), {"tie", "suspect"}, set()]
    assert [d.flags for d in ISRIVote(suspect_limit=limit).combine(["aXz", "aXz", "aDz"]).decisions] == [set(), set(), set()]
    assert "suspect" in ISRIVote(suspect_limit=Fraction(2, 3)).combine(["aXz", "aXz", "aDz"]).decisions[1].flags
    # floats and fractions meet at the boundary: 1 of 5 votes, 4 of 5, and 1/3 of a vote of 1
    assert "suspect" in ISRIVote(suspect_limit=Fraction(1, 5)).combine(["aQz", "aWz", "aEz", "aRz", "aTz"]).decisions[1].flags
    assert "suspect" in ISRIVote(suspect_limit=Fraction(4, 5)).combine(["aXz"] * 4 + ["aBz"]).decisions[1].flags
    third = ISRIVote(suspect="^", suspect_weight=Fraction(1, 3), suspect_limit=1 / 3)
    assert "suspect" in third.combine(["a^X"], weights=[1]).decisions[1].flags
    # three marked votes of 1/4 are a quarter of the possible votes, also where all sources agree
    result = ISRIVote(suspect="^", suspect_weight=0.25, suspect_limit=0.25).combine(["a^b"] * 3)
    assert [d.flags for d in result.decisions] == [set(), {"suspect"}]
    # no character, no mark
    null = ISRIVote(suspect_limit=1).combine(["az", "az", "aXz"]).decisions[1]
    assert null.key is None and null.flags == set()


def test_isri_the_result_has_no_trace_of_the_markers():
    marked, plain = ISRIVote(suspect="^").combine(["Ne^vada", "Newada"]), ISRIVote().combine(["Nevada", "Newada"])
    assert marked.tokens == plain.tokens
    assert marked.network.sources == plain.network.sources
    assert all(type(t) is Token for h in marked.network.sources for t in h.tokens)
    (dropped,) = ISRIVote(nearest=3, suspect="^").combine(["ab", "ab", "ab", "x^yzzz"]).dropped
    assert dropped.tokens == Hypothesis.of("xyzzz", tokenizer=list).tokens
    assert all(type(t) is Token for t in dropped.tokens)


def test_isri_a_reject_character_of_the_output_is_not_suspect():
    engine = ISRIVote(suspect="^", reject="~", suspect_weight=0.5, suspect_limit=0.5)
    result = engine.combine(["a^~z", "a^~z"])
    assert result.text == "a~z" and result.decisions[1].flags == set()


# The option -O (isri_vote, lines 130 to 243): the texts whose counts of character pairs are nearest to the median vote.
# The pairs bc and cd are in three of five texts: median 1. Each other pair is in two texts or fewer: median 0.
# The distances: 1b, 2b and 2b are 1 each. 1x, xx (3 times), and no bc and no cd are 6. So are 1y, yy and the rest.
PAIRS = ["1bcd", "1xxxx", "2bcd", "1yyyy", "2bcd"]


def test_isri_only_the_texts_nearest_to_the_median_vote():
    assert ISRIVote()(PAIRS)[0] == "1"  # 3 votes to 2
    result = ISRIVote(nearest=3).combine([Hypothesis((Token(t),), source=f"s{i}") for i, t in enumerate(PAIRS)])
    assert result.text == "2bcd"
    assert [h.source for h in result.network.sources] == ["s0", "s2", "s4"]
    assert [h.source for h in result.dropped] == ["s1", "s3"]
    assert [(c.key, c.sources) for c in result.decisions[0].candidates] == [("2", (1, 2)), ("1", (0,))]


def test_isri_the_votes_of_the_nearest_texts_are_the_base_of_the_limit():
    # "2" has 2 of 3 votes. Of five votes, 2 are 0.4.
    assert "suspect" not in ISRIVote(nearest=3, suspect_limit=0.5).combine(PAIRS).decisions[0].flags
    assert "suspect" in ISRIVote(nearest=3, suspect_limit=Fraction(2, 3)).combine(PAIRS).decisions[0].flags


def test_isri_the_nearest_text_wins_a_tie():
    # bc is in 3 texts and cd in 2: median 1. The first text has 1b and cx and lacks cd: 3. The others have 2b or 3b: 1.
    texts = ["1bcx", "2bcd", "3bcd"]
    assert ISRIVote()(texts) == "1bcd"
    assert ISRIVote(nearest=3)(texts) == "2bcd"
    assert ISRIVote(nearest=1)(texts) == "2bcd"


def test_isri_the_texts_that_do_not_vote_are_not_aligned():
    # aa has the counts 0, 1, 0, 1: median 0.5. ac has 0, 1, 1, 0: median 0.5. cb is in one text, and a~ has a reject: 0.
    # The distances are 2 (a~: 0.5 + 0.5 + 1), 1 (^aac), 2 (acb) and 1 (aa), so ^aac, aa and a~ vote, in this order.
    # The first characters are a (1/2), a and a. The second are a, a and a reject. The third are c (1) and two nulls.
    engine = ISRIVote(nearest=3, suspect="^", reject="~", suspect_weight=Fraction(1, 2))
    items = [Hypothesis((Token(t),), source=t) for t in ["a~", "^aac", "acb", "aa"]]
    result = engine.combine(items, weights=[1] * 4)
    assert result.text == "aa"
    assert [h.source for h in result.network.sources] == ["^aac", "aa", "a~"]
    assert [h.source for h in result.dropped] == ["acb"]


def test_isri_a_pair_with_a_reject_character_has_the_median_0():
    # ~b has the counts 0, 1, 1. With the median 0, each text has the distance 1, and the first one is taken.
    # With the median 1, the first text has 2, and the second 0.
    assert ISRIVote(nearest=1, reject="~")(["ab", "~b", "~b"]) == "ab"
    assert ISRIVote(nearest=1)(["ab", "~b", "~b"]) == "~b"


def test_isri_the_median_of_an_even_number_of_texts():
    # aa has the counts 0, 1, 2 and 9: the median 1.5 is nearest to 1 and 2. All other pairs are 0.
    assert ISRIVote(nearest=2).combine(["a", "aa", "aaa", "a" * 10]).network.sources[1].tokens == Hypothesis.of("aaa", tokenizer=list).tokens


@pytest.mark.parametrize("nearest", [0, 2.0, True, "3"])
def test_isri_a_wrong_number_of_voters(nearest):
    with pytest.raises(ValueError, match="nearest must be None or an integer of at least 1"):
        ISRIVote(nearest=nearest)


@pytest.mark.parametrize("options, error, text", [
    ({"suspect": "^^"}, ValueError, "suspect must be one character or None"),
    ({"suspect": "^", "reject": "^"}, ValueError, "reject and suspect must be two characters"),
    ({"suspect": "^", "suspect_weight": 2}, ValueError, r"suspect_weight must be a number in \[0, 1\], got 2"),
    ({"suspect_limit": -1}, ValueError, r"suspect_limit must be a number in \[0, 1\], got -1"),
    ({"suspect_weight": 0.5}, TypeError, "suspect_weight needs suspect"),
])
def test_isri_wrong_suspect_options(options, error, text):
    with pytest.raises(error, match=text):
        ISRIVote(**options)


def test_isri_policies_see_the_round_network():
    result = ISRIVote(policies=[Abstain(outcome="keep_anchor", anchor=1)]).combine(["aXz", "aBz"])
    # the tie is contested, and the anchor is source 1
    assert result.text == "aBz"
    assert result.decisions[1].flags == {"tie", "kept_anchor"}


def test_isri_with_one_source_returns_the_source():
    assert ISRIVote()(["abc"]) == "abc"


# ---------------------------------------------------------------- Wemhoener 2013: a word that no source has

# The strings are ours: each source has one wrong character in a different place, so no source has the word.
WONDER = ["it was wxnderful", "it was wonderfal", "it was wondertul"]


def test_the_character_vote_gives_a_word_that_no_source_has():
    assert not any(s == "it was wonderful" for s in WONDER)
    # the word vote ties 1-1-1 on the third word and the first source wins
    assert ROVER()(WONDER) == "it was wxnderful"
    assert CharROVER()(WONDER) == "it was wonderful"
    assert ISRIVote()(WONDER) == "it was wonderful"
    assert CharROVER(order="centroid")(WONDER) == "it was wonderful"


def test_a_wrong_or_an_inserted_character_of_one_source_is_voted_out():
    assert CharROVER()(["the", "the", "tbe"]) == "the"  # b meets h: h has 2 votes
    assert CharROVER()(["the", "the", "tbhe"]) == "the"  # the inserted b meets blank: blank has 2 votes


def test_character_output_that_no_source_proposed_is_made_of_proposed_characters():
    result = CharROVER().combine(WONDER)
    seen = set("".join(WONDER))
    assert set(result.text) <= seen
    assert all(c.sources for d in result.decisions for c in d.candidates if c.key == d.key)


def test_hypotheses_given_as_character_lists_are_taken_as_they_are():
    assert CharROVER()([list("abc"), list("abd"), list("abc")]) == "abc"


# ---------------------------------------------------------------- Hieronymus 2009: the confidence of a word goes to its characters

def test_a_word_hypothesis_becomes_characters_with_the_confidence_and_times_of_the_word():
    h = Hypothesis((Token("ab", 1.0, 2.0, 0.9, meta="m"), Token("c", 2.5, 3.0, 0.5)), source="s", weight=2.0)
    (source,) = CharROVER().align([h]).sources
    assert source.source == "s" and source.weight == 2.0
    assert source.tokens == (
        Token("a", 1.0, 2.0, 0.9),
        Token("b", 1.0, 2.0, 0.9),
        Token(" ", 2.0, 2.0, 0.9),  # the space: the confidence of the word before it, its end as start and end
        Token("c", 2.5, 3.0, 0.5),
    )
    assert all(t.meta is None for t in source.tokens)


def test_word_conf_false_drops_the_confidences_and_keeps_the_times():
    h = Hypothesis((Token("ab", 1.0, 2.0, 0.9), Token("c", 2.5, 3.0, 0.5)))
    (source,) = CharROVER(word_conf=False).align([h]).sources
    assert [t.conf for t in source.tokens] == [None] * 4
    assert [(t.start, t.end) for t in source.tokens] == [(1.0, 2.0), (1.0, 2.0), (2.0, 2.0), (2.5, 3.0)]


def test_words_without_times_give_characters_without_times():
    (source,) = CharROVER().align([Hypothesis((Token("ab"), Token("c")))]).sources
    assert [(t.value, t.start, t.end, t.conf) for t in source.tokens] == [
        ("a", None, None, None), ("b", None, None, None), (" ", None, None, None), ("c", None, None, None),
    ]


TIMED_WORDS = [  # issue 111: the same text, with other times in each source
    Hypothesis((Token("d", a, b), Token("b", c, d)))
    for a, b, c, d in ((0.001, 0.108, 0.127, 0.231), (0.016, 0.103, 0.128, 0.233), (0.015, 0.110, 0.120, 0.225))
]


@pytest.mark.parametrize("engine", [CharROVER, ISRIVote])
def test_a_cost_on_times_refuses_the_characters_of_a_word(engine):
    message = r"^source \d, token 0 \('d'\) is a character with only the times of its word$"
    rebuild = lambda t: Token(t.value, t.start, t.end)
    for options in ({"cost": TimeCost()}, {"cost": TimeCost(), "normalizer": rebuild}, {"aligner": StarAligner(TimeCost())}, {"aligner": POAligner(TimeCost())}):
        with pytest.raises(ValueError, match=message):
            engine(**options)(TIMED_WORDS)


@pytest.mark.parametrize("engine", [CharROVER, ISRIVote])
def test_untimed_is_the_cost_of_the_characters_of_a_word(engine):
    result = engine(cost=TimeCost(untimed=1.0)).combine(TIMED_WORDS)
    assert result.text == "d b"
    assert [(t.start, t.end) for t in result.tokens] == [(0.001, 0.108), (0.108, 0.108), (0.127, 0.231)]


def test_a_cost_on_times_takes_characters_with_their_own_times():
    sources = [[Token("d", 0.0, 0.1), Token(" ", 0.1, 0.2), Token("b", 0.2, 0.3)], [Token("d", 0.01, 0.11), Token(" ", 0.11, 0.19), Token("b", 0.19, 0.3)]]
    assert CharROVER(cost=TimeCost())(sources) == "d b"


OWN_TIMES = [Token("d", 0.0, 0.1), Token(" ", 0.1, 0.2), Token("b", 0.2, 0.3)]


@pytest.mark.parametrize("sources, source", [([TIMED_WORDS[0], OWN_TIMES], 0), ([OWN_TIMES, TIMED_WORDS[0]], 1)])
def test_a_cost_on_times_refuses_one_source_of_words(sources, source):
    with pytest.raises(ValueError, match=rf"^source {source}, token 0 \('d'\) is a character with only the times of its word$"):
        CharROVER(cost=TimeCost())(sources)


def test_each_move_of_the_cost_on_times_reads_the_mark():
    marked, own = Token("d", 1.0, 3.0, own_times=False), Token("d", 1.0, 3.0)
    net = Network([Hypothesis((marked,)), Hypothesis((own,))], default_key)
    net.seed(0)
    slot = net.slots[0]
    cost = TimeCost(untimed=7.0)
    assert (cost.insert(marked, net), cost.insert(own, net)) == (7.0, 2.0)
    assert (cost.match((marked,), slot, net), cost.match((own,), slot, net)) == (0.0, 0.0)  # 7 times the ZeroOne cost of an equal word
    assert cost.match((Token("e", 1.0, 3.0, own_times=False),), slot, net) == cost.match((Token("e", 1.0, 3.0),), slot, net) == 7.0
    assert cost.delete(slot, net) == 7.0
    net = Network([Hypothesis((own,)), Hypothesis((marked,))], default_key)
    net.seed(0)
    assert cost.match((Token("e", 1.0, 3.0, own_times=False),), net.slots[0], net) == 7.0
    assert cost.match((Token("e", 1.0, 3.0),), net.slots[0], net) == cost.mismatch
    assert cost.delete(net.slots[0], net) == 2.0
    with pytest.raises(ValueError, match="'d' has no times"):
        TimeCost().insert(marked, net)


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_a_merge_order_reads_the_mark(order):
    words = Hypothesis((Token("d", 1.0, 2.0),))
    characters = Hypothesis.of([Token("d", 1.0, 2.0)])
    for sources in ([words, list(characters.tokens)], [list(characters.tokens), words]):
        assert [t.own_times for t in CharROVER(order=order).combine(sources).tokens] == [False]


def _marks(tokens):
    return [(t.value, t.start, t.end, t.own_times) for t in tokens]


ONE_A, ONE_B = Hypothesis((Token("a", 1.0, 2.0),)), Hypothesis((Token("b", 1.0, 2.0),))
CHARACTERS = [Token("a", 1.0, 2.0, own_times=False), Token("b", 1.0, 2.0, own_times=False)]


def test_a_mask_with_the_times_of_a_word_keeps_the_mark():
    assert _marks(CharROVER(policies=[Abstain(mask="?")]).combine([ONE_A, ONE_B]).tokens) == [("?", 1.0, 2.0, False)]


def test_a_token_that_borrows_the_times_of_a_word_keeps_the_mark():
    assert _marks(CharROVER().combine([["a"], ["a"], ONE_B]).tokens) == [("a", 1.0, 2.0, False)]
    unproposed, *_ = ROVER._output_tokens(Candidate("z", 0.0, ()), Slot({0: (0,)}), CharROVER().align([ONE_A]))
    assert _marks(unproposed) == [("z", 1.0, 2.0, False)]


def test_a_confusion_network_keeps_the_mark():
    tokens = ConfusionNetworkCombination().combine([CHARACTERS]).tokens
    assert _marks(tokens) == [("a", 1.0, 2.0, False), ("b", 1.0, 2.0, False)]


def test_a_cost_on_times_refuses_a_confusion_network_of_characters():
    network = ConfusionNetwork.from_hypothesis(Hypothesis(tuple(CHARACTERS))).to_hypothesis()
    with pytest.raises(ValueError, match="is a character with only the times of its word$"):
        ROVER(cost=TimeCost())([network, network])


def test_a_join_and_a_split_keep_the_mark():
    assert _marks(SplitMergeROVER().combine([CHARACTERS, ["ab"], ["ab"]]).tokens) == [("ab", 1.0, 2.0, False)]
    split = SplitMergeROVER().combine([CHARACTERS, ["a", "b"], ["ab"]]).tokens
    assert _marks(split) == [("a", 1.0, 2.0, False), ("b", 1.0, 2.0, False)]
    canonical = SplitMergeROVER(convention={"a": "x y"}).combine([CHARACTERS[:1]]).tokens
    assert _marks(canonical) == [("x", 1.0, 1.5, False), ("y", 1.5, 2.0, False)]


def _offset(token):
    return Token(token.value, token.start + 0.5, token.end + 0.5)


def _round(token):
    return Token(token.value, round(token.start, 2), round(token.end, 2))


@pytest.mark.parametrize("normalizer", [_offset, _round])
@pytest.mark.parametrize("engine", [CharROVER, ISRIVote])
def test_a_normalizer_that_changes_the_times_keeps_the_mark(engine, normalizer):
    with pytest.raises(ValueError, match=r"token 0 \('d'\) is a character with only the times of its word$"):
        engine(cost=TimeCost(), normalizer=normalizer)(TIMED_WORDS)
    (source,) = engine(normalizer=_offset).align([ONE_A]).sources
    assert _marks(source.tokens) == [("a", 1.5, 2.5, False)]


def test_a_time_next_to_a_marked_time_keeps_the_mark():
    marked = [Token("a", 0.0, 1.0, own_times=False), Token("b"), Token("c", 2.0, 3.0)]
    assert _marks(CharROVER().combine([marked]).tokens) == [("a", 0.0, 1.0, False), ("b", 1.0, 2.0, False), ("c", 2.0, 3.0, True)]
    before_marked = [Token("a", 0.0, 1.0), Token("b"), Token("c", 2.0, 3.0, own_times=False)]
    assert _marks(CharROVER().combine([before_marked]).tokens) == [("a", 0.0, 1.0, True), ("b", 1.0, 2.0, False), ("c", 2.0, 3.0, False)]
    own = [Token("a", 0.0, 1.0), *marked[1:]]
    assert _marks(CharROVER().combine([own]).tokens) == [("a", 0.0, 1.0, True), ("b", 1.0, 2.0, True), ("c", 2.0, 3.0, True)]


def test_a_mask_and_a_borrowed_token_of_own_times_have_no_mark():
    own = [[Token("a", 1.0, 2.0)], [Token("b", 1.5, 2.5)]]
    assert _marks(CharROVER(policies=[Abstain(mask="?")]).combine(own).tokens) == [("?", 1.0, 2.5, True)]
    assert _marks(CharROVER().combine([["a"], ["a"], own[1]]).tokens) == [("a", 1.5, 2.5, True)]


def test_the_mark_of_a_character_of_a_word_is_in_no_comparison():
    (marked, plain) = CharROVER().align([TIMED_WORDS[0], [Token("d", 0.001, 0.108)]]).sources
    assert marked.tokens[0] == plain.tokens[0] == Token("d", 0.001, 0.108)
    assert repr(marked.tokens[0]) == repr(plain.tokens[0]) and hash(marked.tokens[0]) == hash(plain.tokens[0])
    assert (marked.tokens[0].own_times, plain.tokens[0].own_times) == (False, True)


def test_a_string_is_split_into_characters_and_a_word_list_is_exploded_too():
    (source,) = CharROVER().align(["a b"]).sources
    assert [t.value for t in source.tokens] == ["a", " ", "b"]
    (source,) = CharROVER().align([Hypothesis.of(["a", "b"], source="x")]).sources
    assert [t.value for t in source.tokens] == ["a", " ", "b"] and source.source == "x"


def test_the_confidence_voter_votes_with_the_confidence_of_the_word_of_each_character():
    # by hand, alpha 0.5, three sources: "b" has 1 of 3 votes and the confidence 0.9, "c" has 2 of 3 and the mean 0.25
    #   b: 0.5 * 1/3 + 0.5 * 0.9 = 0.61666...   c: 0.5 * 2/3 + 0.5 * 0.25 = 0.45833...
    hyps = [Hypothesis((Token("ab", conf=0.9),)), Hypothesis((Token("ac", conf=0.2),)), Hypothesis((Token("ac", conf=0.3),))]
    result = CharROVER(voter=ConfidenceVoter("avg", 0.5, 0.0)).combine(hyps)
    assert result.text == "ab"
    d = result.decisions[1]
    assert d.score == pytest.approx(0.5 / 3 + 0.45)
    assert {c.key: c.score for c in d.candidates} == pytest.approx({"b": 0.5 / 3 + 0.45, "c": 1 / 3 + 0.125})
    assert CharROVER(voter=ConfidenceVoter("avg", 1.0, 0.0)).combine(hyps).text == "ac"


def test_the_space_between_two_words_votes_with_the_confidence_of_the_word_before_it():
    # "ab c" against "abc", "abc": the space slot is (space, blank, blank). Alpha 0, null confidence 0.5.
    # The space has the confidence 0.9 of "ab" and not the 0.1 of "c", so it beats 0.5.
    hyps = [
        Hypothesis((Token("ab", conf=0.9), Token("c", conf=0.1))),
        Hypothesis((Token("abc", conf=0.2),)),
        Hypothesis((Token("abc", conf=0.3),)),
    ]
    assert CharROVER(voter=ConfidenceVoter("avg", 0.0, 0.5)).combine(hyps).text == "ab c"
    assert CharROVER().combine(hyps).text == "abc"  # by frequency, blank wins 2-1
    # without word confidences the space has none: default 0.1 loses to 0.5
    assert CharROVER(word_conf=False, voter=ConfidenceVoter("avg", 0.0, 0.5, default_conf=0.1)).combine(hyps).text == "abc"


# ---------------------------------------------------------------- policies and diagnostics

def test_abstain_keep_anchor_removes_char_vote_and_unproposed():
    result = TwoLevelROVER(align="right", policies=[Abstain(outcome="keep_anchor", anchor=0)]).combine(["23", "120", "153"])
    (d,) = result.decisions
    assert result.text == "23"
    assert d.flags == {"tie", "kept_anchor"}


def test_abstain_null_removes_char_vote_too():
    result = TwoLevelROVER(align="right", policies=[Abstain(outcome="null")]).combine(["23", "120", "153"])
    assert result.text == "" and result.decisions[0].flags == {"tie", "abstained"}


def test_diagnostics_counts_a_character_vote_win_as_unmatched():
    result = TwoLevelROVER(align="right").combine(["23", "120", "153"])
    c = contested([result])
    assert (c.slots, c.contested, c.ties, c.unmatched, c.wins, c.sole_wins) == (1, 1, 1, 1, (0, 0, 0), (0, 0, 0))
    # a character vote that picks a proposed word is matched
    again = TwoLevelROVER(align="right", contested="no_majority").combine(["a", "a", "b", "c"])
    c = contested([again])
    assert (c.contested, c.unmatched, c.wins, c.sole_wins) == (1, 0, (1, 1, 0, 0), (0, 0, 0, 0))


def test_to_dict_lists_the_new_candidate_without_supporters():
    record = TwoLevelROVER(align="right").combine(["23", "120", "153"]).to_dict()
    d = record["decisions"][0]
    assert d["form"] == "123" and d["flags"] == ["char_vote", "tie", "unproposed"]
    assert d["supporters"] == [] and d["candidates"][-1]["form"] == "123"


# ---------------------------------------------------------------- determinism

SCRIPT = """
import random
from pyrover import CharROVER, ISRIVote, TwoLevelROVER

rng = random.Random(3)
for _ in range(40):
    sources = [
        " ".join("".join(rng.choice("abc") for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 3)))
        for _ in range(rng.randint(2, 5))
    ]
    for rover in (CharROVER(), ISRIVote(reject="a"), CharROVER(order="centroid"),
                  TwoLevelROVER(), TwoLevelROVER(contested="no_majority", align="right"),
                  TwoLevelROVER(contested="no_majority", align="left"), TwoLevelROVER(contested="no_majority")):
        result = rover.combine(sources)
        print(repr(result.text), [(d.key, d.score, d.margin, sorted(d.flags), [c.key for c in d.candidates]) for d in result.decisions])
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT).stdout


def test_output_does_not_depend_on_the_hash_seed():
    first = run_script(0)
    assert first.count("\n") == 40 * 7
    assert first == run_script(1)


def test_centroid_order_makes_the_output_independent_of_the_source_order():
    for perm in itertools.permutations(WONDER):
        assert CharROVER(order="centroid")(list(perm)) == "it was wonderful"
        assert ISRIVote(order="centroid")(list(perm)) == "it was wonderful"


# ---------------------------------------------------------------- errors

def test_bad_arguments_raise():
    for reject in ("ab", 1):
        with pytest.raises(ValueError, match="reject must be one character or None"):
            ISRIVote(reject=reject)
    for cls in (CharROVER, ISRIVote):
        with pytest.raises(TypeError, match=f"{cls.__name__} sets its own tokenizer"):
            cls(tokenizer=str.split)
        with pytest.raises(TypeError, match=f"{cls.__name__} sets its own detokenizer"):
            cls(detokenizer=" ".join)
    with pytest.raises(TypeError, match="ISRIVote sets its own voter"):
        ISRIVote(voter=FrequencyVoter())
    with pytest.raises(TypeError, match="ISRIVote takes no gaps"):
        ISRIVote(gaps=MemberGaps())
    for name, value in (("region", "left"), ("reject", "?")):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
            CharROVER(**{name: value})
    with pytest.raises(TypeError):
        CharROVER("left")
    with pytest.raises(TypeError):
        ISRIVote("?")
    with pytest.raises(ValueError, match="unknown contested 'x'; allowed: tie, no_majority"):
        TwoLevelROVER(contested="x")
    with pytest.raises(ValueError, match="unknown align 'x'; allowed: aligned, right, left"):
        TwoLevelROVER(align="x")
    with pytest.raises(TypeError):
        TwoLevelROVER("tie")


def test_char_rover_takes_a_voter_and_gaps():
    assert CharROVER(voter=ConfidenceVoter("avg", 1.0), gaps=MemberGaps(3))(WONDER) == "it was wonderful"
    assert CharROVER(word_conf=False)(WONDER) == "it was wonderful"


def test_isri_vote_takes_word_hypotheses_and_is_not_a_char_rover():
    h = Hypothesis((Token("ab", 1.0, 2.0, 0.9), Token("c", 2.5, 3.0, 0.5)))
    for word_conf, conf in ((True, [0.9, 0.9, 0.9, 0.5]), (False, [None] * 4)):
        (source,) = ISRIVote(word_conf=word_conf).align([h]).sources
        assert [(t.value, t.start, t.end) for t in source.tokens] == [
            ("a", 1.0, 2.0), ("b", 1.0, 2.0), (" ", 2.0, 2.0), ("c", 2.5, 3.0),
        ]
        assert [t.conf for t in source.tokens] == conf
    assert not isinstance(ISRIVote(), CharROVER)


# ---------------------------------------------------------------- the simulation

_chars = bench("chars")
SOURCES, simulate = _chars.SOURCES, _chars.simulate


def report(regime):
    lines = []
    for seed in range(5):
        for name, row in simulate(regime, seed).items():
            extra = ""
            if "word_vs_rover" in row:
                w, c = row["word_vs_rover"], row["char_vs_rover"]
                extra = (f"  dW {w.delta * 100:+.2f} [{w.low * 100:+.2f}, {w.high * 100:+.2f}]"
                         f"  dC {c.delta * 100:+.2f} [{c.low * 100:+.2f}, {c.high * 100:+.2f}]")
            lines.append(f"{regime} seed {seed} {name:27s} word {row['word'] * 100:5.2f} char {row['char'] * 100:5.2f}{extra}")
    return "\n".join(lines)


SEEDS = [0, *map(slow, range(1, 5))]


@pytest.mark.parametrize("seed", SEEDS)
def test_simulation_independent_errors_character_voting_beats_the_word_vote(seed):
    table = simulate("independent", seed)
    best_source = min(table[f"source {i}"]["word"] for i in range(SOURCES))
    assert table["ROVER"]["word"] < best_source
    for name in ("CharROVER", "ISRIVote", "TwoLevelROVER tie", "TwoLevelROVER no_majority"):
        row = table[name]
        assert row["word_vs_rover"].high < 0, (name, row["word_vs_rover"])
        assert row["char_vs_rover"].high < 0, (name, row["char_vs_rover"])
        assert row["word"] < table["ROVER"]["word"] and row["char"] < table["ROVER"]["char"]


@pytest.mark.parametrize("seed", SEEDS)
def test_simulation_shared_errors_two_level_with_ties_still_beats_the_word_vote(seed):
    # CharROVER and ISRIVote are not asserted here: the word error of CharROVER is higher than that of ROVER on 3 of the 5 seeds
    row = simulate("shared", seed)["TwoLevelROVER tie"]
    assert row["word_vs_rover"].high < 0, row["word_vs_rover"]
    assert row["char_vs_rover"].high < 0, row["char_vs_rover"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("regime", ["independent", "shared"])
def test_the_simulation_gives_the_result_file(regime, seed):
    script, stored = bench("chars"), bench("results").load("chars")[regime]
    assert len(stored) == len(script.SEEDS) == len(SEEDS)
    assert close(script.run(regime, seed), stored[seed])


@pytest.mark.slow
def test_simulation_report(capsys):
    text = report("independent") + "\n" + report("shared")
    assert text.count("\n") == 2 * 5 * 10 - 1
    print(text)


# ---------------------------------------------------------------- the docs

def blocks(page, kind):
    return [part.split("```")[0] for part in page.split(f"```{kind}\n")[1:]]


@pytest.mark.parametrize("name", ["ISRIVote", "TwoLevelROVER"])
def test_the_examples_of_the_docs_print_the_output_that_the_page_shows(name, capsys):
    page = (ROOT / "docs" / "algorithms" / f"{name}.md").read_text()
    code, shown = blocks(page, "python"), blocks(page, "text")
    assert len(code) == len(shown) >= 1
    namespace = {}
    for c, s in zip(code, shown):
        exec(c, namespace)
        assert capsys.readouterr().out == s


def test_the_example_of_the_char_rover_page_prints_the_output_that_the_page_shows():
    (code,) = fenced(docs_section("algorithms/CharROVER.md", "Example"))
    assert assert_prints_its_comments(code) == ["it was wxnderful", "it was wonderful"]


def test_the_pages_are_in_the_index_the_sources_are_listed_and_the_flag_is_in_the_contract():
    index = (ROOT / "docs" / "pages.md").read_text()
    assert "algorithms/CharROVER.md" in index and "algorithms/ISRIVote.md" in index and "algorithms/TwoLevelROVER.md" in index
    sources = (ROOT / "docs" / "sources.md").read_text()
    for key in ("rice1996", "isri_vote", "wemhoener2013", "hieronymus2009", "correia2022"):
        assert f"| `{key}` |" in sources
    for quote in (
        "The input files are first aligned so that agreements and disagreements among the page readers are evident.",
        "In fact, it is not necessary for a word to be correct in any of the sequences.",
        "The confidence score of each word is assigned to each character it contains.",
        "no single value wins the vote, so we can right-align the values and have the engines vote at the character level",
    ):
        assert quote in sources
    assert "char_vote" in (ROOT / "docs" / "contract.md").read_text()


# ---------------------------------------------------------------- tune compares in the units of the reference

TUNE_REFERENCES = ["hello world", "foo bar", "the cat sat"]
# each line: three sources with one wrong character each, in different places, so each column has a majority
TUNE_SOURCES = [
    ["hallo world", "hello wurld", "hello worlx"],
    ["fxo bar", "foo bxr", "foo bat"],
    ["txe cat sat", "the cxt sat", "the cat sbt"],
]


@pytest.mark.parametrize("make", [CharROVER, TwoLevelROVER, ISRIVote])
def test_tune_scores_character_output_in_words_when_the_reference_is_a_string(make):
    from pyrover import tune

    items = [tune.Item(s, r, f"g{i}") for i, (s, r) in enumerate(zip(TUNE_SOURCES, TUNE_REFERENCES))]
    result = tune.select(make, items, ks=(3,))
    # by hand: every vote gives the reference line, so 0 errors in 2 + 2 + 3 = 7 words
    assert (result.final.errors, result.final.words) == (0, 7)
    assert result.in_sample_wer == 0.0 and result.held_out_wer == 0.0


def test_tune_scores_a_token_list_reference_in_tokens():
    from pyrover import tune

    # the reference is a list of characters: the output is compared as characters
    items = [tune.Item(["ab", "ab", "ax"], ["a", "b"], "g1"), tune.Item(["cd", "cd", "cx"], ["c", "d"], "g2")]
    assert tune.select(CharROVER, items, ks=(3,)).final.errors == 0


def test_cli_tune_scores_char_rover_in_words(tmp_path, capsys):
    import pyrover.cli as cli

    for i, name in enumerate("abc"):
        (tmp_path / f"{name}.txt").write_text("".join(row[i] + "\n" for row in TUNE_SOURCES))
    (tmp_path / "r.txt").write_text("".join(r + "\n" for r in TUNE_REFERENCES))
    args = ["tune", *(str(tmp_path / f"{n}.txt") for n in "abc"), "--ref", str(tmp_path / "r.txt"), "--class", "CharROVER"]
    code = cli.main(args)
    out = capsys.readouterr().out
    assert code == 0
    assert [" ".join(l.split()) for l in out.splitlines() if l.startswith("in-sample")] == ["in-sample WER (%) 0.00"]


def test_explode_takes_the_characters_of_a_word_value_that_is_not_a_string():
    (source,) = CharROVER().align([Hypothesis((Token(12), Token("a")))]).sources
    assert [t.value for t in source.tokens] == ["1", "2", " ", "a"]


@pytest.mark.parametrize("key", [lambda values: tuple(values) or None, lambda values: "".join(values).lower() or None])
def test_the_reject_character_gives_no_vote_with_any_key(key):
    # "E" has two votes and "a" one, and a reject character gives none
    engine = ISRIVote(reject="E", aligner=ProgressiveAligner(key=key))
    assert engine.combine(["E", "E", "a"]).text == "a"


def lower(values):
    return "".join(values).lower() or None


@pytest.mark.parametrize("words", [["CAT", "COB", "BOT"], ["Cat", "cob", "BOT"]])
def test_the_characters_of_the_keys_vote_and_a_new_word_is_the_text_of_the_key(words):
    # by position: c, c, b gives c; a, o, o gives o; t, b, t gives t
    result = TwoLevelROVER(align="right", aligner=ProgressiveAligner(key=lower)).combine(words)
    assert result.text == "cot"
    assert "unproposed" in result.decisions[0].flags


def test_a_new_word_needs_a_key_that_is_text():
    engine = TwoLevelROVER(align="right", aligner=ProgressiveAligner(key=lambda values: tuple(values) or None))
    with pytest.raises(TypeError, match=r"TwoLevelROVER .* the key \('CAT',\) is not a str"):
        engine.combine(["CAT", "COB", "BOT"])


def test_the_default_key_writes_a_new_word_from_values_that_are_not_text():
    # by position: 1, 1, 5 gives 1; 2, 4, 4 gives 4; 3, 5, 3 gives 3
    assert TwoLevelROVER(align="right").combine([[123], [145], [543]]).text == "143"


@pytest.mark.parametrize("align", ["aligned", "left", "right"])
@pytest.mark.parametrize("contested, references, flags", [
    ("tie", ["C", "D"], {"tie", "unproposed"}),  # P(C) = P(D) = 1/2 for the tags A and B, and C is the first text
    ("no_majority", ["C", "C"], {"unproposed"}),  # P(C) = 1: one candidate, with weight 0
])
def test_a_slot_where_no_candidate_has_a_source_keeps_the_word_vote(align, contested, references, flags):
    fitted = TagPairROVER().fit([[["A", "A"], ["B", "B"]]], [references])
    rover = TwoLevelROVER(voter=StackedVoter(fitted), aligner=PositionalAligner(), align=align, contested=contested)
    d = rover.combine([["A"], ["B"]]).decisions[0]
    assert (d.key, d.tokens, d.flags) == ("C", (Token("C"),), flags)
