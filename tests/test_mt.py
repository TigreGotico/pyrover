from __future__ import annotations

import functools
import itertools
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

import pyrover
from helpers import bench, close
from pyrover import ROVER, ConsensusMT, Hypothesis, MultiSkeletonMT, Token, ter
from pyrover.bootstrap import paired_bootstrap, segment_counts
from pyrover.metrics import edit_counts
from pyrover.mt import TER, Shift

ROOT = Path(__file__).resolve().parent.parent


def levenshtein(a, b):
    """Independent edit distance: two rows, no code of pyrover."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def random_pairs(count, seed):
    rng = random.Random(seed)
    return [
        ([rng.choice("abcde") for _ in range(rng.randint(0, 8))], [rng.choice("abcde") for _ in range(rng.randint(1, 8))])
        for _ in range(count)
    ]


# ---------- TER: the worked example of Snover et al. 2006, p. 225

REF = "saudi arabia denied this week information published in the american new york times"
HYP = "this week the saudis denied information published in the new york times"


def test_worked_example_of_snover_et_al():
    r = ter(HYP, REF)
    # 1 shift, 2 substitutions (the saudis -> saudi arabia) and 1 insertion (american): 4 of 13 reference words
    assert (r.edits, r.words, r.reference) == (4, 13.0, 0)
    assert r.score == 4 / 13
    assert r.shifts == (Shift(start=0, length=2, to=3),)  # "this week" moves behind "denied"
    assert r.shifted == tuple("the saudis denied this week information published in the new york times".split())


def test_the_result_is_frozen_and_the_score_is_edits_over_words():
    r = ter("a b", "a b")
    assert isinstance(r, TER) and r.score == 0.0
    with pytest.raises(AttributeError):
        r.edits = 3
    assert pyrover.ter is ter and pyrover.TER is TER and pyrover.Shift is Shift


# ---------- TER: no shift, and the bounds

def test_without_shifts_the_edits_are_the_levenshtein_distance():
    pairs = random_pairs(300, seed=1)
    for hyp, ref in pairs:
        r = ter(hyp, ref, max_shift=0)
        assert r.edits == levenshtein(hyp, ref) and r.shifts == () and r.shifted == tuple(hyp)


def test_ter_never_exceeds_the_levenshtein_distance_over_the_words():
    for hyp, ref in random_pairs(300, seed=2):
        r = ter(hyp, ref)
        assert r.edits <= levenshtein(hyp, ref)
        assert r.score <= levenshtein(hyp, ref) / len(ref)


def test_the_shifts_replay_to_the_shifted_hypothesis_and_the_edits_add_up():
    for hyp, ref in random_pairs(300, seed=3):
        r = ter(hyp, ref)
        words = list(hyp)
        for s in r.shifts:
            block = words[s.start : s.start + s.length]
            rest = words[: s.start] + words[s.start + s.length :]
            assert 1 <= s.length <= 10 and abs(s.to - s.start) <= 50 and s.to != s.start
            words = rest[: s.to] + block + rest[s.to :]
        assert tuple(words) == r.shifted
        assert r.edits == len(r.shifts) + levenshtein(r.shifted, ref)


# ---------- TER: the three constraints, each with a shift that breaks only that one

def test_a_word_that_is_not_in_the_reference_does_not_move():
    # "y" is not in the reference, so it does not move. "a" moves behind it: the distance falls from 2 to 1 (tercom 0.10.0)
    r = ter("a y", "x a")
    assert (r.edits, r.shifts, r.shifted) == (2, (Shift(start=0, length=1, to=1),), ("y", "a"))


def test_constraint_2_a_block_that_matches_in_place_is_not_moved():
    # a b c matches in place. Moving it behind X is as good as moving X in front (1 edit), and a longer block goes
    # first, so without the constraint the block a b c would move
    r = ter("a b c X", "X a b c")
    assert r.edits == 1 and r.shifts == (Shift(start=3, length=1, to=0),)
    # "a" matches in place, so only "b" moves, although moving "a" gives the same distance
    r = ter("a b", "b a a")
    assert r.shifts == (Shift(start=1, length=1, to=0),)


def test_constraint_3_reference_words_that_match_already_are_not_a_destination():
    # "b" at the end matches the reference "b"; the first "b" must not move there, so "c" moves
    r = ter("b b c", "c b")
    assert r.edits == 2 and r.shifts == (Shift(start=2, length=1, to=0),) and r.shifted == ("c", "b", "b")


# ---------- TER: the zero-gain rule, the tie rule and the limits

def test_a_huge_max_shift_costs_nothing():
    start = time.process_time()  # CPU time leaves out the wait for a core
    assert ter("a b c", "c a b", max_shift=10**8).edits == 1
    assert time.process_time() - start < 0.5


def test_the_block_moves_to_the_word_that_the_alignment_pairs_with_the_reference_word():
    # "a a b b b b b" against "a b c a" is 5 edits (the longest common subsequence is "a b", so 7 - 2). The first "a"
    # moves in front of the last "b", where the alignment pairs the last "a" of the reference (tercom 0.10.0: 1 shift)
    r = ter("a a b b b b b", "a b c a")
    assert r.edits == 5 and r.shifts == (Shift(start=0, length=1, to=5),)
    assert r.shifted == tuple("a b b b b a b".split())


def test_a_shift_that_cuts_the_distance_by_one_is_taken_and_it_does_not_change_the_edits():
    # "b d d a" against "d a d b": the distance is 3 (hand count: delete b, insert a, substitute a by b).
    # "d a" moves to the front and leaves the distance 2: a net gain of 0. Then "b" moves to the end, to distance 0.
    r = ter("b d d a", "d a d b")
    assert r.edits == 2 and r.shifts == (Shift(2, 2, 0), Shift(2, 1, 3)) and r.shifted == ("d", "a", "d", "b")
    assert levenshtein("b d d a".split(), "d a d b".split()) == 3
    # the first shift alone leaves the same number of edits: 1 shift + distance 2
    assert levenshtein("d a b d".split(), "d a d b".split()) == 2
    # one shift of gain 1 and no other: the edits equal the distance
    r = ter("a b", "b a a")
    assert len(r.shifts) == 1 and r.edits == 2 == levenshtein(["a", "b"], ["b", "a", "a"])


def test_tie_longest_shift_first():
    # "d a" to the front and "a" behind "d" both reach distance 0 (gain 2): the longer block goes
    r = ter("a d a", "d a a")
    assert r.edits == 1 and r.shifts == (Shift(start=1, length=2, to=0),)


def test_tie_smallest_start_next():
    # "b" to the end and "c" to the front both leave distance 2: the smaller start goes first, then "d" moves
    # behind "c" (tercom 0.10.0: 2 shifts, "c d b")
    r = ter("b d c", "c e b")
    assert r.shifts[0] == Shift(start=0, length=1, to=2)
    assert r.edits == 3 and r.shifts == (Shift(start=0, length=1, to=2), Shift(start=1, length=1, to=0)) and r.shifted == ("c", "d", "b")


def test_tie_smallest_destination_last():
    # "e" can go before either "e" of the reference; both give distance 2, and the front goes first
    r = ter("c a d e", "e e d")
    assert r.shifts == (Shift(start=3, length=1, to=0),) and r.shifted == ("e", "c", "a", "d") and r.edits == 3


def test_max_shift_refuses_a_longer_block():
    hyp, ref = "c d a b", "a b c d"
    assert levenshtein(hyp.split(), ref.split()) == 4
    for limit in (2, 10):  # one block of 2 words moves: 1 edit
        r = ter(hyp, ref, max_shift=limit)
        assert r.edits == 1 and len(r.shifts) == 1 and r.shifts[0].length == 2 and r.shifted == tuple(ref.split())
    # one word at a time: "a" to the front leaves "a c d b" (distance 2), then "b" moves behind "a": 2 shifts
    r = ter(hyp, ref, max_shift=1)
    assert r.edits == 2 and len(r.shifts) == 2 and all(s.length == 1 for s in r.shifts) and r.shifted == tuple(ref.split())
    assert ter(hyp, ref, max_shift=0).edits == 4


def test_max_distance_refuses_a_far_destination():
    hyp, ref = "c d a b", "a b c d"
    # the block moves over 2 words, either "c d" behind "a b" or "a b" before "c d"
    for limit in (2, 50):
        r = ter(hyp, ref, max_distance=limit)
        assert r.edits == 1 and abs(r.shifts[0].to - r.shifts[0].start) == 2
    # within 1 word, no word of the reference is that close to a block (tercom 0.10.0 with -d 1: no shift)
    r = ter(hyp, ref, max_distance=1)
    assert r.edits == 4 and r.shifts == () and r.shifted == tuple(hyp.split())
    r = ter(hyp, ref, max_distance=0)
    assert r.edits == 4 and r.shifts == ()


def test_the_destination_is_the_position_with_the_fewest_edits_around_the_block():
    # "c" goes behind the second "b": "b b c" is 1 edit from "b a c"; before it, "b c b" is 2
    r = ter("c b b", "b a c")
    assert r.edits == 2 and r.shifts == (Shift(start=0, length=1, to=2),) and r.shifted == ("b", "b", "c")
    # "c a" goes to the end: "c b c a" is 1 edit from "b b c a"
    r = ter("c a c b", "b b c a")
    assert r.edits == 2 and r.shifts == (Shift(start=0, length=2, to=2),)


# ---------- TER: references, empty input, other values

def test_several_references_the_fewest_edits_win_and_a_tie_goes_to_the_first():
    # 1 substitution against the first and the second, 2 insertions against the third
    r = ter("a b c", ["a b d", "a x c", "a b c d e"])
    assert (r.edits, r.reference, r.words) == (1, 0, (3 + 3 + 5) / 3)
    assert r.score == 1 / (11 / 3)
    r = ter("a b c", ["x y z", "a b d"])
    assert (r.edits, r.reference) == (1, 1) and r.words == 3.0
    # a tuple of references, and sequences of values
    assert ter(["a", "b"], (["x", "y"], ["a", "b"])).reference == 1
    assert ter(("a", "b"), ["a", "b"]).edits == 0  # one reference of two values


def test_empty_hypothesis_and_empty_reference():
    r = ter("", "a b c")
    assert (r.edits, r.words, r.score, r.shifted) == (3, 3.0, 1.0, ())
    r = ter("a b", "")
    assert (r.edits, r.words, r.score, r.shifted) == (2, 0.0, math.inf, ("a", "b"))
    r = ter("", "")
    assert (r.edits, r.words, r.score) == (0, 0.0, 0.0)
    assert ter([], []).edits == 0


def test_integer_values():
    r = ter([1, 2, 3, 4], [3, 4, 1, 2])
    assert r.edits == 1 and r.shifts == (Shift(start=0, length=2, to=2),) and r.shifted == (3, 4, 1, 2)
    assert ter([1, 2], [[1, 2], [2, 2]]).edits == 0


def test_key_changes_the_comparison_and_the_shifted_values_are_the_original_values():
    assert ter("A b", "a B").edits == 2  # case counts
    assert ter("A b", "a B", key=str.lower).edits == 0
    r = ter(["Hello", "World"], ["world", "hello"], key=str.lower)
    assert r.edits == 1 and r.shifts == (Shift(start=0, length=1, to=1),) and r.shifted == ("World", "Hello")


def test_ter_argument_errors():
    for kwargs in ({"max_shift": -1}, {"max_shift": 1.5}, {"max_distance": -1}, {"max_distance": True}):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            ter("a", "a", **kwargs)
    with pytest.raises(ValueError, match="references"):
        ter("a", [])
    with pytest.raises(ValueError, match="str"):
        ter("a", ["a", ["a"]])


# ---------- ConsensusMT: a moved phrase

NIGHT = ["i saw him last night at the park", "last night i saw him at the park", "i saw him at the park last night"]


def test_rover_loses_a_phrase_that_moves_and_consensus_mt_keeps_it():
    # ROVER puts "last night" in three slots of one source each; in each slot the null candidate has 2 of 3 votes
    assert ROVER().combine(NIGHT).text == "i saw him at the park"
    result = ConsensusMT().combine(NIGHT)
    assert result.text == "i saw him last night at the park"
    # every other source is moved to the skeleton: ter(source, skeleton) is one shift of "last night"
    assert ter(NIGHT[1], NIGHT[0]).shifts == (Shift(0, 2, 3),)
    assert ter(NIGHT[2], NIGHT[0]).shifts == (Shift(6, 2, 3),)
    assert result.network.pretty().splitlines() == [NIGHT[0]] * 3
    assert result.network.skeleton == 0  # Eq. 8 gives 2 for each source: the first wins the tie


def test_the_network_sources_are_the_reordered_hypotheses_with_the_same_token_objects():
    tokens = [
        [Token(w, i * 10.0 + k, i * 10.0 + k + 0.5, 0.5 + 0.1 * i) for k, w in enumerate(text.split())]
        for i, text in enumerate(NIGHT)
    ]
    hyps = [Hypothesis(tuple(t), source=f"s{i}", weight=1.0 + i) for i, t in enumerate(tokens)]
    result = ConsensusMT().combine(hyps)
    for i, (original, kept) in enumerate(zip(hyps, result.network.sources)):
        assert (kept.source, kept.weight) == (original.source, original.weight)
        assert sorted(map(id, kept.tokens)) == sorted(map(id, original.tokens))  # the same objects
    assert result.network.sources[0] is hyps[0]  # the skeleton is not touched
    assert [t.value for t in result.network.sources[1].tokens] == NIGHT[0].split()
    assert all(a is b for a, b in zip(result.network.sources[1].tokens[0:3], tokens[1][2:5]))  # "i saw him", now first
    # a decision maps back to a token of the reordered source
    d = result.decisions[0]
    assert result.network.sources[1].tokens[d.cells[1][0]] is tokens[1][2]


# ---------- ConsensusMT: the skeleton

E = ["a b c d", "d a b c", "a b c e"]


def test_ter_table_of_the_eq_8_example():
    # TER(E_j, E_i): the edits of E_j against the reference E_i, by hand
    table = [[0 if i == j else ter(E[j], E[i]).edits for i in range(3)] for j in range(3)]
    # E1 -> E0: move d (1). E2 -> E0: substitute e (1). E0 -> E1: move d (1). E2 -> E1: insert d, delete e (2).
    # E0 -> E2: substitute d (1). E1 -> E2: delete d, insert e (2).
    assert table == [[0, 1, 1], [1, 0, 2], [1, 2, 0]]
    # sum over j for each i: 2, 3, 3
    assert [sum(table[j][i] for j in range(3)) for i in range(3)] == [2, 3, 3]


def test_mbr_skeleton_is_the_source_with_the_lowest_summed_edits_of_the_others():
    for perm in itertools.permutations(range(3)):
        hyps = [E[i] for i in perm]
        result = ConsensusMT().combine(hyps)
        assert result.network.skeleton == perm.index(0)
        # the skeleton seeds the network, then the others merge in caller order
        k = perm.index(0)
        assert result.network.order == (k, *(i for i in range(3) if i != k))
        # the skeleton text does not depend on the order of the sources
        assert " ".join(t.value for t in result.network.sources[result.network.skeleton].tokens) == E[0]


def test_eq_8_sums_the_edits_not_the_rates_and_a_tie_goes_to_the_earliest_source():
    # lengths 6, 3 and 4. Edits of E_j against E_i, by hand (j rows, i columns):
    #   E0 = a b c d e f: against E1 3 deletions, against E2 1 substitution and 2 deletions
    #   E1 = a b c: against E0 3 insertions, against E2 1 insertion
    #   E2 = a b c x: against E0 1 substitution and 2 insertions, against E1 1 deletion
    # sums over j: E0 6, E1 4, E2 4. Over the rates (edits / words of E_i) E1 would give 2 and E2 1.
    six, three, four = "a b c d e f", "a b c", "a b c x"
    assert [ter(h, r).edits for h, r in ((three, six), (four, six), (six, three), (four, three), (six, four), (three, four))] == [3, 3, 3, 1, 3, 1]
    assert ConsensusMT().combine([six, three, four]).network.skeleton == 1
    assert ConsensusMT().combine([four, three, six]).network.skeleton == 0


def test_eq_8_reads_the_edits_of_the_other_sources_against_the_candidate():
    hyps = ["b a c c c", "a a b", "c b c c a"]
    # TER is not symmetric (values of tercom 0.10.0): "c b c c a" against "b a c c c" takes 2 edits, the other way 3.
    edits = {(i, j): ter(hyps[i], hyps[j]).edits for i in range(3) for j in range(3) if i != j}
    assert edits == {(0, 1): 4, (0, 2): 3, (1, 0): 4, (1, 2): 4, (2, 0): 2, (2, 1): 4}
    # sums of the edits against the candidate: 4 + 2, 4 + 4, 3 + 4. The other direction would give 7, 8 and 6.
    assert ConsensusMT().combine(hyps).network.skeleton == 0


def test_given_and_int_skeletons():
    assert ConsensusMT(skeleton="given").combine(E).network.skeleton == 0
    assert ConsensusMT(skeleton="given").combine([E[2], E[0], E[1]]).network.skeleton == 0
    assert ConsensusMT(skeleton=2).combine(E).network.skeleton == 2
    with pytest.raises(ValueError, match="skeleton 3"):
        ConsensusMT(skeleton=3).combine(E)


def test_mbr_tie_goes_to_the_earliest_source():
    assert ConsensusMT().combine(["a b", "a c"]).network.skeleton == 0
    assert ConsensusMT().combine(["a c", "a b"]).network.skeleton == 0


def test_one_source_and_no_source():
    r = ConsensusMT().combine(["a b c"])
    assert r.text == "a b c" and r.network.skeleton == 0
    r = ConsensusMT().combine([])
    assert r.text == "" and r.network.skeleton is None
    assert MultiSkeletonMT().combine([]).text == ""
    assert MultiSkeletonMT().align([]).skeleton is None
    assert ConsensusMT().align([]).slots == []


def test_the_default_voter_uses_the_source_weights_and_the_voter_argument_works():
    # the skeleton is "a b"; the weights decide the slot of the substitution
    assert ConsensusMT(skeleton="given").combine(["a b", "a c", "a c"], weights=[5.0, 1.0, 1.0]).text == "a b"
    assert ConsensusMT(skeleton="given").combine(["a b", "a c", "a c"]).text == "a c"
    assert ConsensusMT(weights=[5.0, 1.0, 1.0], skeleton="given")(["a b", "a c", "a c"]) == "a b"
    from pyrover import MinRiskVoter

    r = ConsensusMT(voter=MinRiskVoter(), skeleton="given").combine(["a b", "a c", "a c"])
    assert r.text == "a c"


# ---------- MultiSkeletonMT: every source as the skeleton

def test_multi_skeleton_keeps_the_order_of_the_majority_when_the_first_source_moves_a_block():
    hyps = ["x y a b", "a b x y", "a b x y"]
    # skeleton 0: the others move to "x y a b", and the output is "x y a b". Summed edits of the sources against it:
    #   0 + 1 + 1 = 2 (the block "a b" moves once in each of the other two).
    # skeleton 1 and 2: the output is "a b x y", and the sum is 1 + 0 + 0 = 1. The two tie on both sums: the first wins.
    result = MultiSkeletonMT().combine(hyps)
    assert result.network.skeleton == 1 and result.text == "a b x y"
    assert MultiSkeletonMT().align(hyps).skeleton == 1
    assert ConsensusMT(skeleton="given").combine(hyps).text == "x y a b"
    assert [ter(h, "x y a b").edits for h in hyps] == [0, 1, 1] and [ter(h, "a b x y").edits for h in hyps] == [1, 0, 0]


def test_multi_skeleton_ties_go_to_the_lower_summed_edits_of_the_consensus_to_the_sources(monkeypatch):
    # three sources with no word in common: each network outputs its own skeleton (the first supporter wins a
    # three-way tie). With a given table of edits M[h][r] of h against the reference r, the sums are
    #   sum_j M[E_j][c_k]: 2, 2, 3        (the sources against the consensus)
    #   sum_j M[c_k][E_j]: 4, 2, 1        (the consensus against the sources)
    # The first sums tie for k = 0 and 1, the second break the tie to k = 1. The second sums alone give k = 2.
    hyps = ["a b", "c d", "e f"]
    table = {(1, 0): 1, (2, 0): 1, (0, 1): 2, (2, 1): 0, (0, 2): 2, (1, 2): 1}  # (h, r) -> edits
    sums_first = [table[1, 0] + table[2, 0], table[0, 1] + table[2, 1], table[0, 2] + table[1, 2]]
    sums_second = [table[0, 1] + table[0, 2], table[1, 0] + table[1, 2], table[2, 0] + table[2, 1]]
    assert sums_first == [2, 2, 3] and sums_second == [4, 2, 1]
    monkeypatch.setattr(MultiSkeletonMT, "_edits", lambda self, h, r: 0 if h == r else table[hyps.index(" ".join(h)), hyps.index(" ".join(r))])
    result = MultiSkeletonMT().combine(hyps)
    assert result.text == "c d" and result.network.skeleton == 1


def test_multi_skeleton_passes_its_limits_to_ter_and_reads_tuple_values(monkeypatch):
    calls = []
    real = pyrover.mt.ter
    monkeypatch.setattr(pyrover.mt, "ter", lambda *a, **k: calls.append(k) or real(*a, **k))
    MultiSkeletonMT(max_shift=3, max_distance=7).combine(["a b c", "a c b", "b a c"])
    assert calls and all((k["max_shift"], k["max_distance"]) == (3, 7) for k in calls)
    # a value that is a tuple is one token, not a list of references
    assert MultiSkeletonMT()._edits([("a", 1)], [("a", 1)]) == 0
    hyps = [Hypothesis.of([("a", 1), ("b", 2)]), Hypothesis.of([("a", 1), ("b", 2)]), Hypothesis.of([("a", 1), ("c", 3)])]
    assert MultiSkeletonMT().combine(hyps).values == [("a", 1), ("b", 2)]


def test_the_primary_bonus_multiplies_the_weight_of_a_weighted_source():
    # weights 2, 3, 4 and bonus 0.5: skeleton 0 counts 2 * 1.5 = 3.0 in its own network. "b" has 3.0 + 4 = 7 and "c" has 3,
    # so the output is "a b" with the sum 0 + 1 + 0 = 1. Skeleton 1 counts 3 * 1.5 = 4.5: "c" has 4.5 and "b" has 6.
    # Skeleton 2 counts 4 * 1.5 = 6: "b" has 8. The sums are 1, 1, 1 (outputs "a b"), so skeleton 0 wins.
    result = MultiSkeletonMT(primary_bonus=0.5).combine(["a b", "a c", "a b"], weights=[2, 3, 4])
    assert result.network.skeleton == 0 and result.text == "a b"
    assert result.network.sources[0].weight == 3.0  # a sum, 2 + 0.5, would give 2.5


def test_ter_reads_a_str_reference_as_words_for_every_hypothesis_type():
    assert ter(["a", "bb"], "a bb").edits == 0 and ter(("a", "bb"), "a bb").edits == 0
    assert ter(["a", "bb"], "a cc").edits == 1


def test_multi_skeleton_over_nbest_sums_over_the_rank_one_entries_only():
    # entries 0, 1, 2 are "x y a b"; entries 3 and 4 are "a b x y". Rank 1: entries 0, 3, 4.
    lists = [["x y a b", "x y a b", "x y a b"], ["a b x y"], ["a b x y"]]
    # over the rank-1 entries: "x y a b" has 0 + 1 + 1 = 2 and "a b x y" has 1 + 0 + 0 = 1, so skeleton 3.
    # Over all entries "x y a b" would have 0 + 0 + 0 + 1 + 1 = 2 and "a b x y" 3, and skeleton 0 would win.
    result = MultiSkeletonMT().combine_nbest(lists)
    assert result.network.skeleton == 3 and result.text == "a b x y"


def test_the_primary_bonus_changes_the_votes_and_so_the_choice():
    hyps = ["a b", "a c", "a c"]
    # no bonus: every network gives "a c" with the sum 1: the first skeleton wins
    assert MultiSkeletonMT().combine(hyps).network.skeleton == 0
    # bonus 2 (weight 3 for the skeleton): in network 0, "b" has 3 votes and "c" 2, so the output is "a b" with the
    # sum 0 + 1 + 1 = 2. Networks 1 and 2 give "a c" with the sum 1, and the first of them wins.
    result = MultiSkeletonMT(primary_bonus=2.0).combine(hyps)
    assert result.network.skeleton == 1 and result.text == "a c"
    assert MultiSkeletonMT(primary_bonus=2.0).align(hyps).skeleton == 1


def test_multi_skeleton_differs_from_mbr_in_align_and_in_nbest():
    hyps = ["a b", "c c", "c b"]
    # Eq. 8: the sums are 3, 3 and 2, so "c b" is the skeleton. With every source as skeleton, each network has
    # two slots with 2 of 3 votes: the scores are equal, and the first source wins.
    assert ConsensusMT().combine(hyps).network.skeleton == 2
    assert MultiSkeletonMT().combine(hyps).network.skeleton == 0
    assert MultiSkeletonMT().align(hyps).skeleton == 0
    assert MultiSkeletonMT().combine_nbest([[h] for h in hyps]).network.skeleton == 0
    assert ConsensusMT().combine_nbest([[h] for h in hyps]).network.skeleton == 2


def test_references_that_are_not_all_sequences_are_one_reference():
    r = ter([("a", "b"), "c"], [("a", "b"), "c"])
    assert r.edits == 0 and r.words == 2.0


def test_primary_bonus_multiplies_the_weight_of_the_skeleton_in_its_own_network_only():
    hyps = ["d a", "c c", "c c"]
    result = MultiSkeletonMT(primary_bonus=0.5).combine(hyps, weights=[2.0, 1.0, 1.0])
    k = result.network.skeleton
    expected = [2.0, 1.0, 1.0]
    expected[k] *= 1.5
    assert [h.weight for h in result.network.sources] == expected


# ---------- ConsensusMT: N-best

def test_nbest_weights_are_the_system_weight_over_one_plus_the_rank():
    lists = [["a b", "a c", "a d"], ["a b"]]
    result = ConsensusMT().combine_nbest(lists, weights=[1.0, 2.0])
    assert [h.weight for h in result.network.sources] == [1 / 2, 1 / 3, 1 / 4, 1.0]
    # no weights: 1 for each system; the weights of the constructor work too
    assert [h.weight for h in ConsensusMT().combine_nbest(lists).network.sources] == [1 / 2, 1 / 3, 1 / 4, 1 / 2]
    assert [h.weight for h in ConsensusMT(weights=[2.0, 4.0]).combine_nbest(lists).network.sources] == [1.0, 2 / 3, 1 / 2, 2.0]


def test_only_rank_one_entries_can_be_the_skeleton():
    lists = [["p q", "a b"], ["a c"], ["a d"]]
    # entries: 0 "p q", 1 "a b", 2 "a c", 3 "a d". Rank 1: entries 0, 2, 3. Sums over the rank-1 entries: 4, 3, 3.
    # The entry 1 would have the sum 2 if it could be a skeleton.
    assert ConsensusMT().combine_nbest(lists).network.skeleton == 2
    assert ConsensusMT(skeleton="given").combine_nbest(lists).network.skeleton == 0
    assert ConsensusMT(skeleton=2).combine_nbest(lists).network.skeleton == 3  # an int counts lists
    # the rank-1 entries 0, 2 and 4 are "a b", "a c" and "a d": every sum is 2, so entry 0 wins. The entries of
    # rank 2, two copies of "a d", would make entry 4 the best if they counted
    tied = [["a b", "a d"], ["a c", "a d"], ["a d"]]
    assert ConsensusMT().combine_nbest(tied).network.skeleton == 0
    # the rank-1 entries are 0, 3 and 4: sums 4, 3 and 3
    long = [["p q", "a b", "a b"], ["a c"], ["a d"]]
    assert ConsensusMT().combine_nbest(long).network.skeleton == 3
    with pytest.raises(ValueError, match="skeleton 3"):
        ConsensusMT(skeleton=3).combine_nbest(lists)
    result = MultiSkeletonMT().combine_nbest(lists)
    assert result.network.skeleton in (0, 2, 3)


def test_nbest_entries_are_reordered_and_merge_system_by_system():
    lists = [["i saw him last night at the park"], ["last night i saw him at the park", "i saw him at the park last night"]]
    result = ConsensusMT().combine_nbest(lists)
    assert result.text == "i saw him last night at the park"
    assert result.network.skeleton == 0
    assert result.network.pretty().splitlines() == [NIGHT[0]] * 3
    assert [h.weight for h in result.network.sources] == [1 / 2, 1 / 2, 1 / 3]


def test_nbest_errors():
    with pytest.raises(ValueError, match="at least one"):
        ConsensusMT().combine_nbest([["a"], []])
    with pytest.raises(ValueError, match="2 weights for 1 systems"):
        ConsensusMT().combine_nbest([["a"]], weights=[1.0, 2.0])


# ---------- ConsensusMT: determinism, permutations, errors

SCRIPT = """
import random
from pyrover import ConsensusMT, MultiSkeletonMT
rng = random.Random(3)
for _ in range(40):
    hyps = [" ".join(rng.choice("abcd") for _ in range(rng.randint(0, 9))) for _ in range(rng.randint(1, 5))]
    for engine in (ConsensusMT(), ConsensusMT(skeleton="given"), MultiSkeletonMT()):
        r = engine.combine(hyps)
        print(r.text, r.network.skeleton, r.network.pretty().replace(chr(10), "|"))
    r = ConsensusMT().combine_nbest([hyps[:2], hyps[2:]] if len(hyps) > 2 else [hyps])
    print(r.text, r.network.skeleton)
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT).stdout


def test_the_output_does_not_depend_on_the_hash_seed():
    first = run_script(0)
    assert len(first.splitlines()) == 160
    assert first == run_script(1)


def test_permutations_of_the_sources():
    # The skeleton text of "mbr" does not depend on the order when the lowest sum is unique (see
    # test_mbr_skeleton_is_the_source_with_the_lowest_summed_edits_of_the_others). The output does not in general:
    # the others merge in caller order, and a progressive alignment depends on its order. Here the three sources tie
    # in Eq. 8, so the first source is the skeleton, and the others become equal to it.
    for p in itertools.permutations(NIGHT):
        assert ConsensusMT().combine(list(p)).text == p[0]
    # and the counter-example, found by search: the output follows the order
    hyps = ["b a c b a", "c a a", "b d"]  # Eq. 8 gives 7, 6 and 7 edits: the skeleton is "c a a" in every order
    results = [ConsensusMT().combine([hyps[i] for i in p]) for p in itertools.permutations(range(3))]
    assert {" ".join(t.value for t in r.network.sources[r.network.skeleton].tokens) for r in results} == {"c a a"}
    assert {r.text for r in results} == {"c b a", "c a b a"}


def test_arguments_that_ConsensusMT_does_not_take():
    for name, value in (("order", "weight"), ("cost", pyrover.ZeroOne()), ("aligner", pyrover.ProgressiveAligner())):
        with pytest.raises(ValueError, match=name):
            ConsensusMT(**{name: value})
    with pytest.raises(ValueError, match="tokenizer"):
        ConsensusMT(tokenizer=list)
    assert ConsensusMT(tokenizer=str.split).skeleton == "mbr"


def test_bad_arguments():
    for bad in ("first", "all", -1, 1.5, True, None):
        with pytest.raises(ValueError, match="skeleton"):
            ConsensusMT(skeleton=bad)
    for bad in (-0.5, math.inf, math.nan, "1"):
        with pytest.raises(ValueError, match="primary_bonus"):
            MultiSkeletonMT(primary_bonus=bad)
    with pytest.raises(TypeError, match="primary_bonus"):
        ConsensusMT(primary_bonus=1.0)
    with pytest.raises(TypeError, match="skeleton"):
        MultiSkeletonMT(skeleton="mbr")
    with pytest.raises(ValueError, match="MultiSkeletonMT takes no order"):
        MultiSkeletonMT(order="weight")
    for name, engine in itertools.product(("max_shift", "max_distance"), (ConsensusMT, MultiSkeletonMT)):
        with pytest.raises(ValueError, match=name):
            engine(**{name: -1})
    with pytest.raises(ValueError, match="2 weights for 3 sources"):
        ConsensusMT().combine(E, weights=[1.0, 2.0])


def test_the_limits_reach_the_reordering():
    # with max_shift=0 nothing moves, and the network is the one of ROVER with the skeleton first
    r = ConsensusMT(max_shift=0).combine(NIGHT)
    assert [" ".join(t.value for t in h.tokens) for h in r.network.sources] == NIGHT
    r = ConsensusMT(max_distance=0).combine(NIGHT)
    assert [" ".join(t.value for t in h.tokens) for h in r.network.sources] == NIGHT


def test_catalogue_and_policies():
    assert pyrover.catalogue()["ConsensusMT"] == "rosti2007"
    assert pyrover.catalogue()["MultiSkeletonMT"] == "matusov2006"
    assert issubclass(ConsensusMT, ROVER) and issubclass(MultiSkeletonMT, ROVER)
    result = ConsensusMT(policies=[lambda res: None]).combine(NIGHT)
    assert result.text == "i saw him last night at the park"
    assert ConsensusMT()(NIGHT) == "i saw him last night at the park"


# ---------- simulation

VOCABULARY = [f"w{i}" for i in range(300)]
SETTINGS = {"moderate": (0.3, 1, 3), "hard": (0.8, 2, 4)}  # probability of a move, shortest and longest block


def translate(reference, rng, setting):
    """A system: each word is replaced with probability 0.1, then a block moves with the probability of the setting."""
    move, shortest, longest = SETTINGS[setting]
    out = [w if rng.random() >= 0.1 else rng.choice([v for v in VOCABULARY if v != w]) for w in reference]
    if rng.random() < move:
        length = rng.randint(shortest, longest)
        start = rng.randrange(len(out) - length + 1)
        block, rest = out[start : start + length], out[:start] + out[start + length :]
        at = rng.choice([p for p in range(len(rest) + 1) if p != start])
        out = rest[:at] + block + rest[at:]
    return out


def simulate_mt(seed, setting, sentences=150, systems=5):
    rng = random.Random(seed)
    references = [rng.sample(VOCABULARY, rng.randint(8, 14)) for _ in range(sentences)]
    outputs = {name: [] for name in ("ROVER", "ConsensusMT", "MultiSkeletonMT")}
    singles = [[] for _ in range(systems)]
    one, every = ConsensusMT(), MultiSkeletonMT()
    for reference in references:
        hyps = [" ".join(translate(reference, rng, setting)) for _ in range(systems)]
        outputs["ROVER"].append(ROVER()(hyps))
        outputs["ConsensusMT"].append(one(hyps))
        outputs["MultiSkeletonMT"].append(every(hyps))
        for s, h in enumerate(hyps):
            singles[s].append(h)
    refs = [" ".join(r) for r in references]
    single_wer = [sum(edit_counts(r, h).errors for r, h in zip(refs, hs)) for hs in singles]
    outputs["best single"] = singles[min(range(systems), key=single_wer.__getitem__)]
    return refs, outputs


def counts(refs, hyps, metric):
    if metric == "WER":
        return segment_counts(refs, hyps)
    return [(len(r.split()), ter(h, r).edits) for r, h in zip(refs, hyps)]


@functools.lru_cache(maxsize=None)
def mt_table(seed, setting="moderate"):
    """Per system: WER, TER and the paired interval of the difference to ROVER (system minus ROVER), in per cent."""
    refs, outputs = simulate_mt(seed, setting)
    rows = {}
    for name, hyps in outputs.items():
        row = {}
        for metric in ("WER", "TER"):
            mine, base = counts(refs, hyps, metric), counts(refs, outputs["ROVER"], metric)
            interval = paired_bootstrap(mine, base, B=2000, alpha=0.025, seed=seed)
            row[metric] = (100 * sum(e for _, e in mine) / sum(n for n, _ in mine), 100 * interval.low, 100 * interval.high)
        rows[name] = row
    return rows


def check_simulation(seed, setting):
    rows = mt_table(seed, setting)
    for name in ("ROVER", "ConsensusMT", "MultiSkeletonMT"):
        assert rows[name]["WER"][0] < rows["best single"]["WER"][0] and rows[name]["TER"][0] < rows["best single"]["TER"][0]
    assert rows["ROVER"]["WER"][1:] == (0.0, 0.0) and rows["ROVER"]["TER"][1:] == (0.0, 0.0)
    # the whole interval of (MultiSkeletonMT - ROVER) is below 0 for the TER, and its WER is lower in the mean
    assert rows["MultiSkeletonMT"]["TER"][2] < 0 and rows["MultiSkeletonMT"]["WER"][0] < rows["ROVER"]["WER"][0]
    assert rows["ConsensusMT"]["TER"][0] < rows["ROVER"]["TER"][0]
    assert close(bench("consensus_mt").run(seed, setting), bench("results").load("consensus-mt")[setting][seed])
    return rows


@pytest.mark.parametrize("seed", range(5))
def test_simulation_moderate_on_every_seed(seed):
    check_simulation(seed, "moderate")


@pytest.mark.skipif(not os.environ.get("PYROVER_MT_HARD"), reason="about 40 s; set PYROVER_MT_HARD=1")
@pytest.mark.parametrize("seed", range(5))
def test_simulation_hard_on_every_seed(seed):
    rows = check_simulation(seed, "hard")
    assert rows["ConsensusMT"]["TER"][2] < 0 and rows["MultiSkeletonMT"]["WER"][2] < 0
    assert rows["ConsensusMT"]["WER"][0] < rows["ROVER"]["WER"][0] and rows["MultiSkeletonMT"]["WER"][0] < rows["ConsensusMT"]["WER"][0]


def test_ter_counts_a_token_by_its_value():
    # "c a b" to "a b c": one shift of c to the end, 1 edit of 3 words
    words = [["c", "a", "b"], ["a", "b", "c"]]
    hyp, ref = (Hypothesis(tuple(Token(w, i, i + 1, 0.1 * i) for i, w in enumerate(ws))) for ws in words)
    for h in (hyp, hyp.tokens, list(hyp.tokens), words[0]):
        for r in (ref, ref.tokens, [ref], [list(ref.tokens)], words[1], "a b c"):
            got = ter(h, r)
            assert (got.edits, got.words) == (1, 3)
    assert ter(hyp, ref).shifted == (hyp.tokens[1], hyp.tokens[2], hyp.tokens[0])
    assert ter(hyp, ref, key=lambda t: t.start).edits == 0  # a given key gets the token
