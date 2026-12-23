from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import (
    ROVER, Abstain, CharROVER, ConfusionNetwork, ConfusionNetworkCombination, Hypothesis, LVROVER, MemberGaps, ProgressiveAligner, TagPairROVER,
    Token, WPDVROVER, edit_counts, oracle_wer,
)

ROOT = Path(__file__).resolve().parent.parent

# Three sources, one contested slot: "p" has 2 votes, "q" has 1.
# Slots 0..4 = a b [p|q] c d. Decisions 2 has two candidates, the rest one.
# Allowed boundaries: 1 (slots 0,1 single) and 4 (slots 3,4 single). 2 and 3 touch slot 2.
MIDDLE = ["a b p c d", "a b q c d", "a b p c d"]


def middle():
    return ROVER().combine(MIDDLE)


def timed(words, times):
    return Hypothesis.of([Token(w, s, e) for w, (s, e) in zip(words, times)])


def summary(chunks):
    return [(c.span[:2], c.text) for c in chunks]


def test_head_contested_tail_with_two_tokens():
    # max_len=2: [0,1) has 1 token; the next allowed end 4 gives 4 > 2, so [0,1) is the largest fit.
    # From 1: allowed ends 4 (3 tokens) and 5 (4 tokens); none fits 2, so the smallest, 4, is taken.
    assert summary(middle().chunks(2)) == [((0, 1), "a"), ((1, 4), "b p c"), ((4, 5), "d")]


def test_max_len_three_keeps_the_same_cuts():
    # From 0: end 4 has 4 tokens > 3, so end 1. From 1: end 4 has 3 tokens <= 3, end 5 has 4 > 3.
    assert summary(middle().chunks(3)) == [((0, 1), "a"), ((1, 4), "b p c"), ((4, 5), "d")]


def test_max_len_four_takes_the_largest_allowed_end():
    # From 0: end 4 has 4 tokens <= 4, end 5 has 5 > 4. Then slot 4 alone.
    assert summary(middle().chunks(4)) == [((0, 4), "a b p c"), ((4, 5), "d")]


def test_max_len_hundred_gives_one_chunk():
    chunks = middle().chunks(100)
    assert summary(chunks) == [((0, 5), "a b p c d")]
    assert chunks[0].span == (0, 5, None, None)


def test_a_contested_run_of_three_stays_together():
    result = ROVER().combine(["a b p q r c d", "a b s t u c d", "a b p q r c d"])
    # slots 2..4 are contested (p/s, q/t, r/u). Boundary 1 is allowed (slots 0 and 1 agree).
    # Boundaries 2, 3, 4 touch a contested slot, and 5 touches slot 4. Boundary 6 is allowed.
    # max_len=1: [0,1) has 1 token; from 1 no end fits, so the smallest allowed end, 6, gives 5 tokens.
    chunks = result.chunks(1)
    assert summary(chunks) == [((0, 1), "a"), ((1, 6), "b p q r c"), ((6, 7), "d")]
    assert [len(c.tokens) for c in chunks] == [1, 5, 1]


def test_seconds_measure_and_spans():
    words = ["a", "b", "p", "c", "d"]
    times = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0)]
    alt = list(words)
    alt[2] = "q"
    result = ROVER().combine([timed(words, times), timed(alt, times), timed(words, times)])
    # allowed ends 1 and 4. max_len=2 s: [0,1) is 1 s; end 4 is 4 s > 2; from 1 end 4 is 3 s > 2, take 4.
    chunks = result.chunks(2, measure="seconds")
    assert [c.span for c in chunks] == [(0, 1, 0.0, 1.0), (1, 4, 1.0, 4.0), (4, 5, 4.0, 5.0)]
    # max_len=3.5 s: from 0 end 4 is 4 s > 3.5, so end 1; from 1 end 4 is 3 s <= 3.5, end 5 is 4 s.
    assert [c.span[:2] for c in result.chunks(3.5, measure="seconds")] == [(0, 1), (1, 4), (4, 5)]
    assert [c.span[:2] for c in result.chunks(4, measure="seconds")] == [(0, 4), (4, 5)]


def test_seconds_without_times_raises():
    with pytest.raises(ValueError):
        middle().chunks(2, measure="seconds")


def test_min_gap_pause_is_refused_or_allowed():
    # a [0,1], b [1.1,2], c [2,3] in every source. The pause before b is 1.1 - 1.0 = 0.1 s.
    # Boundary 1 has a pause of 0.1 s, boundary 2 has 0 s (b ends at 2.0, c starts at 2.0). All slots agree.
    words, times = ["a", "b", "c"], [(0.0, 1.0), (1.1, 2.0), (2.0, 3.0)]
    result = ROVER().combine([timed(words, times)] * 3)
    assert summary(result.chunks(1)) == [((0, 1), "a"), ((1, 2), "b"), ((2, 3), "c")]
    assert summary(result.chunks(1, min_gap=0.1)) == [((0, 1), "a"), ((1, 3), "b c")]
    assert summary(result.chunks(1, min_gap=0.2)) == [((0, 3), "a b c")]


def test_min_gap_counts_the_tokens_of_every_source():
    # The vote keeps source 0 and 1 times for slot 0 ("a" ends at 1.0), but source 2 holds "a" until 1.2.
    # The pause is then 1.1 - 1.2 < 0.1, so no cut at 1 although the output tokens leave a 0.1 s pause.
    words = ["a", "b"]
    fast = [(0.0, 1.0), (1.1, 2.0)]
    slow = [(0.0, 1.2), (1.1, 2.0)]
    result = ROVER().combine([timed(words, fast), timed(words, fast), timed(words, slow)])
    assert summary(result.chunks(1, min_gap=0.1)) == [((0, 2), "a b")]
    assert summary(result.chunks(1)) == [((0, 1), "a"), ((1, 2), "b")]


def test_min_gap_without_times_refuses_every_cut():
    assert summary(middle().chunks(1, min_gap=0.1)) == [((0, 5), "a b p c d")]


def test_chunk_is_independent_of_the_parent():
    result = middle()
    chunk = result.chunks(3)[1]
    chunk.decisions[1].flags.add("x")
    chunk.decisions[1].cells[0] = (99,)
    chunk.decisions[1].candidates.clear()
    assert result.decisions[2].flags == {"tie"} or result.decisions[2].flags == set()
    assert "x" not in result.decisions[2].flags
    assert result.decisions[2].cells[0] == (2,)
    assert len(result.decisions[2].candidates) == 2
    assert [d.index for d in chunk.decisions] == [0, 1, 2]
    assert [d.index for d in result.decisions] == [0, 1, 2, 3, 4]


def test_chunk_network_fields():
    result = middle()
    chunk = result.chunks(3)[1]
    net = chunk.network
    assert net.sources == result.network.sources
    assert net.key is result.network.key
    assert net.order == result.network.order
    assert net.approximate == result.network.approximate
    assert net.dropped == result.network.dropped
    assert net.slots == result.network.slots[1:4]
    assert chunk.detokenizer is result.detokenizer
    assert chunk.dropped == result.dropped
    assert result.span is None


def test_gaps_are_clipped_and_shifted():
    result = middle()
    result.gaps = [(0, 0, 1), (1, 1, 3), (2, 4, 4), (1, 2, 2)]
    # chunks (0,1), (1,4), (4,5)
    first, mid, last = result.chunks(3)
    assert first.gaps == [(0, 0, 0)]
    assert mid.gaps == [(0, 0, 0), (1, 0, 2), (1, 1, 1)]
    assert last.gaps == [(2, 0, 0)]


def test_abstain_on_a_chunk_does_not_change_the_parent():
    result = middle()
    chunk = result.chunks(3)[1]
    Abstain(min_agreement=0.9)(chunk)
    assert chunk.text == "b <?> c"
    assert "abstained" in chunk.decisions[1].flags
    assert result.text == "a b p c d"
    assert all("abstained" not in d.flags for d in result.decisions)


def test_oracle_wer_and_edit_counts_on_a_chunk():
    chunk = middle().chunks(3)[1]  # b [p|q] c
    assert oracle_wer(chunk, "b q c").errors == 0
    assert oracle_wer(chunk, "b z c").errors == 1
    counts = edit_counts("b q c", chunk.text)
    assert (counts.hits, counts.substitutions, counts.deletions, counts.insertions) == (2, 1, 0, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_len": 0},
        {"max_len": -1},
        {"max_len": float("inf")},
        {"max_len": float("nan")},
        {"max_len": True},
        {"max_len": "3"},
        {"max_len": None},
        {"max_len": 2, "min_gap": -0.1},
        {"max_len": 2, "min_gap": float("nan")},
        {"max_len": 2, "min_gap": True},
        {"max_len": 2, "measure": "words"},
    ],
)
def test_bad_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        middle().chunks(**kwargs)


def test_empty_result_gives_no_chunks():
    assert ROVER().combine([[], []]).chunks(3) == []


def random_result(rng):
    """2 to 4 sources: a shared word list with 20% substitutions, and times that drift."""
    base = [rng.choice("abc") for _ in range(rng.randint(0, 9))]
    sources = []
    for _ in range(rng.randint(2, 4)):
        t, tokens = 0.0, []
        for word in base:
            t += rng.choice([0.0, 0.1, 0.5])
            d = rng.choice([0.1, 0.4])
            word = rng.choice("abc") if rng.random() < 0.2 else word
            tokens.append(Token(word, round(t, 3), round(t + d, 3)))
            t += d
        sources.append(Hypothesis(tuple(tokens)))
    return ROVER().combine(sources)


def source_times(result):
    """(slot, start, end) of every timed source token, read from the sources and the cells."""
    net = result.network
    return [
        (j, net.sources[src].tokens[i].start, net.sources[src].tokens[i].end)
        for j, slot in enumerate(net.slots)
        for src, idx in slot.cells.items()
        for i in idx
        if net.sources[src].tokens[i].start is not None
    ]


def allowed(result, b, min_gap=0.0):
    d = result.decisions
    if not (len(d[b - 1].candidates) == 1 and len(d[b].candidates) == 1):
        return False
    if min_gap <= 0:
        return True
    times = source_times(result)
    before = [e for j, _, e in times if j < b]
    after = [s for j, s, _ in times if j >= b]
    return bool(before) and bool(after) and round(min(after) - max(before), 9) >= min_gap


def test_round_trip_on_random_networks():
    rng = random.Random(5)
    cut_count = 0
    for _ in range(500):
        result = random_result(rng)
        n = len(result.decisions)
        max_len = rng.choice([1, 2, 3, 5])
        min_gap = rng.choice([0.0, 0.1, 0.5])
        chunks = result.chunks(max_len, min_gap=min_gap)
        if n == 0:
            assert chunks == []
            continue
        edges = [c.span[:2] for c in chunks]
        assert edges[0][0] == 0 and edges[-1][1] == n
        assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
        rebuilt = [(c.span[0] + d.index, d) for c in chunks for d in c.decisions]
        assert [i for i, _ in rebuilt] == list(range(n))
        for i, d in rebuilt:
            parent = result.decisions[i]
            assert (d.key, d.tokens, d.flags) == (parent.key, parent.tokens, parent.flags)
        assert " ".join(c.text for c in chunks if c.text) == result.text
        ok = [b for b in range(1, n) if allowed(result, b, min_gap)]
        for (first, last), chunk in zip(edges, chunks):
            assert chunk.network.slots == result.network.slots[first:last]
            if last < n:
                assert last in ok
                cut_count += 1
            if first > 0:
                assert first in ok
            tokens = len(chunk.tokens)
            if tokens > max_len:
                assert not [b for b in ok if first < b < last]
            else:
                later = [b for b in ok if b > last] + [n]
                if last < n:
                    nxt = later[0]
                    assert sum(len(d.tokens) for d in result.decisions[first:nxt]) > max_len
    assert cut_count > 100


SCRIPT = """
import random
from pyrover import ROVER, Hypothesis, Token

rng = random.Random(3)
for _ in range(60):
    srcs = [
        Hypothesis(tuple(Token(rng.choice("abcd"), i * 0.5, i * 0.5 + 0.4) for i in range(rng.randint(0, 9))))
        for _ in range(rng.randint(2, 5))
    ]
    result = ROVER().combine(srcs)
    for m in ("tokens", "seconds"):
        try:
            chunks = result.chunks(2, min_gap=rng.choice([0.0, 0.05]), measure=m)
        except ValueError:
            continue
        print([(c.span, c.text, c.gaps) for c in chunks])
"""


def test_output_is_identical_for_three_hash_seeds():
    outputs = []
    for seed in (0, 1, 2):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT
        )
        outputs.append(done.stdout)
    assert outputs[0].count("\n") > 50
    assert outputs[0] == outputs[1] == outputs[2]


def test_span_times_bound_every_output_token():
    # One source, times out of order: "x" 1.0-1.4, then "y" 0.2-0.6. Every slot agrees, so with a
    # large max_len there is one chunk. Its span runs from the smallest start, 0.2, to the largest end, 1.4.
    result = ROVER().combine([timed(["x", "y"], [(1.0, 1.4), (0.2, 0.6)])])
    (chunk,) = result.chunks(100)
    assert chunk.span == (0, 2, 0.2, 1.4)


def test_seconds_measure_uses_the_bounds_of_the_output_times():
    # The same source: the length of slots [0, 2) is 1.4 - 0.2 = 1.2 s. It does not fit 1.0 s, so the
    # cut falls at slot 1, and the chunks are "x" (1.0-1.4) and "y" (0.2-0.6).
    result = ROVER().combine([timed(["x", "y"], [(1.0, 1.4), (0.2, 0.6)])])
    assert [c.span for c in result.chunks(1.0, measure="seconds")] == [(0, 1, 1.0, 1.4), (1, 2, 0.2, 0.6)]
    assert [c.span for c in result.chunks(1.2, measure="seconds")] == [(0, 2, 0.2, 1.4)]


def test_a_chunk_keeps_the_class_of_its_parent():
    # CrowdKitROVER(keep_empty=True) keeps "" for a slot that won with no word: "a b c" against "a c"
    # twice gives "a", "", "c", and the text "a  c". A chunk of it keeps that rule.
    from pyrover import CrowdKitROVER

    result = CrowdKitROVER(keep_empty=True).combine(["a b c", "a c", "a c"])
    assert result.text == "a  c"
    chunks = result.chunks(100)
    assert [type(c) for c in chunks] == [type(result)] * len(chunks)
    assert " ".join(c.text for c in chunks) == "a  c"


def test_a_max_len_too_large_for_a_float_raises_value_error():
    with pytest.raises(ValueError, match="max_len"):
        middle().chunks(10**400)


# (0.5 - 0.4) is 0.09999999999999998 in floats: both pauses are 0.1 s
@pytest.mark.parametrize("min_gap, chunks", [(0.1, ["a", "b", "c"]), (0.100001, ["a b c"])])
def test_a_pause_of_min_gap_counts_despite_float_rounding(min_gap, chunks):
    source = Hypothesis((Token("a", 0.0, 0.4), Token("b", 0.5, 0.9), Token("c", 1.0, 1.4)))
    assert [c.text for c in ROVER().combine([source, source]).chunks(1, min_gap=min_gap)] == chunks


# the pause is short of min_gap by less than, and by more than, the tolerance of 1e-9 s
@pytest.mark.parametrize("short, chunks", [(5e-10, ["a", "b"]), (1e-8, ["a b"])])
def test_the_size_of_the_pause_tolerance(short, chunks):
    source = Hypothesis((Token("a", 0.0, 0.4), Token("b", 0.5 - short, 0.9)))
    assert [c.text for c in ROVER().combine([source, source]).chunks(1, min_gap=0.1)] == chunks


# at 1.7e9 s the float step is 2.4e-7 s
@pytest.mark.parametrize("pause, n", [(0.1, 41), (0.09999, 1)])
def test_pauses_at_epoch_seconds(pause, n):
    base = 1_700_000_000.0
    source = Hypothesis(tuple(Token("a", base + i * (0.3 + pause), base + i * (0.3 + pause) + 0.3) for i in range(41)))
    assert len(ROVER().combine([source, source]).chunks(1, min_gap=0.1)) == n


def texts(result):
    return [c.text for c in result.chunks(1)]


def test_no_cut_next_to_a_word_that_lvrover_left_off_its_path():
    # Source 2 wrote "y" in slot 1, but its "x" lost slot 0, so "y" is no candidate of slot 1.
    result = LVROVER().combine(["a b c", "a b c", "x y c"])
    assert [len(d.candidates) for d in result.decisions] == [2, 1, 1]
    assert texts(result) == ["a b c"]
    # One more agreed slot: the cut at 3 has "c" and "d" on its sides, and both are agreed.
    assert texts(LVROVER().combine(["a b c d", "a b c d", "x y c d"])) == ["a b c", "d"]


def test_no_cut_next_to_a_reject_character():
    # Slot 1 has b, b and the reject character. The reject character does not vote, but its source did not read "b".
    rover = CharROVER(region="left", reject="~")
    result = rover.combine(["abcd", "abcd", "a~cd"])
    assert [len(d.candidates) for d in result.decisions] == [1, 1, 1, 1]
    assert texts(result) == ["abc", "d"]
    # Every source rejects the character: the sources agree.
    assert texts(rover.combine(["a~c", "a~c"])) == ["a", "~", "c"]


def test_no_cut_next_to_a_tag_that_the_model_scores_zero():
    # In training, (N, V) is always N, so in the vote V has the score 0 and is no candidate.
    rover = TagPairROVER().fit([["N N", "V N"]], ["N N"])
    result = rover.combine(["N N N", "N V N"])
    assert [len(d.candidates) for d in result.decisions] == [1, 1, 1]
    assert texts(result) == ["N N N"]
    # WPDV knows the tag N only, so V has the score 0.
    result = WPDVROVER().fit([["N N", "N N"]], ["N N"]).combine(["N N N", "N V N"])
    assert [len(d.candidates) for d in result.decisions] == [1, 1, 1]
    assert texts(result) == ["N N N"]


def test_a_silent_source_and_the_forms_of_one_key_do_not_stop_a_cut():
    result = ROVER(gaps=MemberGaps(min_len=3)).combine(["a b c d", "a b c d", "a"])
    assert result.gaps == [(2, 1, 3)]
    assert texts(result) == ["a", "b", "c", "d"]
    assert [c.text for b in result.chunks(2) for c in b.chunks(1)] == ["a", "b", "c", "d"]
    folded = ProgressiveAligner(key=lambda values: values[0].lower() if values else None)
    assert texts(ROVER(aligner=folded).combine(["A b", "a B"])) == ["A", "b"]


def test_bins_with_one_word_and_other_posteriors_agree():
    # Bin({"a": 1.0, "b": 0.0}) is not equal to Bin({"a": 1.0}), but "a" is the only word of both.
    sources = [[{"a": 1.0, "b": 0.0}, {"c": 1.0}], [{"a": 1.0}, {"c": 1.0}]]
    result = ConfusionNetworkCombination().combine([ConfusionNetwork.of(s) for s in sources])
    assert texts(result) == ["a", "c"]


def test_a_reject_character_and_its_other_case_agree_under_a_folding_key():
    # The key puts "Q" and "q" in one candidate, and the reject character is the key "q" of both.
    folded = ProgressiveAligner(key=lambda values: values[0].lower() if values else None)
    result = CharROVER(region="left", reject="~", aligner=folded).combine(["aQc", "aqc"])
    assert texts(result) == ["a", "Q", "c"]
    result = CharROVER(region="left", reject="q", aligner=folded).combine(["aQc", "aqc"])
    assert texts(result) == ["a", "Q", "c"]
