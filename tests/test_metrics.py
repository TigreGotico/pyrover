from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from pyrover.metrics import EditCounts, alignment, edit_counts, wer


def counts(c):
    return (c.hits, c.substitutions, c.deletions, c.insertions)


@pytest.mark.parametrize(
    "ref, hyp, expected",
    [
        ("a b c", "a b c", (3, 0, 0, 0)),
        ("a b c", "a x c", (2, 1, 0, 0)),
        ("a b c", "a c", (2, 0, 1, 0)),
        ("a c", "a b c", (2, 0, 0, 1)),
        ("a b", "b a", (1, 0, 1, 1)),
        ("", "a", (0, 0, 0, 1)),
        ("", "", (0, 0, 0, 0)),
    ],
)
def test_hand_counts(ref, hyp, expected):
    assert counts(edit_counts(ref, hyp)) == expected


def test_wer_values():
    assert edit_counts("a b c", "a b c").wer == 0.0
    assert edit_counts("a b c", "a x c").wer == pytest.approx(1 / 3)
    assert edit_counts("a c", "a b c").wer == 0.5
    assert edit_counts("", "a").wer == math.inf
    assert edit_counts("", "a").reference_length == 0
    assert edit_counts("", "").wer == 0.0


def test_swap_alignment():
    # Ending cell (2,2): sub costs 2 with 0 hits; del and ins both cost 2 with 1 hit.
    # Tie: the backtrace prefers deletion, so the last op deletes ref 1 (b).
    assert alignment("a b", "b a") == [("ins", None, 0), ("hit", 0, 1), ("del", 1, None)]


def test_alignment_simple():
    assert alignment("a b c", "a x c") == [("hit", 0, 0), ("sub", 1, 1), ("hit", 2, 2)]
    assert alignment("a b c", "a c") == [("hit", 0, 0), ("del", 1, None), ("hit", 2, 1)]


def test_lower():
    assert counts(edit_counts("The Cat", "the cat", lower=True)) == (2, 0, 0, 0)
    assert counts(edit_counts("The Cat", "the cat")) == (0, 2, 0, 0)


def test_sequences_and_tokenizer():
    assert counts(edit_counts([1, 2, 3], [1, 3])) == (2, 0, 1, 0)
    assert counts(edit_counts("a,b", "a,c", tokenizer=lambda s: s.split(","))) == (1, 1, 0, 0)


def test_corpus_wer():
    assert wer(["a b c", "a b"], ["a x c", "a b"]) == pytest.approx(1 / 5)
    assert wer(["", ""], ["", ""]) == 0.0
    assert wer([""], ["a"]) == math.inf
    with pytest.raises(ValueError):
        wer(["a"], ["a", "b"])


def test_add():
    total = EditCounts(1, 2, 3, 4) + EditCounts(10, 20, 30, 40)
    assert counts(total) == (11, 22, 33, 44)
    assert total.errors == 22 + 33 + 44
    assert total.reference_length == 11 + 22 + 33


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def test_random_pairs_match_levenshtein():
    rng = random.Random(7)
    for _ in range(300):
        ref = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        hyp = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        c = edit_counts(ref, hyp)
        assert c.errors == levenshtein(ref, hyp)
        assert c.hits + c.substitutions + c.deletions == len(ref)
        assert c.hits + c.substitutions + c.insertions == len(hyp)
        ops = alignment(ref, hyp)
        assert [o for o, _, _ in ops].count("hit") == c.hits


def test_golden_jiwer_rows():
    path = Path(__file__).parent / "data" / "golden_jiwer.tsv"
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    *lines, total = rows
    assert total[0] == "ALL"
    summed = [0, 0, 0, 0]
    for _, ref, hyp, *numbers in lines:
        hits, subs, dels, ins = map(int, numbers[:4])
        c = edit_counts(ref, hyp, lower=True)
        assert counts(c) == (hits, subs, dels, ins)
        summed = [s + x for s, x in zip(summed, counts(c))]
    assert summed == list(map(int, total[3:7]))


def test_two_row_counts_equal_the_counts_of_the_full_table():
    rng = random.Random(17)
    for case in range(2000):
        ref = [rng.choice("abcd") for _ in range(rng.randint(0, 14))]
        hyp = [rng.choice("abcd") for _ in range(rng.randint(0, 14))]
        kinds = [op for op, _, _ in alignment(ref, hyp)]
        want = EditCounts(kinds.count("hit"), kinds.count("sub"), kinds.count("del"), kinds.count("ins"))
        assert edit_counts(ref, hyp) == want, (case, ref, hyp)
