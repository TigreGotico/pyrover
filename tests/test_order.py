from __future__ import annotations

import csv
import itertools
import json
import random
from pathlib import Path

import pytest

from pyrover import ROVER, AvgConfidenceROVER, Hypothesis, IterativeROVER, ProgressiveAligner, SplitMergeROVER, Token
from pyrover.align import _centroid_sums
from pyrover.crowdkit import CrowdKitROVER
from pyrover.sim import Channel, simulate

DATA = Path(__file__).parent / "data" / "wanted_cases.tsv"


def merge_order(order, texts, weights=None, names=None):
    weights = weights or [1.0] * len(texts)
    names = names or [""] * len(texts)
    hyps = [Hypothesis.of(t, weight=w, source=n) for t, w, n in zip(texts, weights, names)]
    return ProgressiveAligner(order=order)._merge_order(hyps)


# One case per tie key. Every case has 4 sources.
CANONICAL = [
    # weights 1, 3, 2, 1: weight descending; sources 0 and 3 are equal, caller order
    ("weight", dict(texts=["a", "a", "a", "a"], weights=[1, 3, 2, 1]), [1, 2, 0, 3]),
    # token counts 3, 1, 2, 0
    ("count", dict(texts=["a b c", "a", "a b", ""]), [0, 2, 1, 3]),
    # repr values are 'd', 'b', 'c', 'a'
    ("repr", dict(texts=["d", "b", "c", "a"]), [3, 1, 2, 0]),
    # repr values are '9', '10', '2', '1': a string order, not a number order
    ("repr-int", dict(texts=[[9], [10], [2], [1]]), [3, 1, 2, 0]),
    # same tokens, names "c", "a", "b", "": the empty name is first
    ("name", dict(texts=["a", "a", "a", "a"], names=["c", "a", "b", ""]), [3, 1, 2, 0]),
    # nothing differs
    ("caller", dict(texts=["a", "a", "a", "a"]), [0, 1, 2, 3]),
]


@pytest.mark.parametrize("kwargs, want", [c[1:] for c in CANONICAL], ids=[c[0] for c in CANONICAL])
def test_canonical_merge_order(kwargs, want):
    assert merge_order("canonical", **kwargs) == want


# Distances of "a b", "a", "a b c", "a b": 0-1 is 1, 0-2 is 1, 0-3 is 0, 1-2 is 2, 1-3 is 1, 2-3 is 1.
# Sums: 2, 4, 4, 2.
CENTROID = [
    # distances 1 between all pairs, sums 3 each; weights 1, 2, 1, 3
    ("weight", dict(texts=["a", "b", "c", "d"], weights=[1, 2, 1, 3]), [3, 1, 0, 2]),
    # sums 2, 4, 4, 2: sources 0 and 3 tie on everything, then 2 has more tokens than 1
    ("count", dict(texts=["a b", "a", "a b c", "a b"]), [0, 3, 2, 1]),
    # sums 3 each; repr values 'd', 'b', 'a', 'c'
    ("repr", dict(texts=["d", "b", "a", "c"]), [2, 1, 3, 0]),
    # a, a, b, b: sums 2 each; the a sources are first, ordered by name n1, n2, then m1, m2
    ("name", dict(texts=["a", "a", "b", "b"], names=["n2", "n1", "m2", "m1"]), [1, 0, 3, 2]),
    # b, a, b, b: sums 1, 3, 1, 1; the a source is the farthest, the three b sources tie
    ("caller", dict(texts=["b", "a", "b", "b"]), [0, 2, 3, 1]),
]


@pytest.mark.parametrize("kwargs, want", [c[1:] for c in CENTROID], ids=[c[0] for c in CENTROID])
def test_centroid_merge_order(kwargs, want):
    assert merge_order("centroid", **kwargs) == want


def test_centroid_distances():
    # "a b c" to "a c": one deletion. "a b c" to "x b c d": one substitution and one insertion, 2.
    # "a c" to "x b c d": one substitution and two insertions, 3. Sums: 1 + 2, 1 + 3, 2 + 3.
    hyps = [Hypothesis.of(t) for t in ("a b c", "a c", "x b c d")]
    assert _centroid_sums(hyps) == [3, 4, 5]


def test_centroid_sorts_by_distance_before_weight():
    # Each "a b" has sum 0 + 0 + 3 = 3. "x y z" is 3 from each copy, sum 9, so it is last despite weight 5.
    assert merge_order("centroid", ["a b", "a b", "a b", "x y z"], [1, 1, 1, 5]) == [0, 1, 2, 3]


def test_given_and_weight_are_unchanged():
    texts, weights = ["a", "b", "c"], [1, 3, 1]
    assert merge_order("given", texts, weights) == [0, 1, 2]
    assert merge_order("weight", texts, weights) == [1, 0, 2]


def test_rover_order_reaches_the_aligner():
    assert ROVER(order="centroid").aligner.order == "centroid"
    assert CrowdKitROVER(order="canonical").aligner.order == "canonical"
    assert ROVER().aligner.order == "given"
    with pytest.raises(ValueError):
        ROVER(aligner=ProgressiveAligner(), order="canonical")


def make_rovers(order):
    return {
        "ROVER": ROVER(order=order),
        "CrowdKit": CrowdKitROVER(mbr=0.5, null_penalty=0.8, order=order),
    }


def outcome(result):
    return result.text, [
        (tuple((t.value, t.start, t.end, t.conf) for t in d.tokens), d.score, d.margin, sorted(d.flags))
        for d in result.decisions
    ]


def check_all_permutations(texts, weights):
    for order in ("canonical", "centroid"):
        for name, rover in make_rovers(order).items():
            seen = {
                repr(outcome(rover.combine([texts[i] for i in p], [weights[i] for i in p])))
                for p in itertools.permutations(range(len(texts)))
            }
            assert len(seen) == 1, (order, name, texts, weights)


INVENTED = [
    (["the red door", "the door", "a red door", "the red"], [1, 1, 1, 1]),
    (["open the window", "open window", "close the window", "open the"], [1, 2, 1, 1]),
    (["tea with milk", "tea milk", "tea with sugar", "coffee with milk"], [1, 1, 1, 1]),
    (["", "one two", "one two three", "two three"], [1, 1, 1, 1]),
    (["a b c d", "a b c d", "a x c d", "a b d"], [1, 1, 1, 1]),
    (["go home now", "go home", "go now", "home now"], [2, 1, 1, 1]),
    (["big blue boat", "big boat", "blue boat", "big blue"], [1, 1, 1, 1]),
    (["x y", "x y", "y x", "x"], [1, 1, 1, 1]),
    (["one", "two", "three", "four"], [1, 1, 1, 1]),
    (["cold wet day", "cold day", "wet day", "cold wet day"], [1, 3, 1, 1]),
]


@pytest.mark.parametrize("texts, weights", INVENTED)
def test_permutation_invariance_invented(texts, weights):
    check_all_permutations(texts, weights)


@pytest.mark.parametrize("seed", range(50))
def test_permutation_invariance_simulated(seed):
    rng = random.Random(seed)
    vocabulary = list("abcdef")
    reference = [rng.choice(vocabulary) for _ in range(rng.randint(3, 12))]
    channels = [Channel(0.15, 0.1, 0.1, "none")] * 4
    texts = [" ".join(items) for items, _ in simulate(reference, channels, vocabulary, seed=seed)]
    weights = [rng.choice([1, 1, 2]) for _ in range(4)]
    check_all_permutations(texts, weights)


def member_order_rows():
    with DATA.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle, delimiter="\t") if r["kind"] == "member-order"]
    return rows


def permutations_of(count):
    """Given order, every rotation, the reverse and 200 seeded random permutations."""
    base = list(range(count))
    perms = [base] + [base[k:] + base[:k] for k in range(1, count)] + [base[::-1]]
    rng = random.Random(0)
    for _ in range(200):
        perm = base[:]
        rng.shuffle(perm)
        perms.append(perm)
    return perms


def member_outputs(row, order, make=None):
    members = json.loads(row["members"])
    # mo-06 holds a split and a merged form of one word: it needs the split/merge vote.
    engine = SplitMergeROVER if row["id"] == "mo-06" else CrowdKitROVER
    rover = make(order) if make else engine(mbr=0.5, null_penalty=0.8, order=order)
    outputs = set()
    for perm in permutations_of(len(members)):
        hyps = [Hypothesis.of(members[i]["text"], source=members[i]["system"], weight=members[i]["weight"])
                for i in perm]
        outputs.add(rover.combine(hyps).text)
    return outputs


@pytest.mark.parametrize("order", ["canonical", "centroid"])
@pytest.mark.parametrize("row", member_order_rows(), ids=lambda r: r["id"])
def test_member_order_invariant(row, order):
    assert len(member_outputs(row, order)) == 1


# Rows where an exact cost tie in the alignment decides the output, so it is not the wanted one (docs/order.md,
# "Ties of the alignment"). The outputs come from the default rule: a pair before a deletion before an insertion.
TIED = {
    # Merge order "pane caldo", "latte", "pane". "latte" under "pane" or under "caldo" costs 2 either way, and
    # the pair at the end wins. The slot of "caldo" then holds caldo, latte and the null, with weight 1 each.
    ("mo-01", "canonical"): "pane caldo",
    # Merge order 0, 1, 2. "bella destra" against "destra lunga" costs 2 as two pairs or as a deletion and an
    # insertion. The pairs win, so "destra" of source 1 does not vote with "destra" of source 0.
    ("mo-02", "canonical"): "strada bella destra",
    ("mo-02", "centroid"): "strada bella destra",
}


@pytest.mark.parametrize("order", ["canonical", "centroid"])
@pytest.mark.parametrize("row", member_order_rows(), ids=lambda r: r["id"])
def test_member_order_output(row, order):
    assert member_outputs(row, order) == {TIED.get((row["id"], order), row["wanted_output"])}


def most_equal(order):
    return CrowdKitROVER(mbr=0.5, null_penalty=0.8, order=order, prefer="most_equal")


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_the_rule_most_equal_gives_the_wanted_output_of_mo_02(order):
    row = next(r for r in member_order_rows() if r["id"] == "mo-02")
    assert member_outputs(row, order, most_equal) == {row["wanted_output"]}


def test_a_realignment_gives_the_wanted_output_of_mo_01_and_most_equal_does_not():
    # No word of "latte" is in the network, so both alignments have 0 equal pairs. The third source decides:
    # against it, "latte" under "pane" costs 1 and "latte" under "caldo" costs 2.
    row = next(r for r in member_order_rows() if r["id"] == "mo-01")
    assert member_outputs(row, "canonical", most_equal) == {"pane caldo"}
    assert member_outputs(row, "canonical", lambda order: IterativeROVER(order=order)) == {row["wanted_output"]}


def outputs_over_permutations(rover, hyps):
    return {repr(outcome(rover.combine([hyps[i] for i in p]))) for p in itertools.permutations(range(len(hyps)))}


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_sources_equal_in_words_but_not_in_times_have_one_order(order):
    first = Hypothesis((Token("a", 0, 1), Token("b", 1, 2)))
    second = Hypothesis((Token("a", 5, 6), Token("b", 6, 7)))
    other = Hypothesis.of(["a", "c"])
    assert len(outputs_over_permutations(ROVER(order=order), [first, second, other])) == 1


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_sources_equal_in_words_but_not_in_confidence_have_one_order(order):
    hyps = [Hypothesis((Token("x", conf=c),)) for c in (0.1, 0.2, 0.3)] + [Hypothesis((Token("y", conf=0.2),))]
    assert len(outputs_over_permutations(AvgConfidenceROVER(alpha=0.0, order=order), hyps)) == 1


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_split_merge_with_the_two_to_one_move_keeps_the_order(order):
    rover = SplitMergeROVER(align21=True, order=order)
    assert rover.aligner.order == order
    assert len(outputs_over_permutations(rover, [Hypothesis.of(s) for s in ("bc bc", "ab bc", "bc a bc a")])) == 1


@pytest.mark.parametrize("order", ["canonical", "centroid"])
def test_split_merge_spelling_weights_are_summed_in_merge_order(order):
    # (0.1 + 0.2) + 0.3 != 0.6, while 0.3 + 0.2 + 0.1 == 0.6: a caller-order sum changes the spelling.
    texts, weights = ["icecream"] * 3 + ["ice cream"], [0.1, 0.2, 0.3, 0.6]
    hyps = [Hypothesis.of(s, weight=w) for s, w in zip(texts, weights)]
    assert len(outputs_over_permutations(SplitMergeROVER(order=order), hyps)) == 1
