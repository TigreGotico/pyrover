"""The start of EM by the method of moments: zhang2016, Eq. 13 and steps (1) and (2) of Algorithm 2 (p. 14)."""
from __future__ import annotations

import math
from collections import Counter
from itertools import product

import pytest

from pyrover import Hypothesis, OneCoinROVER, describe
from pyrover.reliability import _moments


def rows(counts):
    """`rows({"xxy": 3})` is 3 items where the sources answer x, x and y."""
    return [list(answers) for answers, n in counts.items() for _ in range(n)]


def population(rights):
    """All answers of independent sources to questions with the answer x: source i is right in rights[i] of 8 cases."""
    counts = {}
    for answers in product("xy", repeat=len(rights)):
        counts["".join(answers)] = math.prod(r if a == "x" else 8 - r for a, r in zip(answers, rights))
    return rows(counts)


def start(items, m, labels):
    """The accuracies before the first E step."""
    return _moments(Counter(tuple(enumerate(map("xyz".index, row))) for row in items), range(m), labels)


def test_the_moments_of_a_whole_population_are_the_accuracies():
    # Every case of three independent sources that are right in 6, 5 and 7 of 8 cases. The start is exact, so EM stays there.
    rover = OneCoinROVER(labels=2, start="moments").fit(population([6, 5, 7]))
    assert rover.accuracies == pytest.approx((6 / 8, 5 / 8, 7 / 8), abs=1e-9)
    assert rover.converged and rover.iterations == 2


def test_a_source_below_chance_gets_a_negative_gap():
    assert start(population([6, 2, 7, 5]), 4, labels=2) == pytest.approx([6 / 8, 2 / 8, 7 / 8, 5 / 8])
    # the first partner of source 0 is the source below chance, so step (1) gives all signs reversed, and step (2) turns them
    assert start(population([6, 1, 7, 5]), 4, labels=2) == pytest.approx([6 / 8, 1 / 8, 7 / 8, 5 / 8])


def test_the_moments_of_a_sample_by_hand():
    # 20 items. Sources 0 and 1 agree in 17, sources 0 and 2 in 14, sources 1 and 2 in 13.
    # N = (1/2)(share - 1/2): 0.175, 0.1 and 0.075.
    items = rows({"xxx": 12, "xxy": 5, "xyx": 2, "yxx": 1})
    gaps = [math.sqrt(0.175 * 0.1 / 0.075), math.sqrt(0.175 * 0.075 / 0.1), math.sqrt(0.1 * 0.075 / 0.175)]
    assert start(items, 3, labels=2) == pytest.approx([0.5 + g for g in gaps])


def test_the_partners_of_a_source_have_the_largest_size_of_a_moment():
    # 22 items. The moments are N01 = 3/44, N02 = -4/44, N03 = -6/44, N12 = -2/44, N13 = -8/44 and N23 = -1/44.
    # The largest sizes without 0, 1, 2 and 3 are at 1-3, 0-3, 1-3 and 0-2. The first partner of source 0 is 1.
    # The signs of N01, N12 and N13 are +, - and -. The gaps add up to more than 0.
    items = rows({"xyyx": 5, "xxyy": 5, "xxxy": 4, "yyxx": 5, "yxyx": 3})
    gaps = [math.sqrt(3 * 6 / 8 / 44), math.sqrt(3 * 8 / 6 / 44), -math.sqrt(2 * 1 / 8 / 44), -math.sqrt(6 * 1 / 4 / 44)]
    assert start(items, 4, labels=2) == pytest.approx([0.5 + g for g in gaps])
    assert [0.5 + g for g in gaps] == pytest.approx([0.72613, 0.80151, 0.42462, 0.31536], abs=1e-5)


def test_the_moments_with_three_labels_by_hand():
    # 10 items, k = 3: N = (2/3)(share - 1/3). The shares of 0-1, 0-2 and 1-2 are 0.8, 0.7 and 0.6.
    items = rows({"xxx": 6, "xxy": 2, "xyx": 1, "xyz": 1})
    n01, n02, n12 = ((2 / 3) * (share - 1 / 3) for share in (0.8, 0.7, 0.6))
    expected = [1 / 3 + math.sqrt(g) for g in (n01 * n02 / n12, n01 * n12 / n02, n02 * n12 / n01)]
    assert expected[0] < 1
    assert start(items, 3, labels=3) == pytest.approx(expected)


def test_a_source_that_is_silent_counts_in_the_common_slots():
    # Source s2 answers half of the items. Its moments use only the items where both sources answer.
    full = population([6, 5, 7])
    items = [[Hypothesis.of(a, source=f"s{i}") for i, a in enumerate(row)] for row in full]
    items += [[Hypothesis.of(a, source=f"s{i}") for i, a in enumerate(row[:2])] for row in full]
    rover = OneCoinROVER(labels=2, start="moments", by="source", prior=0).fit(items)
    assert rover.accuracies == pytest.approx({"s0": 6 / 8, "s1": 5 / 8, "s2": 7 / 8}, abs=1e-9)


def test_the_default_start_is_the_vote():
    items = rows({"xxx": 5, "xxy": 5, "xyx": 2, "yxx": 1})
    assert OneCoinROVER(start="vote").fit(items).accuracies == OneCoinROVER().fit(items).accuracies
    assert describe(OneCoinROVER())["settings"]["start"] == "vote"


@pytest.mark.parametrize("items, text", [
    ([["x", "x"]], "needs at least 3 sources, got 2"),
    (rows({"xxx": 1, "xxy": 1}), "no start for 0: each two of the other sources agree as often as chance"),
])
def test_items_with_no_moment_start(items, text):
    with pytest.raises(ValueError, match=text):
        OneCoinROVER(labels=2, start="moments").fit(items)


def test_two_sources_with_no_common_slot():
    items = [[Hypothesis.of("x", source=s) for s in names] for names in ("ab", "ac")]
    with pytest.raises(ValueError, match="'b' and 'c' have none"):
        OneCoinROVER(start="moments", by="source").fit(items)


def test_an_unknown_start():
    with pytest.raises(ValueError, match="unknown start 'mean'; allowed: vote, moments"):
        OneCoinROVER(start="mean")
