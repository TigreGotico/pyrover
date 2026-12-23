"""WeightedWordVote of preiss2022, section 4.3.3, against hand arithmetic."""
from __future__ import annotations

import copy
import itertools
import pickle
import random

import pytest

from pyrover import Hypothesis, Token, WeightedWordVote


def test_the_best_of_k_gives_k_points_and_the_last_gives_1():
    # ranks 1 to 5 give 5, 4, 3, 2, 1: x has 5 + 3 = 8 and y has 4 + 2 + 1 = 7
    chosen = WeightedWordVote([0, 1, 2, 3, 4]).combine(["x", "y", "x", "y", "y"])
    assert chosen.scores == (8, 7, 8, 7, 7)
    assert (chosen.index, chosen.text) == (0, "x")


def test_the_ranking_holds_indexes_of_the_sources_from_the_best_to_the_last():
    # source 2 is the best (3 points), then source 0 (2), then source 1 (1)
    chosen = WeightedWordVote([2, 0, 1]).combine(["a", "b", "c"])
    assert chosen.scores == (2, 1, 3)
    assert (chosen.index, chosen.text) == (2, "c")
    assert [h.weight for h in chosen.sources] == [2, 1, 3]


def test_a_tie_goes_to_the_prediction_of_the_best_source():
    # 116 has 3, 118 has 2 + 1 = 3: the best source decides, wherever the caller puts it
    assert WeightedWordVote([0, 1, 2]).combine(["116", "118", "118"]).scores == (3, 3, 3)
    assert WeightedWordVote([0, 1, 2])(["116", "118", "118"]) == "116"
    chosen = WeightedWordVote([2, 0, 1]).combine(["118", "118", "116"])
    assert (chosen.index, chosen.text) == (2, "116")


def test_with_three_sources_the_best_source_always_wins():
    # 3 points against 2 + 1 at most
    for texts in itertools.product("abc", repeat=3):
        assert WeightedWordVote([0, 1, 2])(list(texts)) == texts[0]
    assert WeightedWordVote([0, 1, 2, 3])(["a", "b", "b", "c"]) == "b"  # 4 against 3 + 2


def test_the_chosen_source_is_the_best_one_with_the_winning_prediction():
    # a has 4 (source 3) + 1 (source 0) = 5, b has 3 and c has 2
    assert WeightedWordVote([3, 1, 2, 0]).combine(["a", "b", "c", "a"]).index == 3


def test_the_vote_is_on_whole_predictions():
    # word by word, "a" has 4 + 3 = 7 and "d" has 3 + 2 + 1 = 6, so "a d" would win; whole, the sums are 4, 3 and 2 + 1
    chosen = WeightedWordVote([0, 1, 2, 3]).combine(["a x", "a d", "b d", "b d"])
    assert chosen.scores == (4, 3, 3, 3) and chosen.text == "a x"


def test_an_empty_prediction_votes_like_any_other():
    chosen = WeightedWordVote([0, 1, 2]).combine(["", "x", ""])
    assert chosen.scores == (4, 2, 4) and (chosen.index, chosen.text) == (0, "")


def test_random_votes_match_a_count_on_strings():
    rng = random.Random(8)
    for _ in range(300):
        k = rng.randint(1, 6)
        ranking = rng.sample(range(k), k)
        texts = [rng.choice(["a", "b", "a b", ""]) for _ in range(k)]
        points = {}
        for place, i in enumerate(ranking):  # rank order: the first maximum found is the one of the best source
            points[texts[i]] = points.get(texts[i], 0) + k - place
        best = max(points, key=points.get)
        chosen = WeightedWordVote(ranking).combine(texts)
        assert chosen.text == best and chosen.score == points[best]
        assert chosen.index == next(i for i in ranking if texts[i] == best)


def test_fit_ranks_by_the_number_of_exact_predictions():
    # source 0 is right in item 1; source 1 in items 1, 2 and 3; source 2 in items 2 and 3
    items = [["a", "a", "x"], ["x", "b b", "b b"], ["x", "c", "c"]]
    vote = WeightedWordVote().fit(items, ["a", "b b", "c"])
    assert vote.ranking == (1, 2, 0)
    # one wrong word makes the whole prediction wrong: source 1 has none right here
    assert WeightedWordVote().fit([["a b c d", "a b c x"], ["q", "e f g x"]], ["a b c d", "e f g h"]).ranking == (0, 1)


def test_equal_sources_keep_the_order_of_the_caller():
    assert WeightedWordVote().fit([["x", "a", "a"]], ["a"]).ranking == (1, 2, 0)
    assert WeightedWordVote().fit([["x", "y", "z"]], ["a"]).ranking == (0, 1, 2)


def test_fit_uses_the_tokenizer_and_the_normalizer_and_takes_token_lists():
    vote = WeightedWordVote(tokenizer=list, detokenizer="".join, normalizer=lambda t: Token(t.value.lower()))
    assert vote.fit([["ax", "AB"]], ["ab"]).ranking == (1, 0)
    assert vote(["zz", "Yy"]) == "yy"
    assert WeightedWordVote().fit([[["b"], ["a", "c"]]], [["a", "c"]]).ranking == (1, 0)


def test_errors():
    for ranking in ([], [1, 2], [0, 0], [0, 2]):
        with pytest.raises(ValueError, match="ranking must hold each index from 0 to k - 1 once"):
            WeightedWordVote(ranking)
    with pytest.raises(ValueError, match=r"call fit\(\) first or give a ranking"):
        WeightedWordVote().combine(["a"])
    with pytest.raises(ValueError, match="a ranking of 2 sources for 3 sources"):
        WeightedWordVote([0, 1]).combine(["a", "b", "c"])
    with pytest.raises(ValueError, match="1 references for 2 items"):
        WeightedWordVote().fit([["a"], ["b"]], ["a"])
    with pytest.raises(ValueError, match="item 1 has 1 sources, item 0 has 2"):
        WeightedWordVote().fit([["a", "b"], ["b"]], ["a", "b"])
    for make in (lambda: WeightedWordVote([0], weights=[1]), lambda: WeightedWordVote([0]).combine(["a"], weights=[2])):
        with pytest.raises(TypeError, match="takes no weights: the points of the ranking are the weights"):
            make()
    with pytest.raises(TypeError):
        WeightedWordVote([0, 1, 2])("abc")


def test_the_weight_of_a_hypothesis_does_not_vote():
    assert WeightedWordVote([0, 1]).combine([Hypothesis.of("a"), Hypothesis.of("b", weight=9)]).scores == (2, 1)


def test_a_copy_and_a_pickle_choose_as_the_original():
    vote = WeightedWordVote().fit([["x", "a", "a"]], ["a"])
    for twin in (copy.copy(vote), copy.deepcopy(vote), pickle.loads(pickle.dumps(vote))):
        assert twin.combine(["p", "q", "r"]) == vote.combine(["p", "q", "r"])
