"""CharVote and WeightedCharVote of preiss2022, section 4.3.3, against hand arithmetic and a second calculation on strings."""
from __future__ import annotations

import copy
import pickle
import random

import pytest

from pyrover import (
    DOVER,
    ROVER,
    CharROVER,
    CharVote,
    FrameROVER,
    HybridSelect,
    Hypothesis,
    IntervalVote,
    ISRIVote,
    MajoritySelect,
    MBRSelect,
    SequenceMajorityVoting,
    SequenceMaximumSimilarity,
    SplitMergeROVER,
    TimeCost,
    TimeROVER,
    Token,
    TwoLevelROVER,
    WeightedAverageSelect,
    WeightedCharVote,
    WeightedSumSelect,
    WeightedWordVote,
)


def thesis_vote(texts, points):
    """The rule of the thesis on strings. The first text with the most points at a position gives the character."""
    width = max(map(len, texts))
    padded = [text + " " * (width - len(text)) for text in texts]
    out = ""
    for i in range(width):
        support = [sum(p for other, p in zip(padded, points) if other[i] == text[i]) for text in padded]
        out += padded[support.index(max(support))][i]
    while out.endswith(" "):
        out = out[:-1]
    return out


def test_each_position_takes_the_character_with_the_most_votes():
    # position 1: 1 1 7, position 2: 1 1 1, position 3: 8 6 6. The output 116 is the text of source 1
    chosen = CharVote().combine(["118", "116", "716"])
    assert (chosen.text, chosen.index, chosen.scores) == ("116", None, ())
    assert chosen.score == pytest.approx(7 / 9)  # 2 + 3 + 2 of 3 votes at 3 positions


def test_the_output_can_be_a_text_that_no_source_has():
    assert CharVote()(["cot", "cap", "bat"]) == "cat"


def test_a_missing_character_moves_all_later_ones():
    # there is no alignment: "bcd" votes b against a, c against b, d against c and a blank against d
    assert CharVote()(["bcd", "abcd", "bcd"]) == "bcd"
    assert CharVote()(["abcd", "bcde", "abxd"]) == "abcd"


def test_a_blank_that_fills_a_short_text_votes_as_a_space():
    # position 3 is x, blank, blank: the blanks win and go at the end
    assert CharVote()(["abx", "ab", "ab"]) == "ab"
    # position 2 is a space of the text, the blank of a short text, and b: the two spaces win
    assert CharVote()(["a c", "a", "abc"]) == "a c"


def test_only_blanks_at_the_end_go():
    assert CharVote()([" a ", " a ", "b"]) == " a"
    assert CharVote()(["a\t", "a\t"]) == "a\t"
    assert CharVote()(["  ", ""]) == ""


def test_the_first_maximum_wins_a_tie():
    assert CharVote()(["ax", "by", "cz"]) == "ax"
    assert CharVote()(["by", "ax"]) == "by"


def test_points_of_the_ranking_vote_on_each_character():
    # points 4, 3, 2, 1. Position 1: a 4 + 1 = 5 against b 3 + 2 = 5, a tie that the best source wins.
    # position 2: x 4 against y 3 + 2 + 1 = 6
    chosen = WeightedCharVote([0, 1, 2, 3]).combine(["ax", "by", "by", "ay"])
    assert chosen.text == "ay" and chosen.score == pytest.approx(11 / 20)
    assert [h.weight for h in chosen.sources] == [4, 3, 2, 1]


def test_a_tie_goes_to_the_best_source_wherever_the_caller_puts_it():
    # source 2 has 3 points, sources 0 and 1 have 2 + 1 = 3
    assert WeightedCharVote([2, 0, 1])(["118", "118", "116"]) == "116"
    assert WeightedCharVote([0, 1, 2])(["118", "118", "116"]) == "118"


def test_with_three_sources_the_best_source_always_wins():
    rng = random.Random(5)  # 3 points against 2 + 1 at most
    for _ in range(300):
        texts = ["".join(rng.choice("ab ") for _ in range(rng.randint(0, 5))) for _ in range(3)]
        assert WeightedCharVote([1, 0, 2])(texts) == texts[1].rstrip(" ")


def test_random_votes_match_the_second_calculation():
    rng = random.Random(3)
    plain_differs = word_differs = 0
    for _ in range(2000):
        k = rng.randint(1, 7)
        texts = ["".join(rng.choice("ab ") for _ in range(rng.randint(0, 6))) for _ in range(k)]
        plain = thesis_vote(texts, [1] * k)
        assert CharVote()(texts) == plain, texts
        ranking = rng.sample(range(k), k)
        best_first = [texts[i] for i in ranking]
        ranked = thesis_vote(best_first, range(k, 0, -1))
        assert WeightedCharVote(ranking)(texts) == ranked, (texts, ranking)
        plain_differs += plain != ranked
        word_differs += ranked not in texts
    assert plain_differs > 100 and word_differs > 100  # the inputs separate the votes


def test_fit_ranks_the_sources_as_the_word_vote_does():
    items = [["a", "a", "x"], ["x", "b b", "b b"], ["x", "c", "c"]]
    vote = WeightedCharVote().fit(items, ["a", "b b", "c"])
    assert vote.ranking == WeightedWordVote().fit(items, ["a", "b b", "c"]).ranking == (1, 2, 0)


def test_a_hypothesis_of_words_gives_its_characters():
    words = Hypothesis.of([Token("ab", 0.0, 1.0, 0.9), Token("c", 1.0, 2.0, 0.2)], source="A", weight=9)
    chosen = CharVote().combine([words, "ab d", "ab d"])
    assert chosen.text == "ab d"
    assert (chosen.sources[0].source, chosen.sources[0].weight) == ("A", 1)
    assert [t.value for t in chosen.sources[0].tokens] == list("ab c")
    assert all((t.start, t.end, t.conf) == (None, None, None) for t in chosen.tokens)


def test_a_normalizer_sees_each_character():
    lower = CharVote(normalizer=lambda t: Token(t.value.lower()))
    assert lower(["AB", "ab", "cd"]) == "ab"


def test_empty_texts():
    chosen = CharVote().combine(["", ""])
    assert (chosen.text, chosen.tokens, chosen.score) == ("", [], 1.0)
    with pytest.raises(ValueError, match="no source to choose from"):
        CharVote().combine([])


def test_an_alignment_gives_another_vote():
    texts = ["the road", "he road", "th road"]
    assert CharROVER()(texts) == "the road"
    assert CharVote()(texts) == thesis_vote(texts, [1, 1, 1]) != "the road"


def test_errors():
    for make in (lambda: CharVote(weights=[1]), lambda: CharVote().combine(["a"], weights=[2])):
        with pytest.raises(TypeError, match="CharVote takes no weights: each source has one vote"):
            make()
    with pytest.raises(TypeError, match="WeightedCharVote takes no weights: the points of the ranking are the weights"):
        WeightedCharVote([0], weights=[1])
    with pytest.raises(ValueError, match="a ranking of 2 sources for 3 sources"):
        WeightedCharVote([0, 1])(["a", "b", "c"])
    with pytest.raises(ValueError, match=r"call fit\(\) first or give a ranking"):
        WeightedCharVote()(["a"])
    for make in (CharVote, lambda **kwargs: WeightedCharVote([0], **kwargs)):
        for name, value in (("tokenizer", str.split), ("detokenizer", " ".join)):
            with pytest.raises(ValueError, match=f"^(Weighted)?CharVote sets its own {name}$"):
                make(**{name: value})
    with pytest.raises(TypeError, match="pass a list"):
        CharVote()("abc")
    with pytest.raises(TypeError, match="gives no network"):
        HybridSelect(rover=CharVote())


class MyCharVote(CharVote):
    pass


class MyCharROVER(CharROVER):
    pass


@pytest.mark.parametrize("select", [
    CharVote(), WeightedCharVote([0, 1, 2]), MyCharVote(),
    HybridSelect(CharROVER()), HybridSelect(ISRIVote()), HybridSelect(MyCharROVER()),
])
def test_a_choice_that_writes_characters_is_refused(select):
    with pytest.raises(TypeError, match=f"the output of {type(select).__name__} is characters, not words: give another select"):
        HybridSelect(select=select)


def _ones(hypothesis):
    return [1.0]


def test_a_choice_of_words_is_taken_for_a_character_rover():
    texts = ["the cat sat", "a dog ran", "one fish swam"]
    for select in (MBRSelect(), MajoritySelect(), WeightedSumSelect(), WeightedAverageSelect(), WeightedWordVote([0, 1, 2]), HybridSelect(min_agreement=1),
                   SequenceMajorityVoting(_ones), SequenceMaximumSimilarity(_ones)):
        for rover in (ROVER(), CharROVER(), ISRIVote()):
            assert HybridSelect(rover, select, 1)(texts) == "the cat sat"
            assert HybridSelect(rover, select, 1)(TIMED) == "the cat sat"


class MyFrames(FrameROVER):
    pass


TIMED = [Hypothesis(tuple(Token(w, i, i + 1, conf=0.5) for i, w in enumerate(text.split()))) for text in ("the cat sat", "a dog ran", "one fish swam")]


READ_TIMES = [FrameROVER(), MyFrames(), HybridSelect(select=FrameROVER(), min_agreement=1), HybridSelect(TimeROVER()), HybridSelect(ROVER(cost=TimeCost()))]


@pytest.mark.parametrize("select", READ_TIMES)
def test_a_choice_that_reads_times_refuses_the_characters_of_a_word(select):
    for rover in (CharROVER(), ISRIVote(), MyCharROVER(), CharROVER(normalizer=lambda t: Token(t.value, t.start, t.end, t.conf))):
        with pytest.raises(ValueError, match=r"^source \d, token 0 \('.'\) is a character with only the times of its word$"):
            HybridSelect(rover, select, 1)(TIMED)
    for rover in (ROVER(), TwoLevelROVER()):
        assert HybridSelect(rover, select, 1)(TIMED) == "the cat sat"


def _rebuild(token):
    return Token(token.value.lower(), token.start, token.end, token.conf)


def _offset(token):
    return Token(token.value, token.start + 0.5, token.end + 0.5, token.conf)


def _round(token):
    return Token(token.value, round(token.start, 1), round(token.end, 1), token.conf)


@pytest.mark.parametrize("normalizer", [_rebuild, _offset, _round])
@pytest.mark.parametrize("choice", [
    lambda f: FrameROVER(normalizer=f),
    lambda f: HybridSelect(select=FrameROVER(normalizer=f), min_agreement=1),
    lambda f: HybridSelect(ROVER(normalizer=f), FrameROVER(), 1),
    lambda f: HybridSelect(ROVER(cost=TimeCost(), normalizer=f)),
], ids=["frame", "nested select", "nested rover", "time cost"])
def test_a_normalizer_of_the_choice_keeps_the_mark_of_a_character(choice, normalizer):
    sources = [Hypothesis(tuple(Token(t.value, t.start + 0.04, t.end + 0.04, t.conf) for t in h.tokens)) for h in TIMED]
    with pytest.raises(ValueError, match="is a character with only the times of its word$"):
        HybridSelect(CharROVER(), choice(normalizer), 1)(sources)


def test_a_join_of_the_choice_keeps_the_mark_of_a_character():
    words = [Hypothesis((Token("th", 0.0, 0.2),)), Hypothesis((Token("ht", 0.0, 0.2),))]
    joined = SplitMergeROVER(convention={"t h": "th", "h t": "ht"}, cost=TimeCost())
    with pytest.raises(ValueError, match=r"token 0 \('(th|ht)'\) is a character with only the times of its word$"):
        HybridSelect(CharROVER(), HybridSelect(joined), 1)(words)


@pytest.mark.parametrize("select", READ_TIMES)
def test_a_choice_that_reads_times_takes_characters_with_their_own_times(select):
    def characters(text, shift):
        return [Token(c, i + shift, i + shift + 0.9) for i, c in enumerate(text)]

    items = [characters("a b", 0), characters("a c", 0.05), characters("a b", 0.02)]
    for rover in (CharROVER(), ISRIVote()):
        assert HybridSelect(rover, select, 1)(items) == "a b"


@pytest.mark.parametrize("select", [ROVER(), CharROVER(), IntervalVote(), DOVER(), MBRSelect])
def test_a_choice_that_is_no_select_is_refused(select):
    with pytest.raises(TypeError, match="^select must be a Select, got "):
        HybridSelect(select=select)


def test_fit_drops_the_blanks_that_the_vote_drops():
    vote = WeightedCharVote().fit([["x", "ab "], ["x", "cd"], ["ef", "x"]], ["ab", "cd  ", "ef"])
    assert vote.ranking == (1, 0)  # two hits against one; with the blanks, none against one
    assert WeightedCharVote().fit([[" ab", "ab"]], ["ab"]).ranking == (1, 0)  # a blank at the start stays


def test_a_copy_and_a_pickle_vote_as_the_original():
    vote = WeightedCharVote().fit([["x", "a", "a"]], ["a"])
    for twin in (copy.copy(vote), pickle.loads(pickle.dumps(vote))):
        assert twin.combine(["p", "q", "r"]) == vote.combine(["p", "q", "r"])
