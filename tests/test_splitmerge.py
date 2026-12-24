from __future__ import annotations

import json
import random
from enum import Enum
from pathlib import Path

import pytest

from helpers import check_invariant, slow
from pyrover import ROVER, Abstain, CrowdKitROVER, Hypothesis, MinRiskROVER, ProgressiveAligner, SplitMergeROVER, Token
from pyrover.network import Slot, Span
from pyrover.splitmerge import JoinSplits, SplitMergeCost, distance
from pyrover.tokens import JoinedToken

GOLDEN = [
    json.loads(line)
    for line in (Path(__file__).parent / "data" / "golden_split_merge.jsonl").read_text().splitlines()
]
IDS = [row["id"] for row in GOLDEN]


def rover(row, weights, **kwargs):
    return SplitMergeROVER(
        weights=weights, null_penalty=row["params"]["null_penalty"], mbr=row["params"]["mbr"], **kwargs
    )


def weights(row):
    return [m["weight"] for m in row["members"]]


def test_golden_file_size():
    assert len(GOLDEN) == 52


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_without_policy(row):
    texts = [m["text"] for m in row["members"]]
    assert rover(row, weights(row))(texts) == row["output_without_policy"]


@pytest.mark.parametrize("row", GOLDEN, ids=IDS)
def test_after_policy(row):
    assert rover(row, weights(row))(row["members_after_policy"]) == row["output"]


@pytest.mark.parametrize("row", [slow(r) if r["id"] == "long-400" else r for r in GOLDEN], ids=IDS)
def test_align21(row):
    r = rover(row, weights(row), align21=True, max21=0.25)
    assert r(row["members_after_policy"]) == row["output_align21"]


@pytest.mark.parametrize("row", [r for r in GOLDEN if r["order_sensitive"]], ids=lambda r: r["id"])
def test_order_outputs(row):
    pairs = list(zip(row["members_after_policy"], weights(row)))
    n = len(pairs)
    perms = [pairs[k:] + pairs[:k] for k in range(1, n)] + [pairs[::-1]]
    assert len(perms) == len(row["order_outputs"])
    for perm, expected in zip(perms, row["order_outputs"]):
        assert rover(row, [w for _, w in perm])([t for t, _ in perm]) == expected


def hy(*texts, weights=None):
    weights = weights or [1.0] * len(texts)
    return [Hypothesis.of(t, weight=w) for t, w in zip(texts, weights)]


def spell(hyps):
    return JoinSplits.spellings(JoinSplits().join(hyps))


def values(hyp):
    return [t.value for t in hyp.tokens]


def test_join_three_tokens():
    joined = JoinSplits().join(hy("x a b c", "x abc"))
    assert values(joined[0]) == ["x", "abc"]
    assert values(Hypothesis(joined[0].tokens[1].parts)) == ["a", "b", "c"]
    assert [t.value for t in joined[0].tokens[1].parts] == ["a", "b", "c"]
    assert values(joined[1]) == ["x", "abc"]
    # forms "a b c" and "abc" each weigh 1; the longer form wins
    assert JoinSplits.spellings(joined) == {"abc": "a b c"}


def test_join_tries_three_before_two():
    joined = JoinSplits().join(hy("a b c", "abc", "ab c"))
    assert values(joined[0]) == ["abc"]
    assert values(joined[2]) == ["abc"]


def test_own_vocabulary_is_not_a_join_target():
    # V_0 = {ab, a, b} holds "ab", so "a b" in hypothesis 0 stays split.
    # O_1 = {ab} (a and b are in V_1), so "a b" in hypothesis 1 joins.
    joined = JoinSplits().join(hy("ab a b", "a b"))
    assert values(joined[0]) == ["ab", "a", "b"]
    assert values(joined[1]) == ["ab"]


def test_vocabulary_of_the_same_hypothesis_blocks_the_join():
    joined = JoinSplits().join(hy("ab a b", "ab"))
    assert values(joined[0]) == ["ab", "a", "b"]
    assert JoinSplits.spellings(joined) == {}


def test_joined_token_keeps_times_and_mean_conf():
    h = Hypothesis((Token("a", 0.0, 1.0, 0.5), Token("b", 1.0, 3.0, 0.9)))
    t = JoinSplits().join([h, Hypothesis.of("ab")])[0].tokens[0]
    assert (t.value, t.start, t.end, t.conf) == ("ab", 0.0, 3.0, pytest.approx(0.7))
    h = Hypothesis((Token("a", 0.0, 1.0), Token("b", 1.0, 3.0)))
    t = JoinSplits().join([h, Hypothesis.of("ab")])[0].tokens[0]
    assert (t.start, t.end, t.conf) == (0.0, 3.0, None)
    h = Hypothesis((Token("a"), Token("b", 1.0, 3.0)))
    t = JoinSplits().join([h, Hypothesis.of("ab")])[0].tokens[0]
    assert (t.start, t.end) == (None, None)


def test_spelling_tie_longer_form_wins():
    spellings = spell(hy("a b", "ab"))
    assert spellings == {"ab": "a b"}


def test_spelling_tie_later_code_point_wins():
    # "a bc" and "ab c" weigh 1 each and have length 4; "abc" weighs 1 with length 3.
    spellings = spell(hy("a bc", "ab c", "abc"))
    assert spellings == {"abc": "ab c"}


def test_spelling_weight_beats_length():
    # "ab" weighs 2 (two occurrences), "a b" weighs 1
    spellings = spell(hy("a b", "ab", "ab"))
    assert spellings == {"ab": "ab"}


def test_merged_spelling_leaves_one_token():
    res = SplitMergeROVER().combine(["a b", "ab", "ab"])
    assert res.text == "ab"
    assert "split_merge" not in res.decisions[0].flags


def test_split_spelling_gives_the_two_tokens_of_its_source():
    h = [
        Hypothesis((Token("a", 0.0, 1.0), Token("b", 1.0, 3.0)), weight=3.0),
        Hypothesis((Token("ab"),), weight=1.0),
    ]
    res = SplitMergeROVER().combine(h)
    d = res.decisions[0]
    assert res.text == "a b"
    assert [(t.value, t.start, t.end) for t in d.tokens] == [("a", 0.0, 1.0), ("b", 1.0, 3.0)]
    assert "split_merge" in d.flags


def test_distance():
    assert distance("a b", "ab") == 0.0
    assert distance("abc", "abd") == pytest.approx(1 / 3)
    assert distance("ab", "abcd") == 0.5
    assert distance("", "") == 0.0
    assert distance("", "abc") == 1.0


def aligned(texts, max21=0.25):
    return ProgressiveAligner(cost=SplitMergeCost(max21), boundary="unit").build(hy(*texts))


def test_two_to_one_move_is_taken():
    # Slot [xyz]; tokens xy, z. D[1][1] = 1/3 (pair xy~xyz); D[2][1]: pair z~xyz 1 + D[1][0] 1 = 1.67,
    # insert D[1][1] + 1 = 1.33, merge "xy z" = xyz at c = 0: D[0][0] + 0 + 0.5 = 0.5.
    net = aligned(["xyz", "xy z"])
    assert net.pretty() == "xyz\nxy+z"
    assert net.slots[0].weights == {"xyz": 1.0, Span(("xy", "z")): 1.0}


def test_two_to_one_move_is_refused_above_max21():
    # Slot [abxx]; tokens ab, cd. "ab cd" against abxx: c = 2/4 = 0.5 > 0.25, no merge.
    # pair ab 0.5 then insert cd 1 = 1.5; pair cd 1 + D[1][0] 1 = 2.
    assert aligned(["abxx", "ab cd"]).pretty() == "abxx *\nab   cd"
    # with max21 = 0.5 the merge costs 0.5 + 0.5 = 1.0
    assert aligned(["abxx", "ab cd"], max21=0.5).pretty() == "abxx\nab+cd"


def test_single_token_cost():
    net = aligned(["abcd", "x"])
    slot = net.slots[0]
    cost = SplitMergeCost()
    assert cost.match((Token("abcd"),), slot, net) == 0.0
    assert cost.match((Token("abce"),), slot, net) == 0.25
    assert cost.match((Token("y"),), slot, net) == 1.0
    assert cost.delete(slot, net) == 1.0
    assert cost.insert(Token("a"), net) == 1.0
    assert cost.split(Token("a"), (slot, slot), net) is None


def test_slot_with_only_the_null_candidate_costs_one():
    net = aligned(["a", "b"])
    slot = Slot({0: ()}, {None: 1.0})
    assert SplitMergeCost().match((Token("a"),), slot, net) == 1.0
    assert SplitMergeCost().delete(slot, net) == 0.0


def test_merge_matches_a_split_candidate_form():
    net = aligned(["xy", "x y"])
    slot = net.slots[0]
    assert slot.weights == {"xy": 1.0, Span(("x", "y")): 1.0}
    assert SplitMergeCost().match((Token("x"), Token("y")), slot, net) == 0.5


@pytest.mark.parametrize("texts", [["go on", "goon"], ["a b c", "abc", "a b c"], ["to day", "today", "to day"]])
def test_other_classes_keep_the_tokens(texts):
    for cls in (ROVER, CrowdKitROVER, MinRiskROVER):
        net = cls().align(texts)
        assert [values(s) for s in net.sources] == [t.split() for t in texts]
    joined = SplitMergeROVER().align(texts)
    assert any(len(values(s)) == 1 for s in joined.sources)


def test_other_classes_output_unchanged():
    # "goon" against go, on: pair with go (cost 1), then the null; slots [go *] [on goon].
    # Both slots tie; the longer word wins in slot 2, and "go" wins in slot 1 against the null.
    assert CrowdKitROVER()(["go on", "goon"]) == "go goon"
    assert SplitMergeROVER()(["go on", "goon"]) == "go on"


def test_network_invariant_with_align21():
    rng = random.Random(7)
    r = SplitMergeROVER(align21=True, max21=0.5)
    for _ in range(300):
        texts = [
            " ".join(
                "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))
                for _ in range(rng.randint(0, 6))
            )
            for _ in range(rng.randint(2, 5))
        ]
        check_invariant(r.align(texts))


def test_policy_sees_the_split_spelling_and_flag():
    seen = []

    def record(result):
        seen.extend(([t.value for t in d.tokens], set(d.flags)) for d in result.decisions)

    r = SplitMergeROVER(weights=[3, 1], policies=[record])
    assert r(["porta bagagli", "portabagagli"]) == "porta bagagli"
    assert seen == [(["porta", "bagagli"], {"split_merge", "joined"})]


def test_one_instance_is_not_stateful_between_calls():
    r = SplitMergeROVER()
    a, b = ["go on", "goon", "go on"], ["goon", "go on", "goon"]
    net_a, net_b = r.align(a), r.align(b)
    assert r.vote(net_a).text == "go on"
    assert r.vote(net_b).text == "goon"


def test_untimed_split_spelling_is_interpolated_as_one_decision():
    # The joined "portabagagli" wins and is spelled "porta bagagli" (weight 2 against 1).
    # The decision has no times, so it takes the gap 1.0 to 2.0, then each word half of it.
    a, c = Token("a", 0.0, 1.0), Token("c", 2.0, 3.0)
    split = [a, Token("porta"), Token("bagagli"), c]
    r = SplitMergeROVER().combine([split, split, [a, Token("portabagagli"), c]])
    assert [(t.value, t.start, t.end) for t in r.tokens] == [
        ("a", 0.0, 1.0), ("porta", 1.0, 1.5), ("bagagli", 1.5, 2.0), ("c", 2.0, 3.0)]
    assert {"split_merge", "time_interpolated"} <= r.decisions[1].flags


def test_split_spelling_keeps_the_measured_times_of_its_parts():
    # The best supporter wrote "porta bagagli" with times: the output keeps them, not equal halves.
    timed = [Token("il", 0.0, 0.3), Token("porta", 0.35, 0.6), Token("bagagli", 0.6, 1.1)]
    r = SplitMergeROVER().combine([timed, "il portabagagli", "il porta bagagli"])
    assert [(t.value, t.start, t.end) for t in r.tokens] == [
        ("il", 0.0, 0.3), ("porta", 0.35, 0.6), ("bagagli", 0.6, 1.1)]
    assert "split_merge" in r.decisions[1].flags


def test_split_spelling_of_a_merged_token_divides_its_span():
    # Only the merged form has times: the split spelling divides its span in equal parts.
    r = SplitMergeROVER().combine([[Token("il", 0.0, 0.3), Token("portabagagli", 0.4, 1.0)],
                                   "il porta bagagli", "il porta bagagli"])
    assert [(t.value, t.start, t.end) for t in r.tokens] == [
        ("il", 0.0, 0.3), ("porta", 0.4, 0.7), ("bagagli", 0.7, 1.0)]


def _no_joined(result):
    assert not any(isinstance(t, JoinedToken) for t in result.tokens)


def test_borrowed_times_reach_the_split_parts():
    s0 = Hypothesis((Token("x", 0, 1), Token("a"), Token("b"), Token("y", 5, 6)), weight=3)
    s1 = Hypothesis((Token("x", 0, 1), Token("q", 1, 4), Token("y", 5, 6)), weight=1)
    s2 = Hypothesis((Token("ab"),))
    res = SplitMergeROVER().combine([s0, s1, s2])
    d = res.decisions[1]
    assert [(t.value, t.start, t.end) for t in d.tokens] == [("a", 1.0, 2.5), ("b", 2.5, 4.0)]
    assert d.flags == {"split_merge", "joined", "time_borrowed"}


def test_two_stage_combine_ignores_the_marker():
    res1 = SplitMergeROVER().combine(["go on", "goon", "goon"], weights=[2, 1, 1.5])
    _no_joined(res1)
    two = SplitMergeROVER().combine([Hypothesis(tuple(res1.tokens)), "go on", "go on"], weights=[1, 0.4, 0.4])
    ref = SplitMergeROVER().combine(["goon", "go on", "go on"], weights=[1, 0.4, 0.4])
    assert two.text == ref.text


def test_user_meta_joined_is_an_ordinary_token():
    h = [Hypothesis((Token("ab", meta={"joined": "x y"}),)), Hypothesis.of("ab")]
    assert JoinSplits.spellings(JoinSplits().join(h)) == {}
    assert SplitMergeROVER()(h) == "ab"


def test_no_joined_token_in_any_result():
    rng = random.Random(11)
    for align21 in (False, True):
        r = SplitMergeROVER(align21=align21, max21=0.5)
        for _ in range(150):
            texts = [
                " ".join(
                    "".join(rng.choice("ab") for _ in range(rng.randint(1, 2)))
                    for _ in range(rng.randint(0, 5))
                )
                for _ in range(rng.randint(2, 4))
            ]
            _no_joined(r.combine(texts))


def test_a_span_winner_is_not_respelled():
    res = SplitMergeROVER(weights=[1, 3, 1], align21=True).combine(["abcd", "a b c", "ab"])
    assert res.text == "ab c"


def test_the_network_holds_the_joined_token_with_the_tokens_of_its_source():
    sources = [Hypothesis((Token("ice", 0, 1), Token("cream", 1, 3))), Hypothesis.of("icecream"), Hypothesis.of("gelato")]
    result = SplitMergeROVER(convention={"gelato": "icecream"}).combine(sources)
    joined, whole, tabled = (h.tokens[0] for h in result.network.sources)
    assert joined == JoinedToken("icecream", 0, 3, parts=sources[0].tokens)
    assert (whole.parts, whole.tabled) == ((), False)
    assert (tabled.value, tabled.parts, tabled.tabled) == ("icecream", (Token("gelato"),), True)


class Word(str, Enum):
    """`str()` of a member is its name, "Word.ICE", not its value."""

    ICE = "ice"
    CREAM = "cream"
    BOTH = "ice cream"


def test_parts_whose_text_is_not_the_spelling_do_not_replace_it():
    split = Hypothesis((Token(Word.ICE, 0, 1), Token(Word.CREAM, 1, 4)), weight=2)
    result = SplitMergeROVER().combine([Hypothesis.of("icecream"), split, split])
    assert result.text == "ice cream"
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("ice", 0, 2.0), ("cream", 2.0, 4)]


def test_an_anchor_word_of_the_table_is_written_as_the_text_of_the_canonical_form():
    rover = SplitMergeROVER(convention={"gelato": Word.BOTH}, policies=[Abstain(1.0, outcome="keep_anchor")])
    assert rover.combine(["gelato", "x"]).text == "Word.BOTH"


def test_a_run_that_spells_the_canonical_form_is_written_as_the_source_wrote_it():
    rover = SplitMergeROVER(convention={"gelato": Word.BOTH}, policies=[Abstain(1.0, outcome="keep_anchor")])
    assert rover.combine(["ice cream", "x"]).text == "ice cream"


# --- a key: the vote groups the forms, the output holds the words of the sources or of the table ---


def lower(values):
    return " ".join(values).lower() or None


def lower_tuple(values):
    return tuple(v.lower() for v in values) or None


def squash(values):
    return "".join(values).lower() or None


@pytest.mark.parametrize("key", [lower, lower_tuple])
@pytest.mark.parametrize("table, texts, text", [
    ({"nyc": "New York"}, ["in nyc", "in nyc"], "in New York"),
    # the key puts "Color" (weight 1) and "color" (weight 2) in one candidate; the table wins whatever the weights
    ({"colour": "Color"}, ["a colour", "a color", "a color"], "a Color"),
    ({"nyc": "New York"}, ["in nyc", "in NYC", "in NYC"], "in NYC"),  # no source of the winner wrote a word of the table
    # "Ice Cream" weighs 2 and "IceCream" weighs 1
    (None, ["Ice Cream", "Ice Cream", "IceCream"], "Ice Cream"),
])
def test_with_a_key_the_output_holds_written_words(key, table, texts, text):
    assert SplitMergeROVER(convention=table, key=key)(texts) == text


def test_the_spelling_vote_counts_the_exact_value_and_not_the_key():
    # The form "IceCream" has weight 2 + 1 and wins over "icecream" with 2.5. For its spelling, "Ice Cream" has 2 and
    # "IceCream" has 1. By key, the 2.5 of "icecream" would win.
    rover = SplitMergeROVER(weights=[2, 1, 2.5], key=lower)
    result = rover.combine(["Ice Cream", "IceCream", "icecream"])
    assert result.text == "Ice Cream"
    assert [d.key for d in result.decisions] == ["icecream"]
    assert result.decisions[0].flags == {"joined", "split_merge"}


def test_the_canonical_form_keeps_the_times_of_the_words_in_front():
    # "porta bagagli" of the two heavier sources is the form in front, in one cell of two tokens
    table = {"valigia": "PortaBagagli"}
    two = Hypothesis((Token("porta", 1, 2), Token("bagagli", 2, 4)))
    result = SplitMergeROVER(convention=table, align21=True, key=squash).combine([Hypothesis((Token("valigia", 0, 9),)), two, two])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("PortaBagagli", 1, 4)]
    assert result.decisions[0].flags == {"joined", "convention"}


@pytest.mark.parametrize("key, slots", [(None, 3), (lower, 2), (squash, 2)])
def test_the_two_to_one_move_compares_the_keys(key, slots):
    # "PORTABAGAGLI" and "portabagagli" differ in all 12 characters, and their keys in none
    network = SplitMergeROVER(align21=True, key=key).align(["il portabagagli", "il PORTA BAGAGLI"])
    assert len(network.slots) == slots


def test_a_word_with_no_key_is_no_word_for_the_table():
    rover = SplitMergeROVER(convention={"um": "uh"}, key=lambda values: " ".join(v for v in values if v != "uh") or None)
    assert rover(["a um", "a um"]) == "a"
