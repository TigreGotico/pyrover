"""The policies on the result of a confusion network combination. Every expected value is worked by hand in the comments."""
from __future__ import annotations

import random
from fractions import Fraction

import pytest

from pyrover import (
    Abstain, Arbitrate, Blend, ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination, Protect,
)
from pyrover.cn import Bin

BOTH = pytest.mark.parametrize("make", [ConfusionNetworkCombination, MaxPosteriorCombination])

# support, of a total weight of 2: the 2; hat 1.1, cat .9 (margin .1); sat 1.3, null .7 (margin .3)
A = [{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}]
B = [{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}]


def cn(bins, **kwargs):
    return ConfusionNetwork.of(bins, **kwargs)


def combine(policy, *sources, make=ConfusionNetworkCombination, **kwargs):
    return make(policies=[policy], **kwargs).combine([s if isinstance(s, ConfusionNetwork) else cn(s) for s in sources])


# ---- the contested slot

@pytest.mark.parametrize("policy, text", [
    (Abstain(), "the hat sat"),  # both systems support cat and hat, and the posteriors differ
    (Abstain(0.15), "the <?> sat"),
    (Abstain(0.35), "the <?> <?>"),
    (Abstain(min_agreement=0.6), "the <?> sat"),  # hat has .55 of the weight, sat .65
    (Abstain(0.15, outcome="null"), "the sat"),
])
def test_a_slot_is_contested_by_its_posterior_margin(policy, text):
    assert combine(policy, A, B).text == text


def test_the_support_of_a_word_is_its_weighted_posterior_sum():
    # cat 3 * .5 + .25 = 1.75, hat 3 * .5 + .75 = 2.25
    result = ConfusionNetworkCombination(weights=[3, 1]).combine([cn([{"cat": 0.5, "hat": 0.5}]), cn([{"cat": 0.25, "hat": 0.75}])])
    assert {c.key: (c.weight, c.vote_weight) for c in result.decisions[0].candidates} == {"cat": (4, 1.75), "hat": (4, 2.25)}


def test_the_largest_posterior_wins_and_the_sum_is_the_support():
    # a: .875 + 2 * .3125 = 1.5; b: .125 + 2 * .6875 = 1.5
    sources = [[{"a": 0.875, "b": 0.125}], [{"a": 0.3125, "b": 0.6875}], [{"a": 0.3125, "b": 0.6875}]]
    assert MaxPosteriorCombination()([cn(s) for s in sources]) == "a"
    assert combine(Abstain(), *sources, make=MaxPosteriorCombination).text == "<?>"


@BOTH
def test_abstain_masks_the_slots_that_the_exact_posteriors_leave_open(make):
    rng = random.Random(4)
    masked = 0
    for _ in range(300):
        sources, support = [], {}
        for _ in range(rng.randint(2, 4)):
            words = rng.sample(["a", "b", "c"], 2)
            weight, p = rng.choice([1, 2]), Fraction(rng.randint(1, 15), 16)
            sources.append(cn([{words[0]: float(p), words[1]: float(1 - p)}], weight=weight))
            for word, q in zip(words, (p, 1 - p)):
                support[word] = support.get(word, 0) + weight * q
        first, second = sorted(support.values(), reverse=True)[:2]
        contested = (first - second) / sum(s.weight for s in sources) <= Fraction(1, 8)
        assert (combine(Abstain(0.125), *sources, make=make).text == "<?>") == contested
        masked += contested
    assert 50 < masked < 250


# ---- the words of a source

@BOTH
def test_keep_anchor_takes_the_best_word_of_the_bin(make):
    result = combine(Abstain(0.15, outcome="keep_anchor", anchor=0), A, B, make=make)
    decision = result.decisions[1]
    assert (result.text, decision.key, decision.weight, decision.flags) == ("the cat sat", "cat", 0.0, {"kept_anchor"})
    assert decision.tokens[0].conf == 0.6  # the posterior in the bin of the anchor


def test_keep_anchor_with_null_as_the_best_entry_gives_no_word():
    result = combine(Abstain(0.35, outcome="keep_anchor", anchor="one"), cn(A, source="one"), B)
    assert (result.text, result.decisions[2].key, result.decisions[2].tokens) == ("the cat", None, ())


def test_keep_anchor_has_the_times_of_its_bin_or_borrows_them():
    timed, untimed = Bin({"a": 0.5, "b": 0.5}, 1.0, 2.0), Bin({"b": 0.75, "c": 0.25})  # b 1.25, a .5, c .25
    keep = Abstain(1.0, outcome="keep_anchor", anchor=0)
    own = combine(keep, [timed], [untimed]).decisions[0]
    assert (own.key, own.tokens[0].start, own.tokens[0].end, own.time_source, own.flags) == ("a", 1.0, 2.0, 0, {"kept_anchor"})
    borrowed = combine(keep, [untimed], [timed]).decisions[0]
    assert (borrowed.key, borrowed.tokens[0].start, borrowed.time_source) == ("b", 1.0, 1)
    assert borrowed.flags == {"kept_anchor", "time_borrowed"}


def test_a_kept_word_keeps_the_mark_of_times_that_are_not_its_own():
    keep = Abstain(1.0, outcome="keep_anchor", anchor=0)
    token = combine(keep, [Bin({"a": 0.5, "b": 0.5}, 1.0, 2.0, own_times=False)], [{"b": 1}]).tokens[0]
    assert (token.value, token.start, token.own_times) == ("a", 1.0, False)


SWITCHES = pytest.mark.parametrize("switch", [
    Protect({"negation": {"not"}}, "keep_anchor", anchor=0), Blend(lambda decision, network: {"not": 9.0, "now": 0.0}),
])


@BOTH
@SWITCHES
def test_a_switched_word_has_the_times_of_its_largest_weighted_posterior(make, switch):
    # not: 1 * .75, 2 * .5 = 1, 3 * .25 = .75, so the second bin, which has neither the top weight nor the top posterior
    result = combine(
        switch,
        cn([Bin({"not": 0.75, "now": 0.25}, 0.0, 1.0)], weight=1),
        cn([Bin({"not": 0.5, "now": 0.5}, 2.0, 3.0)], weight=2),
        cn([Bin({"not": 0.25, "now": 0.75}, 4.0, 5.0)], weight=3),
        make=make,
    )
    token, decision = result.tokens[0], result.decisions[0]
    assert (token.value, token.start, token.end, decision.time_source) == ("not", 2.0, 3.0, 1)


@BOTH
@SWITCHES
def test_a_switched_word_with_no_timed_supporter_borrows_no_times(make, switch):
    timed = cn([Bin({"now": 1}, 1.0, 2.0)], weight=1.5)
    result = combine(switch, cn([{"not": 1}], weight=2), timed, timed, make=make)
    token, decision = result.tokens[0], result.decisions[0]
    assert (token.value, token.start, token.end, decision.time_source) == ("not", None, None, None)
    assert "time_borrowed" not in decision.flags


def test_a_mask_spans_the_timed_bins_of_the_slot():
    result = combine(Abstain(), [Bin({None: 0.5, "a": 0.5}, 1.0, 2.0)], [Bin({None: 0.5, "a": 0.5}, 1.5, 3.0)])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("<?>", 1.0, 3.0)]


# ---- Protect

# weights 1.25 and 1: now .5 + .875 = 1.375, not .75 + .125 = .875
HEAVY, LIGHT = cn([{"not": 0.6, "now": 0.4}], weight=1.25), cn([{"now": 0.875, "not": 0.125}])


@BOTH
@pytest.mark.parametrize("action, text, flags", [
    ("flag", "now", {"critical_disagreement", "critical_override"}),
    ("keep_anchor", "not", {"critical_disagreement", "kept_anchor"}),
    ("abstain", "<?>", {"critical_disagreement", "critical_override", "abstained"}),
])
def test_protect_reads_the_words(make, action, text, flags):
    result = combine(Protect({"negation": {"not"}}, action), HEAVY, LIGHT, make=make)
    assert (result.text, result.decisions[0].flags, result.lost_words) == (text, flags, ())


def test_a_kept_protected_word_has_the_score_of_the_candidate():
    token = combine(Protect({"negation": {"not"}}, "keep_anchor"), HEAVY, LIGHT).tokens[0]
    assert token.conf == pytest.approx(0.875 / 2.25)


def test_a_predicate_gets_words():
    seen = []
    combine(Protect({"digit": lambda word: seen.append(word) or word.isdigit()}), A, B)
    assert {*seen} == {"the", "cat", "hat", "sat"}


def test_a_protected_word_with_a_small_posterior_is_in_dispute():
    result = combine(Protect({"negation": {"not"}}), [{"go": 1}], [{"go": 0.9, "not": 0.1}])
    assert (result.text, result.decisions[0].flags) == ("go", {"critical_disagreement"})


def test_protect_finds_a_word_that_an_earlier_policy_removed():
    def drop(result):
        result.decisions[0].tokens = ()

    result = ConfusionNetworkCombination(policies=[drop, Protect({"negation": {"not"}})]).combine(["not", "not"])
    assert (result.text, result.lost_words) == ("", ((0, "not"), (1, "not")))


# ---- Blend

def test_blend_switches_to_a_word():
    seen = []

    def scorer(decision, network):
        seen.append([c.key for c in decision.candidates])
        return {"cat": 9.0, "hat": 0.0}

    result = combine(Blend(scorer), A, B)
    token = result.tokens[1]
    assert (result.text, token.conf, result.decisions[1].flags) == ("the cat sat", pytest.approx(0.45), {"scorer_override"})
    assert seen == [["hat", "cat"], ["sat", None]]


def test_blend_breaks_a_tie_of_the_posterior_sums():
    # a and b have 1 each; without the tie, a score of 1 is below the threshold
    tied = combine(Blend(lambda d, n: {"b": 1.0, "a": 0.0}), [{"a": 0.75, "b": 0.25}], [{"b": 0.75, "a": 0.25}])
    assert (tied.text, tied.decisions[0].flags) == ("b", {"tie", "scorer_tiebreak"})
    assert combine(Blend(lambda d, n: {"cat": 1.0, "hat": 0.0}), A, B).text == "the hat sat"


def test_blend_protects_a_word_and_not_the_other_words_of_its_bin():
    # a 1.5, b 1, not .5: the best word of the second source is `not`, and it also supports b
    sources = [{"a": 1}], [{"not": 0.5, "b": 0.375, "a": 0.125}], [{"b": 0.625, "a": 0.375}]
    protect = {"negation": {"not"}}
    free = combine(Blend(lambda d, n: {"b": 9.0, "a": 0.0}, protect=protect), *sources)
    assert (free.text, free.decisions[0].flags) == ("b", {"scorer_override"})
    blocked = combine(Blend(lambda d, n: {"not": 9.0, "a": 0.0}, protect=protect), *sources)
    assert (blocked.text, blocked.decisions[0].flags) == ("a", {"scorer_blocked"})


# ---- Arbitrate

@BOTH
def test_a_form_holds_the_best_word_of_each_bin(make):
    spans = []

    def judge(span):
        spans.append((span.left, [(f.values, f.sources, f.weight) for f in span.forms], span.right))
        return ("cat",)

    result = combine(Arbitrate(judge, 0.35), A, B, make=make)
    assert spans == [(("the",), [(("cat",), (0,), 1.0), (("hat", "sat"), (1,), 1.0)], ())]
    assert result.text == "the cat"
    assert [d.flags for d in result.decisions] == [set(), {"arbitrated"}, {"arbitrated"}]
    assert result.tokens[1].conf == 0.6


def test_a_free_form_of_the_judge():
    result = combine(Arbitrate(lambda span: ("bat", "sits"), 0.35, free_form=True), A, B)
    assert (result.text, [d.key for d in result.decisions]) == ("the bat sits", ["the", "bat", "sits"])


# ---- other ways to a policy

def test_a_policy_on_a_chunk_reads_words():
    chunk = ConfusionNetworkCombination().combine([cn(A), cn(B)]).chunks(10)[0]
    Abstain(0.15, outcome="keep_anchor", anchor=0)(chunk)
    assert chunk.text == "the cat sat"


def test_policies_run_in_order_and_a_final_decision_stays():
    keep = Protect({"animal": {"cat"}}, "keep_anchor", anchor=0)
    assert ConfusionNetworkCombination(policies=[keep, Abstain(0.35)])([cn(A), cn(B)]) == "the cat <?>"
