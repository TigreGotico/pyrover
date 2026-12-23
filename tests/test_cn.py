from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import (
    ROVER, Abstain, ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination, Hypothesis,
    ProgressiveAligner, Token, WeightedROVER,
)
from pyrover.cn import Bin, BinCost, PosteriorVoter
from pyrover.network import Network

ROOT = Path(__file__).resolve().parent.parent

# the hand case: two systems, a null-best bin in A
A = [{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}]
B = [{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}]


def cn(bins, **kwargs):
    return ConfusionNetwork.of(bins, **kwargs)


# ---- Bin and ConfusionNetwork

def test_bin_sorts_by_posterior_then_repr_with_null_last():
    b = Bin({None: 0.25, "b": 0.25, "a": 0.25, "c": 0.25})
    assert b.entries == (("a", 0.25), ("b", 0.25), ("c", 0.25), (None, 0.25))
    assert Bin({"x": 0.2, "y": 0.8}).entries == (("y", 0.8), ("x", 0.2))


def test_bins_built_in_different_orders_are_equal_and_hash_alike():
    one = Bin({"cat": 0.6, "hat": 0.3, None: 0.1}, 1.0, 2.0)
    two = Bin([(None, 0.1), ("hat", 0.3), ("cat", 0.6)], 1.0, 2.0)
    assert one == two and hash(one) == hash(two) and len({one, two}) == 1
    assert one != Bin({"cat": 0.6, "hat": 0.3, None: 0.1}, 1.0, 2.5)
    assert one != Bin({"cat": 0.6, "hat": 0.4})


def test_bin_posterior():
    b = Bin({"a": 0.75, None: 0.25})
    assert (b.posterior("a"), b.posterior(None), b.posterior("z")) == (0.75, 0.25, 0.0)


@pytest.mark.parametrize(
    "posteriors",
    [
        {"a": 0.5, "b": 0.4},  # sums to 0.9
        {"a": 0.5, "b": 0.6},  # sums to 1.1
        {"a": 1.5, "b": -0.5},  # negative
        {"a": True},  # a bool is not a number
        {"a": float("nan"), "b": 1.0},
        {"a": float("inf")},
        {},
        [("a", 0.5), ("a", 0.5)],  # a value twice
    ],
)
def test_bin_refuses_bad_posteriors(posteriors):
    with pytest.raises(ValueError):
        Bin(posteriors)


def test_bin_accepts_a_sum_within_the_tolerance():
    Bin({"a": 0.5, "b": 0.5 + 5e-7})
    with pytest.raises(ValueError):
        Bin({"a": 0.5, "b": 0.5 + 2e-6})


def test_bin_normalize():
    b = Bin({"a": 3, "b": 1}, normalize=True)  # 3/4 and 1/4
    assert b.entries == (("a", 0.75), ("b", 0.25))
    with pytest.raises(ValueError):
        Bin({"a": 0, "b": 0}, normalize=True)
    with pytest.raises(ValueError):
        Bin({"a": 1, "b": -1}, normalize=True)


def test_bin_times_must_be_numbers():
    with pytest.raises(ValueError):
        Bin({"a": 1.0}, start="x")
    with pytest.raises(ValueError):
        Bin({"a": 1.0}, end=float("nan"))


def test_confusion_network_of_takes_mappings_pairs_and_bins():
    net = cn([{"a": 1}, [("b", 0.5), ("c", 0.5)], Bin({None: 1.0})], source="x", weight=2.0)
    assert [b.entries for b in net.bins] == [(("a", 1.0),), (("b", 0.5), ("c", 0.5)), ((None, 1.0),)]
    assert (net.source, net.weight) == ("x", 2.0)
    assert cn([{"a": 2, "b": 2}], normalize=True).bins[0].entries == (("a", 0.5), ("b", 0.5))
    with pytest.raises(ValueError):
        cn([{"a": 1}], weight=0)


def test_from_hypothesis_gives_one_bin_per_token_with_the_times():
    h = Hypothesis.of([Token("a", 0.0, 0.5), Token("b"), Token("c", 1.0, 2.0)], source="s", weight=3.0)
    net = ConfusionNetwork.from_hypothesis(h)
    assert net.bins == (Bin({"a": 1.0}, 0.0, 0.5), Bin({"b": 1.0}), Bin({"c": 1.0}, 1.0, 2.0))
    assert (net.source, net.weight) == ("s", 3.0)
    back = net.to_hypothesis()
    assert [(t.value, t.start, t.end) for t in back.tokens] == [(b, b.start, b.end) for b in net.bins]


# ---- BinCost

def build(sources, cost=None):
    return ProgressiveAligner(cost=cost or BinCost()).build([s.to_hypothesis() for s in sources])


def test_bincost_pair_insert_and_delete_with_a_null_heavy_slot():
    net = Network([cn([{"a": 0.5, None: 0.5}]).to_hypothesis()])
    net.seed(0)
    slot = net.slots[0]  # q = {a: .5, None: .5}
    cost = BinCost()
    tok = lambda posteriors: Token(Bin(posteriors))
    # {a: 1}: min(1, .5) = .5 -> 1 - .5
    assert cost.pair_row(tok({"a": 1.0}), [slot], net) == [0.5]
    # {None: .8, b: .2}: min(.8, .5) + 0 = .5 -> 1 - .5
    assert cost.pair_row(tok({None: 0.8, "b": 0.2}), [slot], net) == [0.5]
    # {b: 1}: no common word -> 1
    assert cost.pair_row(tok({"b": 1.0}), [slot], net) == [1.0]
    # equal to q: overlap 1 -> 0
    assert cost.pair_row(tok({"a": 0.5, None: 0.5}), [slot], net) == [0.0]
    assert cost.match((tok({"a": 1.0}),), slot, net) == 0.5
    # insert: 1 - p(None)
    assert cost.insert(tok({None: 0.8, "b": 0.2}), net) == pytest.approx(0.2)
    assert cost.insert(tok({"b": 1.0}), net) == 1.0
    assert cost.insert(tok({None: 1.0}), net) == 0.0
    # delete: 1 - q(None) = .5
    assert cost.delete(slot, net) == 0.5


def test_bincost_slot_with_an_empty_cell_and_source_weights():
    first = cn([{"a": 1}, {"b": 1}], weight=3.0)
    second = cn([{"a": 1}], weight=1.0)
    net = build([first, second])
    assert net.pretty().count("*") == 1  # the second source has an empty cell in slot 1
    slot = net.slots[1]
    assert slot.cells[1] == ()
    cost = BinCost()
    tok = Token(Bin({"b": 0.5, None: 0.5}))
    # q = (3 * {b: 1} + 1 * {None: 1}) / 4 = {b: .75, None: .25}; overlap .5 + .25 = .75
    assert cost.pair_row(tok, [slot], net) == [0.25]
    # delete: 1 - q(None) = 1 - .25
    assert cost.delete(slot, net) == 0.75


def test_bincost_memo_does_not_change_the_network():
    rng = random.Random(3)
    words = "abc"

    class Plain(BinCost):
        def _mean(self, slot, net):
            self._memo = None
            return super()._mean(slot, net)

    for _ in range(100):
        sources = [random_cn(rng, words) for _ in range(rng.randint(2, 5))]
        assert build(sources).pretty() == build(sources, Plain()).pretty()


def random_cn(rng, words):
    bins = []
    for _ in range(rng.randint(0, 6)):
        chosen = rng.sample([*words, None], rng.randint(1, 3))
        bins.append(Bin({w: 1 for w in chosen}, normalize=True))
    return ConfusionNetwork(tuple(bins), weight=rng.choice([1.0, 2.0, 3.0]))


# ---- the hand case

def combine(a=A, b=B, **kwargs):
    return ConfusionNetworkCombination(**kwargs).combine([cn(a), cn(b)])


def scores(result):
    return [[(c.key, c.score) for c in d.candidates] for d in result.decisions]


def test_hand_case_weights_1_1():
    result = combine()
    assert result.text == "the hat sat"
    got = scores(result)
    # slot 1: the = (1 + 1) / 2
    assert got[0] == [("the", pytest.approx(1.0))]
    # slot 2: hat = (.4 + .7) / 2 = .55 beats cat = (.6 + .3) / 2 = .45
    assert got[1] == [("hat", pytest.approx(0.55)), ("cat", pytest.approx(0.45))]
    # slot 3: sat = (.4 + .9) / 2 = .65 beats null = (.6 + .1) / 2 = .35
    assert got[2] == [("sat", pytest.approx(0.65)), (None, pytest.approx(0.35))]
    assert [t.conf for t in result.tokens] == [pytest.approx(1.0), pytest.approx(0.55), pytest.approx(0.65)]


def test_hand_case_candidate_order_is_first_occurrence_in_merge_order_then_bin_order():
    result = combine()
    # the candidates are ranked; the unranked order shows through the tie chain, so read it from the voter input
    net = result.network
    cands = ConfusionNetworkCombination()._candidates(net.slots[1], net)
    assert [(c.key, c.sources, c.weight) for c in cands] == [("cat", (0, 1), 2.0), ("hat", (0, 1), 2.0)]
    cands = ConfusionNetworkCombination()._candidates(net.slots[2], net)
    assert [c.key for c in cands] == [None, "sat"]  # A's bin lists the null word first
    assert [c.sources for c in cands] == [(0, 1), (0, 1)]


def test_hand_case_weights_3_1():
    result = combine(weights=[3, 1])
    assert result.text == "the cat sat"
    got = scores(result)
    # slot 2: cat = (3 * .6 + .3) / 4 = .525, hat = (3 * .4 + .7) / 4 = .475
    assert got[1] == [("cat", pytest.approx(0.525)), ("hat", pytest.approx(0.475))]
    # slot 3: sat = (3 * .4 + .9) / 4 = .525, null = (3 * .6 + .1) / 4 = .475
    assert got[2] == [("sat", pytest.approx(0.525)), (None, pytest.approx(0.475))]


def test_weights_given_to_combine_win_over_the_constructor():
    engine = ConfusionNetworkCombination(weights=[1, 1])
    assert engine.combine([cn(A), cn(B)], weights=[3, 1]).text == "the cat sat"
    assert engine.combine([cn(A), cn(B)]).text == "the hat sat"
    with pytest.raises(ValueError):
        engine.combine([cn(A), cn(B)], weights=[1, 2, 3])


def test_the_null_best_bin_of_a_carries_evidence():
    # without A's third bin, B's bin is alone: sat = .9 / 2 = .45 < null = (1 + .1) / 2 = .55
    assert combine(a=A[:2]).text == "the hat"
    assert combine().text == "the hat sat"
    # a source whose best entry is null is still aligned: its bin takes the slot of B's bin
    assert combine().network.pretty().count("*") == 0


def test_text_and_hypotheses_are_sources():
    engine = ConfusionNetworkCombination()
    assert engine(["the cat sat", "the cat sat", "the hat sat"]) == "the cat sat"
    result = engine.combine([Hypothesis.of("a b"), cn([{"a": 1}, {"b": 0.5, "c": 0.5}]), "a c"])
    assert result.text == "a b"
    # b = (1 + .5 + 0) / 3, c = (0 + .5 + 1) / 3: b and c tie; the earlier source wins
    assert [d.score for d in result.decisions][1] == pytest.approx(0.5)


# ---- output times, null winner, max rule

def test_output_times_come_from_the_supporter_with_the_largest_weighted_posterior():
    one = cn([Bin({"a": 0.6, "b": 0.4}, 1.0, 2.0)])
    two = cn([Bin({"a": 0.9, "b": 0.1}, 3.0, 4.0)])
    token = ConfusionNetworkCombination().combine([one, two]).tokens[0]
    assert (token.value, token.start, token.end) == ("a", 3.0, 4.0)  # .9 > .6
    token = ConfusionNetworkCombination(weights=[3, 1]).combine([one, two]).tokens[0]
    assert (token.start, token.end) == (1.0, 2.0)  # 3 * .6 = 1.8 > .9
    # a tie goes to the earlier source
    token = ConfusionNetworkCombination().combine([cn([Bin({"a": 1.0}, 5.0, 6.0)]), cn([Bin({"a": 1.0}, 7.0, 8.0)])]).tokens[0]
    assert (token.start, token.end) == (5.0, 6.0)


def test_output_times_skip_untimed_supporters_and_stay_empty_without_any():
    timed = Bin({"a": 0.5, "b": 0.5}, 1.0, 2.0)
    untimed = Bin({"a": 0.9, "b": 0.1})
    token = ConfusionNetworkCombination().combine([cn([untimed]), cn([timed])]).tokens[0]
    assert (token.value, token.start, token.end) == ("a", 1.0, 2.0)
    token = ConfusionNetworkCombination().combine([cn([untimed]), cn([Bin({"a": 1.0})])]).tokens[0]
    assert (token.start, token.end) == (None, None)


def test_a_null_winner_gives_no_token():
    result = ConfusionNetworkCombination().combine([cn([{"a": 1}, {None: 0.7, "x": 0.3}]), cn([{"a": 1}, {None: 0.9, "y": 0.1}])])
    assert result.text == "a"
    assert result.decisions[1].key is None and result.decisions[1].tokens == ()
    # null = (.7 + .9) / 2 = .8, x = .15, y = .05
    assert [(c.key, c.score) for c in result.decisions[1].candidates] == [
        (None, pytest.approx(0.8)), ("x", pytest.approx(0.15)), ("y", pytest.approx(0.05)),
    ]


def test_the_largest_posterior_against_the_largest_sum():
    one = cn([{"a": 0.6, "b": 0.4}])
    two = cn([{"b": 0.5, "c": 0.5}])
    three = cn([{"b": 0.5, "c": 0.5}])
    # sum: a = .6 / 3 = .2, b = (.4 + .5 + .5) / 3 = .467, c = 1 / 3; max: a = .6 / 3 = .2, b = .5 / 3, c = .5 / 3
    assert ConfusionNetworkCombination().combine([one, two, three]).text == "b"
    result = MaxPosteriorCombination().combine([one, two, three])
    assert result.text == "a"  # the one largest posterior, .6, wins
    assert [(c.key, c.score) for c in result.decisions[0].candidates] == [
        ("a", pytest.approx(0.2)), ("b", pytest.approx(0.5 / 3)), ("c", pytest.approx(0.5 / 3)),
    ]
    # weights: max of weight * posterior over the summed weight
    result = MaxPosteriorCombination(weights=[1, 4, 1]).combine([one, two, three])
    assert result.text == "b" and result.decisions[0].score == pytest.approx(2.0 / 6)


def test_tie_chain_is_score_then_summed_weight_then_merge_order():
    # a and b both score .5 * 1 / 2; equal weight; the bin lists a first
    equal = cn([{"a": 0.5, "b": 0.5}])
    result = MaxPosteriorCombination().combine([equal, equal])
    assert [c.key for c in result.decisions[0].candidates] == ["a", "b"]
    # a is held by the sources 0 and 1 (weight 2), b by the source 1 only (weight 1): the score ties at .5 / 3
    first = cn([{"a": 0.5, "c": 0.5}])
    second = cn([{"a": 0.5, "b": 0.5}])
    third = cn([{"c": 0.5, "b": 0.5}], weight=1.0)
    result = MaxPosteriorCombination().combine([first, second, third])
    # a: max(.5, .5) / 3, b: max(.5, .5) / 3, c: max(.5, .5) / 3, each held by 2 sources; a and c have source 0 first, so the text decides
    assert [c.key for c in result.decisions[0].candidates] == ["a", "c", "b"]
    assert {c.score for c in result.decisions[0].candidates} == {0.5 / 3}


# ---- 1-best input against ROVER

def test_one_best_input_is_the_frequency_vote():
    texts = ["the cat sat", "the cat sat", "a cat sat"]
    assert ConfusionNetworkCombination()(texts) == ROVER()(texts) == "the cat sat"
    assert ConfusionNetworkCombination(weights=[1, 1, 3])(texts) == WeightedROVER([1, 1, 3])(texts) == "a cat sat"


def test_the_largest_posterior_of_one_best_input_with_equal_weights_is_the_frequency_vote():
    rng = random.Random(6)
    for _ in range(200):
        texts = [" ".join(rng.choice("abc") for _ in range(rng.randint(0, 6))) for _ in range(rng.randint(1, 5))]
        assert MaxPosteriorCombination()(texts) == ConfusionNetworkCombination()(texts)


# ---- determinism

SCRIPT = """
import random
from pyrover import ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination

rng = random.Random(11)
for _ in range(40):
    sources = []
    for _ in range(rng.randint(2, 4)):
        bins = []
        for _ in range(rng.randint(0, 6)):
            chosen = rng.sample(["a", "b", "c", "d", None], rng.randint(1, 3))
            bins.append({w: rng.choice([1, 2, 3]) for w in chosen})
        sources.append(ConfusionNetwork.of(bins, weight=rng.choice([1.0, 2.0]), normalize=True))
    for make in (ConfusionNetworkCombination, MaxPosteriorCombination):
        result = make().combine(sources)
        print(result.text)
        print([(d.key, d.score, d.margin, sorted(d.flags), [(c.key, c.score) for c in d.candidates]) for d in result.decisions])
        print(result.network.pretty())
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-I", "-c", SCRIPT], env=env, capture_output=True, text=True, check=True)
    return done.stdout


def test_output_is_the_same_for_two_hash_seeds():
    first = run(0)
    assert first.count("\n") > 100
    assert first == run(1)


def test_output_does_not_depend_on_the_order_of_the_bin_entries():
    rng = random.Random(5)
    for _ in range(100):
        sources = [random_cn(rng, "abc") for _ in range(rng.randint(2, 4))]
        shuffled = []
        for s in sources:
            bins = []
            for b in s.bins:
                pairs = list(b.entries)
                rng.shuffle(pairs)
                bins.append(pairs)
            shuffled.append(ConfusionNetwork.of(bins, weight=s.weight))
        a = ConfusionNetworkCombination().combine(sources)
        b = ConfusionNetworkCombination().combine(shuffled)
        assert a.text == b.text
        assert [d.score for d in a.decisions] == [d.score for d in b.decisions]
        assert [[c.key for c in d.candidates] for d in a.decisions] == [[c.key for c in d.candidates] for d in b.decisions]


def test_the_time_source_is_the_supporter_that_gives_the_times():
    one = cn([Bin({"a": 0.6, "b": 0.4}, 1.0, 2.0)])
    two = cn([Bin({"a": 0.9, "b": 0.1}, 3.0, 4.0)])
    result = ConfusionNetworkCombination().combine([one, two])
    assert result.decisions[0].time_source == 1  # .9 > .6
    assert result.to_dict()["decisions"][0]["time_kind"] == "own"
    assert ConfusionNetworkCombination(weights=[3, 1]).combine([one, two]).decisions[0].time_source == 0
    untimed = ConfusionNetworkCombination().combine([cn([Bin({"a": 1.0})]), cn([Bin({"a": 1.0})])])
    assert (untimed.decisions[0].time_source, untimed.to_dict()["decisions"][0]["time_kind"]) == (None, None)


def test_policies_are_refused():
    for make in (ConfusionNetworkCombination, MaxPosteriorCombination):
        message = f"^{make.__name__} takes no policies: a cell of its result is a Bin, not a word; use ROVER"
        with pytest.raises(TypeError, match=message):
            make(policies=[Abstain()])
    with pytest.raises(TypeError, match="unexpected keyword argument 'nonsense'"):
        ConfusionNetworkCombination(nonsense=1)


def test_bin_cost_turns_off_the_anchors():
    rng = random.Random(4)
    words = [f"w{i}" for i in range(40)]
    srcs = [cn([{rng.choice(words): 1.0} for _ in range(300)]) for _ in range(3)]
    rover = ROVER(aligner=ProgressiveAligner(cost=BinCost(), anchor=4, exact_cells=100), voter=PosteriorVoter())
    assert rover.align([s.to_hypothesis() for s in srcs]).approximate is False


def test_bin_times_must_be_in_order():
    with pytest.raises(ValueError, match="after Bin.end"):
        Bin({"a": 1.0}, 2.0, 1.0)


def test_confusion_network_checks_its_weight_and_bins():
    with pytest.raises(ValueError, match="weight"):
        ConfusionNetwork((Bin({"a": 1.0}),), weight=True)
    with pytest.raises(TypeError, match="Bin objects"):
        ConfusionNetwork(({"a": 1.0},))


def test_a_negative_posterior_is_refused_with_normalize():
    with pytest.raises(ValueError, match="must not be negative"):
        Bin({"a": 2.0, "b": -1.0}, normalize=True)


def test_null_is_last_on_a_posterior_tie():
    # repr(True) = 'True' sorts after 'None': only the null rule puts None last
    assert [v for v, _ in Bin({None: 0.5, True: 0.5}).entries] == [True, None]


def test_the_output_token_has_the_score_as_conf():
    token = ConfusionNetworkCombination().combine([cn([{"a": 0.6, "b": 0.4}]), cn([{"a": 0.8, "b": 0.2}])]).tokens[0]
    assert (token.value, token.conf) == ("a", pytest.approx(0.7))  # (.6 + .8) / 2
    timed = [cn([Bin({"a": 0.6, "b": 0.4}, 1.0, 2.0)]), cn([Bin({"a": 0.8, "b": 0.2}, 1.0, 2.0)])]
    token = ConfusionNetworkCombination().combine(timed).tokens[0]
    assert (token.value, token.start, token.conf) == ("a", 1.0, pytest.approx(0.7))


def test_a_bin_with_only_a_start_gives_no_times():
    half = Bin({"a": 1.0}, 1.0, None)
    token = ConfusionNetworkCombination().combine([cn([half]), cn([Bin({"a": 1.0})])]).tokens[0]
    assert (token.start, token.end) == (None, None)


@pytest.mark.parametrize("normalize", [False, True])
def test_posteriors_whose_sum_overflows_are_refused(normalize):
    with pytest.raises(ValueError, match="not finite"):
        Bin({"a": 1e308, "b": 1e308}, normalize=normalize)
