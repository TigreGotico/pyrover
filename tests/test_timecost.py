from __future__ import annotations

import math
import random

import pytest

from pyrover import (
    BayesROVER,
    ClassAwareROVER,
    Hypothesis,
    IROVER,
    IterativeAligner,
    NaiveBayesROVER,
    Network,
    POAligner,
    ProgressiveAligner,
    ROVER,
    SCTKROVER,
    Slot,
    StarAligner,
    TimeCost,
    TimeROVER,
    Token,
    ZeroOne,
    align,
    catalogue,
)
from pyrover.costs import Cost


def timed(*items):
    """A Hypothesis from (word, start, end) triples."""
    return Hypothesis(tuple(Token(w, s, e) for w, s, e in items))


def network(*sources):
    """The first source seeded, ready to align the second."""
    net = Network(sources)
    net.seed(0)
    return net


def slots_of(*cells):
    """A network whose slot j holds the tokens of cells[j], each token as a source of its own.

    `None` in a cell is a source with no token there: the null candidate."""
    sources, slots = [], []
    for cell in cells:
        slot = Slot()
        for t in cell:
            sources.append(Hypothesis(() if t is None else (t,)))
            slot.cells[len(sources) - 1] = () if t is None else (0,)
            slot.weights[None if t is None else t.value] = 1.0
        slots.append(slot)
    net = Network(sources)
    net.slots = slots
    net.order = tuple(range(len(sources)))
    return net


def steps_cost(cost, tokens, net, steps):
    """Total cost of an alignment, summed move by move."""
    total = 0.0
    for step in steps:
        (i0, i1), (j0, j1) = step.items, step.slots
        if i1 > i0 and j1 > j0:
            total += cost.match(tuple(tokens[i0:i1]), net.slots[j0], net)
        elif i1 > i0:
            total += cost.insert(tokens[i0], net)
        else:
            total += cost.delete(net.slots[j0], net)
    return total


def cells_of(net):
    """Per slot, the token values of each source, `*` for a null cell."""
    return [{s: "+".join(map(str, net.values(j, s))) or "*" for s in net.order} for j in range(len(net.slots))]


# Hand case 1. A = a(0, 1) b(1, 2); B = b(0, 1).
# ZeroOne: b with b costs 0, the deletion of slot a costs 1: total 1. The other path costs 1 + 1 = 2.
# TimeCost: b with b costs |1 - 0| + |2 - 1| = 2, plus the deletion of slot a (duration 1): total 3.
#           b with a costs |0 - 0| + |1 - 1| + 0.001, plus the deletion of slot b (duration 1): total 1.001.
A = timed(("a", 0, 1), ("b", 1, 2))
B = timed(("b", 0, 1))


def test_hand_case_one_with_the_default_cost():
    net = network(A, B)
    steps = align(B.tokens, net.slots, ZeroOne(), net)
    assert [(s.items, s.slots) for s in steps] == [((0, 0), (0, 1)), ((0, 1), (1, 2))]
    assert steps_cost(ZeroOne(), B.tokens, net, steps) == 1.0
    result = ROVER().combine([A, B])
    assert cells_of(result.network) == [{0: "a", 1: "*"}, {0: "b", 1: "b"}]


def test_hand_case_one_with_time_cost():
    cost = TimeCost()
    net = network(A, B)
    steps = align(B.tokens, net.slots, cost, net)
    assert [(s.items, s.slots) for s in steps] == [((0, 1), (0, 1)), ((1, 1), (1, 2))]
    assert steps_cost(cost, B.tokens, net, steps) == pytest.approx(1.001)
    assert cost.match((B.tokens[0],), net.slots[1], net) == 2.0
    assert cost.delete(net.slots[0], net) == 1.0
    assert cost.match((B.tokens[0],), net.slots[0], net) == pytest.approx(0.001)
    assert cost.delete(net.slots[1], net) == 1.0
    result = TimeROVER().combine([A, B])
    assert cells_of(result.network) == [{0: "a", 1: "b"}, {0: "b", 1: "*"}]
    assert ROVER(cost=TimeCost()).combine([A, B]).network.pretty() == result.network.pretty()


# Hand case 2, the smallest value over the cells of a slot.
# A = p(0, 10) r(20, 21); B = q(8, 18); C = q(8, 18).
# A with B: q with p costs 8 + 8 + 0.001 = 16.001 and the deletion of slot r costs 1 (17.001);
#   q with r costs 12 + 3 + 0.001 = 15.001 and the deletion of slot p costs 10 (25.001);
#   an insertion of q (10) and the deletions of p and r (10 + 1) cost 21. So q joins p.
# Slot 0 now holds p(0, 10) and q(8, 18), slot 1 holds r(20, 21) and the null cell of B.
# C = q(8, 18) against slot 0: q with q costs 0 + 0 + 0; q with p costs 16.001. The smallest value is 0.
# The slot of the first cell alone would give 16.001; the slot of the last cell alone would give 0 too.
# C against slot 1: only r(20, 21) is a non-null cell: 12 + 3 + 0.001 = 15.001. Deleting slot 1 costs 0 (null cell).
def test_hand_case_two_the_smallest_value_over_the_cells():
    sources = [
        timed(("p", 0, 10), ("r", 20, 21)),
        timed(("q", 8, 18)),
        timed(("q", 8, 18)),
    ]
    cost = TimeCost()
    net = ProgressiveAligner(cost=cost).build(sources[:2])
    assert cells_of(net) == [{0: "p", 1: "q"}, {0: "r", 1: "*"}]
    q = sources[2].tokens[0]
    assert cost.match((q,), net.slots[0], net) == 0.0
    assert cost.match((q,), net.slots[1], net) == pytest.approx(15.001)
    assert cost.delete(net.slots[1], net) == 0.0
    assert cost.delete(net.slots[0], net) == 10.0
    assert cost.pair_row(q, net.slots, net) == [0.0, pytest.approx(15.001)]
    full = ProgressiveAligner(cost=cost).build(sources)
    assert cells_of(full) == [{0: "p", 1: "q", 2: "q"}, {0: "r", 1: "*", 2: "*"}]


# Hand case 3, an insertion costs its duration.
# A = a(0, 1) c(2, 3.5); B = a(0, 1) b(1.25, 1.75) c(2, 3.5).
# Insert b: 1.75 - 1.25 = 0.5. Then a with a and c with c cost 0. Total 0.5.
# b with c would cost |1.25 - 2| + |1.75 - 3.5| + 0.001 = 0.75 + 1.75 + 0.001 = 2.501, and c would then need an insertion.
def test_hand_case_three_an_insertion_costs_its_duration():
    a = timed(("a", 0, 1), ("c", 2, 3.5))
    b = timed(("a", 0, 1), ("b", 1.25, 1.75), ("c", 2, 3.5))
    cost = TimeCost()
    assert cost.insert(b.tokens[1], Network([a, b])) == 0.5
    net = network(a, b)
    steps = align(b.tokens, net.slots, cost, net)
    assert [(s.items, s.slots) for s in steps] == [((0, 1), (0, 1)), ((1, 2), (1, 1)), ((2, 3), (1, 2))]
    assert steps_cost(cost, b.tokens, net, steps) == 0.5
    result = TimeROVER().combine([a, b])
    assert cells_of(result.network) == [{0: "a", 1: "a"}, {0: "*", 1: "b"}, {0: "c", 1: "c"}]


def test_match_formula_and_mismatch_parameter():
    net = slots_of([Token("x", 1.0, 3.0)])
    token = Token("x", 1.5, 2.0)
    assert TimeCost().match((token,), net.slots[0], net) == 1.5  # |1.5 - 1.0| + |2.0 - 3.0|
    other = Token("y", 1.5, 2.0)
    assert TimeCost().match((other,), net.slots[0], net) == pytest.approx(1.501)
    assert TimeCost(mismatch=0.25).match((other,), net.slots[0], net) == 1.75
    assert TimeCost(mismatch=0.0).match((other,), net.slots[0], net) == 1.5


def test_a_cell_of_two_tokens_spans_from_the_first_start_to_the_last_end():
    net = Network([Hypothesis((Token("a", 1.0, 2.0), Token("b", 2.5, 4.0)))])
    net.slots = [Slot(cells={0: (0, 1)})]
    net.order = (0,)
    net._reweigh()
    token = Token("a+b", 1.0, 4.5)
    assert TimeCost().match((token,), net.slots[0], net) == pytest.approx(0.5 + 0.001)


def test_delete_with_a_null_candidate_costs_zero_and_without_costs_the_smallest_duration():
    net = slots_of([Token("a", 0.0, 4.0), Token("b", 0.0, 1.5)], [Token("c", 0.0, 2.0), None])
    cost = TimeCost()
    assert cost.delete(net.slots[0], net) == 1.5
    assert cost.delete(net.slots[1], net) == 0.0


def test_a_token_that_ends_before_it_starts_raises():
    net = slots_of([Token("a", 0.0, 1.0)])
    with pytest.raises(ValueError, match="'b'"):
        TimeCost().insert(Token("b", 2.0, 1.0), net)


def test_the_cost_is_a_cost_with_span_one_and_no_anchors():
    cost = TimeCost()
    assert isinstance(cost, Cost) and cost.span == 1
    assert cost.anchors is False and ZeroOne().anchors is True
    assert cost.mismatch == 0.001 and cost.untimed is None


@pytest.mark.parametrize("kwargs", [{"mismatch": -0.1}, {"untimed": -1.0}, {"mismatch": math.nan}])
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        TimeCost(**kwargs)


# Untimed tokens.
def test_an_untimed_token_of_a_later_source_names_the_source_the_token_and_the_value():
    sources = [timed(("a", 0, 1), ("b", 1, 2)), Hypothesis((Token("a", 0, 1), Token("zeta")))]
    with pytest.raises(ValueError, match=r"source 1, token 1 \('zeta'\)"):
        TimeROVER().combine(sources)


def test_an_untimed_slot_names_the_source_the_token_and_the_value():
    sources = [Hypothesis((Token("a", 0, 1), Token("zeta"))), timed(("a", 0, 1), ("b", 1, 2))]
    with pytest.raises(ValueError, match=r"source 0, token 1 \('zeta'\)"):
        TimeROVER().combine(sources)


def test_plain_text_raises_with_the_default_untimed():
    with pytest.raises(ValueError, match="no times"):
        TimeROVER().combine(["a b", "a b"])


def test_untimed_cost_is_the_zero_one_cost_times_the_factor():
    # token without times: pair 0 for a known word, else 1; insert 1; each times 0.5
    net = slots_of([Token("x", 1.0, 2.0)], [Token("z", 1.0, 2.0), None], [Token("w", 1.0, 2.0)])
    cost = TimeCost(untimed=0.5)
    token = Token("x")
    assert cost.match((token,), net.slots[0], net) == 0.0
    assert cost.match((token,), net.slots[2], net) == 0.5
    assert cost.insert(token, net) == 0.5
    assert cost.delete(net.slots[0], net) == 1.0  # a timed slot with a timed token keeps its duration
    # slot without times: pair, delete
    bare = slots_of([Token("x")], [Token("y"), None], [Token("w")])
    timed_token = Token("x", 1.0, 2.0)
    assert cost.match((timed_token,), bare.slots[0], bare) == 0.0
    assert cost.match((timed_token,), bare.slots[2], bare) == 0.5
    assert cost.delete(bare.slots[0], bare) == 0.5
    assert cost.delete(bare.slots[1], bare) == 0.0
    assert cost.pair_row(token, net.slots, net) == [0.0, 0.5, 0.5]


def test_rover_with_untimed_sources_works_like_zero_one_scaled():
    texts = ["the cat sat", "the cat sad", "a cat sat"]
    assert TimeROVER(untimed=1.0).combine(texts).text == ROVER().combine(texts).text == "the cat sat"


# The fast path and the generic path give the same row.
def random_network(rng, sources=4, length=12):
    words = "abc"
    hyps = []
    for _ in range(sources):
        t, items = 0.0, []
        for _ in range(rng.randint(0, length)):
            t += rng.choice([0.0, 0.25, 0.5])
            d = rng.choice([0.25, 0.5, 1.0])
            items.append((rng.choice(words), t, t + d))
            t += d
        hyps.append(timed(*items))
    return hyps


def test_pair_row_equals_the_generic_row_on_random_networks():
    rng = random.Random(7)
    cost = TimeCost()
    for _ in range(40):
        hyps = random_network(rng)
        net = ProgressiveAligner(cost=cost).build(hyps[:-1])
        for token in hyps[-1].tokens:
            assert cost.pair_row(token, net.slots, net) == Cost.pair_row(cost, token, net.slots, net)


def test_one_cost_object_gives_the_same_networks_as_a_new_one_each_time():
    rng = random.Random(11)
    shared = TimeCost()
    for _ in range(40):
        hyps = random_network(rng)
        want = ProgressiveAligner(cost=TimeCost()).build(hyps)
        got = ProgressiveAligner(cost=shared).build(hyps)
        assert got.pretty() == want.pretty()


def test_a_subclass_that_changes_match_keeps_its_match_in_the_row():
    class Flat(TimeCost):
        def match(self, tokens, slot, net):
            return 7.0

    net = network(A, B)
    assert Flat().pair_row(B.tokens[0], net.slots, net) == [7.0, 7.0]


# Anchors.
def long_case(n=300, seed=3):
    """Two timed sources of unique words. The second drops words and shifts times, so that the exact
    alignment pairs words with different spellings."""
    rng = random.Random(seed)
    first = [(f"w{i}", float(i), i + 0.5) for i in range(n)]
    second = []
    for i, (w, s, e) in enumerate(first):
        if rng.random() < 0.15:
            continue
        shift = rng.choice([0.0, 0.0, 0.25, 0.5, -0.25])
        second.append((w if rng.random() < 0.8 else f"v{i}", s + shift, e + shift))
    return timed(*first), timed(*second)


def steps_of(cost, a, b, **kwargs):
    net = network(a, b)
    return align(b.tokens, net.slots, cost, net, **kwargs), net


def test_a_long_timed_case_uses_the_exact_dp_even_when_anchors_are_asked_for():
    a, b = long_case()
    exact, _ = steps_of(TimeCost(), a, b)
    anchored, net = steps_of(TimeCost(), a, b, anchor=3, exact_cells=1)
    assert anchored == exact
    assert net.approximate is False


def test_the_same_case_with_anchors_valid_uses_anchors():
    class Anchored(TimeCost):
        anchors = True

    a, b = long_case()
    _, net = steps_of(Anchored(), a, b, anchor=3, exact_cells=1)
    assert net.approximate is True


def test_the_aligner_with_anchors_asked_for_gives_the_exact_network():
    a, b = long_case()
    exact = ProgressiveAligner(cost=TimeCost()).build([a, b])
    asked = ProgressiveAligner(cost=TimeCost(), anchor=3, exact_cells=1).build([a, b])
    assert asked.pretty() == exact.pretty()
    assert asked.approximate is False


# Presets.
def test_time_rover_passes_other_arguments_to_rover():
    rover = TimeROVER(mismatch=0.5, untimed=2.0, weights=[1.0, 2.0], order="weight")
    assert isinstance(rover, ROVER)
    assert rover.aligner.cost.mismatch == 0.5 and rover.aligner.cost.untimed == 2.0
    assert rover.weights == [1.0, 2.0] and rover.aligner.order == "weight"


def test_sctk_rover_time_align():
    assert type(SCTKROVER().aligner.cost) is ZeroOne
    assert type(SCTKROVER(time_align=True).aligner.cost) is TimeCost
    assert SCTKROVER(time_align=True).aligner.cost.mismatch == 0.001
    net = SCTKROVER(time_align=True).combine([A, B]).network
    assert cells_of(net) == [{0: "a", 1: "b"}, {0: "b", 1: "*"}]
    assert cells_of(SCTKROVER().combine([A, B]).network) == [{0: "a", 1: "*"}, {0: "b", 1: "b"}]


def test_sctk_rover_time_align_and_cost_conflict():
    with pytest.raises(ValueError, match="time_align"):
        SCTKROVER(time_align=True, cost=ZeroOne())


def test_time_rover_is_in_the_catalogue():
    assert catalogue()["TimeROVER"] == "sctk_time_distance"


def _timed_sources(n=200):
    import random as _random

    rng = _random.Random(0)
    out = []
    for _ in range(3):
        t, toks = 0.0, []
        for _ in range(n):
            toks.append(Token(rng.choice("abcdefghij"), t, t + 0.2, 0.9))
            t += 0.25
        out.append(Hypothesis(tuple(toks)))
    return out


def test_a_used_time_cost_does_not_keep_the_network():
    import gc
    import pickle
    import weakref

    cost = TimeCost()
    engine = ROVER(cost=cost)
    network = engine.align(_timed_sources())
    ref = weakref.ref(network)
    del network
    gc.collect()
    assert ref() is None
    assert len(pickle.dumps(cost)) < 200


def test_a_time_cost_gives_the_same_alignment_after_pickle_and_reuse():
    import pickle

    cost = TimeCost()
    first = ROVER(cost=cost).combine(_timed_sources(40))
    copy = pickle.loads(pickle.dumps(cost))
    again = ROVER(cost=copy).combine(_timed_sources(40))
    assert first.network.pretty() == again.network.pretty()
    assert ROVER(cost=cost).combine(_timed_sources(40)).network.pretty() == first.network.pretty()


# --- the error of a fit names the reference, or the source of the caller ---

TIMED = Hypothesis.of([Token("a", 0, 1), Token("b", 1, 2)])
OTHER = Hypothesis.of([Token("c", 0, 1), Token("b", 1, 2)])
HALF = Hypothesis.of([Token("a", 0, 1), Token("b")])
FITTED = {
    "BayesROVER": BayesROVER,
    "ClassAwareROVER": lambda **kwargs: ClassAwareROVER({"x": {"a"}}, **kwargs),
    "NaiveBayesROVER": lambda **kwargs: NaiveBayesROVER(order="given", **kwargs),
}
ALIGNERS = {
    "progressive": lambda: ProgressiveAligner(TimeCost()),
    "star": lambda: StarAligner(TimeCost()),
    "iterative": lambda: IterativeAligner(ProgressiveAligner(TimeCost())),
    "poa": lambda: POAligner(TimeCost()),
}


@pytest.mark.parametrize("aligner", ALIGNERS)
@pytest.mark.parametrize("name", FITTED)
def test_a_fit_with_untimed_tokens_names_the_reference_or_the_source(name, aligner):
    def fit(hyps, reference):
        FITTED[name](aligner=ALIGNERS[aligner]()).fit([[TIMED, OTHER], hyps], [TIMED, reference])

    with pytest.raises(ValueError, match=r"^the reference of item 1, token 0 \('a'\) has no times$"):
        fit([TIMED, OTHER], "a b")
    with pytest.raises(ValueError, match=r"^the reference of item 1, token 1 \('b'\) has no times$"):
        fit([OTHER, TIMED], HALF)
    with pytest.raises(ValueError, match=r"^item 1, source 1, token 1 \('b'\) has no times$"):
        fit([TIMED, HALF], TIMED)


def test_the_fit_of_irover_names_an_untimed_reference():
    with pytest.raises(ValueError, match=r"^the reference of item 1, token 1 \('b'\) has no times$"):
        IROVER(cost=TimeCost()).fit([[TIMED, OTHER], [TIMED, OTHER]], [TIMED, HALF])
    with pytest.raises(ValueError, match=r"^source 1, token 1 \('b'\) has no times$"):
        IROVER(cost=TimeCost()).fit([[TIMED, HALF]], [TIMED])


def test_the_star_aligner_names_an_untimed_centre():
    # source 1 is the centre: its distance is 1 to "a" and 1 to "a b c", which are 2 apart
    short, long = Hypothesis.of([Token("a", 0, 1)]), Hypothesis.of([Token("a", 0, 1), Token("b", 1, 2), Token("c", 2, 3)])
    with pytest.raises(ValueError, match=r"^source 1, token 1 \('b'\) has no times$"):
        StarAligner(TimeCost()).build([short, HALF, long])


def test_a_token_with_a_start_and_no_end_is_the_untimed_one():
    half = Hypothesis.of([Token("a", 0, 1), Token("b", 1), Token("c")])
    with pytest.raises(ValueError, match=r"^source 1, token 1 \('b'\) has no times$"):
        ROVER(cost=TimeCost()).combine([TIMED, half])
