"""IterativeAligner, IterativeROVER and Network.remove. Expected values come from hand arithmetic."""
from __future__ import annotations

import contextlib
import importlib
import io
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

align_module = importlib.import_module("pyrover.align")

from helpers import assert_prints_its_comments, docs_section, fenced
from pyrover import (
    Hypothesis, IterativeAligner, IterativeROVER, PositionalAligner, ProgressiveAligner, ROVER, StarAligner,
    CharCost, StarROVER, TimeCost, Token, ZeroOne,
)
from pyrover.align import Step
from pyrover.metrics import sum_of_pairs
from pyrover.network import Network

ROOT = Path(__file__).resolve().parent.parent
COMBINATIONS = [(until, keep) for until in ("rounds", "stable") for keep in ("always", "better")]


def texts(*rows):
    return [Hypothesis.of(r) for r in rows]


def random_sources(rng):
    vocab = "abc" if rng.random() < 0.5 else "abcdef"
    return [Hypothesis.of([rng.choice(vocab) for _ in range(rng.randint(0, 8))],
                          weight=rng.choice([1, 1, 2])) for _ in range(rng.randint(1, 6))]


def cells(net):
    """The cells of each slot, in the order of `net.order`."""
    return [tuple(slot.cells[s] for s in net.order) for slot in net.slots]


def check_contract(net, hyps):
    assert set(net.order) == set(range(len(hyps))) and len(net.order) == len(hyps)
    for s, h in enumerate(hyps):
        assert [i for slot in net.slots for i in slot.cells[s]] == list(range(len(h.tokens)))
    assert all(set(slot.cells) == set(range(len(hyps))) for slot in net.slots)
    assert all(any(slot.cells.values()) for slot in net.slots)


# ---- hand case ---------------------------------------------------------------------------------------

HAND = ["b", "c a", "c"]
# ProgressiveAligner, order "given", ZeroOne (a pair costs 0 when the token is a candidate of the slot, else 1;
# an insertion costs 1; a deletion costs 0 when the slot has a null, else 1). Ties go to "pair" first.
# S1 against [b]: pair a with b (1) and insert c (1) = 2, the same as insert c and pair a, and "pair" wins.
# S2 against [* | b] / [c | a]: slots are (S0 *, S1 c) and (S0 b, S1 a). c in slot 0 and a delete of slot 1
# cost 0 + 1; a delete of slot 0 and c in slot 1 cost 0 + 1. "pair" wins, so c goes to slot 1.
#   before:  S0 * b    S1 c a    S2 * c    sum of pairs: slot 0 (*, c, *) 2, slot 1 (b, a, c) 3 = 5
# One cycle. S0 out, in: slot 0 (S1 c, S2 *) and slot 1 (a, c) stay. "b" against them: delete slot 0 (0) and
# pair b with slot 1 (1) = 1, the alternatives cost 2. Same cells.
# S1 out: slot 0 holds only nulls and goes. One slot (S0 b, S2 c) is left. "c a": pair c (0) and insert a (1) = 1;
# insert c and pair a cost 2. Cells: slot 0 (b, c, c), slot 1 (*, a, *).
# S2 out and in: "c" pairs with the candidate c of slot 0 (0), and slot 1 has a null, so the delete costs 0.
#   after:   S0 b *    S1 c a    S2 c *    sum of pairs: slot 0 (b, c, c) 2, slot 1 (*, a, *) 2 = 4


def test_one_cycle_moves_c_of_the_third_source_and_b_of_the_first():
    before = ProgressiveAligner().build(texts(*HAND))
    assert cells(before) == [((), (0,), ()), ((0,), (1,), (0,))]
    assert before.pretty() == "* b\nc a\n* c"
    assert sum_of_pairs(before) == 5
    net = IterativeAligner(rounds=1).build(texts(*HAND))
    assert cells(net) == [((0,), (0,), (0,)), ((), (1,), ())]
    assert net.pretty() == "b *\nc a\nc *"
    assert net.order == before.order == (0, 1, 2)
    assert sum_of_pairs(net) == 4
    assert [slot.weights for slot in net.slots] == [{"b": 1.0, "c": 2.0}, {None: 2.0, "a": 1.0}]


def test_the_vote_changes_from_b_to_c():
    # Before: slot 0 has two nulls and one c, so the null wins. Slot 1 holds b, a, c once each; the first
    # supporter in merge order is S0, so b wins. After: slot 0 holds c twice, slot 1 holds two nulls.
    assert ROVER().combine(HAND).text == "b"
    assert IterativeROVER().combine(HAND).text == "c"


def test_keep_better_gives_the_same_network_on_the_hand_case():
    # The only change is the realignment of S1, from sum of pairs 5 to 4.
    net = IterativeAligner(rounds=1, keep="better").build(texts(*HAND))
    assert net.pretty() == "b *\nc a\nc *"


# A realignment with an equal sum of pairs.
# Base: S0 a b, S1 a *, S2 * b; sum of pairs: slot 0 (a, a, *) 2, slot 1 (b, *, b) 2 = 4.
# S1 out: slot 0 (S0 a, S2 *), slot 1 (S0 b, S2 b). "a": pair with slot 0 (0) and delete slot 1 (no null, 1) = 1,
# or delete slot 0 (a null is there, 0) and pair with slot 1 (1) = 1. "pair" wins the tie, so a moves to slot 1:
#   S0 a b, S1 * a, S2 * b; sum of pairs: slot 0 (a, *, *) 2, slot 1 (b, a, b) 2 = 4. S0 and S2 keep their cells.


def test_keep_better_refuses_a_realignment_with_an_equal_sum_of_pairs_and_always_takes_it():
    hyps = texts("a b", "a", "b")
    assert ProgressiveAligner().build(hyps).pretty() == "a b\na *\n* b"
    assert IterativeAligner(rounds=1, keep="always").build(hyps).pretty() == "a b\n* a\n* b"
    assert IterativeAligner(rounds=1, keep="better").build(hyps).pretty() == "a b\na *\n* b"


def test_a_second_cycle_changes_nothing_on_the_hand_case():
    assert cells(IterativeAligner(rounds=2).build(texts(*HAND))) == cells(IterativeAligner(rounds=1).build(texts(*HAND)))


def test_rounds_0_is_the_network_of_the_base():
    rng = random.Random(21)
    for _ in range(200):
        hyps = random_sources(rng)
        for base in (ProgressiveAligner(), ProgressiveAligner(order="centroid"), StarAligner()):
            plain, net = base.build(hyps), IterativeAligner(base, rounds=0).build(hyps)
            assert cells(net) == cells(plain) and net.order == plain.order
            assert [s.weights for s in net.slots] == [s.weights for s in plain.slots]


# ---- the cycle count ---------------------------------------------------------------------------------

def test_cycles_run():
    stable = IterativeAligner(rounds=10, until="stable")
    stable.build(texts("a b", "a b", "a b"))  # the base network cannot change: one cycle, and it stops
    assert stable.cycles_run == 1
    stable.build(texts(*HAND))  # cycle 1 changes the cells, cycle 2 does not
    assert stable.cycles_run == 2
    every = IterativeAligner(rounds=10)
    every.build(texts("a b", "a b", "a b"))
    assert every.cycles_run == 10
    zero = IterativeAligner(rounds=0)
    zero.build(texts(*HAND))
    assert zero.cycles_run == 0
    assert IterativeAligner().rounds == 2
    one = IterativeAligner(rounds=5, until="stable")
    one.build(texts("a b"))  # one source: nothing to realign
    assert one.cycles_run == 0


# ---- the invariants ----------------------------------------------------------------------------------

@pytest.mark.parametrize("cases", [40, pytest.param(500, marks=pytest.mark.slow)])
@pytest.mark.parametrize("until,keep", COMBINATIONS)
@pytest.mark.parametrize("base", [ProgressiveAligner(), ProgressiveAligner(order="centroid"), StarAligner()],
                         ids=["given", "centroid", "star"])
def test_the_contract_holds_on_random_cases(base, until, keep, cases):
    rng = random.Random(22)
    for _ in range(cases):
        hyps = random_sources(rng)
        net = IterativeAligner(base, rounds=3, until=until, keep=keep).build(hyps)
        check_contract(net, hyps)
        assert net.order == base.build(hyps).order


@pytest.mark.parametrize("cases", [150, pytest.param(500, marks=pytest.mark.slow)])
@pytest.mark.parametrize("until", ["rounds", "stable"])
def test_keep_better_never_raises_the_sum_of_pairs(until, cases):
    rng = random.Random(23)
    lower = 0
    for _ in range(cases):
        hyps = random_sources(rng)
        start = sum_of_pairs(ProgressiveAligner().build(hyps))
        end = sum_of_pairs(IterativeAligner(rounds=3, until=until, keep="better").build(hyps))
        assert end <= start
        lower += end < start
    assert lower > 0


def test_more_cycles_of_keep_better_do_not_end_higher():
    # Each realignment of keep="better" lowers the score, so a later cycle starts from the end of an earlier one.
    rng = random.Random(24)
    for _ in range(300):
        hyps = random_sources(rng)
        one = sum_of_pairs(IterativeAligner(rounds=1, keep="better").build(hyps))
        three = sum_of_pairs(IterativeAligner(rounds=3, keep="better").build(hyps))
        assert three <= one


def test_stable_with_many_rounds_gives_the_network_of_the_fixed_point():
    rng = random.Random(25)
    for _ in range(200):
        hyps = random_sources(rng)
        stable = IterativeAligner(rounds=50, until="stable")
        net = stable.build(hyps)
        if stable.cycles_run < 50:  # it stopped on a cycle without a change, so one more cycle keeps the cells
            assert cells(IterativeAligner(rounds=stable.cycles_run + 1).build(hyps)) == cells(net)


def test_the_approximate_flag_of_the_base_stays():
    rng = random.Random(15)
    words = [str(rng.randrange(10**6)) for _ in range(60)]
    hyps = [Hypothesis.of(w) for w in (words, words[:30] + words[40:], words[:10] + ["zz"] + words[10:])]
    base = ProgressiveAligner(anchor=3, exact_cells=100)
    assert base.build(hyps).approximate
    net = IterativeAligner(base, rounds=1).build(hyps)
    assert net.approximate
    check_contract(net, hyps)
    assert IterativeAligner(base, rounds=1, keep="better").build(hyps).approximate
    assert not IterativeAligner(rounds=1).build(hyps).approximate
    assert not IterativeAligner(rounds=1, keep="better").build(hyps).approximate


@pytest.mark.parametrize("keep", ["always", "better"])
def test_the_approximate_flag_stays_when_the_realignment_is_exact(keep):
    class Marked(ProgressiveAligner):
        def build(self, hypotheses):
            net = super().build(hypotheses)
            net.approximate = True
            return net

    assert IterativeAligner(Marked(), rounds=2, keep=keep).build(texts(*HAND)).approximate


def test_the_realignment_uses_the_settings_of_the_base(monkeypatch):
    seen = []
    real = align_module.align

    def spy(tokens, slots, cost, net, prefer=align_module.PREFER, boundary="cumulative", anchor=0, exact_cells=4_000_000, **kw):
        seen.append((cost, prefer, boundary, anchor, exact_cells))
        return real(tokens, slots, cost, net, prefer, boundary, anchor, exact_cells, **kw)

    monkeypatch.setattr(align_module, "align", spy)
    cost = ZeroOne()
    prefer = ("delete", "pair", "insert", "merge", "split")
    base = ProgressiveAligner(cost, prefer=prefer, boundary="unit", anchor=4, exact_cells=77)
    IterativeAligner(base, rounds=1).build(texts("a b", "a c", "b c"))
    realigned = seen[-3:]  # the base aligns S1 and S2; one cycle aligns the 3 sources
    assert realigned == [(cost, prefer, "unit", 4, 77)] * 3
    seen.clear()
    star = StarAligner(cost, anchor=5, exact_cells=88)
    IterativeAligner(star, rounds=1).build(texts("a b", "a c", "b c"))
    assert seen[-3:] == [(cost, align_module.PREFER, "cumulative", 5, 88)] * 3


def test_weights_and_a_key_come_through():
    hyps = [Hypothesis.of("a b", weight=2.0), Hypothesis.of("a c", weight=1.0), Hypothesis.of("a b", weight=1.0)]
    net = IterativeAligner(rounds=2).build(hyps)
    assert [s.weights for s in net.slots] == [{"a": 4.0}, {"b": 3.0, "c": 1.0}]
    low = ProgressiveAligner(key=lambda values: values[0].lower() if values else None)
    net = IterativeAligner(low).build(texts("A b", "a B", "a b"))
    assert net.key is low.key
    assert [s.weights for s in net.slots] == [{"a": 3.0}, {"b": 3.0}]


def test_a_cost_without_times_raises_the_same_error_as_the_base():
    hyps = [Hypothesis.of([Token("a", start=0.0, end=1.0)]), Hypothesis.of([Token("a")])]
    with pytest.raises(ValueError, match="source 1, token 0 .* has no times"):
        IterativeAligner(ProgressiveAligner(TimeCost())).build(hyps)
    seed_untimed = [Hypothesis.of([Token("a")]), Hypothesis.of([Token("a", start=0.0, end=1.0)])]
    with pytest.raises(ValueError, match="has no times"):
        IterativeAligner(ProgressiveAligner(TimeCost())).build(seed_untimed)


def test_empty_input_and_empty_sources():
    assert IterativeAligner().build([]).slots == []
    assert IterativeAligner().build(texts("a b")).pretty() == "a b"
    net = IterativeAligner().build(texts("", "a b", ""))
    assert net.pretty() == "* *\na b\n* *"
    assert IterativeAligner().build(texts("", "")).slots == []


# ---- the determinism ---------------------------------------------------------------------------------

SCRIPT = """
import random
from pyrover import Hypothesis, IterativeAligner, IterativeROVER, ProgressiveAligner, StarAligner

rng = random.Random(5)
for _ in range(60):
    hyps = [Hypothesis.of([rng.choice("abcd") for _ in range(rng.randint(0, 10))], weight=rng.choice([1, 2]))
            for _ in range(rng.randint(1, 6))]
    for base in (ProgressiveAligner(), StarAligner()):
        for keep in ("always", "better"):
            print(IterativeAligner(base, rounds=4, until="stable", keep=keep).build(hyps).pretty())
            print("~~")
    print(IterativeROVER().combine(hyps).text)
    print("--")
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT).stdout


def test_the_output_is_the_same_for_hash_seeds_0_and_1():
    outputs = [run(seed) for seed in (0, 1)]
    assert outputs[0].count("--") == 60
    assert outputs[0] == outputs[1]


# ---- the refusals ------------------------------------------------------------------------------------

@pytest.mark.parametrize("rounds", [-1, True, False, 1.0, 2.5, "2", None])
def test_rounds_must_be_an_integer_of_0_or_more(rounds):
    with pytest.raises(ValueError, match="rounds must be an integer of 0 or more"):
        IterativeAligner(rounds=rounds)


def test_unknown_until_and_keep_are_refused():
    with pytest.raises(ValueError, match="unknown until 'never'; allowed: rounds, stable"):
        IterativeAligner(until="never")
    with pytest.raises(ValueError, match="unknown keep 'sometimes'; allowed: always, better"):
        IterativeAligner(keep="sometimes")


def test_a_positional_base_is_refused():
    with pytest.raises(ValueError, match="no cost"):
        IterativeAligner(PositionalAligner())


def test_a_base_that_is_no_aligner_of_pyrover_is_refused():
    with pytest.raises(TypeError, match="ProgressiveAligner or a StarAligner"):
        IterativeAligner(IterativeAligner())


def test_iterative_rover_refuses_an_aligner():
    with pytest.raises(TypeError, match="builds its aligner"):
        IterativeROVER(aligner=ProgressiveAligner())
    with pytest.raises(ValueError, match="order and cost to the base"):
        IterativeROVER(base=StarAligner(), order="centroid")
    with pytest.raises(ValueError, match="order and cost to the base"):
        IterativeROVER(base=StarAligner(), cost=ZeroOne())
    with pytest.raises(ValueError, match="unknown keep"):
        IterativeROVER(keep="x")


def test_iterative_rover_passes_the_arguments():
    rover = IterativeROVER(rounds=3, until="stable", keep="better", order="centroid", cost=ZeroOne(), weights=[1, 1, 5])
    aligner = rover.aligner
    assert isinstance(aligner, IterativeAligner)
    assert (aligner.rounds, aligner.until, aligner.keep) == (3, "stable", "better")
    assert aligner.base.order == "centroid"
    assert rover.combine(["a b", "a c", "a d"]).text == "a d"
    cost = CharCost()
    assert IterativeROVER(cost=cost).aligner.base.cost is cost
    assert IterativeROVER(base=StarAligner()).aligner.base.__class__ is StarAligner
    assert isinstance(IterativeROVER(), ROVER) and not isinstance(IterativeROVER(), StarROVER)


# ---- Network.remove and merge(at=) -------------------------------------------------------------------

def test_remove_drops_the_cells_and_the_slots_that_only_the_source_had():
    net = ProgressiveAligner().build(texts("a b", "a x b", "a b"))
    assert net.pretty() == "a * b\na x b\na * b"
    net.remove(1)
    assert net.order == (0, 2)
    assert net.pretty() == "a b\na b"
    assert [s.weights for s in net.slots] == [{"a": 2.0}, {"b": 2.0}]
    assert all(set(slot.cells) == {0, 2} for slot in net.slots)


def test_remove_keeps_a_slot_that_another_source_fills_and_reweighs():
    net = ProgressiveAligner().build(texts("a b", "a x b", "a x b"))
    net.remove(0)
    assert net.pretty() == "a x b\na x b"
    assert [s.weights for s in net.slots] == [{"a": 2.0}, {"x": 2.0}, {"b": 2.0}]
    net = ProgressiveAligner().build(texts("a b", "a x b", "a x b"))
    net.remove(1)
    assert net.pretty() == "a * b\na x b"
    assert [s.weights for s in net.slots] == [{"a": 2.0}, {None: 1.0, "x": 1.0}, {"b": 2.0}]


def test_remove_and_merge_back_at_a_position_restores_the_network():
    net = ProgressiveAligner().build(texts("a b", "a x b", "a b c"))
    before, order = cells(net), net.order
    net.remove(1)
    net.merge(1, [Step((0, 1), (0, 1)), Step((1, 2), (1, 1)), Step((2, 3), (1, 2)), Step((3, 3), (2, 3))], at=1)
    assert net.order == order == (0, 1, 2)
    assert cells(net) == before
    net.remove(0)
    net.merge(0, [Step((0, 1), (0, 1)), Step((1, 1), (1, 2)), Step((1, 2), (2, 3)), Step((2, 2), (3, 4))], at=0)
    assert net.order == (0, 1, 2)
    assert cells(net) == before


@pytest.mark.parametrize("at, error", [(-1, ValueError), (3, ValueError), (99, ValueError), (True, TypeError),
                                       (1.0, TypeError), ("0", TypeError)])
def test_merge_refuses_a_bad_position(at, error):
    net = ProgressiveAligner().build(texts("a b", "a b", "a b"))
    net.remove(1)  # order (0, 2): positions 0 to 2 are allowed
    with pytest.raises(error, match="at must be"):
        net.merge(1, [Step((0, 1), (0, 1)), Step((1, 2), (1, 2))], at=at)
    assert net.order == (0, 2)
    for good in (0, 1, 2):
        again = ProgressiveAligner().build(texts("a b", "a b", "a b"))
        again.remove(1)
        again.merge(1, [Step((0, 1), (0, 1)), Step((1, 2), (1, 2))], at=good)
        assert again.order == (0, 2)[:good] + (1,) + (0, 2)[good:]


def test_remove_refuses_a_source_that_is_not_in_the_network():
    net = ProgressiveAligner().build(texts("a b", "a c"))
    with pytest.raises(ValueError, match="source 5 is not in the network"):
        net.remove(5)
    net.remove(1)
    with pytest.raises(ValueError, match="source 1 is not in the network"):
        net.remove(1)
    empty = ProgressiveAligner().build(texts("", ""))
    empty.remove(0)
    with pytest.raises(ValueError, match="source 0 is not in the network"):
        empty.remove(0)


def test_merge_without_at_appends():
    net = Network(texts("a", "b"))
    net.seed(1)
    net.merge(0, [Step((0, 1), (0, 1))])
    assert net.order == (1, 0)


# ---- the docs page -----------------------------------------------------------------------------------

def test_the_example_of_the_docs_page_prints_what_the_page_shows():
    assert_prints_its_comments(fenced(docs_section("algorithms/IterativeROVER.md", "Example"))[0])
    page = docs_section("algorithms/IterativeROVER.md", "A longer example")
    code = page.split("```python\n")[1].split("```")[0]
    shown = page.split("```text\n")[1].split("```")[0]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(code, {})
    assert buffer.getvalue() == shown
