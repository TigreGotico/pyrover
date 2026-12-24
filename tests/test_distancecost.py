import importlib.util
import pickle
from decimal import Decimal
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import assert_prints_its_comments
from pyrover import ROVER, CharCost, DistanceCost, Hypothesis, ProgressiveAligner, Token, ZeroOne
from pyrover.network import Network, Slot
from pyrover.edits import spelling_distance

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("g2p_bench", ROOT / "bench" / "g2p.py")
g2p = importlib.util.module_from_spec(spec)
sys.modules["g2p_bench"] = g2p
spec.loader.exec_module(g2p)

# Invented features: (voice, place). A vowel is 1.0 from every consonant.
FEATURES = {"p": (0, 0), "b": (1, 0), "t": (0, 1), "d": (1, 1)}


def phone_distance(a, b):
    if a == b:
        return 0.0
    if a not in FEATURES or b not in FEATURES:
        return 1.0
    return 0.5 * abs(FEATURES[a][0] - FEATURES[b][0]) + 0.5 * abs(FEATURES[a][1] - FEATURES[b][1])


def slots_of(*candidate_lists):
    net = Network([])
    net.slots = [Slot(weights={k: 1.0 for k in keys}) for keys in candidate_lists]
    return net


def row(cost, value, *candidate_lists):
    net = slots_of(*candidate_lists)
    return cost.pair_row(Token(value), net.slots, net)


def test_phone_distance_values():
    assert phone_distance("p", "b") == 0.5
    assert phone_distance("b", "t") == 1.0
    assert phone_distance("p", "d") == 1.0
    assert phone_distance("a", "p") == 1.0


def test_a_close_phone_costs_less_than_an_unlike_phone():
    # b to p: scale 2 * 0.5; b to t: 2 * 1.0; the slot {t, p} takes the smaller; {a} is 2 * 1.0
    cost = DistanceCost(phone_distance)
    assert row(cost, "b", ["p"], ["t"], ["t", "p"], ["a"], ["b", "t"]) == [1.0, 2.0, 1.0, 2.0, 0.0]


def test_null_candidate_is_not_a_phone_and_a_null_only_slot_costs_scale():
    cost = DistanceCost(phone_distance, scale=3.0)
    assert row(cost, "b", [None, "p"], [None]) == [1.5, 3.0]


def test_match_equals_the_row_and_forbids_a_merge():
    net = slots_of(["p"], [None], ["d", "t"])
    cost = DistanceCost(phone_distance)
    assert [cost.match((Token("b"),), s, net) for s in net.slots] == [1.0, 2.0, 1.0]
    assert cost.match((Token("b"), Token("p")), net.slots[0], net) is None
    assert cost.split(Token("b"), tuple(net.slots[:2]), net) is None
    assert cost.insert(Token("b"), net) == 1.0
    assert cost.delete(net.slots[1], net) == 0.0 and cost.delete(net.slots[0], net) == 1.0


@pytest.mark.parametrize("bad", [1.5, -0.1, math.nan, math.inf, "0.5", None, Decimal("0.5"), [0.5]])
def test_a_distance_that_is_not_a_number_in_0_1_raises_value_error_and_names_the_keys_and_the_value(bad):
    cost = DistanceCost(lambda a, b: bad)
    with pytest.raises(ValueError) as error:
        row(cost, "b", ["p"])
    assert str(error.value) == f"distance of 'b' and 'p' must be a number in [0, 1], got {bad!r}"


def test_an_int_and_a_bool_are_numbers():
    assert row(DistanceCost(lambda a, b: 1), "b", ["p"]) == [2.0]
    assert row(DistanceCost(lambda a, b: True), "b", ["p"]) == [2.0]


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_the_edges_0_and_1_are_allowed(edge):
    assert row(DistanceCost(lambda a, b: edge), "b", ["p"]) == [2.0 * edge]


def test_a_distance_of_1_is_the_zero_one_substitution_times_scale():
    cost, zero = DistanceCost(lambda a, b: 0.0 if a == b else 1.0, scale=3.0), ZeroOne()
    candidates = (["p"], [None], ["b", "t"], ["t", None])
    net = slots_of(*candidates)
    got = cost.pair_row(Token("b"), net.slots, net)
    assert got == [3.0, 3.0, 0.0, 3.0]
    assert got == [3.0 * z for z in zero.pair_row(Token("b"), net.slots, net)]


def test_scale_0_makes_every_pair_free():
    assert row(DistanceCost(phone_distance, scale=0), "b", ["p"], ["t", "d"], [None], ["b"]) == [0.0] * 4


@pytest.mark.parametrize("scale", [-1, math.inf, math.nan])
def test_scale_must_be_finite_and_not_negative(scale):
    with pytest.raises(ValueError):
        DistanceCost(phone_distance, scale=scale)


def test_the_keys_reach_the_distance_unchanged():
    seen = []

    def distance(a, b):
        seen.append((a, b))
        return 0.5

    cost = DistanceCost(distance)
    assert row(cost, (1, 2), [(1, 3)], [7]) == [1.0, 1.0]
    assert row(cost, 4, [5, None]) == [1.0]
    assert seen == [((1, 2), (1, 3)), ((1, 2), 7), (4, 5)]
    assert [type(x) for pair in seen for x in pair] == [tuple, tuple, tuple, int, int, int]


def test_a_subclass_that_changes_match_keeps_it_in_force():
    class Fixed(DistanceCost):
        def match(self, tokens, slot, net):
            return 7.0

    net = slots_of(["p"], ["q"])
    assert Fixed(phone_distance).pair_row(Token("b"), net.slots, net) == [7.0, 7.0]


# ---- CharCost is a DistanceCost with the spelling distance

def test_char_cost_reads_the_text_of_a_key_that_is_not_a_string():
    # 12 to 13: one substitution of two characters, 1/2; scale 2
    assert row(CharCost(), 12, [13]) == [1.0]


def test_a_char_cost_subclass_can_call_super_match():
    class Sub(CharCost):
        def match(self, tokens, slot, net):
            r = super().match(tokens, slot, net)
            return None if r is None else r + 0.1

    assert ROVER(cost=Sub()).combine(["a b c", "a bb c", "a b d"]).text == "a b c"


def test_a_distance_cost_subclass_can_call_super_match():
    class Sub(DistanceCost):
        def match(self, tokens, slot, net):
            r = super().match(tokens, slot, net)
            return None if r is None else r + 0.1

    assert ROVER(cost=Sub(phone_distance)).combine(["p t a", "b a", "b a"]).text == "b a"


def test_a_used_cost_pickles_small():
    texts = [" ".join(f"w{i % 7}" for i in range(200))] * 3
    cost = CharCost()
    ROVER(cost=cost).combine(texts)
    assert len(pickle.dumps(cost)) < 200


def test_char_cost_distance_attribute_is_the_spelling_distance_of_the_text():
    assert CharCost().distance(12, 13) == 0.5
    assert CharCost().distance("casa", "cosa") == 0.25


def test_char_cost_is_a_distance_cost():
    assert isinstance(CharCost(), DistanceCost)
    with pytest.raises(ValueError):
        CharCost(-1)


def test_char_cost_equals_a_distance_cost_with_the_character_distance_on_300_networks():
    rng = random.Random(3)
    words = ["".join(rng.choice("abc") for _ in range(rng.randint(0, 4))) for _ in range(40)]
    char, graded = CharCost(1.5), DistanceCost(lambda a, b: spelling_distance(str(a), str(b)), scale=1.5)
    compared = 0
    for _ in range(300):
        net = slots_of(*[
            rng.sample(words + [None], rng.randint(1, 3)) for _ in range(rng.randint(1, 5))
        ])
        for word in rng.sample(words, 4):
            token = Token(word)
            want = [char.match((token,), s, net) for s in net.slots]
            assert graded.pair_row(token, net.slots, net) == want
            assert char.pair_row(token, net.slots, net) == want
            assert [graded.match((token,), s, net) for s in net.slots] == want
            compared += len(want)
    assert compared > 1000


# ---- the graded pairing

# Sources 1 to 3: "p t a", "b a", "b a". Hand arithmetic, merge order "given", prefer pair, delete, insert.
# ZeroOne, "b a" into {p} {t} {a}: b to p, b to t and b to a cost 1; delete costs 1.
#   Paths of cost 2: pair b/p, delete t, pair a; or delete p, pair b/t, pair a. The pair move is tried
#   first at the cell (1, 2), so b pairs with t, and p is deleted.
#   Network: {p, *} {t, b} {a}. The third source "b a" costs 0: delete p (the null is a candidate),
#   pair b with {t, b}, pair a.
# DistanceCost (scale 2, p to b 0.5, b to t 1.0): pair b/p costs 1, pair b/t costs 2.
#   Path b/p, delete t, a costs 1 + 1 + 0 = 2. Path delete p, b/t, a costs 1 + 2 + 0 = 3.
#   Network: {p, b} {t, *} {a}. The third source costs 0: b is in {p, b}, delete {t, *}, a.
def test_a_feature_distance_pairs_b_with_p_where_zero_one_pairs_it_with_t():
    hyps = [Hypothesis.of(t) for t in ("p t a", "b a", "b a")]
    zero = ProgressiveAligner(cost=ZeroOne()).build(hyps)
    graded = ProgressiveAligner(cost=DistanceCost(phone_distance)).build(hyps)
    assert [s.weights for s in zero.slots] == [{"p": 1.0, None: 2.0}, {"t": 1.0, "b": 2.0}, {"a": 3.0}]
    assert [s.weights for s in graded.slots] == [{"p": 1.0, "b": 2.0}, {"t": 1.0, None: 2.0}, {"a": 3.0}]


def test_the_two_alignments_after_the_second_source():
    hyps = [Hypothesis.of(t) for t in ("p t a", "b a")]
    zero = ProgressiveAligner(cost=ZeroOne()).build(hyps)
    graded = ProgressiveAligner(cost=DistanceCost(phone_distance)).build(hyps)
    assert [s.weights for s in zero.slots] == [{"p": 1.0, None: 1.0}, {"t": 1.0, "b": 1.0}, {"a": 2.0}]
    assert [s.weights for s in graded.slots] == [{"p": 1.0, "b": 1.0}, {"t": 1.0, None: 1.0}, {"a": 2.0}]


def test_the_phones_are_tokens_that_the_caller_splits():
    hyps = ["tʃ a w", "tʃ a", "dʒ a w"]
    net = ProgressiveAligner(cost=DistanceCost(lambda a, b: 0.0 if a == b else 0.5)).build(
        [Hypothesis.of(h.split()) for h in hyps])
    assert [s.weights for s in net.slots] == [{"tʃ": 2.0, "dʒ": 1.0}, {"a": 3.0}, {"w": 2.0, None: 1.0}]


# ---- determinism

def test_the_output_is_the_same_for_two_hash_seeds():
    outputs = []
    for hashseed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": str(ROOT)}
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('g2p_bench', {str(ROOT / 'bench' / 'g2p.py')!r})\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['g2p_bench'] = m; spec.loader.exec_module(m)\n"
            "from pyrover import ROVER, DistanceCost, ProgressiveAligner, Hypothesis\n"
            "refs, srcs = m.simulate(0)\n"
            "r = ROVER(cost=DistanceCost(m.feature_distance))\n"
            "for s in srcs[:40]:\n"
            "    print(r(s))\n"
            "    print(ProgressiveAligner(cost=DistanceCost(m.feature_distance)).build(Hypothesis.of(x) for x in s).pretty())\n"
        )
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1] and len(outputs[0]) > 1000


# ---- the simulation

def test_the_inventory_has_25_phones_and_each_phone_has_a_close_phone():
    assert len(g2p.PHONES) == 25 == len(set(g2p.PHONES))
    assert all(g2p.NEIGHBOURS[p] for p in g2p.PHONES)
    assert all(0 <= g2p.feature_distance(a, b) <= 1 and g2p.feature_distance(a, b) == g2p.feature_distance(b, a)
               for a in g2p.PHONES for b in g2p.PHONES)


def test_the_systems_make_the_stated_errors():
    references, sources = g2p.simulate(0)
    assert len(references) == 200 and all(3 <= len(r.split()) <= 8 for r in references)
    assert all(len(s) == 5 for s in sources)
    longer = sum(len(x.split()) - len(r.split()) for r, s in zip(references, sources) for x in s)
    assert abs(longer / (200 * 5 * 5.5)) < 0.03  # insertions and deletions at 3 % each cancel on average


@pytest.mark.parametrize("seed", [0, *(pytest.param(seed, marks=pytest.mark.slow) for seed in g2p.SEEDS[1:])])
def test_the_distance_cost_lowers_the_phone_error_rate_in_every_seed(seed):
    result = g2p.rows(seed)
    print({k: round(v["per"], 4) for k, v in result.items()}, flush=True)
    assert result["DistanceCost"]["per"] < result["ROVER()"]["per"]
    assert result["DistanceCost"]["delta"] < 0


# ---- the docs

def blocks(page, kind):
    return [part.split("```")[0] for part in page.split(f"```{kind}\n")[1:]]


@pytest.mark.parametrize("page", ["domains/g2p.md", "algorithms/DistanceCost.md"])
def test_the_examples_of_the_docs_print_the_output_that_the_page_shows(page, capsys):
    text = (ROOT / "docs" / page).read_text()
    code, shown = blocks(text, "python"), blocks(text, "text")
    if page == "domains/g2p.md":
        top, *code = code  # the first example shows its output in a comment
        assert_prints_its_comments(top)
    namespace, printed = {}, []
    for c in code:
        exec(c, namespace)
        if out := capsys.readouterr().out:
            printed.append(out)
    assert printed == shown
