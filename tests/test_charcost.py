from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyrover import ROVER, CharCost, CrowdKitROVER, Hypothesis, ProgressiveAligner, SplitMergeROVER, Token, ZeroOne
from pyrover.network import Network, Slot
from pyrover.edits import spelling_distance
from test_order import member_order_rows, permutations_of

GOLDEN = [
    json.loads(line)
    for line in (Path(__file__).parent.parent / "bench" / "golden_weighted_crowdkit.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize(
    "a, b, want",
    [
        ("casa", "casa", 0.0),
        ("casa", "cosa", 1 / 4),  # one substitution, longer length 4
        ("margarita", "margherita", 2 / 10),  # a to h, then an inserted e; longer length 10
        ("", "casa", 1.0),
        ("casa", "", 1.0),
        ("", "", 0.0),
        ("sole", "luna", 1.0),  # four substitutions
        ("ab", "ba", 1.0),  # two substitutions, no transposition move
    ],
)
def test_distance(a, b, want):
    assert spelling_distance(a, b) == want


def slots_of(*candidate_lists):
    """A network whose slots hold the given keys (None is the null candidate), one slot per list."""
    net = Network([])
    net.slots = [Slot(weights={k: 1.0 for k in keys}) for keys in candidate_lists]
    return net


def match(word, keys, scale=2.0):
    net = slots_of(keys)
    return CharCost(scale).match((Token(word),), net.slots[0], net)


def test_match_null_only_slot_costs_scale():
    assert match("casa", [None]) == 2.0
    assert match("casa", [None], scale=3.0) == 3.0


def test_match_key_in_slot_is_zero():
    assert match("casa", ["casa"]) == 0.0
    assert match("casa", [None, "casa", "sole"]) == 0.0


def test_match_takes_the_closest_candidate():
    # casa to cosa is 1/4, casa to sole is 1; the null candidate is not a word
    assert match("casa", ["cosa", "sole", None]) == 2.0 * 0.25
    assert match("casa", ["sole", "luna"]) == 2.0 * 0.75  # casa to luna: three substitutions of four


def test_other_moves_are_zero_one():
    net = slots_of([None, "a"], ["b"])
    cost = CharCost()
    assert cost.insert(Token("a"), net) == 1.0
    assert cost.delete(net.slots[0], net) == 0.0
    assert cost.delete(net.slots[1], net) == 1.0
    assert cost.span == 1
    assert cost.match((Token("a"), Token("b")), net.slots[0], net) is None
    assert cost.split(Token("a"), tuple(net.slots), net) is None


def test_pair_row_equals_match():
    net = slots_of(["cosa"], [None], ["casa", "sole"], ["luna", None])
    cost = CharCost()
    token = Token("casa")
    assert cost.pair_row(token, net.slots, net) == [cost.match((token,), s, net) for s in net.slots]
    assert cost.pair_row(token, net.slots, net) == [0.5, 2.0, 0.0, 1.5]


def test_scale_must_not_be_negative():
    with pytest.raises(ValueError):
        CharCost(-1)


def test_match_is_zero_exactly_where_zeroone_is():
    net = slots_of(["a"], ["b", None], [None])
    for word in ("a", "b", "c"):
        for slot in net.slots:
            zero = ZeroOne().match((Token(word),), slot, net) == 0.0
            assert (CharCost().match((Token(word),), slot, net) == 0.0) == zero


# "strada bella destra" against "strada destra lunga", the second merged into a network of the first.
# ZeroOne: pair strada 0, then either
#   substitute bella/destra and destra/lunga: 1 + 1 = 2   (the tie goes to the pair)
#   delete bella, pair destra, insert lunga:  1 + 0 + 1 = 2
# so the two words unlike each other share a slot.
# CharCost: bella/destra is 4/6 * 2, destra/lunga is 5/6 * 2, so the substitutions cost 3.0 and the
# deletion plus the insertion still cost 2.0; the path with the gaps wins.
def test_unlike_words_do_not_share_a_slot():
    texts = ["strada bella destra", "strada destra lunga"]
    zero = ProgressiveAligner(cost=ZeroOne()).build([Hypothesis.of(t) for t in texts])
    char = ProgressiveAligner(cost=CharCost()).build([Hypothesis.of(t) for t in texts])
    assert [s.weights for s in zero.slots] == [
        {"strada": 2.0}, {"bella": 1.0, "destra": 1.0}, {"destra": 1.0, "lunga": 1.0}]
    assert [s.weights for s in char.slots] == [
        {"strada": 2.0}, {"bella": 1.0, None: 1.0}, {"destra": 2.0}, {None: 1.0, "lunga": 1.0}]


def test_close_spellings_still_pair():
    net = ProgressiveAligner(cost=CharCost()).build([Hypothesis.of(t) for t in ("la casa blu", "la cosa blu")])
    assert [s.weights for s in net.slots] == [{"la": 2.0}, {"casa": 1.0, "cosa": 1.0}, {"blu": 2.0}]


def test_anchors_stay_valid():
    words = [f"w{i}" for i in range(40)]
    reference, noisy = words, words[:10] + ["zzz"] + words[11:]
    aligner = ProgressiveAligner(cost=CharCost(), anchor=3, exact_cells=100)
    net = aligner.build([Hypothesis.of(reference), Hypothesis.of(noisy)])
    assert [s.weights for s in net.slots][:10] == [{w: 2.0} for w in words[:10]]
    assert net.slots[10].weights == {"w10": 1.0, "zzz": 1.0}


def test_cost_reaches_the_aligner():
    cost = CharCost()
    assert ROVER(cost=cost).aligner.cost is cost
    assert CrowdKitROVER(cost=cost).aligner.cost is cost
    assert CrowdKitROVER(cost=cost).aligner.boundary == "unit"
    assert isinstance(ROVER().aligner.cost, ZeroOne)
    assert isinstance(CrowdKitROVER().aligner.cost, ZeroOne)
    with pytest.raises(ValueError):
        ROVER(aligner=ProgressiveAligner(), cost=cost)


def test_golden_rows_with_the_default_cost_are_unchanged():
    assert len(GOLDEN) == 52
    for row in GOLDEN:
        members = row["members"]
        rover = CrowdKitROVER(
            weights=[m["weight"] for m in members], keep_empty=True,
            null_penalty=row["params"]["null_penalty"], mbr=row["params"]["mbr"],
        )
        assert rover.combine([m["text"] for m in members]).text == row["output"], row["id"]


def outputs(row, order):
    members = json.loads(row["members"])
    rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, order=order, cost=CharCost())
    seen = set()
    for perm in permutations_of(len(members)):
        hyps = [Hypothesis.of(members[i]["text"], source=members[i]["system"], weight=members[i]["weight"])
                for i in perm]
        seen.add(rover.vote(rover.aligner.build(hyps)).text)
    return seen


ROWS = member_order_rows()


@pytest.mark.parametrize("order", ["canonical", "centroid"])
@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_member_order_invariant_with_charcost(row, order):
    assert len(outputs(row, order)) == 1


@pytest.mark.parametrize("order", ["canonical", "centroid"])
@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_member_order_wanted_output_with_charcost(row, order):
    assert outputs(row, order) == {row["wanted_output"]}


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf"), -1, -0.5])
def test_scale_must_be_finite_and_not_negative(scale):
    with pytest.raises(ValueError):
        CharCost(scale)


def test_scale_zero_is_allowed():
    assert CharCost(0).scale == 0


def test_pair_row_of_a_subclass_that_changes_match_uses_match():
    class AlwaysZero(CharCost):
        def match(self, tokens, slot, net):
            return 0.0 if len(tokens) == 1 else None

    net = ProgressiveAligner(cost=AlwaysZero()).build([Hypothesis.of("a b c"), Hypothesis.of("x y z")])
    assert [s.weights for s in net.slots] == [{"a": 1.0, "x": 1.0}, {"b": 1.0, "y": 1.0}, {"c": 1.0, "z": 1.0}]


def test_distance_uses_the_key_text_of_the_token():
    net = Network([], key=lambda values: values[0].lower() if values else None)
    net.slots = [Slot(weights={"cosa": 1.0})]
    cost = CharCost()
    assert cost.match((Token("CASA"),), net.slots[0], net) == cost.match((Token("casa"),), net.slots[0], net) == 0.5
    assert cost.pair_row(Token("CASA"), net.slots, net) == [0.5]


def test_split_merge_aligner_has_its_own_cost():
    with pytest.raises(ValueError, match="own cost"):
        SplitMergeROVER(align21=True, cost=CharCost())
    assert SplitMergeROVER(align21=False, cost=CharCost()).aligner.cost.scale == 2.0
