"""Partial order alignment and its heaviest-link consensus. Expected values come from hand arithmetic or enumeration."""
from __future__ import annotations

import itertools
import random
from functools import lru_cache

import pytest

from pyrover.splitmerge import SplitMergeCost
from pyrover.costs import Cost
from pyrover import (
    Abstain, CharCost, Hypothesis, MemberGaps, POAligner, POAROVER, Protect, ROVER, TagPairROVER, TimeCost, Token, ZeroOne,
)
from pyrover.network import Network
from pyrover.poa import _Graph
from pyrover.stacked import StackedVoter


def network(*sources, **kwargs) -> Network:
    return POAligner(**kwargs).build([Hypothesis.of(s) for s in sources])


# ---- alignment ----------------------------------------------------------------------------------------------


class Uneven(ZeroOne):
    """A pair of unequal keys costs 5, an insertion 2 and a deletion 3, or 7 for the key "b"."""

    def match(self, tokens, slot, net):
        return 5.0 * super().match(tokens, slot, net)

    pair_row = Cost.pair_row

    def insert(self, token, net):
        return 2.0

    def delete(self, slot, net):
        return 7.0 if "b" in slot.weights else 3.0


COSTS = [(ZeroOne(), 1, 1, lambda key: 1), (Uneven(), 5, 2, lambda key: 7 if key == "b" else 3)]


def paths(graph, sources):
    """Every path of the graph of the first `sources` sources, as a tuple of nodes. The links come from the words of
    the sources and the cells of the nodes, not from the links that the graph stores."""
    before, ends = {}, set()
    for s in range(sources):
        node_of = {slot.cells[s]: node for node, slot in enumerate(graph.nodes) if s in slot.cells}
        last = None
        for i in range(len(graph.net.sources[s].tokens)):
            node = node_of[(i,)]
            before.setdefault(node, set()).add(last)
            last = node
        ends.add(last)

    def back(node):
        return [()] if node is None else [p + (node,) for b in before[node] for p in back(b)]
    return [p for end in ends for p in back(end)]


def edit_cost(tokens, keys, pair, insert, delete):
    """The lowest cost to align `tokens` with one linear path, by plain recursion."""
    @lru_cache(None)
    def cost(i, j):
        if i == len(tokens) and j == len(keys):
            return 0
        options = []
        if i < len(tokens):
            options.append(insert + cost(i + 1, j))
        if j < len(keys):
            options.append(delete(keys[j]) + cost(i, j + 1))
        if i < len(tokens) and j < len(keys):
            options.append((pair if tokens[i] != keys[j] else 0) + cost(i + 1, j + 1))
        return min(options)
    return cost(0, 0)


def cost_of(tokens, aligned, every, keys, pair, insert, delete):
    """The cost of an alignment: its pairs and insertions, and the deletions of the best path through its nodes."""
    used = [v for v in aligned if v is not None]
    cost = sum(insert if v is None else pair * (keys[v] != t) for t, v in zip(tokens, aligned))
    return cost + min(sum(delete(keys[v]) for v in path if v not in used)
                      for path in every if [v for v in path if v in used] == used)


@pytest.mark.parametrize("cost, pair, insert, delete", COSTS, ids=["ZeroOne", "Uneven"])
def test_each_alignment_has_the_lowest_cost_over_every_path_of_the_graph(cost, pair, insert, delete):
    words = ["".join(w) for n in range(5) for w in itertools.product("ab", repeat=n)]
    rng = random.Random(0)
    cases = [(a, b) for a in words for b in words]
    cases += [tuple(rng.choice(words) for _ in range(4)) for _ in range(300)]
    cases += [tuple("".join(rng.choices("abc", k=rng.randint(0, 5))) for _ in range(4)) for _ in range(300)]
    checked = branched = 0
    for case in cases:
        net = Network([Hypothesis.of(list(word)) for word in case])
        graph = _Graph(net)
        for s, word in enumerate(case):
            aligned = [None] * len(word)
            if s:
                aligned = graph.align(s, cost)
                keys = [next(iter(node.weights)) for node in graph.nodes]
                every = paths(graph, s)
                lowest = min(edit_cost(tuple(word), tuple(keys[v] for v in p), pair, insert, delete) for p in every)
                assert cost_of(word, aligned, every, keys, pair, insert, delete) == lowest, case[: s + 1]
                checked += 1
                branched += len(every) > 1
            graph.add(s, aligned)
            net.order += (s,)
    assert checked == 31 * 31 + 600 * 3 and branched > 500


def test_every_source_reads_back_and_every_slot_holds_all_sources():
    rng = random.Random(1)
    for _ in range(300):
        words = ["".join(rng.choices("abcd", k=rng.randint(0, 8))) for _ in range(5)]
        net = network(*map(list, words))
        for s, word in enumerate(words):
            assert [i for slot in net.slots for i in slot.cells[s]] == list(range(len(word))), words
        assert all(list(slot.cells) == [0, 1, 2, 3, 4] and any(slot.cells.values()) for slot in net.slots)


def test_aligned_tokens_that_differ_share_a_slot_and_an_equal_token_joins_its_own_node():
    # The y of source 2 is aligned to b, and the slot of b already has the y of source 1.
    net = network("a b c", "d y e", "a y c")
    assert net.pretty() == "a b c\nd y e\na y c"
    assert net.slots[1].weights == {"b": 1.0, "y": 2.0}
    assert ROVER(aligner=POAligner())(["a b c", "d y e", "a y c"]) == "a y c"


def test_a_repeated_pair_of_sources_adds_no_slot():
    assert network("a b c", "d y e", "a y c", "a b c", "d y e").pretty() == "a b c\nd y e\na y c\na b c\nd y e"


def test_a_skip_that_an_earlier_source_made_is_free_and_another_skip_is_not():
    # Source 1 skips b and c together. A source that skips only c pays for one deletion, as in a plain alignment:
    # "a b d" costs 1 on the path a b c d, and 1 (insert b) on the path a d. The path of the first source wins.
    assert network("a b c d", "a d", "a b d").pretty() == "a b c d\na * * d\na b * d"


def test_a_source_can_end_at_the_last_node_of_a_later_source():
    # The x of source 1 pairs with c, read from the end. "z x" costs 1 on the path a x of source 1, and 3 on a b c.
    assert network("a b c", "a x", "z x").pretty() == "a b c\na * x\nz * x"


def test_a_cost_sees_the_summed_weight_of_the_sources_of_a_node():
    seen = []

    class Record(ZeroOne):
        def delete(self, slot, net):
            seen.append(dict(slot.weights))
            return super().delete(slot, net)

    POAROVER(cost=Record(), weights=[2.0, 3.0, 1.0]).combine(["a", "a", "a"])
    assert seen == [{"a": 2.0}, {"a": 5.0}]


def test_on_a_tie_a_pair_goes_before_a_deletion_with_an_insertion():
    # c with a, then delete b, or delete a, then c with b: both cost 2.
    assert network("a b", "c").pretty() == "a b\n* c"


def test_on_a_tie_a_pair_goes_before_an_insertion():
    # The second or the first a of source 1 pairs with the node, and the other one is inserted. Read from the end,
    # the pair comes first.
    assert network("a", "a a").pretty() == "* a\na a"


def test_on_a_tie_the_earlier_predecessor_wins():
    # The z costs 1 as a pair with b, and 1 as an insertion between a and d. The node d has the predecessors b and a,
    # in the order of the sources that made them.
    assert network("a b d", "a d", "a z d").pretty() == "a b d\na * d\na z d"
    assert network("a d", "a b d", "a z d").pretty() == "a * * d\na b * d\na * z d"


def test_a_node_fuses_by_the_custom_key():
    net = network("The cat", "the cat", "THE dog", key=lambda values: str(values[0]).lower() if values else None)
    assert [slot.weights for slot in net.slots] == [{"the": 3.0}, {"cat": 2.0, "dog": 1.0}]
    assert POAROVER(key=lambda values: str(values[0]).lower() if values else None)(["b x", "B y", "b y"]) == "b y"


def test_a_shared_node_gives_a_timed_cost_all_its_sources():
    def x(start, end):
        return Hypothesis((Token("x", start, end),))

    # The third token costs 17 on the shared node: |8 - 2| + |18 - 7|. Without it, 5 for the deletion of the shortest
    # token of the node and 10 for the insertion are 15.
    assert network(x(0.0, 8.0), x(2.0, 7.0), x(8.0, 18.0), cost=TimeCost()).pretty() == "x *\nx *\n* x"
    # Against source 0 the third token costs 6 (more than 2 + 2 for a node of its own), against source 1 it costs 0.
    assert network(x(0.0, 8.0), x(6.0, 8.0), x(6.0, 8.0), cost=TimeCost()).pretty() == "x\nx\nx"


def test_a_graded_cost_puts_close_spellings_together():
    assert network("the cat sat", "cats sat", cost=CharCost()).pretty() == "the cat  sat\n*   cats sat"


@pytest.mark.parametrize("times", [(None, None), (1.0, None), (None, 2.0)])
def test_a_token_without_both_times_is_named(times):
    sources = [[Token("a", 0.0, 1.0)], [Token("a", 0.0, 1.0), Token("b", *times)]]
    with pytest.raises(ValueError, match=r"^source 1, token 1 \('b'\) has no times$"):
        POAROVER(cost=TimeCost()).combine(sources)


def test_refused_arguments():
    with pytest.raises(ValueError, match="span 1"):
        POAligner(cost=SplitMergeCost())
    with pytest.raises(TypeError, match="takes no order"):
        POAROVER(order="weight")
    with pytest.raises(TypeError, match="takes no aligner"):
        POAROVER(aligner=POAligner())
    with pytest.raises(TypeError, match="POAROVER takes no gaps"):
        POAROVER(gaps=MemberGaps(5))
    assert POAROVER(gaps=None, key=None)(["a"]) == "a"


def test_the_network_takes_member_gaps_with_the_plain_vote():
    # Sources 1 and 2 are silent in the slots 1 to 5, so only source 0 votes there.
    result = ROVER(aligner=POAligner(), gaps=MemberGaps(5)).combine(["a p q r s t c", "a c", "a c"])
    assert result.gaps == [(1, 1, 5), (2, 1, 5)]
    assert result.text == "a p q r s t c"


# ---- consensus ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sources, text", [
    (["a c", "a c", "a x y c"], "a c"),
    (["a c"] * 4 + ["a p q r s c"], "a c"),
    (["hello"] * 4 + ["so yes um well hello"], "hello"),
    (["hello"] * 4 + ["hello thanks for watching bye"], "hello"),
])
def test_a_long_insertion_of_one_source_does_not_beat_the_others(sources, text):
    for k in range(len(sources)):
        assert POAROVER()(sources[k:] + sources[:k]) == text


@pytest.mark.parametrize("sources, text, vote", [
    (["go home", "go hom", "go hone", "go houm", "go houme thanks for watching bye"],
     "go houme thanks for watching bye", "go home"),
    (["a b1 c", "a b2 c", "a b3 c", "a b4 c", "a p q r s c"], "a p q r s c", "a b1 c"),
])
def test_a_long_source_wins_when_all_sources_differ(sources, text, vote):
    # Each link after the first word has the weight of one source. The heavier path wins the tie, here the longest.
    for k in range(len(sources)):
        assert POAROVER()(sources[k:] + sources[:k]) == text
    assert ROVER()(sources) == vote


def test_a_token_that_is_not_equal_to_itself():
    nan = float("nan")
    assert POAROVER().combine([[nan, 1], [nan, 1], [2, 1]]).values[0] is nan
    assert [d.key for d in POAROVER().combine([[1, float("nan")], [1], [1]]).decisions] == [1, None]


def test_links_carry_the_source_weights():
    sources = ["a x c", "a x c", "a y c"]
    assert POAROVER()(sources) == "a x c"
    assert POAROVER(weights=[1, 1, 3])(sources) == "a y c"
    assert POAROVER(weights=[2.0, 5.0])(["a a a a", "b"]) == "b"  # the one link into the end from b weighs 5


def test_a_node_keeps_its_heaviest_link_and_not_the_heaviest_path():
    # Into c: 3 from b, 4 from a. The path a b c has the higher sum, 7 + 3 + 3 against 7 + 4.
    assert POAROVER(weights=[3, 4])(["a b c", "a c"]) == "a c"


def test_a_tie_of_links_goes_to_the_heavier_path_then_to_the_first_source():
    # Into c: 1 from a and 1 from x. The path to x weighs 2 + 1, the path to a weighs 2.
    assert POAROVER()(["a c", "a x c"]) == "a x c"
    assert POAROVER()(["a", "b"]) == "a"
    assert POAROVER()(["b", "a"]) == "b"
    assert POAROVER()(["a p c", "a q c"]) == "a p c"
    assert POAROVER()(["a q c", "a p c"]) == "a q c"


@pytest.mark.parametrize("sources, text", [([], ""), ([""], ""), (["a b"], "a b"), (["", "", "a"], ""), (["", "a", "a"], "a")])
def test_few_sources_and_silent_sources(sources, text):
    assert POAROVER()(sources) == text


def test_a_token_that_the_key_maps_to_null_is_no_node_of_the_path():
    def key(values):
        return None if values in ((), ("uh",)) else values[0]

    # The link from a to b weighs 4, over uh and direct. The link from x to b weighs 3.
    assert POAROVER(key=key, weights=[2, 2, 3])(["a uh b", "a b", "a x b"]) == "a b"


def test_the_choice_against_the_vote_has_a_flag_and_the_vote_keeps_its_rank():
    # Slot 1 holds b, y and y. The links into c are b (1) and y (1), and both paths weigh 3: the first source wins.
    decision = POAROVER().combine(["a b c", "d y e", "a y c"]).decisions[1]
    assert (decision.key, decision.flags) == ("b", {"poa_choice"})
    assert [(c.key, c.weight) for c in decision.candidates] == [("y", 2.0), ("b", 1.0)]
    assert decision.margin == pytest.approx(1 / 3 - 2 / 3)
    assert all("poa_choice" not in d.flags for d in POAROVER().combine(["a b", "a b", "a c"]).decisions)


@pytest.mark.parametrize("policy, flag, key", [
    (Abstain(0.6), "abstained", None),
    (Protect({"x": {"b"}}, "keep_anchor", anchor=1), "kept_anchor", "y"),
])
def test_a_policy_that_replaces_the_winner_removes_the_flag(policy, flag, key):
    decision = POAROVER(policies=[policy]).combine(["a b c", "d y e", "a y c"]).decisions[1]
    assert flag in decision.flags and "poa_choice" not in decision.flags
    assert decision.tokens[0].value == (key or "<?>")


def test_the_path_follows_a_changed_network():
    rover = POAROVER()
    net = rover.align(["a x c", "a c", "a x c", "a c", "a c"])
    assert rover.vote(net).text == "a c"
    net.remove(1)
    net.remove(3)
    assert rover.vote(net).text == "a x c"  # 2 sources with x against 1
    net.remove(0)
    net.remove(2)
    assert (rover.vote(net).text, net.pretty()) == ("a c", "a c")


def test_the_path_of_a_network_of_another_aligner():
    assert POAROVER().vote(ROVER().align(["a c", "a c", "a x y c"])).text == "a c"


def test_a_slot_takes_the_vote_winner_when_the_voter_removed_the_word_of_the_path():
    # the tags A and B always have the reference C, so C is the only candidate of slot 0; both sources give X in slot 1
    fitted = TagPairROVER().fit([[["A", "X"], ["B", "X"]]], [["C", "X"]])
    result = POAROVER(voter=StackedVoter(fitted)).combine([["A", "X"], ["B", "X"]])
    assert [(d.key, d.flags) for d in result.decisions] == [("C", {"unproposed"}), ("X", set())]
