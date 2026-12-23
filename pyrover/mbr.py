from __future__ import annotations

from collections.abc import Hashable, Sequence

from pyrover.nbest import NBestList, NBestROVER
from pyrover.network import Network, Slot
from pyrover.rover import ROVER
from pyrover.tokens import Hypothesis, _source_list
from pyrover.voting import _add, total_weight

__all__ = ["MBRAligner", "MBRDecoding"]

TIE = 1e-12  # a share of the total weight: a smaller gain is the rounding of a sum
PAIR, SKIP, NULL = range(3)  # the three lines of the minimum in Fig. 4 and 5


class MBRAligner:
    """The alignment of every source with the word sequence R that the loop of Xu et al. 2011, Fig. 6, ends with.

    Each source is one path, and its weight is the probability of the path. The first R is the source of the highest
    weight. Each round takes the heaviest candidate at each position of R. A null position stands before, between and
    after the words of R, so that a round can insert a word."""

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        network = Network(hypotheses)
        if not network.sources:
            return network
        network.order = tuple(range(len(network.sources)))
        values = [[t.value for t in h.tokens] for h in network.sources]
        words = values[max(network.order, key=network.weight)]
        while True:
            symbols = [None]
            for word in words:
                symbols += [word, None]
            places = [_place(v, symbols) for v in values]
            network.slots = _slots(places, len(symbols))
            network._reweigh()
            winners = [max(slot.weights, key=slot.weights.get) for slot in network.slots]
            gain = _add(slot.weights[w] - slot.weights.get(s, 0.0) for slot, w, s in zip(network.slots, winners, symbols))
            if gain <= TIE * total_weight(network):
                break
            words = [w for w in winners if w is not None]
        network.slots = _with_skipped(network.slots, places)
        network._reweigh()
        return network


def _place(values: list, symbols: list[Hashable]) -> list[tuple[int, int]]:
    """For each token, (PAIR, the position that it takes) or (SKIP, the number of positions before it).

    This is Fig. 5 for a lattice with one path. The paper adds a small constant to the cost of a skip. Here an edit
    costs more than all skips together, which is the same order for each small constant.

    A value matches a position as a key of a `dict` does, by identity or `==`. So a NaN object matches itself, as it
    does in the vote, and the loop of `build` gains in each round and ends."""
    edit = len(values) + 1
    costs = [0]
    for s in symbols:
        costs.append(costs[-1] + edit * (s is not None))
    moves = []
    for value in values:
        before, costs, row = costs, [costs[0] + edit + 1], [SKIP]
        for q, s in enumerate(symbols):
            options = before[q] + edit * (value is not s and value != s), before[q + 1] + edit + 1, costs[q] + edit * (s is not None)
            costs.append(min(options))
            row.append(options.index(costs[-1]))  # the first line wins a tie (Eq. A.17)
        moves.append(row)
    q, places = len(symbols), []
    for row in reversed(moves):
        while row[q] == NULL:
            q -= 1
        move = row[q]
        q -= move == PAIR
        places.append((move, q))
    return places[::-1]


def _slots(places: list[list[tuple[int, int]]], count: int) -> list[Slot]:
    """One slot for each position, with the tokens that take it."""
    slots = [Slot({s: () for s in range(len(places))}) for _ in range(count)]
    for s, of_source in enumerate(places):
        for i, (move, q) in enumerate(of_source):
            if move == PAIR:
                slots[q].cells[s] = (i,)
    return slots


def _with_skipped(slots: list[Slot], places: list[list[tuple[int, int]]]) -> list[Slot]:
    """The slots that hold a token, and one more slot for each token that takes no position.

    Such a token has at most half of the weight, and the null of the other sources wins its slot."""
    before: list[list[Slot]] = [[] for _ in range(len(slots) + 1)]
    for s, of_source in enumerate(places):
        for i, (move, q) in enumerate(of_source):
            if move == SKIP:
                before[q].append(Slot({t: (i,) if t == s else () for t in range(len(places))}))
    out = before[0]
    for slot, skipped in zip(slots, before[1:]):
        out += [slot, *skipped] if any(slot.cells.values()) else skipped
    return out


class MBRDecoding(NBestROVER):
    """The system combination of Xu et al. 2011 (section 7.4) for word sequences or N-best lists: a word sequence with a
    low expected edit distance to all sources. It need not be one of the sources."""

    def __init__(self, weights: Sequence[float] | None = None, **rover_kwargs):
        for name in ("aligner", "order", "cost", "gaps"):
            if name in rover_kwargs:
                raise TypeError(f"MBRDecoding takes no {name}: its loop aligns and votes")
        super().__init__(weights, aligner=MBRAligner(), **rover_kwargs)

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        hyps = _source_list(hyps)
        lists = sum(isinstance(h, NBestList) for h in hyps)
        if lists and lists < len(hyps):
            raise TypeError(f"{lists} of {len(hyps)} sources are NBestList objects: give all systems as lists, or none")
        return super().align(hyps, weights) if lists else ROVER.align(self, hyps, weights)
