"""Partial order alignment (Lee, Grasso and Sharlow 2002) and the heaviest-link consensus (Lee 2003).

Written from the text of the papers and from published descriptions. No code of the POA program is used.
"""
from __future__ import annotations

import heapq
from array import array
from collections.abc import Hashable, Sequence

from pyrover.costs import Cost, UntimedToken, ZeroOne
from pyrover.network import Network, Slot, default_key
from pyrover.rover import ROVER
from pyrover.tokens import Hypothesis

_START = -1
_INSERT = -1


class _Graph:
    """The partial order graph of the sources merged so far. Nodes that are aligned to each other share a column."""

    def __init__(self, net: Network):
        self.net = net
        self.nodes: list[Slot] = []  # for each node, the sources that pass through it
        self.column: list[int] = []  # node -> column
        self.members: list[dict[Hashable, int]] = []  # column -> key -> node
        self.before: list[list[int]] = []  # node -> predecessors, in the order of their first source
        self.ends: list[int] = []  # the last node of each path

    def column_order(self) -> list[int]:
        """The columns in topological order. The smallest column number goes first when two are free."""
        after: list[set[int]] = [set() for _ in self.members]
        for node, before in enumerate(self.before):
            for b in before:
                if b != _START:
                    after[self.column[b]].add(self.column[node])
        waiting = [0] * len(self.members)
        for columns in after:
            for c in columns:
                waiting[c] += 1
        ready = [c for c, n in enumerate(waiting) if n == 0]
        order = []
        while ready:
            column = heapq.heappop(ready)
            order.append(column)
            for c in after[column]:
                waiting[c] -= 1
                if waiting[c] == 0:
                    heapq.heappush(ready, c)
        return order

    def align(self, source: int, cost: Cost) -> list[int | None]:
        """The node that each token of `source` is aligned to, or None for an inserted token.

        `D[i][v]` is the lowest cost to align the first `i` tokens with a path that ends at node `v`. Each move
        looks at every predecessor of `v`. On a tie a pair goes before a deletion, a deletion before an
        insertion, and an earlier predecessor before a later one.
        """
        net, tokens = self.net, self.net.sources[source].tokens
        order = [v for c in self.column_order() for v in self.members[c].values()]
        place = {_START: 0} | {v: j for j, v in enumerate(order, 1)}
        slots = [self.nodes[v] for v in order]
        before = [[place[b] for b in self.before[v]] for v in order]
        deletes = [cost.delete(slot, net) for slot in slots]

        # A move is -1 for an insertion, 2 * p for a pair and 2 * p + 1 for a deletion from predecessor place p.
        row = [0.0]
        moves = array("i", [0])
        for ps, delete in zip(before, deletes):
            p = min(ps, key=row.__getitem__)
            moves.append(2 * p + 1)
            row.append(row[p] + delete)
        table = [moves]
        for token in tokens:
            insert = cost.insert(token, net)
            last, row = row, [row[0] + insert]
            moves = array("i", [_INSERT])
            for ps, pair, delete, above in zip(before, cost.pair_row(token, slots, net), deletes, last[1:]):
                if len(ps) == 1:
                    p = q = ps[0]
                else:
                    p, q = min(ps, key=last.__getitem__), min(ps, key=row.__getitem__)
                best, move = row[q] + delete, 2 * q + 1
                if pair is not None and last[p] + pair <= best:
                    best, move = last[p] + pair, 2 * p
                if above + insert < best:
                    best, move = above + insert, _INSERT
                row.append(best)
                moves.append(move)
            table.append(moves)

        aligned: list[int | None] = [None] * len(tokens)
        i, j = len(tokens), min((place[v] for v in self.ends), key=row.__getitem__)
        while i or j:
            move = table[i][j]
            if move == _INSERT:
                i -= 1
                continue
            if move % 2 == 0:
                i -= 1
                aligned[i] = order[j - 1]
            j = move // 2
        return aligned

    def add(self, source: int, aligned: list[int | None]) -> None:
        """Fuse each token with the node of its key in the column it is aligned to, or add a node there."""
        last = _START
        weight = self.net.weight(source)
        for index, (token, target) in enumerate(zip(self.net.sources[source].tokens, aligned)):
            key = self.net.key((token.value,))
            if target is None:
                column = len(self.members)
                self.members.append({})
            else:
                column = self.column[target]
            node = self.members[column].get(key)
            if node is None:
                node = self.members[column][key] = len(self.nodes)
                self.nodes.append(Slot({}, {key: 0.0}))
                self.column.append(column)
                self.before.append([])
            self.nodes[node].cells[source] = (index,)
            self.nodes[node].weights[key] += weight
            if last not in self.before[node]:
                self.before[node].append(last)
            last = node
        if last not in self.ends:
            self.ends.append(last)

    def slots(self) -> list[Slot]:
        """One slot for each column."""
        slots = []
        for column in self.column_order():
            cells = {s: () for s in self.net.order}
            for node in self.members[column].values():
                cells.update(self.nodes[node].cells)
            slots.append(Slot(cells))
        return slots


class POAligner:
    """Align the sources one by one to a partial order graph (Lee, Grasso and Sharlow 2002).

    `cost` must have `span` 1, because a node holds one token. A cost sees a node as a `Slot` that holds only
    the sources that pass through the node.
    """

    def __init__(self, cost: Cost | None = None, key=None):
        self.cost = cost or ZeroOne()
        if self.cost.span != 1:
            raise ValueError("POAligner needs a cost with span 1: a graph node holds one token")
        self.key = key or default_key

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = Network(hypotheses, self.key)
        graph = _Graph(net)
        for source, hypothesis in enumerate(net.sources):
            try:
                aligned = graph.align(source, self.cost) if source else [None] * len(hypothesis.tokens)
            except UntimedToken as error:
                i, token = next((i, t) for i, t in enumerate(hypothesis.tokens) if t.start is None or t.end is None)
                raise ValueError(f"source {source}, token {i} ({token.value!r}) has no times") from error
            graph.add(source, aligned)
            net.order += (source,)
        net.slots = graph.slots()
        net._reweigh()
        return net


def _heaviest_links(network: Network) -> list[Hashable]:
    """The key of the consensus in each slot, None where the consensus has no token.

    A node is a (slot, key) pair, and a link joins two nodes that are neighbours in a source. Its weight is the
    summed weight of those sources. Each node keeps its heaviest incoming link, and on a tie the one with the
    heavier path behind it. The consensus follows the kept links back from the end.
    """
    start, end = (-1, None), (len(network.slots), None)
    links: dict[tuple, dict[tuple, float]] = {end: {}}
    for s in network.order:
        last = start
        for j in range(len(network.slots)):
            key = network.key(network.values(j, s))
            if key is not None:
                into = links.setdefault((j, key), {})
                into[last] = into.get(last, 0.0) + network.weight(s)
                last = j, key
        links[end][last] = links[end].get(last, 0.0) + network.weight(s)
    keys: list[Hashable] = [None] * len(network.slots)
    if not network.order:
        return keys
    score, kept = {start: 0.0}, {}
    for node in sorted(links, key=lambda node: node[0]):
        into = links[node]
        best = kept[node] = max(into, key=lambda before: (into[before], score[before]))
        score[node] = score[best] + into[best]
    node = kept[end]
    while node != start:
        keys[node[0]] = node[1]
        node = kept[node]
    return keys


class POAROVER(ROVER):
    """`ROVER` on a partial order graph, with the heaviest-link path as the output.

    The vote ranks the candidates of each slot and sets their scores. The path chooses the winner: its token,
    or the null candidate in a slot that the path skips.
    """

    choice_flag = "poa_choice"

    def __init__(self, *, cost: Cost | None = None, key=None, **kwargs):
        for name in ("order", "aligner"):
            if name in kwargs:
                raise TypeError(f"POAROVER builds its aligner and takes no {name}")
        if kwargs.get("gaps") is not None:
            raise ValueError("POAROVER takes no gaps: its output is a path, not a vote in each slot; "
                             "use ROVER(aligner=POAligner(), gaps=...)")
        super().__init__(aligner=POAligner(cost, key), **kwargs)

    def _choose(self, ranked_by_slot, network):
        # A dict finds a key that is not equal to itself, such as NaN.
        return [{c.key: c for c in ranked}[key] for ranked, key in zip(ranked_by_slot, _heaviest_links(network))]
