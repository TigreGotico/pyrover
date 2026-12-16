from __future__ import annotations

import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from pyrover.costs import Cost, ZeroOne
from pyrover.network import Network, default_key
from pyrover.tokens import Hypothesis


@dataclass(frozen=True, slots=True)
class Step:
    items: tuple[int, int]  # half-open range of token indexes in the new source
    slots: tuple[int, int]  # half-open range of slot indexes before the merge


PREFER = ("pair", "delete", "insert", "merge", "split")


def _moves(i, j, tokens, slots, cost, net, best):
    """Every allowed move into cell (i, j) as (kind, n, total), merge and split by n ascending."""
    if i and j:
        c = cost.match((tokens[i - 1],), slots[j - 1], net)
        if c is not None:
            yield "pair", 1, best[i - 1][j - 1] + c
        for k in range(2, min(cost.span, i) + 1):
            c = cost.match(tuple(tokens[i - k : i]), slots[j - 1], net)
            if c is not None:
                yield "merge", k, best[i - k][j - 1] + c
        for k in range(2, min(cost.span, j) + 1):
            c = cost.split(tokens[i - 1], tuple(slots[j - k : j]), net)
            if c is not None:
                yield "split", k, best[i - 1][j - k] + c
    if i:
        yield "insert", 1, best[i - 1][j] + cost.insert(tokens[i - 1], net)
    if j:
        yield "delete", 1, best[i][j - 1] + cost.delete(slots[j - 1], net)


BOUNDARIES = ("cumulative", "unit")


def align(
    tokens, slots, cost: Cost, net: Network, prefer=PREFER, boundary: str = "cumulative"
) -> list[Step]:
    """Lowest-cost alignment of `tokens` against `slots` (contract 4.2). Costs must be pure functions:
    the backtrace recomputes them and compares totals with ==."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"unknown boundary {boundary!r}; allowed: {', '.join(BOUNDARIES)}")
    unknown = [k for k in prefer if k not in PREFER]
    if unknown:
        raise ValueError(f"unknown move {unknown[0]!r} in prefer; allowed: {', '.join(PREFER)}")
    n, m = len(tokens), len(slots)
    best = [array("d", [math.inf]) * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n + 1):
        row = best[i]
        for j in range(m + 1):
            if boundary == "unit" and (not i or not j):
                row[j] = float(i + j)
            elif i or j:
                row[j] = min(total for _, _, total in _moves(i, j, tokens, slots, cost, net, best))

    steps = []
    i, j = n, m
    while i or j:
        if boundary == "unit" and (not i or not j):
            steps.append(Step((i, i), (j - 1, j)) if not i else Step((i - 1, i), (j, j)))
            i, j = (i, j - 1) if not i else (i - 1, j)
            continue
        found = list(_moves(i, j, tokens, slots, cost, net, best))
        choice = next(
            ((kind, k) for wanted in prefer for kind, k, total in found
             if kind == wanted and total == best[i][j]),
            None,
        )
        if choice is None:
            raise ValueError(f"prefer={prefer!r} has no move that reaches cell ({i}, {j})")
        kind, k = choice
        if kind == "pair":
            steps.append(Step((i - 1, i), (j - 1, j)))
            i, j = i - 1, j - 1
        elif kind == "merge":
            steps.append(Step((i - k, i), (j - 1, j)))
            i, j = i - k, j - 1
        elif kind == "split":
            steps.append(Step((i - 1, i), (j - k, j)))
            i, j = i - 1, j - k
        elif kind == "insert":
            steps.append(Step((i - 1, i), (j, j)))
            i -= 1
        else:
            steps.append(Step((i, i), (j - 1, j)))
            j -= 1
    steps.reverse()
    return steps


class ProgressiveAligner:
    def __init__(self, cost: Cost | None = None, order="given", prefer=PREFER, key=None,
                 boundary: str = "cumulative"):
        if order in ("canonical", "centroid"):
            raise NotImplementedError(f"order={order!r} is not available yet")
        if not (callable(order) or order in ("given", "weight")):
            raise ValueError(f"unknown order {order!r}")
        self.cost = cost or ZeroOne()
        self.order = order
        self.prefer = prefer
        self.key = key or default_key
        if boundary not in BOUNDARIES:
            raise ValueError(f"unknown boundary {boundary!r}; allowed: {', '.join(BOUNDARIES)}")
        self.boundary = boundary

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = Network(hypotheses, self.key)
        for k, s in enumerate(self._merge_order(net.sources)):
            if k == 0:
                net.seed(s)
            else:
                steps = align(net.sources[s].tokens, net.slots, self.cost, net, self.prefer, self.boundary)
                net.merge(s, steps)
        return net

    def _merge_order(self, hypotheses) -> list[int]:
        indexes = list(range(len(hypotheses)))
        if self.order == "given":
            return indexes
        if self.order == "weight":
            return sorted(indexes, key=lambda i: -hypotheses[i].weight)
        order = list(self.order(hypotheses))
        if sorted(order) != indexes:
            raise ValueError("order must return a permutation of the source indexes")
        return order
