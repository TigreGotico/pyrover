from __future__ import annotations

import math
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product

from pyrover.costs import Cost, UntimedSource, UntimedToken, ZeroOne
from pyrover.metrics import edit_counts, sum_of_pairs
from pyrover.network import Network, Slot, Span, default_key
from pyrover.tokens import Hypothesis

__all__ = ["IterativeAligner", "PREFER", "PositionalAligner", "ProgressiveAligner", "StarAligner", "Step", "TreeAligner",
           "align"]


@dataclass(frozen=True, slots=True)
class Step:
    items: tuple[int, int]  # half-open range of token indexes in the new source
    slots: tuple[int, int]  # half-open range of slot indexes before the merge


PREFER = ("pair", "delete", "insert", "merge", "split")
MOST_EQUAL = "most_equal"  # a value of `prefer`: the most pairs with an equal key, then the order of PREFER


def _moves(i, j, tokens, slots, cost, net, best):
    """Every allowed move into cell (i, j) as (kind, tokens taken, slots taken, total), merge and split by n ascending."""
    if i and j:
        c = cost.match((tokens[i - 1],), slots[j - 1], net)
        if c is not None:
            yield "pair", 1, 1, best[i - 1][j - 1] + c
        for k in range(2, min(cost.span, i) + 1):
            c = cost.match(tuple(tokens[i - k : i]), slots[j - 1], net)
            if c is not None:
                yield "merge", k, 1, best[i - k][j - 1] + c
        for k in range(2, min(cost.span, j) + 1):
            c = cost.split(tokens[i - 1], tuple(slots[j - k : j]), net)
            if c is not None:
                yield "split", 1, k, best[i - 1][j - k] + c
    if i:
        yield "insert", 1, 0, best[i - 1][j] + cost.insert(tokens[i - 1], net)
    if j:
        yield "delete", 0, 1, best[i][j - 1] + cost.delete(slots[j - 1], net)


BOUNDARIES = ("cumulative", "unit")


class _Band:
    """One row of a banded table, cells `lo` to `lo + len(v) - 1`; other cells cost infinity."""

    __slots__ = ("lo", "v")

    def __init__(self, lo):
        self.lo = lo
        self.v = array("d")

    def __getitem__(self, j):
        k = j - self.lo
        return self.v[k] if 0 <= k < len(self.v) else math.inf

    def window(self, first, last):
        """Cells `first` to `last` as a list, with infinity outside the band."""
        lo, hi = self.lo, self.lo + len(self.v) - 1
        a, b = max(first, lo), min(last, hi)
        if a > b:
            return [math.inf] * (last - first + 1)
        return [math.inf] * (a - first) + self.v[a - lo : b - lo + 1].tolist() + [math.inf] * (last - b)


def _fill_generic(tokens, slots, cost, net, boundary, best):
    n, m = len(tokens), len(slots)
    for i in range(n + 1):
        row = best[i]
        for j in range(m + 1):
            if boundary == "unit" and (not i or not j):
                row[j] = float(i + j)
            elif i or j:
                row[j] = min(total for *_, total in _moves(i, j, tokens, slots, cost, net, best))


def _fill_pairs(tokens, slots, cost, net, boundary, best):
    """Same table as `_fill_generic` for costs with span 1: no generator, one-sided costs precomputed."""
    n, m = len(tokens), len(slots)
    ins = [cost.insert(t, net) for t in tokens]
    dele = [cost.delete(s, net) for s in slots]
    unit = boundary == "unit"
    row = best[0]
    row[0] = 0.0
    for j in range(1, m + 1):
        row[j] = float(j) if unit else row[j - 1] + dele[j - 1]
    for i in range(1, n + 1):
        prev = best[i - 1]
        left = float(i) if unit else prev[0] + ins[i - 1]
        row = array("d", [left])
        ic = ins[i - 1]
        for diag, up, c, dl in zip(prev, prev[1:], cost.pair_row(tokens[i - 1], slots, net), dele):
            low = up + ic
            x = left + dl
            if x < low:
                low = x
            if c is not None:
                x = diag + c
                if x < low:
                    low = x
            left = low
            row.append(low)
        best[i] = row


def _optimal_moves(i, j, tokens, slots, cost, net, prefer, boundary, best):
    """The moves (kind, tokens taken, slots taken) that reach cell (i, j) at its cost, in the order of `prefer`."""
    if boundary == "unit" and (not i or not j):
        return [("delete", 0, 1) if not i else ("insert", 1, 0)]
    lowest = best[i][j]
    found = [(kind, di, dj) for kind, di, dj, total in _moves(i, j, tokens, slots, cost, net, best) if total == lowest]
    return [move for wanted in prefer for move in found if move[0] == wanted]


def _most_equal(tokens, slots, net, span, moves):
    """Row by row, the cells that an alignment of the lowest cost can use, as {slot index: move}: the move with
    the most equal pairs behind it."""
    rows = [{} for _ in range(len(tokens) + 1)]
    rows[-1][len(slots)] = ()
    shared = {}  # one copy of each tuple of moves: a table can have millions of cells
    for i in reversed(range(len(rows))):
        waiting = list(rows[i])
        while waiting:
            j = waiting.pop()
            found = tuple(moves(i, j)) if i or j else ()
            rows[i][j] = shared.setdefault(found, found)
            for _, di, dj in found:
                if j - dj not in rows[i - di]:
                    rows[i - di][j - dj] = ()
                    if not di:
                        waiting.append(j - dj)
    equal = []
    for i, row in enumerate(rows):
        equal.append({})
        key = net.key((tokens[i - 1].value,)) if i else None
        for j in sorted(row):
            counts = [equal[i - di][j - dj] + (kind == "pair" and key in slots[j - 1].weights) for kind, di, dj in row[j]]
            equal[i][j] = max(counts, default=0)
            row[j] = row[j][counts.index(equal[i][j])] if counts else ()
        if i >= span:
            equal[i - span] = None  # no later row reads it
    return rows


def _backtrace(tokens, slots, cost, net, prefer, boundary, best, n, m, i0=0, j0=0):
    """Steps from cell (n, m) back to (0, 0), in forward order; offsets i0, j0 shift the indexes."""
    order = PREFER if prefer == MOST_EQUAL else prefer

    def moves(i, j):
        found = _optimal_moves(i, j, tokens, slots, cost, net, order, boundary, best)
        if not found:
            raise ValueError(f"prefer={prefer!r} has no move that reaches cell ({i}, {j})")
        return found

    chosen = _most_equal(tokens, slots, net, cost.span, moves) if prefer == MOST_EQUAL else None
    steps = []
    i, j = n, m
    while i or j:
        _, di, dj = chosen[i][j] if chosen else moves(i, j)[0]
        steps.append(Step((i0 + i - di, i0 + i), (j0 + j - dj, j0 + j)))
        i, j = i - di, j - dj
    steps.reverse()
    return steps


def _align_exact(tokens, slots, cost, net, prefer, boundary, i0=0, j0=0, _generic=False):
    n, m = len(tokens), len(slots)
    best = [array("d", [math.inf]) * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    fill = _fill_generic if _generic or cost.span != 1 else _fill_pairs
    fill(tokens, slots, cost, net, boundary, best)
    return _backtrace(tokens, slots, cost, net, prefer, boundary, best, n, m, i0, j0)


def _align_banded(tokens, slots, cost, net, prefer, boundary, i0, j0):
    """DP over the cells within `max(|n - m| + 50, 200)` of the diagonal; sets `net.approximate`."""
    n, m = len(tokens), len(slots)
    width = max(abs(n - m) + 50, 200)
    if width >= m:
        return _align_exact(tokens, slots, cost, net, prefer, boundary, i0, j0)
    net.approximate = True
    unit = boundary == "unit"
    pairs = cost.span == 1
    if pairs:
        ins = [cost.insert(t, net) for t in tokens]
        dele = [cost.delete(s, net) for s in slots]
    best = []
    for i in range(n + 1):
        centre = i * m // n
        lo, hi = max(0, centre - width), min(m, centre + width)
        row = _Band(lo)
        best.append(row)
        if not pairs:
            for j in range(lo, hi + 1):
                if unit and (not i or not j):
                    row.v.append(float(i + j))
                elif i or j:
                    row.v.append(min(total for *_, total in _moves(i, j, tokens, slots, cost, net, best)))
                else:
                    row.v.append(0.0)
        elif i == 0:
            left = 0.0
            row.v.append(left)
            for j in range(1, hi + 1):
                left = float(j) if unit else left + dele[j - 1]
                row.v.append(left)
        else:
            prev, ic = best[i - 1], ins[i - 1]
            left = math.inf
            first = lo
            if lo == 0:
                left = float(i) if unit else prev[0] + ic
                row.v.append(left)
                first = 1
            diag, up = prev.window(first - 1, hi - 1), prev.window(first, hi)
            costs = cost.pair_row(tokens[i - 1], slots[first - 1 : hi], net)
            for dg, u, c, dl in zip(diag, up, costs, dele[first - 1 : hi]):
                low = u + ic
                x = left + dl
                if x < low:
                    low = x
                if c is not None:
                    x = dg + c
                    if x < low:
                        low = x
                left = low
                row.v.append(low)
    return _backtrace(tokens, slots, cost, net, prefer, boundary, best, n, m, i0, j0)


MAX_SLOT_NGRAMS = 16  # a slot position with more key combinations is not indexed


AUTO_FACTOR = 16  # "auto": V**n must reach this many times the number of cells
AUTO_MIN = 3


def _auto_size(tokens, slots, net):
    """Smallest n >= AUTO_MIN with V**n >= AUTO_FACTOR * cells, V the number of distinct keys; 0 if V < 2."""
    alphabet = {net.key((t.value,)) for t in tokens}
    for slot in slots:
        alphabet.update(k for k in slot.weights if not isinstance(k, Span))
    alphabet.discard(None)
    if len(alphabet) < 2:
        return 0
    size, reach = AUTO_MIN, len(alphabet) ** AUTO_MIN
    while reach < AUTO_FACTOR * len(tokens) * len(slots):
        size += 1
        reach *= len(alphabet)
    return size


def _anchors(tokens, slots, net, size):
    """Pairs (i, j) to keep as cost-0 steps, in increasing order of both i and j.

    An anchor is an n-gram of keys that occurs once among the tokens and at one slot position."""
    keys = [net.key((t.value,)) for t in tokens]
    seen: dict = {}
    for i in range(len(keys) - size + 1):
        gram = tuple(keys[i : i + size])
        seen[gram] = seen.get(gram, 0) + 1
    home: dict = {}  # n-gram -> slot position, or -1 when more than one position has it
    options = [[k for k in slot.weights if k is not None] for slot in slots]
    for j in range(len(slots) - size + 1):
        window = options[j : j + size]
        if math.prod(map(len, window)) > MAX_SLOT_NGRAMS:
            continue
        for gram in product(*window):
            home[gram] = -1 if gram in home else j
    found = []
    for i in range(len(keys) - size + 1):
        gram = tuple(keys[i : i + size])
        if seen[gram] == 1 and home.get(gram, -1) >= 0:
            found.append((i, home[gram]))
    chain = _longest_chain(found)
    # Anchors on one diagonal whose n-grams touch form a run of matched pairs. The first and the
    # last pair of a run border a gap and are the least safe, so a run keeps only its inner pairs.
    runs = []
    x = 0
    while x < len(chain):
        y = x + 1
        while (y < len(chain) and chain[y][0] - chain[y][1] == chain[y - 1][0] - chain[y - 1][1]
               and chain[y][0] - chain[y - 1][0] <= size):
            y += 1
        shift = chain[x][1] - chain[x][0]
        run = [(i, i + shift) for i in range(chain[x][0] + 1, chain[y - 1][0] + size - 1)]
        if run and not (runs and (run[0][0] <= runs[-1][-1][0] or run[0][1] <= runs[-1][-1][1])):
            runs.append(run)
        x = y
    return [pair for run in _drop_detours(runs, len(tokens) - len(slots)) for pair in run]


def _drop_detours(runs, end):
    """Drop each run whose diagonal leaves the path of its neighbours by more than the run is long.

    A run on diagonal d between diagonals a and b adds |d - a| + |b - d| - |b - a| indels."""
    changed = True
    while changed:
        changed = False
        kept = []
        for k, run in enumerate(runs):
            d = run[0][0] - run[0][1]
            before = kept[-1][0][0] - kept[-1][0][1] if kept else 0
            after = runs[k + 1][0][0] - runs[k + 1][0][1] if k + 1 < len(runs) else end
            if abs(d - before) + abs(after - d) - abs(after - before) > len(run):
                changed = True
            else:
                kept.append(run)
        runs = kept
    return runs


def _longest_chain(pairs):
    """Longest chain with i and j both rising; among the longest, the first by (i, j)."""
    tails: list[int] = []  # patience tails of -j, scanning from the right
    length = [0] * len(pairs)
    for x in range(len(pairs) - 1, -1, -1):
        v = -pairs[x][1]
        at = bisect_left(tails, v)
        if at == len(tails):
            tails.append(v)
        else:
            tails[at] = v
        length[x] = at + 1
    chain = []
    need = len(tails)
    last_j = -1
    for x, (i, j) in enumerate(pairs):
        if length[x] == need and j > last_j:
            chain.append((i, j))
            need -= 1
            last_j = j
    return chain


def _align_anchored(tokens, slots, cost, net, prefer, boundary, anchor, exact_cells):
    if anchor == "auto":
        anchor = _auto_size(tokens, slots, net)
    anchors = _anchors(tokens, slots, net, anchor) if anchor else []
    anchors = [(i, j) for i, j in anchors if cost.match((tokens[i],), slots[j], net) == 0]
    net.approximate = net.approximate or bool(anchors)
    steps = []
    i = j = 0
    for ai, aj in [*anchors, (len(tokens), len(slots))]:
        gap_t, gap_s = tokens[i:ai], slots[j:aj]
        # "unit" is defined for row 0 and column 0 of the whole table only
        edge = boundary if i == 0 and j == 0 else "cumulative"
        if gap_t or gap_s:
            if len(gap_t) * len(gap_s) > exact_cells:
                steps += _align_banded(gap_t, gap_s, cost, net, prefer, edge, i, j)
            else:
                steps += _align_exact(gap_t, gap_s, cost, net, prefer, edge, i, j)
        if ai < len(tokens):
            steps.append(Step((ai, ai + 1), (aj, aj + 1)))
        i, j = ai + 1, aj + 1
    return steps


def _check_anchor(anchor, exact_cells):
    if not (anchor == "auto" or (isinstance(anchor, int) and anchor >= 0)) or exact_cells < 1:
        raise ValueError('anchor must be "auto" or an integer of 0 or more, and exact_cells 1 or more')


def _check_prefer(prefer):
    if prefer == MOST_EQUAL:
        return
    if isinstance(prefer, str):
        raise ValueError(f"unknown rule {prefer!r} in prefer; allowed: a tuple of moves, or the string {MOST_EQUAL!r}")
    unknown = [k for k in prefer if k not in PREFER]
    if unknown:
        raise ValueError(f"unknown move {unknown[0]!r} in prefer; allowed: {', '.join(PREFER)}")


def align(
    tokens, slots, cost: Cost, net: Network, prefer=PREFER, boundary: str = "cumulative",
    anchor: int | str = 0, exact_cells: int = 4_000_000, *, _generic: bool = False,
) -> list[Step]:
    """Lowest-cost alignment of `tokens` against `slots` (contract 4.2). Costs must be pure functions:
    the backtrace recomputes them and compares totals with ==. With `anchor` >= 1 and more than
    `exact_cells` cells, the alignment goes through anchors (contract 4.2); anchor="auto" sizes the n-gram by the alphabet and is approximate."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"unknown boundary {boundary!r}; allowed: {', '.join(BOUNDARIES)}")
    _check_prefer(prefer)
    _check_anchor(anchor, exact_cells)
    if anchor and cost.anchors and len(tokens) * len(slots) > exact_cells:
        return _align_anchored(tokens, slots, cost, net, prefer, boundary, anchor, exact_cells)
    return _align_exact(tokens, slots, cost, net, prefer, boundary, _generic=_generic)


ORDERS = ("given", "weight", "canonical", "centroid")


def _canonical_key(i: int, hypotheses) -> tuple:
    h = hypotheses[i]
    values = tuple(repr(t.value) for t in h.tokens)
    marks = tuple(repr((t.start, t.end, t.conf)) for t in h.tokens)
    return (-h.weight, -len(h.tokens), values, h.source, marks, tuple(t.own_times for t in h.tokens), i)


def _centroid_sums(hypotheses) -> list[int]:
    """Summed edit distance of each source to all others; each pair is computed once."""
    values = [[t.value for t in h.tokens] for h in hypotheses]
    sums = [0] * len(values)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            distance = edit_counts(values[i], values[j]).errors
            sums[i] += distance
            sums[j] += distance
    return sums


class ProgressiveAligner:
    def __init__(self, cost: Cost | None = None, order="given", prefer=PREFER, key=None,
                 boundary: str = "cumulative", anchor: int | str = 0, exact_cells: int = 4_000_000):
        if not (callable(order) or order in ORDERS):
            raise ValueError(f"unknown order {order!r}")
        self.cost = cost or ZeroOne()
        self.order = order
        _check_prefer(prefer)
        self.prefer = prefer
        self.key = key or default_key
        if boundary not in BOUNDARIES:
            raise ValueError(f"unknown boundary {boundary!r}; allowed: {', '.join(BOUNDARIES)}")
        self.boundary = boundary
        _check_anchor(anchor, exact_cells)
        self.anchor = anchor
        self.exact_cells = exact_cells

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = Network(hypotheses, self.key)
        for k, s in enumerate(self._merge_order(net.sources)):
            if k == 0:
                net.seed(s)
            else:
                try:
                    steps = align(net.sources[s].tokens, net.slots, self.cost, net, self.prefer, self.boundary,
                                  self.anchor, self.exact_cells)
                except UntimedToken as error:
                    raise UntimedSource.first(s, net.sources[s].tokens) from error
                net.merge(s, steps)
        return net

    def _merge_order(self, hypotheses) -> list[int]:
        indexes = list(range(len(hypotheses)))
        if self.order == "given":
            return indexes
        if self.order == "weight":
            return sorted(indexes, key=lambda i: -hypotheses[i].weight)
        if self.order == "canonical":
            return sorted(indexes, key=lambda i: _canonical_key(i, hypotheses))
        if self.order == "centroid":
            sums = _centroid_sums(hypotheses)
            return sorted(indexes, key=lambda i: (sums[i], *_canonical_key(i, hypotheses)))
        order = list(self.order(hypotheses))
        if sorted(order) != indexes:
            raise ValueError("order must return a permutation of the source indexes")
        return order


class StarAligner:
    """Centre-star alignment (Shamir 1999, after Gusfield 1997): the source with the lowest summed edit
    distance to the others is the centre. Every other source is aligned to the centre alone, in caller
    order, so the network keeps an optimal pairwise alignment of each source with the centre."""

    def __init__(self, cost: Cost | None = None, key=None, anchor: int | str = 0, exact_cells: int = 4_000_000):
        self.cost = cost or ZeroOne()
        if self.cost.span != 1:
            raise ValueError("StarAligner needs a cost with span 1: a merge or a split has no place in a star")
        self.key = key or default_key
        _check_anchor(anchor, exact_cells)
        self.anchor = anchor
        self.exact_cells = exact_cells

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = Network(hypotheses, self.key)
        if not hypotheses:
            return net
        sums = _centroid_sums(net.sources)
        centre = min(range(len(sums)), key=lambda i: (sums[i], *_canonical_key(i, net.sources)))
        net.seed(centre)
        alone = Network(net.sources, self.key)
        alone.seed(centre)
        for s in range(len(hypotheses)):
            if s != centre:
                net.merge(s, self._steps(net, alone, centre, s))
        return net

    def _align(self, tokens, slots, net, s, source):
        try:
            return align(tokens, slots, self.cost, net, anchor=self.anchor, exact_cells=self.exact_cells)
        except UntimedToken as error:
            raise UntimedSource.first(s, source.tokens) from error

    def _steps(self, net, alone, centre, s):
        """Steps that merge source `s` into `net`: the alignment with the centre alone, then each run of
        tokens that the centre lacks against the slots of its gap."""
        tokens = net.sources[s].tokens
        n = len(alone.slots)
        partner = [None] * n  # centre token -> source token
        extra = [[] for _ in range(n + 1)]  # gap -> source tokens that lie in it
        steps = self._align(tokens, alone.slots, alone, s, net.sources[s])
        net.approximate = net.approximate or alone.approximate
        for step in steps:
            (a, b), (c, d) = step.items, step.slots
            if c == d:
                extra[c].append(a)
            elif a != b:
                partner[c] = a
        home = [j for j, slot in enumerate(net.slots) if slot.cells[centre]]
        out = []
        first = 0
        for gap in range(n + 1):
            last = home[gap] if gap < n else len(net.slots)
            run = extra[gap]
            if run:
                a = run[0]
                for step in self._align(tokens[a : run[-1] + 1], net.slots[first:last], net, s, net.sources[s]):
                    out.append(Step((step.items[0] + a, step.items[1] + a), (step.slots[0] + first, step.slots[1] + first)))
            else:
                out += [Step((0, 0), (j, j + 1)) for j in range(first, last)]
            if gap < n:
                i = partner[gap]
                out.append(Step((0, 0) if i is None else (i, i + 1), (last, last + 1)))
            first = last + 1
        return out


class PositionalAligner:
    """Align sources of equal token count: slot `j` holds token `j` of every source."""

    def __init__(self, key: Callable[[tuple], Hashable] = default_key):
        self.key = key

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        counts = {len(h.tokens) for h in hypotheses}
        if len(counts) > 1:
            raise ValueError(f"sources differ in token count: {sorted(counts)}")
        net = Network(hypotheses, self.key)
        width = counts.pop() if counts else 0
        for s in range(len(hypotheses)):
            if s == 0:
                net.seed(0)
            else:
                net.merge(s, [Step((j, j + 1), (j, j + 1)) for j in range(width)])
        return net


UNTILS = ("rounds", "stable")
KEEPS = ("always", "better")


def _layout(net: Network) -> tuple:
    return tuple(tuple(slot.cells[s] for s in net.order) for slot in net.slots)


def _copy(net: Network) -> Network:
    other = Network(net.sources, net.key)
    other.slots = [Slot(dict(slot.cells), dict(slot.weights)) for slot in net.slots]
    other.order = net.order
    other.approximate = net.approximate
    return other


class IterativeAligner:
    """Refinement of the network of `base` (Barton and Sternberg 1987, p. 328). In one cycle, each source in
    turn is removed, aligned again with the network of the other sources, and merged back. `rounds` cycles
    run; with `until="stable"` the run also stops after a cycle that changes no cell. With `keep="better"` a
    realignment stays only when it gives a strictly lower sum of pairs. `cycles_run` is the number of cycles
    of the last `build`. The cost, `key`, `prefer`, `boundary`, `anchor` and `exact_cells` come from `base`."""

    def __init__(self, base=None, rounds: int = 2, until: str = "rounds", keep: str = "always"):
        base = ProgressiveAligner() if base is None else base
        if isinstance(base, PositionalAligner):
            raise ValueError("PositionalAligner has no cost to realign with: use ProgressiveAligner or StarAligner")
        if not isinstance(base, (ProgressiveAligner, StarAligner)):
            raise TypeError("base must be a ProgressiveAligner or a StarAligner")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ValueError("rounds must be an integer of 0 or more")
        if until not in UNTILS:
            raise ValueError(f"unknown until {until!r}; allowed: {', '.join(UNTILS)}")
        if keep not in KEEPS:
            raise ValueError(f"unknown keep {keep!r}; allowed: {', '.join(KEEPS)}")
        self.base = base
        self.rounds = rounds
        self.until = until
        self.keep = keep
        self.cycles_run = 0

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = self.base.build(hypotheses)
        order = net.order
        self.cycles_run = 0
        if len(order) < 2:
            return net
        for _ in range(self.rounds):
            before = _layout(net)
            for position, s in enumerate(order):
                net = self._realign(net, s, position)
            self.cycles_run += 1
            if self.until == "stable" and _layout(net) == before:
                break
        return net

    def _realign(self, net: Network, s: int, position: int) -> Network:
        base = self.base
        prefer, boundary = (base.prefer, base.boundary) if isinstance(base, ProgressiveAligner) else (PREFER, "cumulative")
        work = _copy(net) if self.keep == "better" else net
        work.remove(s)
        try:
            steps = align(work.sources[s].tokens, work.slots, base.cost, work, prefer, boundary,
                          base.anchor, base.exact_cells)
        except UntimedToken as error:
            raise UntimedSource.first(s, work.sources[s].tokens) from error
        work.merge(s, steps, position)
        if self.keep == "better" and sum_of_pairs(work) >= sum_of_pairs(net):
            return net
        return work


class TreeAligner:
    """Refinement of the network of `base` by the edges of a tree of the sources (Edgar 2004, Stage 3). Each edge
    cuts the sources into two groups, and the slots of the two groups are aligned again. A realignment stays only
    when it gives a lower sum of pairs. A cycle visits every edge, and the run stops after a cycle that changes
    nothing, or after `rounds` cycles. `cycles_run` is the number of cycles of the last `build`."""

    def __init__(self, base=None, rounds: int | None = None):
        base = ProgressiveAligner() if base is None else base
        if isinstance(base, PositionalAligner):
            raise ValueError("a realignment moves the tokens of PositionalAligner to other slots: use another base")
        if isinstance(base, type) or not hasattr(base, "build"):
            raise TypeError(f"base takes an object with a build method, for example ProgressiveAligner(), not {base!r}")
        if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0):
            raise ValueError("rounds must be None or an integer of 0 or more")
        self.base = base
        self.rounds = rounds
        self.cycles_run = 0

    def build(self, hypotheses: Sequence[Hypothesis]) -> Network:
        net = self.base.build(hypotheses)
        self.cycles_run = 0
        if len(net.order) < 2:
            return net
        # a column holds the pair (cell, key) of each source in one slot
        columns = [{s: (slot.cells[s], net.key(net.values_of(s, slot.cells[s]))) for s in net.order} for slot in net.slots]
        groups = _tree_groups(columns, net.order)
        done = {}  # group -> the columns after its last visit: a second visit to them changes nothing
        while self.cycles_run != self.rounds:
            before = columns
            for group in groups:
                if done.get(group) is not columns:
                    columns = done[group] = _realigned(columns, group, tuple(s for s in net.order if s not in group))
            self.cycles_run += 1
            if columns is before:
                break
        net.slots = [Slot({s: column[s][0] for s in net.order}) for column in columns]
        net._reweigh()
        return net


def _tree_groups(columns: list[dict], order: tuple[int, ...]) -> list[tuple[int, ...]]:
    """The sources below each edge of the UPGMA tree, by decreasing distance of the lower end from the root. All leaves
    have the same distance, and a node that UPGMA makes later is nearer to the root."""
    distance = {}
    for a, b in combinations(order, 2):
        pairs = [(column[a][1], column[b][1]) for column in columns if column[a][0] or column[b][0]]
        share = Fraction(sum(len({x, y}) - 1 for x, y in pairs), len(pairs) or 1)
        distance[(a,), (b,)] = distance[(b,), (a,)] = share
    groups = [(s,) for s in order]
    roots = list(groups)
    while len(roots) > 2:
        a, b = min(combinations(roots, 2), key=distance.get)
        roots = [c for c in roots if c not in (a, b)]
        for c in roots:
            mean = (len(a) * distance[a, c] + len(b) * distance[b, c]) / len(a + b)
            distance[a + b, c] = distance[c, a + b] = mean
        roots.append(a + b)
        groups.append(a + b)
    groups.remove(roots[1])  # the two edges at the root make the same two groups
    return groups


def _realigned(columns: list[dict], left: tuple[int, ...], right: tuple[int, ...]) -> list[dict]:
    """The columns after an alignment of the two groups, or `columns` when the sum of pairs does not fall."""
    sides = [[column for column in columns if any(column[s][0] for s in group)] for group in (left, right)]
    counts = [[Counter(column[s][1] for s in group) for column in side] for side, group in zip(sides, (left, right))]
    now = sum(column[a][1] != column[b][1] for column in columns for a in left for b in right)
    steps = _align_columns(*counts, len(left), len(right), now)
    if steps is None:
        return columns
    empty = dict.fromkeys((*left, *right), ((), None))
    out = []
    for i, j in steps:
        column = dict(empty)
        if i is not None:
            column |= {s: sides[0][i][s] for s in left}
        if j is not None:
            column |= {s: sides[1][j][s] for s in right}
        out.append(column)
    return out


def _align_columns(xs: list[Counter], ys: list[Counter], a: int, b: int, limit: int) -> list[tuple] | None:
    """The pairs (x, y) of columns with the fewest pairs of sources that differ, or None when that is not below `limit`.
    `None` in a pair is a gap. `a` and `b` are the numbers of sources of the two groups."""
    n, m = len(xs), len(ys)

    def least(k: int) -> int:
        """A path through a cell with i - j = k has at least |k| gaps before it, and |n - m - k| after it."""
        return sum(d * b if d > 0 else -d * a for d in (k, n - m - k))

    low, high = min(0, n - m), max(0, n - m)
    if least(low) >= limit:
        return None
    while low > -m and least(low - 1) < limit:
        low -= 1
    while high < n and least(high + 1) < limit:
        high += 1
    width = high - low + 1
    alone_x = [b * (a - x[None]) for x in xs]
    alone_y = [a * (b - y[None]) for y in ys]
    where = defaultdict(list)  # key -> the columns of ys that have it, with the number of sources
    for j, y in enumerate(ys, 1):
        for key, c in y.items():
            where[key].append((j, c))
    # row[t] is the cost of the cell (i, j) with t = j - i + high
    row = [math.inf] * high + [0]
    for j in range(1, min(m, -low) + 1):
        row.append(row[-1] + alone_y[j - 1])
    row += [math.inf] * (width + 1 - len(row))
    moves = [bytes([2]) * width]
    for i in range(1, n + 1):
        above, row, move = row, [math.inf] * (width + 1), bytearray(width)
        pair = [a * b] * (m + 1)
        for key, c in xs[i - 1].items():
            for j, d in where.get(key, ()):
                pair[j] -= c * d
        alone, before = alone_x[i - 1], math.inf
        for t in range(max(0, high - i), min(width, m - i + high + 1)):
            j = i - high + t
            value = above[t] + pair[j] if j else math.inf
            other = above[t + 1] + alone
            if other < value:
                value, move[t] = other, 1
            if j:
                other = before + alone_y[j - 1]
                if other < value:
                    value, move[t] = other, 2
            row[t] = before = value
        moves.append(move)
    if row[m - n + high] >= limit:
        return None
    steps, i, j = [], n, m
    while i or j:
        move = moves[i][j - i + high]
        i, j = i - (move != 2), j - (move != 1)
        steps.append((None if move == 2 else i, None if move == 1 else j))
    return steps[::-1]
