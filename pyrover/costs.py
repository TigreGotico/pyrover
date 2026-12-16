from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrover.network import Network, Slot
    from pyrover.tokens import Token


class Cost:
    """Costs of the alignment moves. `None` forbids a move; all other costs are finite and 0 or more."""

    span: int = 1  # the largest n of an n:1 or 1:n move; 1 means no such move
    anchors: bool = True  # False when a match of equal keys can cost more than 0: `align` then ignores `anchor`

    def match(self, tokens: tuple[Token, ...], slot: Slot, net: Network) -> float | None:
        """One token: the 1:1 move. 2 to `span` tokens: the merge move."""
        raise NotImplementedError

    def split(self, token: Token, slots: tuple[Slot, ...], net: Network) -> float | None:
        """One token against 2 to `span` adjacent slots."""
        raise NotImplementedError

    def insert(self, token: Token, net: Network) -> float:
        raise NotImplementedError

    def delete(self, slot: Slot, net: Network) -> float:
        raise NotImplementedError

    def pair_row(self, token: Token, slots: Sequence[Slot], net: Network) -> list[float | None]:
        """`match((token,), slot)` for every slot. A subclass may compute the row faster."""
        return [self.match((token,), s, net) for s in slots]


class ZeroOne(Cost):
    def match(self, tokens, slot, net):
        if len(tokens) > 1:
            return None
        return 0.0 if net.key((tokens[0].value,)) in slot.weights else 1.0

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        return 1.0

    def delete(self, slot, net):
        return 0.0 if None in slot.weights else 1.0

    def pair_row(self, token, slots, net):
        if type(self).match is not ZeroOne.match:  # a subclass that changes match must keep it in force
            return super().pair_row(token, slots, net)
        key = net.key((token.value,))
        return [0.0 if key in s.weights else 1.0 for s in slots]


@lru_cache(maxsize=65536)
def _distance(a: str, b: str) -> float:
    """Character edit distance of `a` and `b`, divided by the longer length (0 for two empty strings)."""
    if a == b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (ca != cb))
    return row[-1] / max(len(a), 1)


class CharCost(ZeroOne):
    """`ZeroOne` with a graded substitution: a token costs `scale` times the spelling distance
    to the closest word of the slot, so a close spelling pairs and an unlike word does not."""

    def __init__(self, scale: float = 2.0):
        if not 0 <= scale < math.inf:
            raise ValueError(f"scale must be a finite number, 0 or more, got {scale}")
        self.scale = scale

    def match(self, tokens, slot, net):
        if len(tokens) > 1:
            return None
        key = net.key((tokens[0].value,))
        return self._cost(key, str(key), slot)

    def pair_row(self, token, slots, net):
        if type(self).match is not CharCost.match:  # a subclass that changes match must keep it in force
            return Cost.pair_row(self, token, slots, net)
        key = net.key((token.value,))
        text, scale = str(key), self.scale
        row = []
        for slot in slots:
            weights = slot.weights
            if key in weights:
                row.append(0.0)
                continue
            best = 1.0
            for candidate in weights:
                if candidate is not None:
                    d = _distance(text, candidate if candidate.__class__ is str else str(candidate))
                    if d < best:
                        best = d
            row.append(scale * best)
        return row

    def _cost(self, key, text, slot):
        weights = slot.weights
        if key in weights:
            return 0.0
        words = [str(c) for c in weights if c is not None]
        if not words:
            return self.scale
        return self.scale * min(_distance(text, w) for w in words)


class UntimedToken(ValueError):
    """A token to align has no times. `ProgressiveAligner.build` adds the source and the token index."""


class TimeCost(Cost):
    """The word-to-word distance of SCTK `rover -T` (`wwd_time_WORD`), in seconds.

    A match costs the begin and end time differences, plus `mismatch` when the words differ. An insertion
    costs the duration of the token, a deletion the smallest duration in the slot. A token or slot without
    times raises `ValueError`, or with `untimed=s` costs `s` times the `ZeroOne` cost of the move."""

    anchors = False

    def __init__(self, mismatch: float = 0.001, untimed: float | None = None):
        if not (math.isfinite(mismatch) and mismatch >= 0):
            raise ValueError(f"mismatch must be finite and 0 or more, got {mismatch!r}")
        if untimed is not None and not (math.isfinite(untimed) and untimed >= 0):
            raise ValueError(f"untimed must be None, or finite and 0 or more, got {untimed!r}")
        self.mismatch = mismatch
        self.untimed = untimed
        self._memo = None  # (network, merge order, {id(slot): (slot, timed cells)}), valid until the next merge

    def match(self, tokens, slot, net):
        if len(tokens) > 1:
            return None
        return self._row(tokens[0], (slot,), net)[0]

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        if token.start is None or token.end is None:
            if self.untimed is None:
                raise UntimedToken(f"token {token.value!r} has no times")
            return self.untimed
        _check_finite(token)
        duration = token.end - token.start
        if not duration >= 0:
            raise ValueError(f"token {token.value!r} ends before it starts")
        return duration

    def delete(self, slot, net):
        if None in slot.weights:
            return 0.0
        cells = _timed_cells(slot, net)
        if not cells:
            return self._without_times(slot, net, 1.0)
        shortest = min(end - start for start, end, _ in cells)
        if not shortest >= 0:
            raise ValueError("a cell of the slot ends before it starts")
        return shortest

    def pair_row(self, token, slots, net):
        if type(self).match is not TimeCost.match:  # a subclass that changes match must keep it in force
            return super().pair_row(token, slots, net)
        return self._row(token, slots, net)

    def _row(self, token, slots, net):
        if token.start is None or token.end is None:
            if self.untimed is None:
                raise UntimedToken(f"token {token.value!r} has no times")
            key = net.key((token.value,))
            return [self.untimed * (0.0 if key in s.weights else 1.0) for s in slots]
        _check_finite(token)
        start, end, key, mismatch = token.start, token.end, net.key((token.value,)), self.mismatch
        row = []
        for slot, cells in zip(slots, self._cells(slots, net)):
            if not cells:
                row.append(self._without_times(slot, net, 0.0 if key in slot.weights else 1.0))
                continue
            best = math.inf
            for cell_start, cell_end, cell_key in cells:
                d = abs(start - cell_start) + abs(end - cell_end)
                if cell_key != key:
                    d += mismatch
                if d < best:
                    best = d
            row.append(best)
        return row

    def _cells(self, slots, net):
        """`_timed_cells` of each slot. The row of every token of one alignment reads the same cells,
        and a merge changes `net.order`, so the memo is kept until then."""
        memo = self._memo
        if memo is None or memo[0] is not net or memo[1] != net.order:
            memo = self._memo = (net, net.order, {})
        found = memo[2]
        cells = []
        for slot in slots:
            entry = found.get(id(slot))
            if entry is None:
                entry = found[id(slot)] = (slot, _timed_cells(slot, net))  # the slot stays alive: its id is not reused
            cells.append(entry[1])
        return cells

    def _without_times(self, slot, net, zero_one):
        """The cost of a move on a slot with no timed cell: `untimed` times the `ZeroOne` cost, or an error."""
        if self.untimed is not None:
            return self.untimed * zero_one
        for source, indexes in slot.cells.items():
            for i in indexes:
                token = net.sources[source].tokens[i]
                if token.start is None or token.end is None:
                    raise ValueError(f"source {source}, token {i} ({token.value!r}) has no times")
        raise ValueError("a slot has no token with times")


def _check_finite(token):
    if not (math.isfinite(token.start) and math.isfinite(token.end)):
        raise ValueError(f"token {token.value!r} has a time that is not finite")


def _timed_cells(slot, net):
    """`(start, end, key)` of each non-null cell of the slot whose first token has a start and last token an end."""
    cells = []
    for source, indexes in slot.cells.items():
        if indexes:
            tokens = net.sources[source].tokens
            first, last = tokens[indexes[0]], tokens[indexes[-1]]
            if first.start is not None and last.end is not None:
                if not math.isfinite(first.start):
                    raise ValueError(f"token {first.value!r} has a time that is not finite")
                if not math.isfinite(last.end):
                    raise ValueError(f"token {last.value!r} has a time that is not finite")
                cells.append((first.start, last.end, net.key(tuple(tokens[i].value for i in indexes))))
    return cells
