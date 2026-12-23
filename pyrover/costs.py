from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Hashable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrover.network import Network, Slot
    from pyrover.tokens import Token

__all__ = ["CharCost", "Cost", "DistanceCost", "TimeCost", "ZeroOne"]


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


class DistanceCost(ZeroOne):
    """`ZeroOne` with a graded substitution from a caller distance: a token costs `scale` times the
    distance to the closest candidate of the slot. `distance(a, b)` takes two keys and returns an
    `int` or `float` in [0, 1]; another value raises `ValueError`. The distance must be pure: the
    same pair can be asked more than once."""

    def __init__(self, distance: Callable[[Hashable, Hashable], float], scale: float = 2.0):
        if not 0 <= scale < math.inf:
            raise ValueError(f"scale must be a finite number, 0 or more, got {scale}")
        self.distance = distance
        self.scale = scale

    def match(self, tokens, slot, net):
        if len(tokens) > 1:
            return None
        return self._row(tokens[0], (slot,), net)[0]

    def pair_row(self, token, slots, net):
        if type(self).match is not DistanceCost.match:  # a subclass that changes match must keep it in force
            return Cost.pair_row(self, token, slots, net)
        return self._row(token, slots, net)

    def _row(self, token, slots, net):
        key = net.key((token.value,))
        scale, distance = self.scale, self._checked
        row = []
        for slot in slots:
            weights = slot.weights
            if key in weights:
                row.append(0.0)
                continue
            best = 1.0
            for candidate in weights:
                if candidate is not None:
                    d = distance(key, candidate)
                    if d < best:
                        best = d
            row.append(scale * best)
        return row

    def _checked(self, a, b):
        d = self.distance(a, b)
        if not (isinstance(d, (int, float)) and 0 <= d <= 1):
            raise ValueError(f"distance of {a!r} and {b!r} must be a number in [0, 1], got {d!r}")
        return d


def _char_distance(a, b):
    return _distance(str(a), str(b))


class CharCost(DistanceCost):
    """`DistanceCost` with the spelling distance of `str(key)`: a token costs `scale` times the distance
    to the closest word of the slot, so a close spelling pairs and an unlike word does not."""

    def __init__(self, scale: float = 2.0):
        super().__init__(_char_distance, scale)

    def _row(self, token, slots, net):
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


def has_own_times(token) -> bool:
    return token.own_times and token.start is not None and token.end is not None


class UntimedToken(ValueError):
    """A token to align has no times. The aligner turns it into an `UntimedSource`."""


class UntimedSource(ValueError):
    """A token of the source at index `source` has no times. `detail` is the message without the source."""

    source: int
    detail: str

    @classmethod
    def at(cls, source: int, index: int, token) -> UntimedSource:
        lack = "has no times" if token.own_times else "is a character with only the times of its word"
        detail = f"token {index} ({token.value!r}) {lack}"
        error = cls(f"source {source}, {detail}")
        error.source, error.detail = source, detail
        return error

    @classmethod
    def first(cls, source: int, tokens) -> UntimedSource:
        """The error for the first token of `tokens` without times."""
        return cls.at(source, *next((i, t) for i, t in enumerate(tokens) if not has_own_times(t)))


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
        self._memo = weakref.WeakKeyDictionary()  # network -> ((change count, merge order), {id(slot): (slot, timed cells)}); dies with the network

    def match(self, tokens, slot, net):
        if len(tokens) > 1:
            return None
        return self._row(tokens[0], (slot,), net)[0]

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        if not has_own_times(token):
            if self.untimed is None:
                raise UntimedToken(f"token {token.value!r} has no times")
            return self.untimed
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
        if not has_own_times(token):
            if self.untimed is None:
                raise UntimedToken(f"token {token.value!r} has no times")
            key = net.key((token.value,))
            return [self.untimed * (0.0 if key in s.weights else 1.0) for s in slots]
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

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_memo"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._memo = weakref.WeakKeyDictionary()

    def _cells(self, slots, net):
        """`_timed_cells` of each slot. The row of every token of one alignment reads the same cells,
        so the memo is kept until the next `seed`, `merge` or `remove`, or another `net.order` (`POAligner` sets it)."""
        entry = self._memo.get(net)
        state = net._changes, net.order
        if entry is None or entry[0] != state:
            entry = self._memo[net] = (state, {})
        found = entry[1]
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
                if not has_own_times(token):
                    raise UntimedSource.at(source, i, token)
        raise ValueError("a slot has no token with times")


def _timed_cells(slot, net):
    """`(start, end, key)` of each non-null cell of the slot whose first token has a start and last token an end."""
    cells = []
    for source, indexes in slot.cells.items():
        if indexes:
            tokens = net.sources[source].tokens
            first, last = tokens[indexes[0]], tokens[indexes[-1]]
            if first.own_times and first.start is not None and last.end is not None:
                cells.append((first.start, last.end, net.key(tuple(tokens[i].value for i in indexes))))
    return cells
