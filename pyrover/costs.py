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
