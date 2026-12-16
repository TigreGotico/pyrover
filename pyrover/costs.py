from __future__ import annotations

from collections.abc import Sequence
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
