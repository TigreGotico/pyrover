from __future__ import annotations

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
