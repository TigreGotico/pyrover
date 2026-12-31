from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

from pyrover.tokens import Hypothesis, Token, _check_total

__all__ = ["Network", "Slot", "Span", "default_key"]


class Span(tuple):
    """Key of a cell with two or more tokens. Never equal to a plain tuple."""

    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, Span) and tuple.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("pyrover.Span", *self))


def default_key(values: tuple) -> Hashable:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return Span(values)


@dataclass(slots=True)
class Slot:
    cells: dict[int, tuple[int, ...]] = field(default_factory=dict)
    weights: dict[Hashable, float] = field(default_factory=dict)


class Network:
    def __init__(
        self,
        sources: Sequence[Hypothesis],
        key: Callable[[tuple], Hashable] = default_key,
    ):
        if key(()) is not None:
            raise ValueError("key(()) must be None: the empty cell is the null candidate")
        self.sources = tuple(sources)
        _check_total(h.weight for h in self.sources)
        self.order: tuple[int, ...] = ()
        self.slots: list[Slot] = []
        self.key = key
        self.approximate = False
        self._changes = 0  # counts the changes of the slots, for caches of a cost
        self.dropped: tuple[Hypothesis, ...] = ()
        self.reordered = False  # True when `sources` is not in the order of the caller

    def values(self, slot: int, source: int) -> tuple:
        return tuple(t.value for t in self.tokens(slot, source))

    def tokens(self, slot: int, source: int) -> tuple[Token, ...]:
        tokens = self.sources[source].tokens
        return tuple(tokens[i] for i in self.slots[slot].cells[source])

    def values_of(self, source: int, indexes: tuple[int, ...]) -> tuple:
        tokens = self.sources[source].tokens
        return tuple(tokens[i].value for i in indexes)

    def weight(self, source: int) -> float:
        return self.sources[source].weight

    def seed(self, source: int) -> None:
        self.slots = [Slot({source: (i,)}) for i in range(len(self.sources[source].tokens))]
        self.order = (source,)
        self._reweigh()

    def remove(self, source: int) -> None:
        """Drop `source`, then every slot that no other source has a token in. `ValueError` if it is not in `order`."""
        if source not in self.order:
            raise ValueError(f"source {source!r} is not in the network")
        self.order = tuple(s for s in self.order if s != source)
        for slot in self.slots:
            del slot.cells[source]
        self.slots = [slot for slot in self.slots if any(slot.cells.values())]
        self._reweigh()

    def merge(self, source: int, steps, at: int | None = None) -> None:
        """Merge `source` into the network. It joins `order` at the end, or at position `at`, an int from 0 to `len(order)`."""
        if at is not None:
            if isinstance(at, bool) or not isinstance(at, int):
                raise TypeError("at must be an integer")
            if not 0 <= at <= len(self.order):
                raise ValueError(f"at must be from 0 to {len(self.order)}")
        new_slots = []
        for step in steps:
            first, last = step.slots
            items = tuple(range(*step.items))
            if first == last:
                cells = {s: () for s in self.order}
                cells[source] = items
                new_slots.append(Slot(cells))
            elif last - first == 1:
                slot = self.slots[first]
                slot.cells[source] = items
                new_slots.append(slot)
            else:
                cells = {
                    s: tuple(i for slot in self.slots[first:last] for i in slot.cells[s])
                    for s in self.order
                }
                cells[source] = items
                new_slots.append(Slot(cells))
        self.slots = new_slots
        self.order = self.order + (source,) if at is None else self.order[:at] + (source,) + self.order[at:]
        self._reweigh()

    def pretty(self) -> str:
        rows = [
            ["+".join(map(str, self.values(j, s))) or "*" for j in range(len(self.slots))]
            for s in self.order
        ]
        widths = [max(len(row[j]) for row in rows) for j in range(len(self.slots))]
        return "\n".join(
            " ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows
        )

    def _reweigh(self) -> None:
        self._changes += 1
        for j, slot in enumerate(self.slots):
            weights: dict[Hashable, float] = {}
            for s in self.order:
                key = self.key(self.values(j, s))
                weights[key] = weights.get(key, 0.0) + self.sources[s].weight
            slot.weights = weights
