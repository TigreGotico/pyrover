from __future__ import annotations

from dataclasses import dataclass

from pyrover.network import Network, Slot

__all__ = ["MemberGaps"]


@dataclass(frozen=True, slots=True)
class MemberGaps:
    """Runs of at least `min_len` slots in which one source is silent. The source does not vote there."""

    min_len: int = 5

    def __post_init__(self):
        if isinstance(self.min_len, bool) or not isinstance(self.min_len, int) or self.min_len < 1:
            raise ValueError(f"min_len must be an int of at least 1, got {self.min_len!r}")

    def find(self, network: Network) -> list[tuple[int, int, int]]:
        """`(source, first_slot, last_slot)` for each run, sorted by source, then first slot."""
        runs = []
        for s in sorted(network.order):
            first = None
            for j, slot in enumerate(network.slots):
                if not slot.cells[s]:
                    if first is None:
                        first = j
                elif first is not None:
                    runs.append((s, first, j - 1))
                    first = None
            if first is not None:
                runs.append((s, first, len(network.slots) - 1))
        return [run for run in runs if run[2] - run[1] + 1 >= self.min_len]


def without(slot: Slot, network: Network, silent: set[int]) -> Slot:
    """A copy of the slot without the cells of the silent sources; the weights are summed again."""
    cells = {s: c for s, c in slot.cells.items() if s not in silent}
    weights: dict = {}
    for s in network.order:
        if s in cells:
            key = network.key(network.values_of(s, cells[s]))
            weights[key] = weights.get(key, 0.0) + network.weight(s)
    return Slot(cells, weights)
