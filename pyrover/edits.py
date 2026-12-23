"""The table of the edit distance: an insertion, a deletion and a substitution cost 1. Internal: no public names."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

__all__ = []


def next_row(row: list[int], x: Any, b: Sequence, step: int = 1, hit: int = 0) -> list[int]:
    """The row of `a + [x]` against each prefix of `b`, from the row of `a`. An edit adds `step`, a pair of equal values adds `hit`."""
    left = row[0] + step
    new = [left]
    for y, diag, up in zip(b, row, row[1:]):
        low = diag + hit if y == x else diag + step
        up += step
        if up < low:
            low = up
        left += step
        if left < low:
            low = left
        left = low
        new.append(low)
    return new


def edit_rows(a: Sequence, b: Sequence) -> list[list[int]]:
    """rows[i][k]: the edit distance of a[:i] and b[:k]."""
    rows = [list(range(len(b) + 1))]
    for x in a:
        rows.append(next_row(rows[-1], x, b))
    return rows


def value_bits(b: Sequence) -> dict[Any, int]:
    """For each value of `b`, an integer with the bit k set where b[k] is the value."""
    bits: dict[Any, int] = {}
    for k, value in enumerate(b):
        bits[value] = bits.get(value, 0) | 1 << k
    return bits


def advance(row: tuple[int, int], words: Sequence, bits: dict[Any, int], full: int) -> tuple[int, int]:
    """The row of `a + words` from the row of `a`, one bit for each value of `b` (Myers 1999, section 3).

    A row is (rises, falls): bit k is set where the distance to b[:k + 1] is one more, or one less, than to b[:k]. So
    the distance to `b` is len(a) + rises.bit_count() - falls.bit_count(). The row of an empty `a` is (full, 0), and
    `full` has a bit for each value of `b`."""
    rises, falls = row
    for word in words:
        equal = bits.get(word, 0)
        level = ((equal & rises) + rises ^ rises) | equal
        up = (falls | full & ~(level | rises)) << 1 | 1
        down = (rises & level) << 1
        steep = equal | falls
        rises = (down | ~(steep | up)) & full
        falls = up & steep & full
    return rises, falls


def edit_distance(a: Sequence, b: Sequence) -> int:
    row = list(range(len(b) + 1))
    for x in a:
        row = next_row(row, x, b)
    return row[-1]


@lru_cache(maxsize=65536)
def spelling_distance(a: str, b: str) -> float:
    """The edit distance of the characters, divided by the longer length (0 for two empty strings)."""
    return 0.0 if a == b else edit_distance(a, b) / max(len(a), len(b))
