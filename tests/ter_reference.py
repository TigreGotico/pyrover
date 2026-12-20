"""Frozen copy of the TER search of pyrover.mt before the speed work; the differential tests compare against it."""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from typing import Any

from pyrover.metrics import alignment, edit_counts
from pyrover.mt import MAX_DISTANCE, MAX_SHIFT, TER, Shift


def ter(
    hypothesis: str | Sequence[Hashable],
    references: str | Sequence,
    *,
    max_shift: int = MAX_SHIFT,
    max_distance: int = MAX_DISTANCE,
    key: Callable[[Any], Hashable] | None = None,
) -> TER:
    """Translation edit rate of `hypothesis` against the closest reference (Snover et al. 2006).

    A str is split on white space, as a hypothesis and as a single reference. With a str `hypothesis`, `references`
    is a str or a list of str. Otherwise `references` is one sequence of values, or a list or tuple whose items are all lists or tuples (one for each
    reference). `key` maps a value to the key that is compared; the default is the value.
    """
    _check_limit("max_shift", max_shift)
    _check_limit("max_distance", max_distance)
    hyp = hypothesis.split() if isinstance(hypothesis, str) else list(hypothesis)
    refs = _references(hypothesis, references)
    key = key or _identity
    hyp_keys = [key(v) for v in hyp]
    best = None
    for index, reference in enumerate(refs):
        found = _search([key(v) for v in reference], hyp_keys, max_shift, max_distance)
        if best is None or found[0] < best[0][0]:
            best = (found, index)
    (edits, shifts, order), index = best
    return TER(edits, sum(map(len, refs)) / len(refs), shifts, tuple(hyp[i] for i in order), index)


def _identity(value):
    return value


def _check_limit(name: str, value) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer of at least 0, got {value!r}")


def _references(hypothesis, references) -> list[list]:
    if isinstance(hypothesis, str):
        items = [references] if isinstance(references, str) else list(references)
        if not all(isinstance(r, str) for r in items):
            raise ValueError("with a str hypothesis, each reference must be a str")
        refs = [r.split() for r in items]
    elif isinstance(references, str):
        refs = [references.split()]
    elif isinstance(references, (list, tuple)) and references and all(isinstance(r, (list, tuple)) for r in references):
        refs = [list(r) for r in references]
    else:
        refs = [list(references)]
    if not refs:
        raise ValueError("references is empty")
    return refs


def _search(ref: list, keys: list, max_shift: int, max_distance: int):
    """Greedy shifts against one reference: (edits, shifts, original indexes in the shifted order)."""
    order = list(range(len(keys)))
    current = list(keys)
    distance = edit_counts(ref, current).errors
    shifts: list[Shift] = []
    while distance:
        best = None
        pairs = alignment(ref, current)
        for shift, moved, after in _candidates(ref, current, pairs, max_shift, max_distance):
            gain = distance - after
            rank = (gain, shift.length, -shift.start, -shift.to)
            if gain >= 1 and (best is None or rank > best[0]):
                best = (rank, shift)
        if best is None:
            break
        shift = best[1]
        distance -= best[0][0]
        order = _move(order, shift)
        current = _move(current, shift)
        shifts.append(shift)
    return len(shifts) + distance, tuple(shifts), order


def _move(items: list, shift: Shift) -> list:
    block = items[shift.start : shift.start + shift.length]
    rest = items[: shift.start] + items[shift.start + shift.length :]
    return rest[: shift.to] + block + rest[shift.to :]


def _candidates(ref: list, hyp: list, pairs, max_shift: int, max_distance: int):
    """Every shift that keeps the three constraints of Snover et al. and the limits, with the moved hypothesis and its distance.

    `pairs` is one optimal alignment of `hyp` to `ref`. A block is in place when its words are exact matches of
    consecutive reference words, and a stretch of the reference is matched when its words are exact matches of
    consecutive hypothesis words."""
    ref_of = {j: i for i, j in pairs if i is not None and j is not None and ref[i] == hyp[j]}
    hyp_of = {i: j for j, i in ref_of.items()}
    n = len(hyp)
    for length in range(min(max_shift, n), 0, -1):
        for start in range(n - length + 1):
            block = hyp[start : start + length]
            if _in_place(ref_of, range(start, start + length)):
                continue  # constraint 2
            targets = [
                d for d in range(len(ref) - length + 1)
                if ref[d : d + length] == block and not _in_place(hyp_of, range(d, d + length))  # constraints 1 and 3
            ]
            if not targets:
                continue
            rest = hyp[:start] + hyp[start + length :]
            front, back = _lev_rows(rest, ref), _lev_rows(rest[::-1], ref[::-1])
            for d in targets:
                # the block matches ref[d : d + length], so its position costs the edits of the words before and after it
                options = [t for t in range(len(rest) + 1) if abs(t - start) <= max_distance]  # includes start
                costs = {t: front[t][d] + back[len(rest) - t][len(ref) - d - length] for t in options}
                lowest = min(costs.values())
                for to in (t for t in options if costs[t] == lowest):
                    shift = Shift(start, length, to)
                    moved = _move(hyp, shift)
                    after = edit_counts(ref, moved).errors
                    # constraint 1 after the shift: an optimal alignment matches the block to ref[d : d + length].
                    # `lowest` is the least distance with that match, so it holds exactly when the distance is `lowest`.
                    if after == lowest:
                        yield shift, moved, after


def _lev_rows(a: list, b: list) -> list[list[int]]:
    """rows[i][k]: the edit distance of a[:i] and b[:k]."""
    row = list(range(len(b) + 1))
    rows = [row]
    for x in a:
        new = [row[0] + 1]
        for k, y in enumerate(b):
            new.append(min(row[k + 1] + 1, new[k] + 1, row[k] + (x != y)))
        rows.append(new)
        row = new
    return rows



def _in_place(matched: dict[int, int], positions: range) -> bool:
    """Every position is an exact match, and the partners are consecutive."""
    partners = [matched.get(p) for p in positions]
    return None not in partners and all(b == a + 1 for a, b in zip(partners, partners[1:]))
