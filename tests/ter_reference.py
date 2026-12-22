"""Clean-room reference for the TER rules documented in ``docs/ter.md``."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pyrover.mt import Shift, TER


def _parts(value: Any, split_string: bool) -> tuple[tuple, tuple]:
    """Return original values and the values on which comparisons operate."""
    if split_string and isinstance(value, str):
        words = tuple(value.split())
        return words, words
    tokens = getattr(value, "tokens", None)
    if tokens is not None and not isinstance(value, (str, list, tuple)):
        original = tuple(tokens)
        return original, tuple(token.value for token in original)
    original = tuple(value)
    return original, original


def _references(references: Any, split_string: bool) -> list[tuple[tuple, tuple]]:
    if split_string and isinstance(references, str):
        return [_parts(references, True)]
    if not split_string and isinstance(references, (list, tuple)):
        if not references:
            return [((), ())]
        if all(isinstance(item, (list, tuple)) for item in references):
            return [_parts(item, False) for item in references]
    if split_string and isinstance(references, (list, tuple)):
        if not references:
            return [((), ())]
        return [_parts(item, True) for item in references]
    return [_parts(references, split_string)]


def _table(hyp: tuple, ref: tuple) -> list[list[int]]:
    n, m = len(hyp), len(ref)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        table[i][0] = i
    for k in range(1, m + 1):
        table[0][k] = k
    for i in range(1, n + 1):
        row, previous = table[i], table[i - 1]
        word = hyp[i - 1]
        for k in range(1, m + 1):
            pair = previous[k - 1] + (word != ref[k - 1])
            row[k] = min(pair, previous[k] + 1, row[k - 1] + 1)
    return table


def _distance(hyp: tuple, ref: tuple) -> int:
    """Exact edit distance, using only two rows."""
    if not hyp:
        return len(ref)
    if not ref:
        return len(hyp)
    previous = list(range(len(ref) + 1))
    for i, word in enumerate(hyp, 1):
        row = [i] + [0] * len(ref)
        for k, other in enumerate(ref, 1):
            row[k] = min(
                previous[k - 1] + (word != other),
                previous[k] + 1,
                row[k - 1] + 1,
            )
        previous = row
    return previous[-1]


def _alignment(hyp: tuple, ref: tuple, table: list[list[int]]):
    """Trace one alignment using the documented pair/insertion/deletion order."""
    steps = []
    i, k = len(hyp), len(ref)
    while i or k:
        if i and k:
            cost = 0 if hyp[i - 1] == ref[k - 1] else 1
            if table[i][k] == table[i - 1][k - 1] + cost:
                steps.append(("pair", i - 1, k - 1, cost == 0))
                i -= 1
                k -= 1
                continue
        if i and table[i][k] == table[i - 1][k] + 1:
            steps.append(("insertion", i - 1, k, False))
            i -= 1
            continue
        # A deletion is always available at a cell not resolved above.
        steps.append(("deletion", i, k - 1, False))
        k -= 1
    steps.reverse()

    hyp_wrong = [False] * len(hyp)
    ref_wrong = [False] * len(ref)
    ref_pos = [-1] * len(ref)
    hyp_index = 0
    for kind, i, k, match in steps:
        if kind == "pair":
            ref_pos[k] = i
            hyp_index = i + 1
            if not match:
                hyp_wrong[i] = True
                ref_wrong[k] = True
        elif kind == "insertion":
            hyp_wrong[i] = True
            hyp_index = i + 1
        else:
            ref_wrong[k] = True
            ref_pos[k] = hyp_index - 1
    return hyp_wrong, ref_wrong, ref_pos


def _stretches(hyp: tuple, ref: tuple, max_shift: int) -> dict[tuple, list[int]]:
    """Index reference blocks whose words all occur in the hypothesis."""
    words = set(hyp)
    result: dict[tuple, list[int]] = {}
    for target in range(len(ref)):
        block = []
        for k in range(target, min(len(ref), target + max_shift)):
            if ref[k] not in words:
                break
            block.append(ref[k])
            result.setdefault(tuple(block), []).append(target)
    return result


def _move(values: tuple, start: int, length: int, to: int) -> tuple:
    block = values[start : start + length]
    rest = values[:start] + values[start + length :]
    return rest[:to] + block + rest[to:]


def _destination(behind: int, start: int, last: int, n: int) -> int:
    length = last - start + 1
    if behind < start:
        return behind + 1
    if behind > last:
        return behind - (last - start)
    return min(behind, n - length)


def _candidates(
    hyp: tuple,
    ref: tuple,
    hyp_wrong: list[bool],
    ref_wrong: list[bool],
    ref_pos: list[int],
    max_shift: int,
    max_distance: int,
):
    """Gather candidates in block-length groups, preserving creation order."""
    n = len(hyp)
    groups: list[list[tuple[int, int, int]]] = [[] for _ in range(max_shift + 1)]
    stretches = _stretches(hyp, ref, max_shift)
    for start in range(n):
        for last in range(start, min(n, start + max_shift)):
            length = last - start + 1
            targets = stretches.get(hyp[start : last + 1])
            if not targets:
                break
            if not any(hyp_wrong[start : last + 1]):
                continue
            reachable = False
            for target in targets:
                position = ref_pos[target]
                if (
                    position == start
                    or start <= position <= last
                    or position < start - max_distance
                    or position > start + max_distance
                ):
                    continue
                reachable = True
                if not any(ref_wrong[target : target + length]):
                    continue
                for offset in range(-1, length):
                    if offset == -1 and target == 0:
                        behind = -1
                    else:
                        behind = ref_pos[target + offset]
                    if behind == start:
                        continue
                    to = _destination(behind, start, last, n)
                    groups[length].append((start, length, to))
            if not reachable:
                break
    return groups


def _one_reference(
    original: tuple,
    hyp: tuple,
    ref: tuple,
    max_shift: int,
    max_distance: int,
):
    if not hyp or not ref:
        return max(len(hyp), len(ref)), (), original

    shifts = []
    shifted = original
    current = hyp
    while True:
        table = _table(current, ref)
        distance = table[-1][-1]
        if max_shift == 0 or max_distance == 0:
            return distance + len(shifts), tuple(shifts), shifted
        hyp_wrong, ref_wrong, ref_pos = _alignment(current, ref, table)
        groups = _candidates(
            current, ref, hyp_wrong, ref_wrong, ref_pos, max_shift, max_distance
        )
        best = None
        best_distance = None
        best_shifted = None
        best_keys = None
        for length in range(max_shift, 0, -1):
            for start, block_length, to in groups[length]:
                candidate_keys = _move(current, start, block_length, to)
                candidate_distance = _distance(candidate_keys, ref)
                if candidate_distance < distance and (
                    best is None or candidate_distance < best_distance
                ):
                    best = (start, block_length, to)
                    best_distance = candidate_distance
                    best_keys = candidate_keys
                    best_shifted = _move(shifted, start, block_length, to)
        if best is None:
            return distance + len(shifts), tuple(shifts), shifted
        start, length, to = best
        shifts.append(Shift(start=start, length=length, to=to))
        shifted = best_shifted
        current = best_keys


def ter(
    hypothesis: Any,
    references: Any,
    *,
    max_shift: int = 10,
    max_distance: int = 50,
    key: Callable[[Any], Any] | None = None,
) -> TER:
    """Count TER edits using the ten public rules in ``docs/ter.md``."""
    if not isinstance(max_shift, int) or max_shift < 0:
        raise ValueError("max_shift must be an integer of at least 0")
    if not isinstance(max_distance, int) or max_distance < 0:
        raise ValueError("max_distance must be an integer of at least 0")

    split_string = isinstance(hypothesis, str)
    original, hyp_values = _parts(hypothesis, split_string)
    refs = _references(references, split_string)
    key = key or (lambda value: value)
    hyp = tuple(key(value) for value in hyp_values)
    ref_keys = [tuple(key(value) for value in values) for _, values in refs]

    best = None
    for index, ((ref_original, _), ref) in enumerate(zip(refs, ref_keys)):
        edits, shifts, shifted = _one_reference(
            original, hyp, ref, max_shift, max_distance
        )
        if best is None or edits < best[0]:
            best = (edits, index, shifts, shifted)
    edits, reference, shifts, shifted = best
    words = sum(len(original_ref) for original_ref, _ in refs) / len(refs)
    return TER(
        edits=edits,
        words=words,
        shifts=shifts,
        shifted=tuple(shifted),
        reference=reference,
    )
