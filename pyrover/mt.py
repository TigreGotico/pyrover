"""Translation edit rate (TER) and ROVER on a TER skeleton, for machine translation outputs."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.align import ProgressiveAligner
from pyrover.network import Network
from pyrover.result import Result
from pyrover.rover import ROVER
from pyrover.tokens import Hypothesis, Token, _source_list

__all__ = ["ConsensusMT", "MultiSkeletonMT", "Shift", "TER", "ter"]

MAX_SHIFT = 10
MAX_DISTANCE = 50


@dataclass(frozen=True, slots=True)
class Shift:
    start: int  # first position of the block, in the hypothesis before this shift
    length: int
    to: int  # first position of the block, in the hypothesis without the block


@dataclass(frozen=True, slots=True)
class TER:
    edits: int
    words: float  # average length of the references
    shifts: tuple[Shift, ...]  # in the order applied
    shifted: tuple  # the hypothesis after all shifts, as the original values
    reference: int  # index of the closest reference

    @property
    def score(self) -> float:
        if self.words == 0:
            return math.inf if self.edits else 0.0
        return self.edits / self.words


def ter(
    hypothesis: str | Hypothesis | Sequence[Hashable],
    references: str | Hypothesis | Sequence,
    *,
    max_shift: int = MAX_SHIFT,
    max_distance: int = MAX_DISTANCE,
    key: Callable[[Any], Hashable] | None = None,
) -> TER:
    """Translation edit rate of `hypothesis` against the closest reference (Snover et al. 2006).

    A str is split on white space, as a hypothesis and as a single reference. With a str `hypothesis`, `references`
    is a str or a list of str. Otherwise `references` is one sequence of values, or a list or tuple whose items are all lists or tuples (one for each
    reference). A `Hypothesis` is the sequence of its tokens. `key` maps an item to the key that is compared; the
    default is the item, and the value of a `Token`.
    """
    _check_limit("max_shift", max_shift)
    _check_limit("max_distance", max_distance)
    hyp = hypothesis.split() if isinstance(hypothesis, str) else _items(hypothesis)
    refs = _references(hypothesis, references)
    key = key or _compared
    ids: dict = {}  # one int for each key, so the search compares ints
    hyp_keys = [ids.setdefault(key(v), len(ids)) for v in hyp]
    best = None
    for index, reference in enumerate(refs):
        found = _search([ids.setdefault(key(v), len(ids)) for v in reference], hyp_keys, max_shift, max_distance)
        if best is None or found[0] < best[0][0]:
            best = (found, index)
    (edits, shifts, order), index = best
    return TER(edits, sum(map(len, refs)) / len(refs), shifts, tuple(hyp[i] for i in order), index)


def _compared(item):
    return item.value if isinstance(item, Token) else item


def _items(sequence) -> list:
    return list(sequence.tokens if isinstance(sequence, Hypothesis) else sequence)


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
    elif isinstance(references, (list, tuple)) and references and all(isinstance(r, (list, tuple, Hypothesis)) for r in references):
        refs = [_items(r) for r in references]
    else:
        refs = [_items(references)]
    if not refs:
        raise ValueError("references is empty")
    return refs


def _search(ref: list[int], keys: list[int], max_shift: int, max_distance: int):
    """Greedy shifts against one reference: (edits, shifts, original indexes in the shifted order)."""
    order = list(range(len(keys)))
    current = list(keys)
    blocks = _ref_blocks(ref, set(keys), max_shift)
    head = _lev_rows(current, ref)
    distance = head[-1][-1]
    shifts: list[Shift] = []
    while distance:
        found = _best_shift(ref, current, blocks, head, distance, max_shift, max_distance)
        if found is None:
            break
        shift, distance = found
        order = _move(order, shift)
        current = _move(current, shift)
        head = _lev_rows(current, ref)
        shifts.append(shift)
    return len(shifts) + distance, tuple(shifts), order


def _move(items: list, shift: Shift) -> list:
    block = items[shift.start : shift.start + shift.length]
    rest = items[: shift.start] + items[shift.start + shift.length :]
    return rest[: shift.to] + block + rest[shift.to :]


def _ref_blocks(ref: list[int], words: set[int], max_shift: int) -> dict[tuple, list[int]]:
    """Every stretch of `ref` of at most `max_shift` words that are all in `words`, with its start positions, ascending."""
    blocks: dict[tuple, list[int]] = {}
    for start in range(len(ref)):
        for end in range(start, min(len(ref), start + max_shift)):
            if ref[end] not in words:
                break
            blocks.setdefault(tuple(ref[start : end + 1]), []).append(start)
    return blocks


def _best_shift(ref, hyp, blocks, head, distance: int, max_shift: int, max_distance: int):
    """The shift to apply and the distance after it, or None (rules in docs/ter.md).

    Candidates come longest block first, in the order of `_candidates`. The first one with the lowest distance
    after it wins, and only a distance below `distance` counts."""
    by_length = _candidates(ref, hyp, blocks, _error_marks(ref, hyp, head), max_shift, max_distance)
    if not any(by_length):
        return None
    tail = _lev_rows(hyp[::-1], ref[::-1])
    seen: dict[tuple, int] = {}
    best = None
    for length in range(len(by_length), 0, -1):
        for candidate in by_length[length - 1]:
            if best is not None and distance - best[1] - 1 >= 2 * length:
                return Shift(*best[0]), best[1]  # a block of L words changes the distance by at most 2L: no later shift wins
            if candidate not in seen:
                seen[candidate] = _distance_after(hyp, ref, head, tail, *candidate)
            after = seen[candidate]
            if after < distance and (best is None or after < best[1]):
                best = (candidate, after)
    return None if best is None else (Shift(*best[0]), best[1])


def _error_marks(ref: list[int], hyp: list[int], head):
    """`hyp_wrong[i]`: hypothesis word i is inserted or substituted. `ref_wrong[k]`: reference word k is deleted or
    substituted. `ref_pos[k]`: the hypothesis position of reference word k (for a deleted word, the last hypothesis
    position before it, -1 before the first).

    The alignment is traced back from the end, and a cell keeps the first of equal costs in the order pair,
    insertion, deletion (docs/ter.md)."""
    i, k = len(hyp), len(ref)
    steps = []
    while i or k:
        cost = head[i][k]
        if i and k and head[i - 1][k - 1] + (hyp[i - 1] != ref[k - 1]) == cost:
            steps.append("match" if hyp[i - 1] == ref[k - 1] else "sub")
            i -= 1
            k -= 1
        elif i and head[i - 1][k] + 1 == cost:
            steps.append("ins")
            i -= 1
        else:
            steps.append("del")
            k -= 1
    hyp_wrong = [False] * len(hyp)
    ref_wrong = [False] * len(ref)
    ref_pos = [0] * len(ref)
    h = r = -1
    for step in reversed(steps):
        if step == "ins":
            h += 1
            hyp_wrong[h] = True
            continue
        r += 1
        ref_wrong[r] = step != "match"
        if step == "del":
            ref_pos[r] = h
        else:
            h += 1
            ref_pos[r] = h
            hyp_wrong[h] = step == "sub"
    return hyp_wrong, ref_wrong, ref_pos


def _candidates(ref, hyp, blocks, marks, max_shift: int, max_distance: int) -> list[list[tuple[int, int, int]]]:
    """The shifts to try, as (start, length, to), grouped by length minus 1 (rules in docs/ter.md).

    A block of `hyp` is a candidate when `ref` holds the same words. It goes behind the hypothesis word that the
    alignment pairs with a reference word of a match, or to the front."""
    hyp_wrong, ref_wrong, ref_pos = marks
    by_size: list[list[tuple[int, int, int]]] = [[] for _ in range(min(max_shift, len(hyp)))]
    if max_shift <= 0 or max_distance <= 0:
        return by_size
    for start in range(len(hyp)):
        for last in range(start, min(len(hyp), start + max_shift)):
            matches = blocks.get(tuple(hyp[start : last + 1]))
            if matches is None:
                break
            if not any(hyp_wrong[start : last + 1]):
                continue
            size = last - start
            in_range = False
            for target in matches:
                anchor = ref_pos[target]
                if anchor == start or start <= anchor <= last or abs(anchor - start) > max_distance:
                    continue
                in_range = True
                if not any(ref_wrong[target : target + size + 1]):
                    continue
                for offset in range(-1, size + 1):
                    if offset == -1 and target == 0:
                        behind = -1
                    else:
                        behind = ref_pos[target + offset]
                        if behind == start:
                            continue
                    by_size[size].append((start, size + 1, _destination(start, last, behind, len(hyp))))
            if not in_range:
                break
    return by_size


def _destination(start: int, last: int, behind: int, total: int) -> int:
    """The position of the block in the hypothesis without it, when it goes behind hypothesis word `behind` (-1: first).

    A word inside the block moves the block forward by `behind - start` words, but not past the last word."""
    if behind < start:
        return behind + 1
    if behind > last:
        return behind - (last - start)
    return min(behind, total - (last - start + 1))


def _distance_after(hyp: list[int], ref: list[int], head, tail, start: int, length: int, to: int) -> int:
    """The distance of `ref` to `hyp` after a shift. Words before the first end and after the last end keep their rows."""
    n, m = len(hyp), len(ref)
    low = min(start, to)
    high = max(start, to) + length
    block = hyp[start : start + length]
    if to >= start:
        middle = hyp[start + length : to + length] + block
    else:
        middle = block + hyp[to : start]
    row = head[low]
    for word in middle:
        row = _next_row(row, word, ref)
    suffix = tail[n - high]
    return min(row[k] + suffix[m - k] for k in range(m + 1))


def _distance(a: list[int], b: list[int]) -> int:
    row = list(range(len(b) + 1))
    for x in a:
        row = _next_row(row, x, b)
    return row[-1]


def _next_row(row: list[int], x: int, b: list[int]) -> list[int]:
    """The edit distances of a[:i + 1] to every prefix of b, from those of a[:i]."""
    left = row[0] + 1
    new = [left]
    append = new.append
    for y, diag, up in zip(b, row, row[1:]):
        low = diag if x == y else diag + 1
        up += 1
        if up < low:
            low = up
        left += 1
        if left < low:
            low = left
        append(low)
        left = low
    return new


def _lev_rows(a: list[int], b: list[int]) -> list[list[int]]:
    """rows[i][k]: the edit distance of a[:i] and b[:k]."""
    row = list(range(len(b) + 1))
    rows = [row]
    for x in a:
        row = _next_row(row, x, b)
        rows.append(row)
    return rows


class _SkeletonROVER(ROVER):
    """The alignment to a TER skeleton, which `ConsensusMT` and `MultiSkeletonMT` share. A subclass gives `_network`,
    the network of the prepared sources; `firsts` are the sources that can be the skeleton."""

    def __init__(self, *, max_shift: int = MAX_SHIFT, max_distance: int = MAX_DISTANCE, **rover_kwargs):
        name = type(self).__name__
        for argument in ("order", "cost", "aligner"):
            if argument in rover_kwargs:
                raise ValueError(f"{name} takes no {argument}: the skeleton seeds the network and the others merge in caller order")
        if rover_kwargs.get("tokenizer", str.split) is not str.split:
            raise ValueError(f"{name} takes no tokenizer other than str.split")
        _check_limit("max_shift", max_shift)
        _check_limit("max_distance", max_distance)
        super().__init__(**rover_kwargs)
        self.max_shift = max_shift
        self.max_distance = max_distance

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        sources = self.prepare(self._sources(hyps, weights))
        return self._network(sources, range(len(sources)))

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Result:
        sources = self.prepare(self._sources(hyps, weights))
        return self._result(sources, range(len(sources)))

    def _result(self, sources, firsts) -> Result:
        return self.vote(self._network(sources, firsts))

    def combine_nbest(self, lists, weights: Sequence[float] | None = None) -> Result:
        """Combine the N-best lists of the systems, best first.

        The entry of rank r (counted from 1) of list i has the weight `weights[i] / (1 + r)`. Only the rank-1 entries
        can be a skeleton."""
        lists = [_source_list(entries) for entries in _source_list(lists)]
        if any(not entries for entries in lists):
            raise ValueError("an N-best list needs at least one hypothesis")
        system = self.weights if weights is None else weights
        if system is not None and len(system) != len(lists):
            raise ValueError(f"{len(system)} weights for {len(lists)} systems")
        flat = [h for entries in lists for h in entries]
        entry_weights = [
            (1.0 if system is None else system[i]) / (1 + rank)
            for i, entries in enumerate(lists)
            for rank in range(1, len(entries) + 1)
        ]
        firsts = [sum(len(e) for e in lists[:i]) for i in range(len(lists))]
        return self._result(self.prepare(self._sources(flat, entry_weights)), firsts)

    def _build(self, sources, skeleton: int | None, cache: dict, bonus: float | None = None) -> Network:
        """The network with source `skeleton` as the skeleton; `bonus` raises its weight. None: there is no source."""
        if skeleton is None:
            network = ProgressiveAligner().build([])
            network.skeleton = None
            network.originals = ()
            return network
        reordered = [h if i == skeleton else dataclasses.replace(h, tokens=self._ter(sources, i, skeleton, cache).shifted) for i, h in enumerate(sources)]
        if bonus is not None:
            reordered[skeleton] = dataclasses.replace(reordered[skeleton], weight=reordered[skeleton].weight * (1 + bonus))
        order = [skeleton, *(i for i in range(len(reordered)) if i != skeleton)]
        network = ProgressiveAligner(order=lambda _: order).build(reordered)
        network.skeleton = skeleton
        network.originals = tuple(sources)
        return network

    def _ter(self, sources, i: int, j: int, cache: dict) -> TER:
        """TER of source i against source j."""
        if (i, j) not in cache:
            cache[i, j] = ter(
                sources[i].tokens, sources[j].tokens,
                max_shift=self.max_shift, max_distance=self.max_distance, key=_value,
            )
        return cache[i, j]


class ConsensusMT(_SkeletonROVER):
    """ROVER on a TER skeleton, for translations: the other hypotheses are reordered to the skeleton, then aligned
    (Rosti et al. 2007, section 5).

    `skeleton` is "mbr" (Eq. 8 of the paper), "given" (the first source) or a source index. In `combine_nbest`, an
    index counts lists."""

    SKELETONS = ("mbr", "given")

    def __init__(self, *, skeleton="mbr", **kwargs):
        if not (skeleton in self.SKELETONS or (type(skeleton) is int and skeleton >= 0)):
            raise ValueError(f"skeleton must be one of {', '.join(self.SKELETONS)} or a source index, got {skeleton!r}")
        super().__init__(**kwargs)
        self.skeleton = skeleton

    def _network(self, sources, firsts) -> Network:
        cache: dict = {}  # TER of each ordered pair, once for the choice and the network
        skeleton = self._choose_skeleton(sources, list(firsts), cache) if sources else None
        return self._build(sources, skeleton, cache)

    def _choose_skeleton(self, sources, firsts: list[int], cache: dict) -> int:
        if self.skeleton == "given":
            return firsts[0]
        if type(self.skeleton) is int:
            if self.skeleton >= len(firsts):
                raise ValueError(f"skeleton {self.skeleton} is out of range for {len(firsts)} sources")
            return firsts[self.skeleton]
        # Eq. 8: the lowest sum of the edits of the others against it; the first of equal sums
        sums = {i: sum(self._ter(sources, j, i, cache).edits for j in firsts if j != i) for i in firsts}
        return min(firsts, key=lambda i: (sums[i], i))


class MultiSkeletonMT(_SkeletonROVER):
    """Every hypothesis takes the role of the skeleton once (after Matusov et al. 2006): one network for each, voted,
    and the consensus closest to the sources wins.

    From the paper: every hypothesis as the primary translation, and `primary_bonus` for the arcs of that one. Not
    from the paper: TER aligns in place of GIZA++, the networks are not united in one lattice, and a rule of pyrover
    chooses the consensus."""

    def __init__(self, *, primary_bonus: float = 0.0, **kwargs):
        if type(primary_bonus) not in (int, float) or not (math.isfinite(primary_bonus) and primary_bonus >= 0):
            raise ValueError(f"primary_bonus must be a finite number of at least 0, got {primary_bonus!r}")
        super().__init__(**kwargs)
        self.primary_bonus = primary_bonus

    def _network(self, sources, firsts) -> Network:
        return self._result(sources, firsts).network if sources else self._build(sources, None, {})

    def _result(self, sources, firsts) -> Result:
        """The consensus with the lowest summed TER to the original sources (Eq. 8 of Rosti et al. with the consensus
        in place of a source); a tie goes to the lower summed TER of the consensus to the sources, then to the first
        skeleton."""
        if not sources:
            return self.vote(self._build(sources, None, {}))
        firsts = list(firsts)
        originals = {i: [t.value for t in sources[i].tokens] for i in firsts}
        best = None
        for k in firsts:
            result = self.vote(self._build(sources, k, {}, self.primary_bonus))
            out = result.values
            rank = (
                sum(self._edits(originals[j], out) for j in firsts),
                sum(self._edits(out, originals[j]) for j in firsts),
            )
            if best is None or rank < best[1]:
                best = (result, rank)
        return best[0]

    def _edits(self, hypothesis, reference) -> int:
        return ter(hypothesis, [reference], max_shift=self.max_shift, max_distance=self.max_distance).edits


def _value(token):
    return token.value
