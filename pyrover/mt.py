"""Translation edit rate (TER) and ROVER on a TER skeleton, for machine translation outputs."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.align import ProgressiveAligner
from pyrover.metrics import alignment
from pyrover.network import Network
from pyrover.result import Result
from pyrover.rover import ROVER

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
    ids: dict = {}  # one int for each key, so the search compares ints
    hyp_keys = [ids.setdefault(key(v), len(ids)) for v in hyp]
    best = None
    for index, reference in enumerate(refs):
        found = _search([ids.setdefault(key(v), len(ids)) for v in reference], hyp_keys, max_shift, max_distance)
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


def _search(ref: list[int], keys: list[int], max_shift: int, max_distance: int):
    """Greedy shifts against one reference: (edits, shifts, original indexes in the shifted order)."""
    order = list(range(len(keys)))
    current = list(keys)
    distance = _distance(ref, current)
    shifts: list[Shift] = []
    while distance:
        best = None
        pairs = alignment(ref, current)
        for shift, after in _candidates(ref, current, pairs, max_shift, max_distance, distance):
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


def _candidates(ref: list[int], hyp: list[int], pairs, max_shift: int, max_distance: int, distance: int):
    """Every shift that keeps the three constraints of Snover et al. and the limits, with the distance after it.

    `pairs` is one optimal alignment of `hyp` to `ref`. A block is in place when its words are exact matches of
    consecutive reference words, and a stretch of the reference is matched when its words are exact matches of
    consecutive hypothesis words.

    The distance of `hyp[:i]` to `ref[:k]` and of `hyp[i:]` to `ref[k:]` is tabled once. A shift changes only the
    words between its two ends, so every other distance extends a row of these tables.

    A shift is yielded only when its distance is `lowest` and below `distance`, the distance of `hyp`: the caller
    takes a shift only with a gain of at least 1, and the distance after a shift is never above `lowest`."""
    ref_of = {j: i for i, j in pairs if i is not None and j is not None and ref[i] == hyp[j]}
    hyp_of = {i: j for j, i in ref_of.items()}
    n, m = len(hyp), len(ref)
    starts_at: dict[int, list[int]] = {}
    for d, word in enumerate(ref):
        starts_at.setdefault(word, []).append(d)
    rref = ref[::-1]
    head = _lev_rows(hyp, ref)  # head[i][k]: hyp[:i] to ref[:k]
    tail = _lev_rows(hyp[::-1], rref)  # tail[n - i][m - k]: hyp[i:] to ref[k:]
    for length in range(min(max_shift, n), 0, -1):
        for start in range(n - length + 1):
            block = hyp[start : start + length]
            if _in_place(ref_of, range(start, start + length)):
                continue  # constraint 2
            targets = [
                d for d in starts_at.get(block[0], ())
                if d + length <= m and ref[d : d + length] == block and not _in_place(hyp_of, range(d, d + length))  # constraints 1 and 3
            ]
            if not targets:
                continue
            end = start + length
            options = range(max(0, start - max_distance), min(n - length, start + max_distance) + 1)  # includes start
            # front[t][d]: rest[:t] to ref[:d]; back[t][d]: rest[t:] to ref[d:] (as ref[m - d] of the reversed rows)
            front = {t: head[t] for t in options if t <= start}
            row = head[start]
            for t in range(start + 1, options.stop):
                row = _next_row(row, hyp[t + length - 1], ref)
                front[t] = row
            back = {t: tail[n - t - length] for t in options if t >= start}
            row = tail[n - end]
            for t in range(start - 1, options.start - 1, -1):
                row = _next_row(row, hyp[t], rref)
                back[t] = row
            for d in targets:
                # the block matches ref[d : d + length], so its position costs the edits of the words before and after it
                costs = {t: front[t][d] + back[t][m - d - length] for t in options}
                lowest = min(costs.values())
                if lowest >= distance:
                    continue
                for to in options:
                    if costs[to] != lowest:
                        continue
                    shift = Shift(start, length, to)
                    after = _distance_after(hyp, ref, head, tail, shift)
                    # constraint 1 after the shift: an optimal alignment matches the block to ref[d : d + length].
                    # `lowest` is the least distance with that match, so it holds exactly when the distance is `lowest`.
                    if after == lowest:
                        yield shift, after


def _distance_after(hyp: list[int], ref: list[int], head, tail, shift: Shift) -> int:
    """The distance of `ref` to `hyp` after `shift`. Words before the first end and after the last end keep their rows."""
    n, m = len(hyp), len(ref)
    low = min(shift.start, shift.to)
    high = max(shift.start, shift.to) + shift.length
    block = hyp[shift.start : shift.start + shift.length]
    if shift.to >= shift.start:
        middle = hyp[shift.start + shift.length : shift.to + shift.length] + block
    else:
        middle = block + hyp[shift.to : shift.start]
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


def _in_place(matched: dict[int, int], positions: range) -> bool:
    """Every position is an exact match, and the partners are consecutive."""
    partners = [matched.get(p) for p in positions]
    return None not in partners and all(b == a + 1 for a, b in zip(partners, partners[1:]))


class ConsensusMT(ROVER):
    """ROVER on a TER skeleton, for translations: the other hypotheses are reordered to the skeleton, then aligned.

    `skeleton` is "mbr" (Eq. 8 of Rosti et al. 2007), "given" (the first source), a source index, or "all"
    (one network for each source as skeleton, after Matusov et al. 2006; the consensus closest to the sources wins)."""

    SKELETONS = ("mbr", "given", "all")

    def __init__(
        self, *, skeleton="mbr", primary_bonus: float = 0.0, max_shift: int = MAX_SHIFT, max_distance: int = MAX_DISTANCE,
        **rover_kwargs,
    ):
        for name in ("order", "cost", "aligner"):
            if name in rover_kwargs:
                raise ValueError(f"ConsensusMT takes no {name}: the skeleton seeds the network and the others merge in caller order")
        if rover_kwargs.get("tokenizer", str.split) is not str.split:
            raise ValueError("ConsensusMT takes no tokenizer other than str.split")
        if not (skeleton in self.SKELETONS or (type(skeleton) is int and skeleton >= 0)):
            raise ValueError(f"skeleton must be one of {', '.join(self.SKELETONS)} or a source index, got {skeleton!r}")
        if type(primary_bonus) not in (int, float) or not (math.isfinite(primary_bonus) and primary_bonus >= 0):
            raise ValueError(f"primary_bonus must be a finite number of at least 0, got {primary_bonus!r}")
        if primary_bonus and skeleton != "all":
            raise ValueError('primary_bonus needs skeleton="all"')
        _check_limit("max_shift", max_shift)
        _check_limit("max_distance", max_distance)
        super().__init__(**rover_kwargs)
        self.skeleton = skeleton
        self.primary_bonus = primary_bonus
        self.max_shift = max_shift
        self.max_distance = max_distance

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        sources = self.prepare(self._sources(hyps, weights))
        if self.skeleton == "all" and sources:
            return self._all(sources, range(len(sources))).network
        return self._build(sources, range(len(sources)))

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Result:
        sources = self.prepare(self._sources(hyps, weights))
        if self.skeleton == "all" and sources:
            return self._all(sources, range(len(sources)))
        return self.vote(self._build(sources, range(len(sources))))

    def combine_nbest(self, lists, weights: Sequence[float] | None = None) -> Result:
        """Combine the N-best lists of the systems, best first.

        The entry of rank r (counted from 1) of list i has the weight `weights[i] / (1 + r)`. Only the rank-1 entries
        can be the skeleton, and an int `skeleton` counts lists."""
        lists = [list(entries) for entries in lists]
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
        sources = self.prepare(self._sources(flat, entry_weights))
        if self.skeleton == "all" and sources:
            return self._all(sources, firsts)
        return self.vote(self._build(sources, firsts))

    def _all(self, sources, firsts) -> Result:
        """One network for each possible skeleton, voted. The consensus with the lowest summed TER to the original
        sources wins (Eq. 8 with the consensus in place of a source); a tie goes to the lower summed TER of the
        consensus to the sources, then to the first skeleton."""
        firsts = list(firsts)
        originals = {i: [t.value for t in sources[i].tokens] for i in firsts}
        best = None
        for k in firsts:
            result = self.vote(self._build(sources, firsts, k, bonus=True))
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

    def _build(self, sources, firsts, skeleton=None, bonus: bool = False) -> Network:
        """The network of one skeleton. `firsts` are the sources that can be the skeleton."""
        if not sources:
            network = ProgressiveAligner().build([])
            network.skeleton = None
            return network
        cache: dict = {}  # TER of each ordered pair, once for this network
        if skeleton is None:
            skeleton = self._choose_skeleton(sources, firsts, cache)
        reordered = [h if i == skeleton else dataclasses.replace(h, tokens=self._ter(sources, i, skeleton, cache).shifted) for i, h in enumerate(sources)]
        if bonus:
            reordered[skeleton] = dataclasses.replace(reordered[skeleton], weight=reordered[skeleton].weight * (1 + self.primary_bonus))
        order = [skeleton, *(i for i in range(len(reordered)) if i != skeleton)]
        network = ProgressiveAligner(order=lambda _: order).build(reordered)
        network.skeleton = skeleton
        return network

    def _ter(self, sources, i: int, j: int, cache: dict) -> TER:
        """TER of source i against source j."""
        if (i, j) not in cache:
            cache[i, j] = ter(
                sources[i].tokens, sources[j].tokens,
                max_shift=self.max_shift, max_distance=self.max_distance, key=_value,
            )
        return cache[i, j]

    def _choose_skeleton(self, sources, firsts, cache: dict) -> int:
        firsts = list(firsts)
        if self.skeleton == "given":
            return firsts[0]
        if type(self.skeleton) is int:
            if self.skeleton >= len(firsts):
                raise ValueError(f"skeleton {self.skeleton} is out of range for {len(firsts)} sources")
            return firsts[self.skeleton]
        # Eq. 8: the lowest sum of the edits of the others against it; the first of equal sums
        sums = {i: sum(self._ter(sources, j, i, cache).edits for j in firsts if j != i) for i in firsts}
        return min(firsts, key=lambda i: (sums[i], i))


def _value(token):
    return token.value
