"""Translation edit rate (TER) and ROVER on a TER skeleton, for machine translation outputs."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.align import ProgressiveAligner
from pyrover.metrics import alignment, edit_counts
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
        if skeleton is None:
            skeleton = self._choose_skeleton(sources, firsts)
        reordered = [h if i == skeleton else dataclasses.replace(h, tokens=self._ter(sources, i, skeleton).shifted) for i, h in enumerate(sources)]
        if bonus:
            reordered[skeleton] = dataclasses.replace(reordered[skeleton], weight=reordered[skeleton].weight * (1 + self.primary_bonus))
        order = [skeleton, *(i for i in range(len(reordered)) if i != skeleton)]
        network = ProgressiveAligner(order=lambda _: order).build(reordered)
        network.skeleton = skeleton
        return network

    def _ter(self, sources, i: int, j: int) -> TER:
        """TER of source i against source j."""
        return ter(
            sources[i].tokens, sources[j].tokens,
            max_shift=self.max_shift, max_distance=self.max_distance, key=_value,
        )

    def _choose_skeleton(self, sources, firsts) -> int:
        firsts = list(firsts)
        if self.skeleton == "given":
            return firsts[0]
        if type(self.skeleton) is int:
            if self.skeleton >= len(firsts):
                raise ValueError(f"skeleton {self.skeleton} is out of range for {len(firsts)} sources")
            return firsts[self.skeleton]
        # Eq. 8: the lowest sum of the edits of the others against it; the first of equal sums
        sums = {i: sum(self._ter(sources, j, i).edits for j in firsts if j != i) for i in firsts}
        return min(firsts, key=lambda i: (sums[i], i))


def _value(token):
    return token.value
