"""Voting on labelled intervals of a continuous axis: `IntervalVote` and `DOVER` (Stolcke and Yoshioka 2019)."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from pyrover.tokens import _is_number

SPEECH_RULES = ("total", "winner")
RANK_EXPONENT = 0.1


@dataclass(frozen=True, slots=True)
class Interval:
    start: float
    end: float
    label: Hashable

    def __post_init__(self):
        for name in ("start", "end"):
            if not _is_number(getattr(self, name)):
                raise ValueError(f"Interval.{name} must be a finite number, got {getattr(self, name)!r}")
        if not self.start < self.end:
            raise ValueError(f"Interval needs start < end, got {self.start!r} and {self.end!r}")
        if self.label is None:
            raise ValueError("Interval.label must not be None")


def _check_weight(weight, what: str) -> None:
    if not _is_number(weight) or weight <= 0:
        raise ValueError(f"{what} must be a finite number greater than 0, got {weight!r}")


@dataclass(frozen=True, slots=True)
class Labelling:
    """One source: intervals that do not overlap, sorted by start."""

    intervals: tuple[Interval, ...]
    source: str = ""
    weight: float = 1.0

    def __post_init__(self):
        _check_weight(self.weight, "Labelling.weight")
        ordered = tuple(sorted(self.intervals, key=lambda i: (i.start, i.end)))
        for a, b in zip(ordered, ordered[1:]):
            if b.start < a.end:
                raise ValueError(f"intervals overlap inside one source: {a} and {b}")
        object.__setattr__(self, "intervals", ordered)

    @classmethod
    def of(cls, data, *, source: str | None = None, weight: float | None = None) -> Labelling:
        """A `Labelling`, or an iterable of `Interval` or `(start, end, label)` tuples."""
        if isinstance(data, Labelling):
            changes = {k: v for k, v in (("source", source), ("weight", weight)) if v is not None}
            return dataclasses.replace(data, **changes) if changes else data
        items = tuple(x if isinstance(x, Interval) else Interval(*x) for x in data)
        return cls(items, source or "", 1.0 if weight is None else weight)


def regions(labellings: Iterable[Labelling]) -> list[tuple[float, float]]:
    """The maximal segments between consecutive boundaries of any source, from the first start to the last end."""
    bounds = sorted({b for lab in labellings for i in Labelling.of(lab).intervals for b in (i.start, i.end)})
    return list(zip(bounds, bounds[1:]))


def _labels(intervals: Iterable[Interval]) -> list:
    """The labels in order of first appearance."""
    return list(dict.fromkeys(i.label for i in intervals))


def _overlaps(a: Sequence[Interval], b: Sequence[Interval]) -> dict[tuple, float]:
    """Common duration of each pair of labels (a, b), by a sweep over two sorted lists."""
    out: dict[tuple, float] = {}
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i].start, b[j].start), min(a[i].end, b[j].end)
        if lo < hi:
            key = (a[i].label, b[j].label)
            out[key] = out.get(key, 0) + (hi - lo)
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return out


def max_assignment(matrix: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Pairs (row, column) of an injective map with the largest summed weight, by the Hungarian method.

    The matrix is rectangular and has weights of 0 or more. A pair of weight 0 is not returned. Pairs are in row order.
    """
    n = len(matrix)
    m = len(matrix[0]) if n else 0
    if n == 0 or m == 0:
        return []
    transposed = n > m
    w = [list(col) for col in zip(*matrix)] if transposed else matrix
    pairs = _hungarian_min([[-x for x in row] for row in w])
    if transposed:
        pairs = [(j, i) for i, j in pairs]
    return [(i, j) for i, j in sorted(pairs) if matrix[i][j] > 0]


def _hungarian_min(cost: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Kuhn and Munkres with potentials, for n rows and m >= n columns; every row is matched."""
    n, m = len(cost), len(cost[0])
    u, v = [0] * (n + 1), [0] * (m + 1)
    owner, way = [0] * (m + 1), [0] * (m + 1)  # owner[j]: the row matched to column j (1-based, 0 for none)
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        slack, used = [math.inf] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], math.inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if reduced < slack[j]:
                    slack[j], way[j] = reduced, j0
                if slack[j] < delta:
                    delta, j1 = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    return [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]


class _Match(NamedTuple):
    pairs: list[tuple[Hashable, Hashable, float]]  # (label of a, label of b, common duration)
    matched: float  # summed duration of the pairs
    overlap: float  # duration with a label in both


def _best_map(a: Sequence[Interval], b: Sequence[Interval]) -> _Match:
    """The injective map of the labels of `a` to those of `b` with the longest summed common duration."""
    common = _overlaps(a, b)
    rows, cols = _labels(a), _labels(b)
    matrix = [[common.get((r, c), 0) for c in cols] for r in rows]
    pairs = [(rows[i], cols[j], matrix[i][j]) for i, j in max_assignment(matrix)]
    return _Match(pairs, sum(d for _, _, d in pairs), sum(common.values()))


@dataclass(frozen=True, slots=True)
class IntervalErrors:
    missed: float
    false_alarm: float
    confusion: float
    reference_time: float
    rate: float | None


def _rate(errors: float, reference_time: float) -> float | None:
    """Errors over the scored reference time (NIST RT-09 plan, section 6.1, for one label at a time)."""
    return errors / reference_time if reference_time else None


def _no_score_zones(reference: Sequence[Interval], collar: float) -> list[tuple[float, float]]:
    """Merged zones of +-collar around every boundary of the reference intervals."""
    zones = sorted(z for i in reference for z in ((i.start - collar, i.start + collar), (i.end - collar, i.end + collar)))
    merged: list[list[float]] = []
    for lo, hi in zones:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def _clip(intervals: Sequence[Interval], zones: Sequence[tuple[float, float]]) -> list[Interval]:
    """The parts of the intervals outside the zones."""
    out, j = [], 0
    for iv in intervals:
        while j < len(zones) and zones[j][1] <= iv.start:
            j += 1
        cursor, k = iv.start, j
        while k < len(zones) and zones[k][0] < iv.end:
            if zones[k][0] > cursor:
                out.append(Interval(cursor, zones[k][0], iv.label))
            cursor = max(cursor, zones[k][1])
            k += 1
        if cursor < iv.end:
            out.append(Interval(cursor, iv.end, iv.label))
    return out


def interval_error(reference, hypothesis, *, collar: float = 0.0) -> IntervalErrors:
    """Missed, false alarm and confusion time of `hypothesis` under the best injective map of its labels.

    The map is computed on all time. With `collar` above 0, time within +-collar of each boundary of a reference
    interval is then not scored, as `md-eval` does with its option `-c`.
    """
    if not _is_number(collar) or collar < 0:
        raise ValueError(f"collar must be a finite number of 0 or more, got {collar!r}")
    ref, hyp = Labelling.of(reference), Labelling.of(hypothesis)
    best = _best_map(ref.intervals, hyp.intervals)
    if collar > 0:
        zones = _no_score_zones(ref.intervals, collar)
        ref_items, hyp_items = _clip(ref.intervals, zones), _clip(hyp.intervals, zones)
        common = _overlaps(ref_items, hyp_items)
        overlap, matched = sum(common.values()), sum(common.get((r, h), 0) for r, h, _ in best.pairs)
    else:
        ref_items, hyp_items, overlap, matched = ref.intervals, hyp.intervals, best.overlap, best.matched
    ref_time = sum(i.end - i.start for i in ref_items)
    hyp_time = sum(i.end - i.start for i in hyp_items)
    missed, false_alarm, confusion = ref_time - overlap, hyp_time - overlap, overlap - matched
    return IntervalErrors(missed, false_alarm, confusion, ref_time, _rate(missed + false_alarm + confusion, ref_time))


@dataclass(frozen=True, slots=True)
class RegionVote:
    start: float
    end: float
    tally: tuple[tuple[Hashable, float], ...]  # (label, summed weight), in order of first support
    winner: Hashable | None
    tie: bool  # two or more labels have the highest tally
    speech_weight: float  # summed weight of the sources that have a label here
    label: Hashable | None  # the output label; None when the region is not kept


@dataclass(frozen=True, slots=True)
class IntervalResult:
    intervals: tuple[Interval, ...]
    regions: tuple[RegionVote, ...]
    mapping: tuple[dict, ...] = ()  # DOVER: for each source in caller order, its label -> the common label
    order: tuple[int, ...] = ()  # the order in which the sources vote and tie (indexes into the caller list)
    weights: tuple[float, ...] = ()  # the weight of each source, in caller order


def _region_labels(source: Labelling, regs: Sequence[tuple[float, float]]) -> list:
    """The label of `source` in each region, or None."""
    out, i, items = [], 0, source.intervals
    for start, _ in regs:
        while i < len(items) and items[i].end <= start:
            i += 1
        out.append(items[i].label if i < len(items) and items[i].start <= start else None)
    return out


def _vote(sources: Sequence[Labelling], weights: Sequence[float], speech: str) -> tuple[list[Interval], list[RegionVote]]:
    """The vote of Figure 1 of the paper, region by region. Sources and weights are in tie order."""
    regs = regions(sources)
    columns = [_region_labels(s, regs) for s in sources]
    total = math.fsum(weights)
    votes: list[RegionVote] = []
    for r, (start, end) in enumerate(regs):
        by_label: dict[Hashable, list[float]] = {}
        for column, w in zip(columns, weights):
            if column[r] is not None:
                by_label.setdefault(column[r], []).append(w)
        tally = tuple((label, math.fsum(ws)) for label, ws in by_label.items())
        speech_weight = math.fsum(w for ws in by_label.values() for w in ws)
        winner, best, tie = None, 0.0, False
        for label, t in tally:
            if t > best:
                winner, best, tie = label, t, False
            elif t == best:
                tie = True
        evidence = speech_weight if speech == "total" else best
        keep = winner is not None and 2 * evidence >= total
        votes.append(RegionVote(start, end, tally, winner, tie, speech_weight, winner if keep else None))
    merged: list[Interval] = []
    for v in votes:
        if v.label is None:
            continue
        if merged and merged[-1].label == v.label and merged[-1].end == v.start:
            merged[-1] = Interval(merged[-1].start, v.end, v.label)
        else:
            merged.append(Interval(v.start, v.end, v.label))
    return merged, votes


def _check_speech(speech: str) -> None:
    if speech not in SPEECH_RULES:
        raise ValueError(f"speech must be one of {SPEECH_RULES}, got {speech!r}")


def _source_weights(sources: Sequence[Labelling], weights: Sequence[float] | None) -> list[float]:
    """The weight of each labelling times the weight the caller gives it."""
    if weights is None:
        return [s.weight for s in sources]
    if len(weights) != len(sources):
        raise ValueError(f"{len(weights)} weights for {len(sources)} sources")
    for w in weights:
        _check_weight(w, "a weight")
    return [s.weight * w for s, w in zip(sources, weights)]


class IntervalVote:
    """Weighted vote on each region, for labels that are already in one space.

    The sources vote in caller order. A tie goes to the label of the earliest source that supports it.
    `speech="total"`: a region keeps a label when the summed weight of all sources that have a label there is at
    least half of the total weight (section 2.2 of the paper). `speech="winner"`: when the tally of the winner is.
    """

    def __init__(self, *, weights: Sequence[float] | None = None, speech: str = "total", tie: str = "first"):
        _check_speech(speech)
        if tie != "first":
            raise ValueError(f"tie must be 'first', got {tie!r}")
        self.weights, self.speech, self.tie = weights, speech, tie

    def combine(self, labellings: Iterable[Any]) -> IntervalResult:
        sources = [Labelling.of(x) for x in labellings]
        weights = _source_weights(sources, self.weights)
        intervals, votes = _vote(sources, weights, self.speech)
        return IntervalResult(tuple(intervals), tuple(votes), (), tuple(range(len(sources))), tuple(weights))


def _resolve(pairs: Sequence[tuple[Hashable, Hashable, float, int]]) -> dict:
    """Keep the pair (l, r, d, k) of the longest d (ties: the earlier source k); drop the pairs with the same l or r."""
    kept: dict = {}
    taken: set = set()
    for label, target, _, _ in sorted(pairs, key=lambda p: (-p[2], p[3])):
        if label not in kept and target not in taken:
            kept[label] = target
            taken.add(target)
    return kept


class DOVER:
    """Diarization output voting: map the labels of each source to a common space, then `IntervalVote`.

    `order="der"` ranks the sources by their mean `interval_error` rate against all other sources;
    `order="given"` keeps the caller order. With `rank_weights` the source of rank i has the weight `1 / i ** 0.1`,
    times the weight of the caller. A common label is the string `"{source index}:{label}"`, with the index of the
    source in the caller list that introduced the label.
    """

    def __init__(
        self,
        *,
        weights: Sequence[float] | None = None,
        order: str = "der",
        rank_weights: bool = True,
        speech: str = "total",
    ):
        if order not in ("der", "given"):
            raise ValueError(f"order must be 'der' or 'given', got {order!r}")
        _check_speech(speech)
        self.weights, self.order, self.rank_weights, self.speech = weights, order, rank_weights, speech

    def combine(self, labellings: Iterable[Any]) -> IntervalResult:
        sources = [Labelling.of(x) for x in labellings]
        for s in sources:
            labels = _labels(s.intervals)
            if len({str(x) for x in labels}) != len(labels):
                raise ValueError(f"two labels of one source have the same string: {labels}")
        base = _source_weights(sources, self.weights)
        order = self._order(sources)
        mapping, relabelled = _map_labels(sources, order)
        weights = list(base)
        if self.rank_weights:
            for rank, s in enumerate(order, 1):
                weights[s] = base[s] * rank**-RANK_EXPONENT
        intervals, votes = _vote(
            [Labelling(tuple(relabelled[s])) for s in order], [weights[s] for s in order], self.speech
        )
        return IntervalResult(tuple(intervals), tuple(votes), tuple(mapping), tuple(order), tuple(weights))

    def _order(self, sources: Sequence[Labelling]) -> list[int]:
        n = len(sources)
        if self.order == "given":
            return list(range(n))
        mean = []
        for i in range(n):
            rates = [interval_error(sources[j], sources[i]).rate for j in range(n) if j != i]
            rates = [r for r in rates if r is not None]
            mean.append(math.fsum(rates) / len(rates) if rates else 0.0)
        return sorted(range(n), key=mean.__getitem__)


def _map_labels(sources: Sequence[Labelling], order: Sequence[int]) -> tuple[list[dict], dict[int, list[Interval]]]:
    """Section 2.2: map each source, in order, to the earlier ones; a label without a partner keeps its own."""
    mapping: list[dict] = [{} for _ in sources]
    relabelled: dict[int, list[Interval]] = {}
    for position, s in enumerate(order):
        items = sources[s].intervals
        pairs = [
            (label, target, d, q)
            for q in range(position)
            for label, target, d in _best_map(items, relabelled[order[q]]).pairs
        ]
        chosen = _resolve(pairs)
        mapping[s] = {label: chosen.get(label, f"{s}:{label}") for label in _labels(items)}
        relabelled[s] = [Interval(i.start, i.end, mapping[s][i.label]) for i in items]
    return mapping, relabelled
