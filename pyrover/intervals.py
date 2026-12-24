"""Voting on labelled intervals of a continuous axis: `IntervalVote`, `DOVER` and `MultiAnchorDOVER` (Stolcke and Yoshioka 2019),
`GlobalMappingDOVER` and `DOVERLap` (Raj et al. 2021)."""
from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from typing import Any, NamedTuple

from pyrover.tokens import _check_total, _check_weight_list, _is_number, _plain, _refuse_mapping, _source_list
from pyrover.voting import TIE, _add

__all__ = [
    "DOVER",
    "DOVERLap",
    "GlobalMappingDOVER",
    "Interval",
    "IntervalErrors",
    "IntervalResult",
    "IntervalVote",
    "Labelling",
    "MultiAnchorDOVER",
    "OverlapRegionVote",
    "RegionVote",
    "interval_error",
    "regions",
]

SPEECH_RULES = ("total", "winner")
RANK_EXPONENT = 0.1


@dataclass(frozen=True, slots=True)
class Interval:
    start: float
    end: float
    label: Hashable

    def __post_init__(self):
        for name, x in (("start", self.start), ("end", self.end)):
            if not _is_number(x):
                raise ValueError(f"Interval.{name} must be a finite number, got {x!r}")
            object.__setattr__(self, name, _plain(x))
        if not self.start < self.end:
            raise ValueError(f"Interval needs start < end, got {self.start!r} and {self.end!r}")
        if self.label is None:
            raise ValueError("Interval.label must not be None")


def _check_weight(weight, what: str) -> None:
    if not _is_number(weight) or weight <= 0:
        raise ValueError(f"{what} must be a finite number greater than 0, got {weight!r}")


def _merge_by_label(intervals: Iterable[Interval]) -> list[Interval]:
    """Join touching intervals of one label; raise `ValueError` when two of one label overlap."""
    by_label: dict[Hashable, list[Interval]] = {}
    for iv in intervals:
        by_label.setdefault(iv.label, []).append(iv)
    merged: list[Interval] = []
    for items in by_label.values():
        items.sort(key=lambda i: (i.start, i.end))
        current = items[0]
        for nxt in items[1:]:
            if nxt.start < current.end:
                raise ValueError(f"intervals of one label overlap inside one source: {current} and {nxt}")
            if nxt.start == current.end:
                current = Interval(current.start, nxt.end, current.label)
            else:
                merged.append(current)
                current = nxt
        merged.append(current)
    return merged


@dataclass(frozen=True, slots=True)
class Labelling:
    """One source: intervals sorted by start.

    By default the intervals do not overlap. With `overlap=True` intervals of different labels may overlap, and
    touching intervals of one label are joined; two intervals of one label must not overlap.
    """

    intervals: tuple[Interval, ...]
    source: str = ""
    weight: float = 1.0
    overlap: bool = False

    def __post_init__(self):
        _check_weight(self.weight, "Labelling.weight")
        if self.overlap:
            ordered = tuple(sorted(_merge_by_label(self.intervals), key=lambda i: (i.start, i.end)))
        else:
            ordered = tuple(sorted(self.intervals, key=lambda i: (i.start, i.end)))
            for a, b in zip(ordered, ordered[1:]):
                if b.start < a.end:
                    raise ValueError(f"intervals overlap inside one source: {a} and {b}")
        object.__setattr__(self, "intervals", ordered)

    @classmethod
    def of(
        cls, data, *, source: str | None = None, weight: float | None = None, overlap: bool | None = None
    ) -> Labelling:
        """A `Labelling`, or an iterable of `Interval` or `(start, end, label)` tuples."""
        if isinstance(data, Labelling):
            given = (("source", source), ("weight", weight), ("overlap", overlap))
            changes = {k: v for k, v in given if v is not None}
            return dataclasses.replace(data, **changes) if changes else data
        _refuse_mapping(data, "the source")
        items = tuple(x if isinstance(x, Interval) else Interval(*x) for x in data)
        return cls(items, source or "", 1.0 if weight is None else weight, bool(overlap))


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


def max_assignment(matrix: Sequence[Sequence[float]], scale: float = 0) -> list[tuple[int, int]]:
    """Pairs (row, column) of an injective map with the largest summed weight, by the Hungarian method.

    The matrix is rectangular and has weights of 0 or more. A pair of weight 0 is not returned. Pairs are in row order.

    Of several maps with that sum it gives the first one: each row in turn takes the smallest column that such a map
    allows, and no column only when no column is allowed. Sums are equal within `TIE * max(sum, scale)`; `scale` is
    the largest absolute time when the weights are durations.
    """
    n = len(matrix)
    m = len(matrix[0]) if n else 0
    if n == 0 or m == 0:
        return []
    # The method takes the shorter side as its rows. cost - u - v is 0 for its matched cells and 0 or more for the others.
    transposed = n > m
    cost = [[-x for x in line] for line in (zip(*matrix) if transposed else matrix)]
    partner, u, v = _hungarian_min(cost)
    # A map is a best one when all its cells have a reduced cost of 0. k pairs share the tolerance of the sum.
    k = max(n, m)
    limit = TIE * max(-_add([line[j] for line, j in zip(cost, partner)]), scale) / k
    tight = [
        [j for j, (x, w) in enumerate(zip(line, v)) if x - above - w <= limit or j == best]
        for line, above, best in zip(cost, u, partner)
    ]
    if all(len(cells) == 1 for cells in tight):  # no other best map
        pairs = sorted((j, i) for i, j in enumerate(partner)) if transposed else enumerate(partner)
        return [(i, j) for i, j in pairs if matrix[i][j] > 0]
    # A k x k matching: a row or column with no partner takes an added one, which has no weight and the potential 0.
    # Such a row or column has the potential 0 itself, so only one with a potential of 0 can take an added one.
    free = sorted(set(range(k)) - set(partner))
    loose = [j for j, w in enumerate(v) if -w <= limit]
    if transposed:
        column = [m + free.index(i) if i in free else 0 for i in range(n)]
        for j, i in enumerate(partner):
            column[i] = j
        allowed = [set() for _ in range(n)]
        for j, rows in enumerate(tight):
            for i in rows:
                allowed[i].add(j)
        for i in loose:
            allowed[i].add(m)  # stands for every added column, m to k - 1
    else:
        column = partner + free
        allowed = [set(cells) for cells in tight] + [set(loose)] * (k - n)  # the added rows do not change
    if any(len(columns) > 1 for columns in allowed):
        owner = {j: i for i, j in enumerate(column)}
        for i in range(n):
            weighted = sorted(j for j in allowed[i] if j < m and matrix[i][j] > 0)
            for j in weighted:
                if column[i] == j or _move(i, j, m, allowed, column, owner):
                    allowed[i] = {j}
                    break
            else:
                allowed[i].difference_update(weighted)  # the row stays without a partner
    return [(i, j) for i, j in enumerate(column[:n]) if j < m and matrix[i][j] > 0]


def _move(row: int, target: int, m: int, allowed: list[set[int]], column: list[int], owner: dict[int, int]) -> bool:
    """Give `target` to `row` in the matching `column`, if the other rows can change their columns in `allowed`.

    This is a search for a path from the row that holds `target` to the column that `row` leaves. In `allowed`, `m`
    stands for every column from m."""
    first, free = owner[target], column[row]
    taker: dict[int, int] = {}  # column -> the row that would take it
    queue = [first]
    for r in queue:  # the loop adds to the queue
        for j in (j for c in allowed[r] for j in (range(m, len(column)) if c == m else (c,))):
            if j == target or j in taker:
                continue
            taker[j] = r
            if j != free:
                queue.append(owner[j])
                continue
            while True:
                r = taker[j]
                left = column[r]
                column[r], owner[j] = j, r
                if r == first:
                    break
                j = left
            column[row], owner[target] = target, row
            return True
    return False


def _hungarian_min(cost: Sequence[Sequence[float]]) -> tuple[list[int], list[float], list[float]]:
    """Kuhn and Munkres with potentials, for n rows and m >= n columns; every row is matched.

    Gives the column of each row and the potentials u of the rows and v of the columns: cost - u - v is 0 or more,
    and 0 for the matched pairs."""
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
    column = [0] * n
    for j in range(1, m + 1):
        if owner[j]:
            column[owner[j] - 1] = j - 1
    return column, u[1:], v[1:]


class _Match(NamedTuple):
    pairs: list[tuple[Hashable, Hashable, float]]  # (label of a, label of b, common duration)
    matched: float  # summed duration of the pairs
    overlap: float  # duration with a label in both


def _best_map(a: Sequence[Interval], b: Sequence[Interval], scale: float) -> _Match:
    """The injective map of the labels of `a` to those of `b` with the longest summed common duration."""
    common = _overlaps(a, b)
    rows, cols = _labels(a), _labels(b)
    matrix = [[common.get((r, c), 0) for c in cols] for r in rows]
    pairs = [(rows[i], cols[j], matrix[i][j]) for i, j in max_assignment(matrix, scale)]
    return _Match(pairs, _add(d for _, _, d in pairs), _add(common.values()))


@dataclass(frozen=True, slots=True)
class IntervalErrors:
    missed: float
    false_alarm: float
    confusion: float
    reference_time: float
    rate: float | None


def _rate(errors: float, reference_time: float) -> float | None:
    """Errors over the scored reference speaker time (NIST RT-09 plan, section 6.1)."""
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


Segment = tuple[float, float, tuple[int, ...], tuple[int, ...]]  # start, end, reference labels, hypothesis labels


def _segments(reference: Sequence[Interval], hypothesis: Sequence[Interval]) -> list[Segment]:
    """The stretches between change points of either side that have a label, with the active labels as indexes into `_labels`."""
    events = []
    for side, items in enumerate((reference, hypothesis)):
        index = {label: k for k, label in enumerate(_labels(items))}
        for iv in items:
            events += [(iv.start, side, index[iv.label], 1), (iv.end, side, index[iv.label], -1)]
    events.sort(key=lambda e: e[0])
    active: tuple[dict[int, int], dict[int, int]] = ({}, {})
    out: list[Segment] = []
    i = 0
    while i < len(events):
        now = events[i][0]
        while i < len(events) and events[i][0] == now:
            _, side, label, step = events[i]
            count = active[side].get(label, 0) + step
            if count:
                active[side][label] = count
            else:
                del active[side][label]
            i += 1
        if i < len(events) and (active[0] or active[1]):
            out.append((now, events[i][0], tuple(sorted(active[0])), tuple(sorted(active[1]))))
    return out


def _clip(segments: Sequence[Segment], zones: Sequence[tuple[float, float]]) -> list[Segment]:
    """The parts of the segments outside the zones."""
    out, j = [], 0
    for lo, hi, ref, hyp in segments:
        while j < len(zones) and zones[j][1] <= lo:
            j += 1
        cursor, k = lo, j
        while k < len(zones) and zones[k][0] < hi:
            if zones[k][0] > cursor:
                out.append((cursor, zones[k][0], ref, hyp))
            cursor = max(cursor, zones[k][1])
            k += 1
        if cursor < hi:
            out.append((cursor, hi, ref, hyp))
    return out


def interval_error(reference, hypothesis, *, collar: float = 0.0) -> IntervalErrors:
    """Missed, false alarm and confusion time of `hypothesis` under the best injective map of its labels.

    Both sides may have overlap (`Labelling(overlap=True)`; a plain list of intervals counts as one). A segment
    between two change points, of length d with N_ref reference labels, N_sys hypothesis labels and N_correct
    reference labels whose mapped label is active, adds d * max(N_ref - N_sys, 0) to the missed time,
    d * max(N_sys - N_ref, 0) to the false alarm, d * (min(N_ref, N_sys) - N_correct) to the confusion and
    d * N_ref to the reference time. The map is computed on all time. With `collar` above 0, time within +-collar of
    each boundary of a reference interval as the caller gives it is then not scored, as `md-eval` does with its option
    `-c`. Touching intervals of one label keep the boundary between them, except in a `Labelling(overlap=True)`, which
    joins them.
    """
    if not _is_number(collar) or collar < 0:
        raise ValueError(f"collar must be a finite number of 0 or more, got {collar!r}")
    collar = _plain(collar)
    if isinstance(reference, Labelling):
        given = reference.intervals
    else:
        _refuse_mapping(reference, "the reference")
        given = tuple(x if isinstance(x, Interval) else Interval(*x) for x in reference)
    ref, hyp = Labelling.of(given, overlap=True), Labelling.of(hypothesis, overlap=True)
    segments = _segments(ref.intervals, hyp.intervals)
    joint = [[0.0] * len(_labels(hyp.intervals)) for _ in _labels(ref.intervals)]
    for lo, hi, ref_active, hyp_active in segments:
        for r in ref_active:
            for h in hyp_active:
                joint[r][h] += hi - lo
    partner = dict(max_assignment(joint, _largest_time((ref, hyp))))
    if collar > 0:
        segments = _clip(segments, _no_score_zones(given, collar))
    missed = false_alarm = confusion = ref_time = 0
    for lo, hi, ref_active, hyp_active in segments:
        n_ref, n_sys = len(ref_active), len(hyp_active)
        correct = sum(partner.get(r) in hyp_active for r in ref_active)
        d = hi - lo
        missed += d * max(n_ref - n_sys, 0)
        false_alarm += d * max(n_sys - n_ref, 0)
        confusion += d * (min(n_ref, n_sys) - correct)
        ref_time += d * n_ref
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
class OverlapRegionVote:
    """One region of `DOVERLap`: the weighted tally of each common label and the labels that it keeps."""

    start: float
    end: float
    tally: tuple[tuple[Hashable, float], ...]  # (label, summed weight), in order of first support
    count: int  # the number of speakers: the weighted mean of the counts of the sources, rounded
    labels: tuple[Hashable, ...]  # the labels that have output in the region, in the order of the common labels
    tie: bool  # labels with the tally of the last place do not all fit


@dataclass(frozen=True, slots=True)
class IntervalResult:
    intervals: tuple[Interval, ...]
    regions: tuple[RegionVote | OverlapRegionVote, ...]
    mapping: tuple[dict, ...] = ()  # for each source in caller order, its label -> the common label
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


def _single_speaker_sources(labellings: Iterable[Any], who: str) -> list[Labelling]:
    sources = [Labelling.of(x) for x in _source_list(labellings, sets=True)]
    if any(s.overlap for s in sources):
        raise ValueError(f"{who} needs sources with no overlap; use DOVERLap for Labelling(overlap=True)")
    return sources


def _source_weights(sources: Sequence[Labelling], weights: Sequence[float] | None) -> list[float]:
    """The weight of each labelling times the weight the caller gives it."""
    out = [_plain(s.weight) for s in sources]
    if weights is not None:
        _check_weight_list(weights, len(sources))
        for w in weights:
            _check_weight(w, "a weight")
        out = [own * _plain(w) for own, w in zip(out, weights)]
    _check_total(out)
    if not all(map(float, out)):  # a Fraction above 0 can be 0 as a float
        raise ValueError("the weight of a source, times its weight in `weights` when given, is too small for a float")
    return out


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
        sources = _single_speaker_sources(labellings, "IntervalVote")
        weights = _source_weights(sources, self.weights)
        intervals, votes = _vote(sources, weights, self.speech)
        return IntervalResult(tuple(intervals), tuple(votes), (), tuple(range(len(sources))), tuple(weights))


def _largest_time(sources: Iterable[Labelling]) -> float:
    return max((abs(t) for source in sources for i in source.intervals for t in (i.start, i.end)), default=0)


def _sort_ties(items: list, values: list[float], scale: float = 0, own: Callable | None = None) -> None:
    """Put each tie of `items`, which are in the rank order of their `values`, in their own order.

    Two values a and b are tied when |a - b| <= TIE * max(|a|, |b|, s). The scale s is the size of the times that
    the values come from, in the unit of the values. It is `scale`, or with `own` the larger of `own(item)` of the
    two items, which is at most `scale`. A value that is tied with the value before it is in its tie, so a chain of
    such neighbours is one tie, also when its two ends are further apart."""
    near_to = partial(math.isclose, rel_tol=TIE, abs_tol=TIE * scale)

    def tied(k: int) -> bool:  # the values at k and k + 1
        a, b = values[k], values[k + 1]
        if a == b:
            return True
        if not near_to(a, b):
            return False
        return own is None or math.isclose(a, b, rel_tol=TIE, abs_tol=TIE * max(own(items[k]), own(items[k + 1])))

    done = 0  # the first position after the last tie that was sorted
    # equal values are in their own order already: only a tie of unequal values needs work
    for k in [k for k, near in enumerate(map(near_to, values, values[1:])) if near and values[k] != values[k + 1]]:
        if k < done or not tied(k):
            continue
        start, end = k, k + 2
        while start > done and tied(start - 1):  # never back into a sorted tie, whose items have moved
            start -= 1
        while end < len(values) and tied(end - 1):
            end += 1
        items[start:end] = sorted(items[start:end])
        done = end


def _ranked(values: Sequence[float], scale: float = 0, reverse: bool = False) -> list[int]:
    """The indexes of `values` in rank order, ties (`_sort_ties`) in the order of the indexes."""
    order = sorted(range(len(values)), key=values.__getitem__, reverse=reverse)
    _sort_ties(order, [values[i] for i in order], scale)
    return order


def _resolve(pairs: Sequence[tuple[Hashable, Hashable, float, int]], scale: float = 0) -> dict:
    """Keep the pair (l, r, d, k) of the longest d (ties: the earlier source k); drop the pairs with the same l or r."""
    kept: dict = {}
    taken: set = set()
    pairs = sorted(pairs, key=lambda p: p[3])
    for label, target, _, _ in (pairs[i] for i in _ranked([p[2] for p in pairs], scale, reverse=True)):
        if label not in kept and target not in taken:
            kept[label] = target
            taken.add(target)
    return kept


def _names(sources: Sequence[Labelling]) -> list[list]:
    """The labels of each source, in order of first appearance. A common label holds `str(label)`, so these must differ."""
    names = [_labels(s.intervals) for s in sources]
    for labels in names:
        if len({str(x) for x in labels}) != len(labels):
            raise ValueError(f"two labels of one source have the same string: {labels}")
    return names


def _relabel(source: Labelling, names: dict) -> Labelling:
    return Labelling(tuple(Interval(i.start, i.end, names[i.label]) for i in source.intervals), overlap=source.overlap)


def _incremental_mapping(sources: Sequence[Labelling], order: Sequence[int]) -> list[dict]:
    """Section 2.2 of Stolcke and Yoshioka: map each source, in order, to the earlier ones; a label without a partner keeps its own."""
    names = _names(sources)
    largest = _largest_time(sources)
    mapping: list[dict] = [{} for _ in sources]
    earlier: list[Labelling] = []
    for s in order:
        pairs = [
            (label, target, d, q)
            for q, mapped in enumerate(earlier)
            for label, target, d in _best_map(sources[s].intervals, mapped.intervals, largest).pairs
        ]
        chosen = _resolve(pairs, largest)
        mapping[s] = {label: chosen.get(label, f"{s}:{label}") for label in names[s]}
        earlier.append(_relabel(sources[s], mapping[s]))
    return mapping


def _mapped_vote(
    sources: Sequence[Labelling], mapping: Sequence[dict], order: Sequence[int], weights: Sequence[float], speech: str
) -> IntervalResult:
    """The vote on the common labels. The sources vote and tie in `order`; the other arguments are in caller order."""
    intervals, votes = _vote([_relabel(sources[s], mapping[s]) for s in order], [weights[s] for s in order], speech)
    return IntervalResult(tuple(intervals), tuple(votes), tuple(mapping), tuple(order), tuple(weights))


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
        sources = _single_speaker_sources(labellings, type(self).__name__)
        weights = _source_weights(sources, self.weights)
        order = self._order(sources)
        if self.rank_weights:
            for rank, s in enumerate(order, 1):
                weights[s] *= rank**-RANK_EXPONENT
        return _mapped_vote(sources, self._mapping(sources, order), order, weights, self.speech)

    def _order(self, sources: Sequence[Labelling]) -> list[int]:
        n = len(sources)
        if self.order == "given":
            return list(range(n))
        largest = _largest_time(sources)
        mean, scale = [], 0.0
        for i in range(n):
            errors = [interval_error(sources[j], sources[i]) for j in range(n) if j != i]
            errors = [e for e in errors if e.rate is not None]
            mean.append(math.fsum(e.rate for e in errors) / len(errors) if errors else 0.0)
            if errors:
                scale = max(scale, math.fsum(largest / e.reference_time for e in errors) / len(errors))
        return _ranked(mean, scale)

    def _mapping(self, sources: Sequence[Labelling], order: Sequence[int]) -> list[dict]:
        return _incremental_mapping(sources, order)


class MultiAnchorDOVER:
    """DOVER with each source once as the anchor, then DOVER on the outputs (Stolcke and Yoshioka 2019, section 2.4).

    Run k maps the labels with source k first and the other sources after it in caller order. The last run combines the
    outputs with equal weights, in the order of their anchors. There are no rank weights: in the paper they belong to
    the other strategy, the order by DER. In the result a source is a run: `mapping[k]` maps the labels of the output
    of run k, and a common label is `"{run}:{source index}:{label}"`.
    """

    def __init__(self, *, weights: Sequence[float] | None = None, speech: str = "total"):
        _check_speech(speech)
        self.weights, self.speech = weights, speech

    def combine(self, labellings: Iterable[Any]) -> IntervalResult:
        sources = _single_speaker_sources(labellings, "MultiAnchorDOVER")
        weights = _source_weights(sources, self.weights)
        outputs = []
        for anchor in range(len(sources)):
            order = [anchor, *(s for s in range(len(sources)) if s != anchor)]
            run = _mapped_vote(sources, _incremental_mapping(sources, order), order, weights, self.speech)
            outputs.append(Labelling(run.intervals))
        return DOVER(order="given", rank_weights=False, speech=self.speech).combine(outputs)


OVERLAP_RULES = ("sum", "iou")
TIE_RULES = ("split", "keep")
RANK_RULES = ("paper", "centroid", "none")


def _label_spans(items: Iterable[Interval]) -> dict[Hashable, list[tuple[float, float]]]:
    """The sorted, disjoint spans of each label, in order of first appearance."""
    out: dict[Hashable, list[tuple[float, float]]] = {}
    for iv in items:
        out.setdefault(iv.label, []).append((iv.start, iv.end))
    return out


def _common_time(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> float:
    """Common duration of two sorted lists of disjoint spans."""
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        total += max(min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]), 0.0)
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _relative_overlaps(a: Labelling, b: Labelling, rule: str) -> tuple[list[list[float]], list[list[float]]]:
    """M_ij for each label i of `a` (rows) and j of `b` (columns), labels in order of first appearance.

    `rule="sum"`: common time over the sum of the speaking times of i and j (Raj et al. 2021, text of Figure 3).
    `rule="iou"`: common time over the time with i or j (`compute_spk_overlap` of the reference code).
    Also gives, in the same shape, 1 over the divisor of each M_ij above 0, else 0: the part of a time in M_ij.
    """
    spans_b = _label_spans(b.intervals).values()
    time_b = [_add(e - s for s, e in ys) for ys in spans_b]
    rows, parts = [], []
    for xs in _label_spans(a.intervals).values():
        time_a = _add(e - s for s, e in xs)
        row, part = [], []
        for ys, tb in zip(spans_b, time_b):
            common = _common_time(xs, ys)
            divisor = time_a + tb - (common if rule == "iou" else 0.0)
            row.append(common / divisor)
            part.append(1 / divisor if common else 0)
        rows.append(row)
        parts.append(part)
    return rows, parts


def _tuple_costs(pairs: dict[tuple[int, int], list[list[float]]], sizes: Sequence[int]) -> list[tuple[float, tuple[int, ...]]]:
    """Equation 3: the cost of each tuple, minus the sum of M over its pairs, in lexicographic order of the tuples.

    `pairs[k, l]` is the matrix of source k against source l (k < l). The pairs are added in the order (0, 1),
    (0, 2), ..., (1, 2), ...
    """
    terms = sorted(pairs)
    out = []
    for t in itertools.product(*(range(n) for n in sizes)):
        cost = 0.0
        for k, l in terms:
            cost += pairs[k, l][t[k]][t[l]]
        out.append((-cost, t))
    return out


def _contradicts(matching: Sequence[tuple[int, ...]], t: tuple[int, ...]) -> bool:
    """True when some tuple of the matching has the same label as `t` in the same source."""
    return any(t[i] == m[i] for m in matching for i in range(len(t)))


def _greedy_matching(
    costs: Sequence[tuple[float, tuple[int, ...]]], sizes: Sequence[int], scale: float = 0, own: Callable | None = None
) -> list[tuple[int, ...]]:
    """Algorithm 1: rounds of a greedy maximal matching on the tuples sorted by cost, until every label is in a tuple.

    A round looks at the tuples that hold at least one label that is not yet in the matching. It adds a tuple when
    no tuple of this round has the same label in the same source. Labels of earlier rounds may come again.
    Tied costs (`_sort_ties`) take the lexicographic order of their tuples.
    """
    ranked = sorted(costs, key=itemgetter(0))
    tuples = [t for _, t in ranked]
    _sort_ties(tuples, [c for c, _ in ranked], scale, own)
    remaining = [set(range(n)) for n in sizes]
    matching: list[tuple[int, ...]] = []
    while any(remaining):
        taken: list[tuple[int, ...]] = []
        for t in tuples:
            if any(label in left for label, left in zip(t, remaining)) and not _contradicts(taken, t):
                taken.append(t)
                if len(taken) == min(sizes):
                    break
        for t in taken:
            for left, label in zip(remaining, t):
                left.discard(label)
        matching += taken
    return matching


def _active_labels(source: Labelling, regs: Sequence[tuple[float, float]]) -> list[tuple]:
    """The labels of `source` that are active in each region."""
    out, live, i, items = [], [], 0, source.intervals
    for start, _ in regs:
        while i < len(items) and items[i].start <= start:
            live.append(items[i])
            i += 1
        live = [iv for iv in live if iv.end > start]
        out.append(tuple(iv.label for iv in live))
    return out


def _share_places(tally, count: int, order: dict) -> tuple[list, list, int]:
    """The labels that fill `count` places by tally: those above the last place, the tied ones and the free places."""
    boundary = sorted((t for _, t in tally), reverse=True)[count - 1]
    clear = [label for label, t in tally if t > boundary]
    tied = sorted((label for label, t in tally if t == boundary), key=order.__getitem__)
    return clear, tied, count - len(clear)


def _vote_overlap(
    sources: Sequence[Labelling], weights: Sequence[float], tie: str, labels: Sequence[Hashable], total: float = 1.0
) -> tuple[list[Interval], list[OverlapRegionVote]]:
    """Section 2.4: in each region the top n labels by tally, n being the weighted mean count of the sources, rounded.

    `weights` add up to `total`. `labels` is the order of the common labels. `tie="keep"` keeps every label with the
    tally of the last place. `tie="split"` fills the free places r of m tied labels by cutting the region into m
    equal sub-regions; sub-region j goes to the tied labels j, j + 1, ..., j + r - 1 (modulo m).
    """
    order = {label: k for k, label in enumerate(labels)}
    regs = regions(sources)
    columns = [_active_labels(s, regs) for s in sources]
    spans: dict[Hashable, list[list[float]]] = {}
    votes: list[OverlapRegionVote] = []
    for r, (start, end) in enumerate(regs):
        by_label: dict[Hashable, list[float]] = {}
        for column, w in zip(columns, weights):
            for label in column[r]:
                by_label.setdefault(label, []).append(w)
        tally = tuple((label, math.fsum(ws) / total) for label, ws in by_label.items())
        count = round(math.fsum(w * len(column[r]) for column, w in zip(columns, weights)) / total)
        pieces: list[tuple[float, float, Hashable]] = []
        unresolved = False
        if count > 0:
            clear, tied, free = _share_places(tally, count, order)
            pieces += [(start, end, label) for label in clear]
            if tie == "keep" or free == len(tied):
                pieces += [(start, end, label) for label in tied]
                unresolved = free < len(tied)
            else:
                unresolved = True
                m = len(tied)
                edges = [start + (end - start) * j / m for j in range(m)] + [end]
                for j in range(m):
                    pieces += [(edges[j], edges[j + 1], tied[(j + q) % m]) for q in range(free)]
        for lo, hi, label in pieces:
            runs = spans.setdefault(label, [])
            if runs and runs[-1][1] == lo:
                runs[-1][1] = hi
            else:
                runs.append([lo, hi])
        kept = sorted({label for _, _, label in pieces}, key=order.__getitem__)
        votes.append(OverlapRegionVote(start, end, tally, count, tuple(kept), unresolved))
    intervals = [Interval(lo, hi, label) for label, runs in spans.items() for lo, hi in runs]
    intervals.sort(key=lambda i: (i.start, i.end, order[i.label]))
    return intervals, votes


def _check_max_tuples(max_tuples) -> None:
    if not isinstance(max_tuples, int) or isinstance(max_tuples, bool) or max_tuples < 1:
        raise ValueError(f"max_tuples must be an integer of 1 or more, got {max_tuples!r}")


def _global_mapping(sources: Sequence[Labelling], overlap: str, max_tuples: int) -> tuple[list[dict], list[str], list[float], float]:
    """Section 2.3 of Raj et al.: Algorithm 1 over the sources that have a label.

    Returns the mapping of each source, the common labels in the order of their tuples, the total relative overlap
    of each source with the others and the time scale of these totals (`_sort_ties`)."""
    names = _names(sources)
    live = [s for s, labels in enumerate(names) if labels]
    sizes = tuple(len(names[s]) for s in live)
    tuples = math.prod(sizes)
    if tuples > max_tuples:
        raise ValueError(
            f"the cost tensor has {tuples} tuples, more than max_tuples={max_tuples}; "
            "its size is the product of the label counts and grows exponentially with the number of sources"
        )
    largest = _largest_time(sources)
    pairs, parts = {}, {}
    for p in range(len(live)):
        for q in range(p + 1, len(live)):
            pairs[p, q], parts[p, q] = _relative_overlaps(sources[live[p]], sources[live[q]], overlap)
    entries: list[list[float]] = [[] for _ in sources]
    of_time: list[list[float]] = [[] for _ in sources]
    for (p, q), matrix in pairs.items():
        for row, part in zip(matrix, parts[p, q]):
            for k in (live[p], live[q]):
                entries[k] += row
                of_time[k] += part
    totals = [math.fsum(e) for e in entries]  # no order of the sources or labels changes a total
    scale = largest * max((math.fsum(x) for x in of_time), default=0)
    most = largest * math.fsum(max(map(max, part)) for part in parts.values())  # no tuple has a larger scale

    def scale_of(t: tuple[int, ...]) -> float:
        return largest * math.fsum(part[t[p]][t[q]] for (p, q), part in parts.items())

    group: list[dict[Hashable, int]] = [{} for _ in sources]
    for k, t in enumerate(_greedy_matching(_tuple_costs(pairs, sizes), sizes, most, scale_of)):
        for p, label in enumerate(t):
            group[live[p]].setdefault(names[live[p]][label], k)
    common: dict[int, str] = {}
    for s, labels in enumerate(names):
        for label in labels:
            common.setdefault(group[s][label], f"{s}:{label}")
    mapping = [{label: common[group[s][label]] for label in labels} for s, labels in enumerate(names)]
    return mapping, [common[k] for k in sorted(common)], totals, scale


class GlobalMappingDOVER(DOVER):
    """DOVER with the label mapping of DOVER-Lap (Raj et al. 2021, section 3.3 and Table 1, "DOVER + global mapping").

    The order, the weights and the vote are those of `DOVER`, whose arguments it takes. The labels of all sources are
    mapped at once by Algorithm 1 of the paper, as in `DOVERLap`, so the mapping does not follow the order.
    `max_tuples` limits the size of the cost tensor. A common label is the string `"{source index}:{label}"` of its
    member from the source of the lowest index.
    """

    def __init__(self, *, max_tuples: int = 1_000_000, **dover_kwargs):
        super().__init__(**dover_kwargs)
        _check_max_tuples(max_tuples)
        self.max_tuples = max_tuples

    def _mapping(self, sources: Sequence[Labelling], order: Sequence[int]) -> list[dict]:
        return _global_mapping(sources, "sum", self.max_tuples)[0]


class DOVERLap:
    """DOVER-Lap: map the labels of all sources to a common space at once, then vote with several speakers a region.

    `max_tuples` limits the product of the label counts of the sources. `overlap` is `"sum"` or `"iou"`, `tie` is
    `"split"` or `"keep"`, and `rank` is `"paper"`, `"centroid"` or `"none"`. docs/algorithms/DOVERLap.md gives
    their meaning."""

    def __init__(
        self,
        *,
        weights: Sequence[float] | None = None,
        overlap: str = "sum",
        tie: str = "split",
        rank: str = "paper",
        max_tuples: int = 1_000_000,
    ):
        for name, value, allowed in (("overlap", overlap, OVERLAP_RULES), ("tie", tie, TIE_RULES), ("rank", rank, RANK_RULES)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        _check_max_tuples(max_tuples)
        self.weights, self.overlap, self.tie, self.rank, self.max_tuples = weights, overlap, tie, rank, max_tuples

    def combine(self, labellings: Iterable[Any]) -> IntervalResult:
        sources = [Labelling.of(x, overlap=True) for x in _source_list(labellings, sets=True)]
        if not sources:
            return IntervalResult((), (), (), (), ())
        base = _source_weights(sources, self.weights)
        mapping, common, totals, scale = _global_mapping(sources, self.overlap, self.max_tuples)
        if self.rank == "none":
            order, weights, total = range(len(sources)), base, math.fsum(base)  # the counts are exact for whole weights
        else:
            order = _ranked(totals, scale, reverse=self.rank != "paper")
            rank_weights = [0.0] * len(sources)
            for rank, s in enumerate(order, 1):
                rank_weights[s] = rank**-RANK_EXPONENT
            weights, total = [b * w for b, w in zip(base, _normalised(rank_weights))], 1.0
            if all(weights):
                weights = _normalised(weights)
        shares = tuple(w / total for w in weights)
        if not all(shares):  # a product, or the share of a much larger sum
            raise ValueError("the weight of a source is too small: its share of the votes is 0 as a float")
        relabelled = [_relabel(source, names) for source, names in zip(sources, mapping)]
        intervals, votes = _vote_overlap(relabelled, weights, self.tie, common, total)
        return IntervalResult(tuple(intervals), tuple(votes), tuple(mapping), tuple(order), shares)


def _normalised(values: Sequence[float]) -> list[float]:
    total = math.fsum(values)
    return [v / total for v in values]
