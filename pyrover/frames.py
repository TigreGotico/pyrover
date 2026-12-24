"""The frame-based system combination of Hoffmeister et al. 2006, for sources that are one timed output each."""
from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import NamedTuple

from pyrover.costs import UntimedSource, has_own_times
from pyrover.selection import Select, Selection
from pyrover.tokens import Hypothesis, Token, _is_number
from pyrover.voting import TIE, _add

__all__ = ["FrameROVER"]


ERRORS = ("hyp", "path", "arc")
ALPHA, GAMMA = 0.05, 0.5


class _Arc(NamedTuple):
    first: int  # index of the boundary where the arc starts
    last: int
    token: Token | None  # None for the empty word


class FrameROVER(Select):
    """The path through the words of all sources with the lowest frame word error (hoffmeister2006, Eq. 5 and 6).

    `error` is the normalisation of the frame error: `"hyp"` by the words of the output, `"path"` by the words of the
    output and of the sources (hoffmeister2011, Eq. 4.5), or `"arc"` by the shorter word of each pair (Eq. 4.4)."""

    def __init__(self, alpha: float = ALPHA, frame: float = 0.02, *, error: str = "hyp", gamma: float = GAMMA, **kwargs):
        if not (_is_number(alpha) and 0 <= alpha <= 1):
            raise ValueError(f"alpha must be a number in [0, 1], got {alpha!r}")
        if not (_is_number(frame) and frame > 0):
            raise ValueError(f"frame must be a finite number greater than 0, got {frame!r}")
        if error not in ERRORS:
            raise ValueError(f"unknown error {error!r}; allowed: {', '.join(ERRORS)}")
        if not (_is_number(gamma) and 0 <= gamma <= 1):
            raise ValueError(f"gamma must be a number in [0, 1], got {gamma!r}")
        if alpha != ALPHA and error != "hyp":
            raise TypeError("alpha needs error='hyp'")
        if gamma != GAMMA and error != "path":
            raise TypeError("gamma needs error='path'")
        super().__init__(**kwargs)
        self.alpha = alpha
        self.frame = frame
        self.error = error
        self.gamma = gamma

    def scores(self, sources):
        return self._decode(sources)[2]

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Selection:
        sources = self._prepare(hyps, weights)
        tokens, score, scores = self._decode(sources)
        return Selection(None, Hypothesis(tokens, "vote"), score, tuple(scores), tuple(sources), None, self.detokenizer)

    def _decode(self, sources: list[Hypothesis]) -> tuple[tuple[Token, ...], float, list[float]]:
        """The tokens and the score of the best path, and the score of the path of each source."""
        spans = self._spans(sources)
        bounds = sorted({b for words in spans for start, end, _ in words for b in (start, end)})
        paths = _paths(spans, bounds)
        n = max(len(bounds) - 1, 0)
        cost, base = (self._hyp if self.error == "hyp" else self._pairs)(sources, paths, bounds, n)
        paths.append([_Arc(k, k + 1, None) for k in range(n)])  # a path can change source across any stretch
        costs = [[cost(arc) for arc in path] for path in paths]
        best, step = [math.inf] * n + [0.0], [None] * n  # from each boundary to the end
        arcs = [pair for path, values in zip(paths, costs) for pair in zip(path, values)]
        for arc, value in sorted(arcs, key=lambda pair: -pair[0].first):
            value += best[arc.last]
            if value < best[arc.first] and not math.isclose(value, best[arc.first], rel_tol=TIE, abs_tol=TIE):
                best[arc.first], step[arc.first] = value, arc
        tokens, k = [], 0
        while k < n:
            if step[k].token is not None:
                tokens.append(step[k].token)
            k = step[k].last
        return tuple(tokens), 0.0 - (best[0] + base), [0.0 - _add([base, *values]) for values in costs[:-1]]

    def _hyp(self, sources, paths, bounds, n):
        """The cost of an arc by Eq. 5, and the cost that every path has."""
        support: list[dict[Hashable, float]] = [{} for _ in range(n)]  # between two boundaries: word -> summed weight
        for source, path in zip(sources, paths):
            for arc in path:
                word = _word(arc)
                for k in range(arc.first, arc.last):
                    support[k][word] = support[k].get(word, 0) + source.weight
        total = _add(h.weight for h in sources)

        def cost(arc: _Arc) -> float:
            word, frames = _word(arc), bounds[arc.last] - bounds[arc.first]
            mass = _add(support[k].get(word, 0) * (bounds[k + 1] - bounds[k]) for k in range(arc.first, arc.last))
            return (frames - mass / total) / (1 + self.alpha * (frames - 1))

        return cost, 0.0

    def _pairs(self, sources, paths, bounds, n):
        """The same for Eq. 4.5 and Eq. 4.4 of the thesis, which read each arc of a source that overlaps the arc."""
        covers = [[arc for arc in path for _ in range(arc.first, arc.last)] for path in paths]  # stretch -> arc
        total = _add(h.weight for h in sources)

        def cost(arc: _Arc) -> float:
            word, frames, terms = _word(arc), bounds[arc.last] - bounds[arc.first], []
            for source, cover in zip(sources, covers):
                k = arc.first
                while k < arc.last:
                    other = cover[k]
                    length = bounds[other.last] - bounds[other.first]
                    same = 0
                    if _word(other) == word:
                        same = bounds[min(arc.last, other.last)] - bounds[max(arc.first, other.first)]
                    if self.error == "path":
                        terms.append(source.weight * same * (self.gamma / frames + (1 - self.gamma) / length))
                    else:
                        span = bounds[max(arc.last, other.last)] - bounds[min(arc.first, other.first)]
                        terms.append(source.weight * (span - same) / min(frames, length))
                    k = other.last
            return self.gamma - _add(terms) / total if self.error == "path" else _add(terms) / total

        if self.error == "arc":
            return cost, 0.0
        return cost, (1 - self.gamma) * _add(h.weight * len(path) for h, path in zip(sources, paths)) / total

    def _spans(self, sources: list[Hypothesis]) -> list[list[tuple[int, int, Token]]]:
        """For each source, `(first frame, end frame, token)` of its words: in order, without overlap, one frame or more."""
        spans = []
        for s, h in enumerate(sources):
            words, before, free = [], -math.inf, -math.inf  # free: the end frame of the word in front
            for i, t in enumerate(h.tokens):
                if not has_own_times(t):
                    raise UntimedSource.at(s, i, t)
                if t.end < t.start or t.start < before:
                    fault = "ends before it starts" if t.end < t.start else "starts before the token in front of it"
                    raise ValueError(f"source {s}, token {i} ({t.value!r}) {fault}")
                before = t.start
                start = max(round(t.start / self.frame), free)
                free = max(round(t.end / self.frame), start + 1)
                words.append((start, free, t))
            spans.append(words)
        return spans


def _word(arc: _Arc) -> Hashable:
    return None if arc.token is None else arc.token.value


def _paths(spans, bounds: list[int]) -> list[list[_Arc]]:
    """The words of each source as arcs between boundaries, with an arc of the empty word in each gap."""
    index = {b: k for k, b in enumerate(bounds)}
    paths = []
    for words in spans:
        path, k = [], 0
        for start, end, token in words:
            if index[start] > k:
                path.append(_Arc(k, index[start], None))
            path.append(_Arc(index[start], index[end], token))
            k = index[end]
        if k < len(bounds) - 1:
            path.append(_Arc(k, len(bounds) - 1, None))
        paths.append(path)
    return paths
