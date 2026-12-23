"""Choose one whole hypothesis: no alignment, no slot network."""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pyrover.cn import ConfusionNetworkCombination
from pyrover.metrics import edit_counts
from pyrover.mt import ConsensusMT
from pyrover.result import Result
from pyrover.rover import ROVER
from pyrover.splitmerge import _unjoin
from pyrover.tokens import Hypothesis, Token, _is_number, _plain, _source_list
from pyrover.voting import _add

TIE = 1e-12


@dataclass(frozen=True, slots=True)
class Selection:
    index: int | None  # the chosen source, an index into `sources`; None when a vote made the output
    hypothesis: Hypothesis
    score: float
    scores: tuple[float | None, ...]  # one for each source; higher is better; None = no part
    sources: tuple[Hypothesis, ...]
    result: Result | None = None
    detokenizer: Callable[[list[str]], str] = " ".join

    @property
    def tokens(self) -> list[Token]:
        return list(self.hypothesis.tokens)

    @property
    def values(self) -> list[Any]:
        return [t.value for t in self.hypothesis.tokens]

    @property
    def text(self) -> str:
        return self.detokenizer([str(v) for v in self.values])


class Select:
    """Score every source and return the best one. A subclass implements `scores`."""

    _sources = ROVER._sources  # the input rules of ROVER

    def __init__(
        self,
        *,
        weights: Sequence[float] | None = None,
        tokenizer: Callable[[str], Sequence] = str.split,
        detokenizer: Callable[[list[str]], str] = " ".join,
        normalizer: Callable | None = None,
    ):
        self.weights = weights
        self.tokenizer = tokenizer
        self.detokenizer = detokenizer
        self.normalizer = normalizer

    def scores(self, sources: list[Hypothesis]) -> list[float | None]:
        raise NotImplementedError

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Selection:
        sources = self._prepare(hyps, weights)
        return self._pick(sources, self.scores(sources))

    def _prepare(self, hyps, weights) -> list[Hypothesis]:
        sources = self._sources(hyps, weights)
        if not sources:
            raise ValueError("no source to choose from")
        return sources

    def __call__(self, hyps, weights: Sequence[float] | None = None) -> str:
        return self.combine(hyps, weights).text

    def _pick(self, sources: list[Hypothesis], scores: list[float | None]) -> Selection:
        """The highest score, then the highest weight, then the first source.

        Scores within `TIE` of the highest are equal: the rounding of a sum depends on the order of the sources."""
        taking_part = [(i, h.weight, s) for i, (h, s) in enumerate(zip(sources, scores, strict=True)) if s is not None]
        if not taking_part:
            raise ValueError("no source has a score")
        for i, _, s in taking_part:
            if not math.isfinite(s):
                raise ValueError(f"the score of source {i} is not a finite number: {s!r}")
        top = max(s for _, _, s in taking_part)
        tied = [(i, w) for i, w, s in taking_part if math.isclose(s, top, rel_tol=TIE, abs_tol=TIE)]
        best = max(tied, key=lambda t: t[1])[0]
        return Selection(best, sources[best], scores[best], tuple(scores), tuple(sources), None, self.detokenizer)


class MBRSelect(Select):
    """The source with the lowest expected distance to all sources (xu2011, Eq. 3 and 4)."""

    def __init__(self, distance: Callable[[list, list], float] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.distance = distance

    def scores(self, sources):
        values = [[t.value for t in h.tokens] for h in sources]
        n = len(sources)
        total = _add(h.weight for h in sources)
        dist = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self.distance is not None:
                    dist[i][j] = self.distance(values[i], values[j])
                elif j < i:
                    dist[i][j] = dist[j][i]
                else:
                    dist[i][j] = edit_counts(values[i], values[j]).errors
        return [0 - _add(h.weight * dist[i][j] for j, h in enumerate(sources)) / total for i in range(n)]


class ConfidenceSelect(Select):
    """The source with the highest mean token confidence times its weight."""

    def __init__(self, default_conf: float | None = None, **kwargs):
        if default_conf is not None and not _is_number(default_conf):
            raise ValueError(f"default_conf must be None or a finite number, got {default_conf!r}")
        super().__init__(**kwargs)
        self.default_conf = None if default_conf is None else _plain(default_conf)

    def scores(self, sources):
        out = []
        for i, h in enumerate(sources):
            confs = []
            for t in h.tokens:
                if t.conf is None and self.default_conf is None:
                    raise ValueError(f"source {i} ({h.source!r}) has a token without conf and default_conf is None")
                confs.append(self.default_conf if t.conf is None else t.conf)
            out.append(_add(confs) / len(confs) * h.weight if confs else 0.0)
        return out


def _token_values(h: Hypothesis) -> tuple:
    return tuple(t.value for t in h.tokens)


class MajoritySelect(Select):
    """The answer with the most summed weight (wang2022). `key` maps a source to the answer.

    `aggregate="mean"` is the weighted average of wang2022: the summed weight of the answer divided by the number of sources with that answer."""

    def __init__(self, key: Callable[[Hypothesis], Hashable | None] | None = None, aggregate: str = "sum", **kwargs):
        if aggregate not in ("sum", "mean"):
            raise ValueError(f"aggregate must be 'sum' or 'mean', got {aggregate!r}")
        super().__init__(**kwargs)
        self.key = key or _token_values
        self.aggregate = aggregate

    def scores(self, sources):
        total = _add(h.weight for h in sources)
        keys = [self.key(h) for h in sources]
        groups: dict[Hashable, list[float]] = {}
        for k, h in zip(keys, sources):
            if k is not None:
                groups.setdefault(k, []).append(h.weight)
        share = {k: _add(ws) / (total if self.aggregate == "sum" else len(ws)) for k, ws in groups.items()}
        return [None if k is None else share[k] for k in keys]


class EmbeddingSelect(Select):
    """Sequence Majority Voting (`method="mean"`) or Sequence Maximum Similarity (`"sum"`) of li2019."""

    def __init__(self, embed: Callable[[Hypothesis], Sequence[float]], method: str = "mean", **kwargs):
        if method not in ("mean", "sum"):
            raise ValueError(f"method must be 'mean' or 'sum', got {method!r}")
        super().__init__(**kwargs)
        self.embed = embed
        self.method = method

    def scores(self, sources):
        vectors = [list(self.embed(h)) for h in sources]
        dim = len(vectors[0])
        for i, v in enumerate(vectors):
            if len(v) != dim:
                raise ValueError(f"embedding of source {i} has {len(v)} values, source 0 has {dim}")
            if not all(_is_number(x) for x in v):
                raise ValueError(f"embedding of source {i} has a value that is not a finite number")
        vectors = [[_plain(x) for x in v] for v in vectors]
        weights = [h.weight for h in sources]
        if self.method == "mean":
            total = _add(weights)
            mean = [_add(w * v[d] for w, v in zip(weights, vectors)) / total for d in range(dim)]
            return [_cosine(v, mean) for v in vectors]
        return [
            _add(w * _cosine(v, u) for j, (w, u) in enumerate(zip(weights, vectors)) if j != i)
            for i, v in enumerate(vectors)
        ]


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.hypot(*a), math.hypot(*b)
    return _add((x / na) * (y / nb) for x, y in zip(a, b)) if na and nb else 0.0


class OracleSelect(Select):
    """The source with the fewest word errors against a reference: a bound for evaluation."""

    def combine(self, hyps, reference, weights: Sequence[float] | None = None) -> Selection:
        sources = self._prepare(hyps, weights)
        ref = [t.value for t in self._sources([reference], [1.0])[0].tokens]
        scores = [0.0 - edit_counts(ref, [t.value for t in h.tokens]).errors for h in sources]
        return self._pick(sources, scores)

    def __call__(self, hyps, reference, weights: Sequence[float] | None = None) -> str:
        return self.combine(hyps, reference, weights).text


class HybridSelect(Select):
    """The vote of `rover` when the sources agree enough; else the choice of `select` among the sources of that vote."""

    def __init__(self, rover: ROVER | None = None, select: Select | None = None, min_agreement: float = 0.5):
        if not 0 <= min_agreement <= 1:
            raise ValueError(f"min_agreement must be between 0 and 1, got {min_agreement!r}")
        if isinstance(select, OracleSelect):
            raise TypeError("select must work without a reference: OracleSelect needs one")
        if isinstance(rover, ConfusionNetworkCombination):
            raise TypeError("the sources of ConfusionNetworkCombination are bins, not words: give another rover")
        self.rover = rover or ROVER()
        self.select = select or MBRSelect()
        self.min_agreement = min_agreement

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Selection:
        hyps = _source_list(hyps)
        if not hyps:
            raise ValueError("no source to choose from")
        result = self.rover.combine(hyps, weights)
        network = result.network
        written = network.originals if isinstance(self.rover, ConsensusMT) else network.sources
        sources = tuple(_unjoin(h) for h in written)
        agreement = _add(d.agreement for d in result.decisions) / len(result.decisions) if result.decisions else 1.0
        if agreement >= self.min_agreement:
            vote = Hypothesis(tuple(result.tokens), "vote")
            return Selection(None, vote, agreement, (), sources, result, result.detokenizer)
        choice = self.select.combine(sources)
        return replace(choice, result=result, detokenizer=result.detokenizer)
