"""Choose one whole hypothesis: no alignment, no slot network."""
from __future__ import annotations

import math
import operator
import statistics
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import Any

from pyrover.calibrate import _check_bins
from pyrover.chars import _CharacterEngine
from pyrover.cn import ConfusionNetworkCombination
from pyrover.intervals import DOVER, DOVERLap, IntervalVote, MultiAnchorDOVER
from pyrover.metrics import edit_counts, gleu
from pyrover.mt import _SkeletonROVER
from pyrover.reliability import _check_labels, _chi2_isf, _distinct, _Items
from pyrover.oracle import OracleROVER
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse
from pyrover.stacked import WPDVWordROVER
from pyrover.tokens import Hypothesis, Token, _is_number, _plain, _source_list
from pyrover.voting import TIE, _MissingConfidence, _add

__all__ = [
    "BAYCOM",
    "CharVote",
    "ConfidenceSelect",
    "HRRASA",
    "HybridSelect",
    "MBRSelect",
    "MajoritySelect",
    "OracleSelect",
    "RASA",
    "Select",
    "Selection",
    "SequenceMajorityVoting",
    "SequenceMaximumSimilarity",
    "WeightedAverageSelect",
    "WeightedCharVote",
    "WeightedSumSelect",
    "WeightedWordVote",
]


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
                    raise _MissingConfidence(i, h.source)
                confs.append(self.default_conf if t.conf is None else t.conf)
            out.append(_add(confs) / len(confs) * h.weight if confs else 0.0)
        return out


def _token_values(h: Hypothesis) -> tuple:
    return tuple(t.value for t in h.tokens)


class _AnswerSelect(Select):
    """A choice between answers. `key` maps a source to its answer, or to None when the source takes no part."""

    def __init__(self, key: Callable[[Hypothesis], Hashable | None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.key = key or _token_values

    def _answers(self, sources) -> tuple[list[Hashable | None], dict[Hashable, list[float]]]:
        """The answer of each source, and the weights of the sources with each answer."""
        keys = [self.key(h) for h in sources]
        weights = defaultdict(list)
        for k, h in zip(keys, sources):
            if k is not None:
                weights[k].append(h.weight)
        return keys, weights


class WeightedSumSelect(_AnswerSelect):
    """The answer with the largest summed weight (wang2022, Table 1, weighted sum)."""

    def scores(self, sources):
        keys, weights = self._answers(sources)
        total = _add(h.weight for h in sources)
        share = {k: _add(ws) / total for k, ws in weights.items()}
        return [None if k is None else share[k] for k in keys]


class WeightedAverageSelect(_AnswerSelect):
    """The answer with the largest mean weight (wang2022, Table 1, weighted average; preiss2022, section 4.3.3, AvgProb)."""

    def scores(self, sources):
        keys, weights = self._answers(sources)
        mean = {k: _add(ws) / len(ws) for k, ws in weights.items()}
        return [None if k is None else mean[k] for k in keys]


class _PointSelect(Select):
    """A vote where the class gives each source its points, so the caller gives no weights. Here each source has 1 point."""

    why_no_weights = "each source has one vote"

    def __init__(self, *args, **kwargs):
        if "weights" in kwargs:
            self._refuse_weights()
        super().__init__(*args, **kwargs)

    def _refuse_weights(self):
        raise TypeError(f"{type(self).__name__} takes no weights: {self.why_no_weights}")

    def _prepare(self, hyps, weights):
        if weights is not None:
            self._refuse_weights()
        hyps = _source_list(hyps)
        return super()._prepare(hyps, self._points(len(hyps)))

    def _points(self, n: int) -> list[float]:
        return [1.0] * n


class MajoritySelect(_PointSelect, WeightedSumSelect):
    """The answer that most sources give (wang2022, majority vote; preiss2022, section 4.3.3, WordVote)."""


class _JudgedSelect(_Items, _PointSelect):
    """A choice that learns from items with references which whole predictions of each source are right."""

    def _judge(self, hyps_list, references) -> list[list[tuple[Hypothesis, bool]]]:
        """For each source: its hypothesis in each item, and whether the prediction equals the reference."""
        items = self._items(hyps_list)
        references = _source_list(references, "references")
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        judged = [[] for _ in items[0]]
        for hyps, reference in zip(items, references):
            truth, *sources = self._sources([reference, *hyps], None)
            wanted = self._prediction(truth)
            for row, h in zip(judged, sources):
                row.append((h, self._prediction(h) == wanted))
        return judged

    def _prediction(self, h: Hypothesis) -> list:
        return list(_token_values(h))


class _RankedSelect(_JudgedSelect):
    """The points of preiss2022, section 4.3.3: the best of k sources has k points, the last has 1.

    `ranking` holds the indexes of the sources of the caller, the best source first. `fit` makes it from references."""

    why_no_weights = "the points of the ranking are the weights"

    def __init__(self, ranking: Sequence[int] | None = None, **kwargs):
        super().__init__(**kwargs)
        if ranking is not None:
            ranking = tuple(ranking)
            if not ranking or sorted(ranking) != list(range(len(ranking))):
                raise ValueError(f"ranking must hold each index from 0 to k - 1 once, got {ranking!r}")
        self.ranking = ranking

    def fit(self, hyps_list, references):
        """Rank the sources by the number of items where the prediction equals the reference; the first source wins a tie."""
        hits = [sum(right for _, right in row) for row in self._judge(hyps_list, references)]
        self.ranking = tuple(sorted(range(len(hits)), key=lambda i: -hits[i]))
        return self

    def _points(self, n):
        if self.ranking is None:
            raise ValueError("call fit() first or give a ranking")
        if n != len(self.ranking):
            raise ValueError(f"a ranking of {len(self.ranking)} sources for {n} sources")
        return [n - self.ranking.index(i) for i in range(n)]


class WeightedWordVote(_RankedSelect):
    """The whole prediction with the most points (preiss2022, section 4.3.3)."""

    def scores(self, sources):
        points = Counter()
        for h in sources:
            points[_token_values(h)] += h.weight
        return [points[_token_values(h)] for h in sources]


class BAYCOM(_JudgedSelect):
    """Bayesian model combination: the whole hypothesis with the highest posterior (lecouteux2008, Eq. 5.38).

    `fit` counts how often each source is right, and the mean token confidences of its right and of its wrong
    hypotheses in `bins` equal bins of 0 to 1. `log_prior` maps a hypothesis to the natural logarithm of P(h); without
    it, all hypotheses are equally likely. `labels` is the least number of competing hypotheses."""

    why_no_weights = "the learned probabilities are the weights"

    def __init__(self, log_prior: Callable[[Hypothesis], float] | None = None, *, labels: int = 2, bins: int = 10, **kwargs):
        _check_labels(labels)
        _check_bins(bins)
        super().__init__(**kwargs)
        self.log_prior = log_prior
        self.labels = labels
        self.bins = bins
        self.accuracies: tuple[float, ...] | None = None  # P_i(Cor)
        self.right_scores: tuple[tuple[float, ...], ...] | None = None  # P(S_i | Cor), one probability for each bin
        self.wrong_scores: tuple[tuple[float, ...], ...] | None = None  # P(S_i | Err)

    def fit(self, hyps_list, references) -> BAYCOM:
        """Count the three probabilities of each source on items with references, each count plus one."""
        judged = self._judge(hyps_list, references)
        right_scores = tuple(self._distribution(h for h, right in row if right) for row in judged)
        wrong_scores = tuple(self._distribution(h for h, right in row if not right) for row in judged)
        self.accuracies = tuple((sum(right for _, right in row) + 1) / (len(row) + 2) for row in judged)
        self.right_scores, self.wrong_scores = right_scores, wrong_scores
        return self

    def _distribution(self, hyps) -> tuple[float, ...]:
        found = [b for h in hyps if (b := self._bin(h)) is not None]
        return tuple((found.count(b) + 1) / (len(found) + self.bins) for b in range(self.bins))

    def _bin(self, h: Hypothesis) -> int | None:
        """The bin of the mean confidence: bin b holds (b / bins, (b + 1) / bins], and 0 is in bin 0. None: no confidence."""
        confs = [t.conf for t in h.tokens if t.conf is not None]
        if not confs:
            return None
        for c in confs:
            if not 0 <= c <= 1:
                raise ValueError(f"a confidence must be a number in 0 to 1, got {c!r}")
        # this mean is exact, so equal confidences have a mean in their own bin
        return bisect_left(range(1, self.bins + 1), statistics.mean(confs), key=lambda b: b / self.bins)

    def _points(self, n):
        if self.accuracies is None:
            raise ValueError("call fit() first")
        if n != len(self.accuracies):
            raise ValueError(f"{len(self.accuracies)} sources at fit, {n} sources now")
        return super()._points(n)

    def scores(self, sources):
        members = defaultdict(list)
        for i, h in enumerate(sources):
            members[_token_values(h)].append(i)
        others = max(self.labels, len(members)) - 1  # N - 1
        scores = {}
        for values, indexes in members.items():
            terms = [0.0 if self.log_prior is None else self.log_prior(sources[indexes[0]])]
            for i in indexes:
                p = self.accuracies[i]
                terms.append(math.log(p * others / (1 - p)))
                b = self._bin(sources[i])
                if b is not None:
                    terms.append(math.log(self.right_scores[i][b] / self.wrong_scores[i][b]))
            scores[values] = math.fsum(terms)
        return [scores[_token_values(h)] for h in sources]


class CharVote(_PointSelect):
    """A vote on each character position (preiss2022, section 4.3.3). There is no alignment: blanks at the end bring the
    texts to one length, and the blanks at the end of the output go."""

    def __init__(self, **kwargs):
        _refuse(self, kwargs, "tokenizer", "detokenizer", why="sets its own {}")
        super().__init__(tokenizer=list, detokenizer="".join, **kwargs)

    def _sources(self, hyps, weights):
        return super()._sources([_characters(h) if isinstance(h, Hypothesis) else h for h in hyps], weights)

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Selection:
        sources = self._prepare(hyps, weights)
        voters = sorted(sources, key=lambda h: -h.weight)  # the first maximum wins a tie, so the best source is first
        chosen, won = [], 0
        for column in zip_longest(*map(_token_values, voters), fillvalue=" "):
            points = Counter()
            for character, h in zip(column, voters):
                points[character] += h.weight
            best = max(points, key=points.get)
            chosen.append(best)
            won += points[best]
        share = won / (len(chosen) * sum(h.weight for h in sources)) if chosen else 1.0
        return Selection(None, Hypothesis(tuple(map(Token, _cut(chosen))), "vote"), share, (), tuple(sources), None, self.detokenizer)


class WeightedCharVote(_RankedSelect, CharVote):
    """`CharVote` with the points of a ranking of the sources (preiss2022, section 4.3.3)."""

    def _prediction(self, h):
        return _cut(super()._prediction(h))


def _cut(characters: list) -> list:
    """The characters without the blanks at the end."""
    while characters and characters[-1] == " ":
        characters.pop()
    return characters


def _characters(h: Hypothesis) -> Hypothesis:
    """The words of a hypothesis, joined by blanks, as characters with no confidence and no times."""
    return replace(h, tokens=tuple(map(Token, " ".join(str(t.value) for t in h.tokens))))


class _EmbeddingChoice(Select):
    """A choice on the embedding of each source. `embed` maps a source to a vector."""

    def __init__(self, embed: Callable[[Hypothesis], Sequence[float]], **kwargs):
        super().__init__(**kwargs)
        self.embed = embed

    def _vectors(self, sources) -> list[list[float]]:
        vectors = [list(self.embed(h)) for h in sources]
        dim = len(vectors[0])
        for i, v in enumerate(vectors):
            if len(v) != dim:
                raise ValueError(f"embedding of source {i} has {len(v)} values, source 0 has {dim}")
            if not all(_is_number(x) for x in v):
                raise ValueError(f"embedding of source {i} has a value that is not a finite number")
        return [[_plain(x) for x in v] for v in vectors]


class SequenceMajorityVoting(_EmbeddingChoice):
    """The source with the highest cosine similarity to the mean embedding (li2019, section 3.1)."""

    def scores(self, sources):
        vectors = self._vectors(sources)
        weights = [h.weight for h in sources]
        total = _add(weights)
        mean = [_add(w * x for w, x in zip(weights, column)) / total for column in zip(*vectors)]
        return [_cosine(v, mean) for v in vectors]


class SequenceMaximumSimilarity(_EmbeddingChoice):
    """The source with the largest sum of cosine similarities to the other sources (li2019, section 3.2)."""

    def scores(self, sources):
        vectors = self._vectors(sources)
        weights = [h.weight for h in sources]
        return [
            _add(w * _cosine(v, u) for j, (w, u) in enumerate(zip(weights, vectors)) if j != i)
            for i, v in enumerate(vectors)
        ]


class RASA(_Items, _EmbeddingChoice):
    """Reliability Aware Sequence Aggregation (li2019, section 3.3): the source with the highest cosine similarity to
    the mean embedding weighted by the reliability of each source. `fit` learns the reliabilities without references.

    `reliabilities[i]` belongs to the source at index i of the caller. With `by="source"`, `reliabilities` is a dict from
    `Hypothesis.source` to a reliability, and `default` is the reliability of a name that it lacks."""

    def __init__(
        self,
        embed: Callable[[Hypothesis], Sequence[float]],
        reliabilities: Sequence[float] | Mapping[str, float] | None = None,
        *,
        by: str = "index",
        default: float | None = None,
        alpha: float = 0.05,
        max_iter: int = 1000,
        tol: float = 1e-7,
        floor: float = 1e-5,
        **kwargs,
    ):
        if "weights" in kwargs:
            raise TypeError(NO_WEIGHTS.format(type(self).__name__))
        if by not in ("index", "source"):
            raise ValueError(f"by must be 'index' or 'source', got {by!r}")
        if by == "index" and (default is not None or isinstance(reliabilities, Mapping)):
            raise TypeError("default and a mapping of reliabilities need by='source'")
        if by == "source" and reliabilities is not None and not isinstance(reliabilities, Mapping):
            raise TypeError("by='source' needs reliabilities that are a mapping from a source name to a reliability")
        if reliabilities is not None:
            reliabilities = dict(reliabilities) if by == "source" else tuple(reliabilities)
        given = [] if reliabilities is None else list(reliabilities.values() if by == "source" else reliabilities)
        for r in given + ([] if default is None else [default]):
            if not _is_number(r) or r <= 0:
                raise ValueError(f"a reliability must be a finite number greater than 0, got {r!r}")
        if not _is_number(alpha) or not 0 < alpha / 2 < 0.5:
            raise ValueError(f"alpha must be a number with 0 < alpha < 1, got {alpha!r}")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be an integer of at least 1, got {max_iter!r}")
        if not _is_number(tol) or tol < 0:
            raise ValueError(f"tol must be a finite number of at least 0, got {tol!r}")
        if not _is_number(floor) or floor <= 0:
            raise ValueError(f"floor must be a finite number greater than 0, got {floor!r}")
        super().__init__(embed, **kwargs)
        self.reliabilities = reliabilities
        self.by = by
        self.default = default
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.floor = floor
        self.iterations: int | None = None
        self.converged: bool | None = None

    def _prepare(self, hyps, weights):
        if weights is not None:
            raise TypeError(NO_WEIGHTS.format(type(self).__name__))
        return super()._prepare(hyps, None)

    def scores(self, sources):
        reliabilities = self._reliabilities(sources)
        vectors = self._vectors(sources)
        estimate = _weighted_mean(vectors, reliabilities)
        return [_cosine(v, estimate) for v in vectors]

    def _local(self, sources, vectors) -> list[float]:
        """The reliability of each answer inside its item. All answers of an item are equal here."""
        return [1.0] * len(sources)

    def _reliabilities(self, sources) -> list[float]:
        if self.reliabilities is None:
            raise ValueError("call fit() first or give reliabilities")
        if self.by == "index":
            if len(sources) != len(self.reliabilities):
                raise ValueError(f"{len(self.reliabilities)} reliabilities for {len(sources)} sources")
            return list(self.reliabilities)
        names = [h.source for h in sources]
        _distinct(names, "the choice")
        for name in names:
            if name not in self.reliabilities and self.default is None:
                raise ValueError(f"no reliability for the source {name!r}")
        return [self.reliabilities.get(name, self.default) for name in names]

    def fit(self, hyps_list) -> RASA:
        """Set the reliabilities from the answers of many items, without references.

        With `by="source"`, items may have different numbers of sources, and `default` becomes the reliability of one
        source that gave all the answers."""
        items = []
        for j, hyps in enumerate(self._items(hyps_list)):
            sources = self._sources(hyps, None)
            vectors = self._vectors(sources)
            # A coordinate that is 0 in every vector of the item changes nothing. Count vectors have many.
            used = [column for column in zip(*vectors) if any(column)]
            items.append((self._workers(sources, j), list(zip(*used)) or vectors, self._local(sources, vectors)))
        counts = Counter(w for workers, _, _ in items for w in workers)
        quantiles = {n: _chi2_isf(self.alpha / 2, n) for n in {*counts.values()}}
        estimates = [_weighted_mean(vectors, [1.0] * len(vectors)) for _, vectors, _ in items]
        for iteration in range(1, self.max_iter + 1):
            squares = defaultdict(list)
            for (workers, vectors, local), estimate in zip(items, estimates):
                for w, v, g in zip(workers, vectors, local):
                    squares[w].append(math.dist(v, estimate) ** 2 / g)
            beta = {w: quantiles[n] / max(math.fsum(squares[w]), self.floor) for w, n in counts.items()}
            previous = estimates
            estimates = [
                _weighted_mean(vectors, [g * beta[w] for w, g in zip(workers, local)]) for workers, vectors, local in items
            ]
            change = math.fsum(math.dist(a, b) ** 2 for a, b in zip(estimates, previous))
            if change <= self.tol:
                break
        self.iterations, self.converged = iteration, change <= self.tol
        if self.by == "index":
            self.reliabilities = tuple(beta[i] for i in range(len(beta)))
        else:
            self.reliabilities = {name: beta[name] for name in sorted(beta)}
            distance = math.fsum(d for ds in squares.values() for d in ds)
            self.default = _chi2_isf(self.alpha / 2, counts.total()) / max(distance, self.floor)
        return self


class HRRASA(RASA):
    """Hybrid Reliability and Representation Aware Sequence Aggregation (li2020, section 2.3): `RASA` with one more
    reliability for each answer, from its similarity to the other answers of the item, in the embedding and in the words.

    `embedding_share` is lambda_emb of the paper, and lambda_seq is 1 minus it. `similarity` compares two lists of token
    values and gives a number from 0 to 1."""

    def __init__(
        self,
        embed: Callable[[Hypothesis], Sequence[float]],
        reliabilities: Sequence[float] | Mapping[str, float] | None = None,
        *,
        embedding_share: float = 0.5,
        similarity: Callable[[list, list], float] = gleu,
        **kwargs,
    ):
        if not _is_number(embedding_share) or not 0 <= embedding_share <= 1:
            raise ValueError(f"embedding_share must be a number from 0 to 1, got {embedding_share!r}")
        super().__init__(embed, reliabilities, **kwargs)
        self.embedding_share = embedding_share
        self.similarity = similarity

    def scores(self, sources):
        reliabilities = self._reliabilities(sources)
        vectors = self._vectors(sources)
        local = self._local(sources, vectors)
        estimate = _weighted_mean(vectors, [g * r for g, r in zip(local, reliabilities)])
        return [r * _kernel(v, estimate) + g for r, v, g in zip(reliabilities, vectors, local)]

    def _local(self, sources, vectors):
        """gamma of Eq. 4 to 6, at least `floor`: a gamma of 0 would be a divisor. A single answer has 1."""
        if len(sources) == 1:
            return [1.0]
        texts = [[t.value for t in h.tokens] for h in sources]
        share, others = self.embedding_share, len(sources) - 1
        local = []
        for i, (v, text) in enumerate(zip(vectors, texts)):
            near = math.fsum(_kernel(v, w) for j, w in enumerate(vectors) if j != i) / others
            alike = math.fsum(self._similarity(text, other) for j, other in enumerate(texts) if j != i) / others
            local.append(max(share * near + (1 - share) * alike, self.floor))
        return local

    def _similarity(self, a, b) -> float:
        value = self.similarity(a, b)
        if not _is_number(value) or not 0 <= value <= 1:
            raise ValueError(f"similarity must give a number from 0 to 1, got {value!r}")
        return value


NO_WEIGHTS = "{} takes no weights: the reliabilities are the weights"


def _weighted_mean(vectors: list[list[float]], weights: list[float]) -> list[float]:
    total = math.fsum(weights)
    return [math.fsum(map(operator.mul, weights, column)) / total for column in zip(*vectors)]


def _kernel(a: Sequence[float], b: Sequence[float]) -> float:
    """exp(-|a - b|^2 / (|a|^2 |b|^2)) of li2020, Eq. 4 and 7. With a zero vector: 1 for equal vectors, else 0."""
    distance, size = math.dist(a, b), math.hypot(*a) * math.hypot(*b)
    if not distance:
        return 1.0
    ratio = distance / size if size else math.inf
    return math.exp(-ratio * ratio)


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


NO_NETWORK = (Select, IntervalVote, DOVER, MultiAnchorDOVER, DOVERLap)  # the result of these classes and of their subclasses has no network


def _as_written(hyp: Hypothesis) -> Hypothesis:
    """The source with the tokens that it wrote in place of its joined tokens."""
    if not any(t.parts for t in hyp.tokens):
        return hyp
    return replace(hyp, tokens=tuple(p for t in hyp.tokens for p in t.parts or (t,)))


class HybridSelect(Select):
    """The vote of `rover` when the sources agree enough; else the choice of `select` among the sources of that vote."""

    def __init__(self, rover: ROVER | None = None, select: Select | None = None, min_agreement: float = 0.5):
        if not 0 <= min_agreement <= 1:
            raise ValueError(f"min_agreement must be between 0 and 1, got {min_agreement!r}")
        if select is not None and not isinstance(select, Select):
            raise TypeError(f"select must be a Select, got {select!r}")
        if isinstance(select, OracleSelect):
            raise TypeError("select must work without a reference: OracleSelect needs one")
        if isinstance(select, CharVote) or isinstance(select, HybridSelect) and isinstance(select.rover, _CharacterEngine):
            raise TypeError(f"the output of {type(select).__name__} is characters, not words: give another select")
        if isinstance(rover, ConfusionNetworkCombination):
            raise TypeError("the sources of ConfusionNetworkCombination are bins, not words: give another rover")
        if isinstance(rover, WPDVWordROVER):
            raise TypeError("HybridSelect has no words to give to WPDVWordROVER: give another rover")
        if isinstance(rover, OracleROVER):
            raise TypeError("OracleROVER needs a reference: give a rover that votes")
        if isinstance(rover, NO_NETWORK):
            raise TypeError(f"{type(rover).__name__} gives no network to read the agreement from: give a rover that votes on a network")
        if rover is not None and not isinstance(rover, ROVER):
            raise TypeError(f"rover must be a ROVER, got {rover!r}")
        self.rover = rover or ROVER()
        self.select = select or MBRSelect()
        self.min_agreement = min_agreement

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Selection:
        hyps = _source_list(hyps)
        if not hyps:
            raise ValueError("no source to choose from")
        result = self.rover.combine(hyps, weights)
        network = result.network
        written = network.originals if isinstance(self.rover, _SkeletonROVER) else network.sources
        sources = tuple(_as_written(h) for h in written)
        agreement = _add(d.agreement for d in result.decisions) / len(result.decisions) if result.decisions else 1.0
        if agreement >= self.min_agreement:
            vote = Hypothesis(tuple(result.tokens), "vote")
            return Selection(None, vote, agreement, (), sources, result, result.detokenizer)
        choice = self.select.combine(sources)
        return replace(choice, result=result, detokenizer=result.detokenizer)
