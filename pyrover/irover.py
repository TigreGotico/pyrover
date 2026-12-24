"""IROVER: a classifier chooses the candidate of each slot (Hillard et al. 2007)."""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from pyrover.align import ProgressiveAligner, align
from pyrover.costs import UntimedSource, UntimedToken, ZeroOne
from pyrover.network import Network
from pyrover.rover import ROVER, _refuse, _shallow_copy
from pyrover.tokens import _is_number, _plain, _source_list
from pyrover.voting import Candidate, _add, total_weight

__all__ = ["IROVER", "LogisticRegression"]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gauss-Jordan elimination with partial pivoting."""
    n = len(b)
    m = [[*row, b[i]] for i, row in enumerate(a)]
    for c in range(n):
        pivot = max(range(c, n), key=lambda r: abs(m[r][c]))
        if m[pivot][c] == 0:
            raise ValueError("singular matrix")
        m[c], m[pivot] = m[pivot], m[c]
        m[c] = [v / m[c][c] for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                factor = m[r][c]
                m[r] = [v - factor * w for v, w in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]


def _mean(values: list[float]) -> float:
    """Equal values give that value exactly: a sum and a division can round it away."""
    return values[0] if values.count(values[0]) == len(values) else math.fsum(values) / len(values)


class LogisticRegression:
    """Logistic regression with an L2 penalty, fitted by Newton's method on standardised features.

    The loss is the summed log loss plus `l2 / 2` times the squared weights. The intercept has no penalty.
    A feature with one value in all training rows gets the value 0.
    With one class only, the weights are 0 and the probability is (k + 1) / (n + 2) for k of n rows in the class."""

    def __init__(self, l2: float = 1.0, max_iter: int = 50, tol: float = 1e-10):
        if not _is_number(l2) or l2 <= 0:
            raise ValueError(f"l2 must be a finite number above 0, got {l2!r}")
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.weights: list[float] | None = None  # in the standardised space
        self.intercept = 0.0
        self.mean: list[float] | None = None
        self.scale: list[float] | None = None  # the standard deviation of each feature

    def fit(self, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> LogisticRegression:
        n = len(rows)
        if n == 0 or len(labels) != n:
            raise ValueError(f"{n} rows and {len(labels)} labels: need the same number, at least 1")
        d = len(rows[0])
        if any(len(r) != d for r in rows):
            raise ValueError("the rows have different lengths")
        rows = [[_plain(v) for v in r] for r in rows]
        labels = [_plain(y) for y in labels]
        self.mean = [_add(r[k] for r in rows) / n for k in range(d)]
        self.scale = [
            # min == max: the rounding error of the mean would give a constant a deviation above 0
            0.0 if min(r[k] for r in rows) == max(r[k] for r in rows)
            else math.sqrt(_add((r[k] - self.mean[k]) ** 2 for r in rows) / n)
            for k in range(d)
        ]
        positives = sum(labels)
        if positives in (0, n):  # one class: the intercept alone would grow without limit
            self.weights = [0.0] * d
            self.intercept = math.log((positives + 1) / (n - positives + 1))
            return self
        x = [[1.0, *self._standardise(r)] for r in rows]
        theta = [0.0] * (d + 1)  # the intercept first
        for _ in range(self.max_iter):
            grad = [self.l2 * t for t in theta]
            grad[0] = 0.0
            hess = [[0.0] * (d + 1) for _ in range(d + 1)]
            for k in range(1, d + 1):
                hess[k][k] = self.l2
            for row, y in zip(x, labels):
                p = _sigmoid(_add(t * v for t, v in zip(theta, row)))
                w = p * (1 - p)
                for a in range(d + 1):
                    grad[a] += (p - y) * row[a]
                    for b in range(d + 1):
                        hess[a][b] += w * row[a] * row[b]
            step = _solve(hess, grad)
            theta = [t - s for t, s in zip(theta, step)]
            if max(abs(s) for s in step) <= self.tol:
                break
        self.intercept, self.weights = theta[0], theta[1:]
        return self

    def predict_proba(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid(self.intercept + _add(w * v for w, v in zip(self.weights, self._standardise(r)))) for r in rows]

    def _standardise(self, row: Sequence[float]) -> list[float]:
        return [(v - m) / s if s > 0 else 0.0 for v, m, s in zip(map(_plain, row), self.mean, self.scale)]


class Trained(NamedTuple):
    rows: int
    positives: int


class IROVER(ROVER):
    """ROVER whose choice of the candidate in each slot comes from a classifier trained against references.

    After Hillard et al. (2007), section 3.3 and 3.4. The vote of `ROVER()` ranks the candidates and
    makes their features. The candidate with the highest probability wins; equal probabilities go to the vote rank."""

    choice_flag = "classifier_choice"

    def __init__(
        self,
        *,
        classifier=None,
        features: Callable[[Candidate, int, Network], Sequence[float]] | None = None,
        l2: float = 1.0,
        null_threshold: float | None = None,
        **rover_kwargs,
    ):
        _refuse(self, rover_kwargs, "voter")
        if null_threshold is not None and not (_is_number(null_threshold) and 0 <= null_threshold <= 1):
            raise ValueError(f"null_threshold must be None or a number from 0 to 1, got {null_threshold!r}")
        super().__init__(**rover_kwargs)
        self.classifier = LogisticRegression(l2) if classifier is None else classifier
        self.features = features
        self.l2 = l2
        self.null_threshold = null_threshold
        self._shared = None  # the classifier that a copy of this engine can also hold
        self.trained: Trained | None = None
        self._sources_fitted = 0
        self._width = 0
        self._collecting = False
        self._seen: list[list[Candidate]] = []

    def __copy__(self) -> IROVER:
        """The two share the classifier until a `fit`: see `_own_classifier`."""
        self._shared = self.classifier
        return _shallow_copy(self)

    def _own_classifier(self):
        """The classifier to train. One that a copy also votes with stays as it is, and a deep copy of it learns."""
        if self.classifier is not self._shared:
            return self.classifier
        try:
            return copy.deepcopy(self.classifier)
        except Exception as error:
            raise TypeError(
                "a copy of this IROVER shares the classifier, and copy.deepcopy refuses it: set another `classifier` before fit"
            ) from error

    def fit(self, hyps_list, references) -> IROVER:
        """Train the classifier on items with a reference: `hyps_list[j]` holds the sources of item j."""
        items = [_source_list(hyps) for hyps in hyps_list]
        references = _source_list(references, "references")
        if not items:
            raise ValueError("hyps_list is empty")
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        for i, hyps in enumerate(items):
            if len(hyps) != len(items[0]):
                raise ValueError(f"item {i} has {len(hyps)} sources, item 0 has {len(items[0])}")
        rows: list[list[float]] = []
        labels: list[int] = []
        for item, (hyps, reference) in enumerate(zip(items, references)):
            network = self.align(hyps)
            forms = self._reference_forms(network, reference, item)
            for j, ranked in enumerate(self._rank_slots(network)):
                if len(ranked) < 2 or j not in forms:
                    continue
                want = network.key(forms[j])
                rows += self._rows(ranked, j, network)
                labels += [int(c.key == want) for c in ranked]
        if not rows:
            raise ValueError("no slot with disagreement and a reference word or a null")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("features must return the same number of values for every candidate")
        classifier = self._own_classifier()
        classifier.fit(rows, labels)
        self.classifier = classifier
        self._shared = None
        self.trained = Trained(len(rows), sum(labels))
        self._sources_fitted = len(items[0])
        self._width = len(rows[0])
        return self

    def _rank_slots(self, network: Network) -> list[list[Candidate]]:
        """The ranked candidates of each slot, as the vote of `ROVER` makes them."""
        self._collecting = True
        try:
            self._decide(network)
        finally:
            self._collecting = False
        return self._seen

    def _reference_forms(self, network: Network, reference, item: int) -> dict[int, tuple]:
        """Slot index -> the values of the reference in that slot, () for none. Slots that the reference does not fill 1:1 are absent."""
        tokens = self._sources([reference], [1.0])[0].tokens
        a = self.aligner
        if isinstance(a, ProgressiveAligner):
            try:
                steps = align(tokens, network.slots, a.cost, network, a.prefer, a.boundary, a.anchor, a.exact_cells)
            except UntimedToken as error:
                detail = UntimedSource.first(0, tokens).detail
                raise ValueError(f"the reference of item {item}, {detail}") from error
        else:
            steps = align(tokens, network.slots, ZeroOne(), network)
        return {
            step.slots[0]: tuple(tokens[i].value for i in range(*step.items))
            for step in steps
            if step.slots[1] - step.slots[0] == 1
        }

    def _rows(self, ranked: list[Candidate], j: int, network: Network) -> list[list[float]]:
        total = total_weight(network)
        # one division, and `_mean` keeps a constant: equal margins and equal confidences are equal floats
        margin = (ranked[0].vote_weight - ranked[1].vote_weight) / total
        rows = []
        for rank, c in enumerate(ranked):
            confs = []
            for s in c.sources:
                tokens = network.tokens(j, s)
                if tokens and all(t.conf is not None for t in tokens):
                    confs.append(_mean([float(t.conf) for t in tokens]))
            row = [
                c.weight / total,
                rank,
                rank == 0,
                c.key is None,
                len(network.slots[j].cells[c.sources[0]]),
                len(c.sources) / len(network.sources),
                _mean(confs) if confs else 0.0,
                max(confs) if confs else 0.0,
                bool(confs),
                margin,
                len(ranked),
                *(s in c.sources for s in range(len(network.sources))),
            ]
            if self.features is not None:
                row += self.features(c, j, network)
            rows.append([float(v) for v in row])
        return rows

    def _choose(self, ranked_by_slot, network):
        if self._collecting:
            self._seen = ranked_by_slot
            return [ranked[0] for ranked in ranked_by_slot]
        if self.trained is None:
            raise RuntimeError("IROVER needs fit")
        if len(network.sources) != self._sources_fitted:
            raise ValueError(f"fitted with {self._sources_fitted} sources, got {len(network.sources)}")
        rows = [row for j, ranked in enumerate(ranked_by_slot) if len(ranked) > 1 for row in self._rows(ranked, j, network)]
        if rows and len(rows[0]) != self._width:
            raise ValueError(f"fitted with {self._width} features, got {len(rows[0])}")
        probabilities = self._probabilities(rows)
        wins, at = [], 0
        for ranked in ranked_by_slot:
            if len(ranked) < 2:
                wins.append(ranked[0])
                continue
            p = probabilities[at : at + len(ranked)]
            at += len(ranked)
            if self.null_threshold is not None and all(c.key is not None for c in ranked) and max(p) < self.null_threshold:
                wins.append(Candidate(None, 0.0, ()))
            else:
                wins.append(ranked[max(range(len(ranked)), key=lambda i: (p[i], -i))])
        return wins

    def _probabilities(self, rows: list[list[float]]) -> list[float]:
        if not rows:
            return []
        out = [p if _is_number(p) else p[1] for p in self.classifier.predict_proba(rows)]
        if len(out) != len(rows):
            raise ValueError(f"the classifier gave {len(out)} probabilities for {len(rows)} rows")
        return out
