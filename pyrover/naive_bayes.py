from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Hashable

from pyrover.align import ProgressiveAligner
from pyrover.reliability import _Fitted
from pyrover.rover import ROVER, _refuse_voter, _shallow_copy
from pyrover.tokens import _is_number, _source_list
from pyrover.voting import Candidate, Voter

__all__ = ["NaiveBayesROVER", "NaiveBayesVoter"]

ORDERS = ("accuracy", "given")


class NaiveBayesVoter(Voter):
    """The score of a candidate x is the sum over the sources of log P(key of the source | x), plus log P(x).

    `pairs[i][(c, x)]` counts the slots where the reference has x and source i has c. `given[x]` counts the slots where
    the reference has x, and `total` all slots. `keys` is the number of keys of the table, for the smoothing."""

    tie_break = ("score", "order")

    def __init__(self, pairs: list[Counter], given: Counter, total: int, keys: int, smoothing: float):
        super().__init__()
        self._pairs = pairs
        self._given = given
        self._total = total
        self._keys = keys
        self._smoothing = smoothing

    def _log(self, count: int, base: int) -> float:
        count += self._smoothing
        if not count:
            return -math.inf
        p = count / (base + self._smoothing * self._keys)  # 0.0 when the smoothing underflows or overflows
        return math.log(p) if p > 0 else -math.inf

    def score(self, candidates: list[Candidate], slot, net) -> None:
        if len(net.sources) != len(self._pairs):
            raise ValueError(f"fitted with {len(self._pairs)} sources, {len(net.sources)} sources given")
        observed = [net.key(net.values_of(s, slot.cells[s])) for s in range(len(net.sources))]
        for c in candidates:
            x = c.key
            terms = [self._log(self._given[x], self._total)]
            terms += [self._log(pairs[(key, x)], self._given[x]) for pairs, key in zip(self._pairs, observed)]
            c.score = math.fsum(terms)  # -inf when a term is -inf


class NaiveBayesROVER(_Fitted, ROVER):
    """The naive Bayes vote of Boschetti et al. 2009, Eq. 5: the key x of a slot that maximises
    P(x) times the product over the sources of P(key of the source | x), counted on items with a reference."""

    def __init__(self, *, smoothing: float = 1.0, order: str = "accuracy", **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if not _is_number(smoothing) or smoothing < 0:
            raise ValueError(f"smoothing must be a finite number of at least 0, got {smoothing!r}")
        if order not in ORDERS:
            raise ValueError(f"unknown order {order!r}; allowed: {', '.join(ORDERS)}")
        for name in ("gaps", "weights"):
            if name in rover_kwargs:
                raise TypeError(f"{type(self).__name__} takes no {name}")
        super().__init__(order=self._by_accuracy if order == "accuracy" else "given", **rover_kwargs)
        self.smoothing = smoothing
        self.order = order
        self.accuracies: tuple[float, ...] | None = None
        self.voter = None
        self._fitting = False

    def __copy__(self) -> NaiveBayesROVER:
        """A copy merges by its own accuracies, so that a fit of one of the two leaves the other as it is."""
        other = _shallow_copy(self)
        if isinstance(self.aligner, ProgressiveAligner) and self.aligner.order == self._by_accuracy:
            other.aligner = copy.copy(self.aligner)
            other.aligner.order = other._by_accuracy
        return other

    def _by_accuracy(self, hyps) -> list[int]:
        """Merge order: the best training accuracy first, a tie in caller order. Caller order before a fit and in a fit."""
        if self.accuracies is None or self._fitting:
            return list(range(len(hyps)))
        return sorted(range(len(hyps)), key=lambda i: -self.accuracies[i])

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(f"{type(self).__name__} takes no weights")
        hyps = _source_list(hyps)
        if self.accuracies is not None and not self._fitting and len(hyps) != len(self.accuracies):
            raise ValueError(f"fitted with {len(self.accuracies)} sources, {len(hyps)} sources given")
        return super().align(hyps)

    def fit(self, hyps_list, references) -> NaiveBayesROVER:
        """Count, over the slots of each item aligned with its reference, how often source i has the key c where the
        reference has the key x. A source with no token in a slot has the null key, and so has a reference with no
        token. The accuracy of a source is the share of the slots where it has the key of the reference."""
        items = self._items(hyps_list)
        references = list(references)
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        m = len(items[0])
        pairs = [Counter() for _ in range(m)]
        given: Counter = Counter()
        keys: set[Hashable] = {None}
        total = 0
        self._fitting = True
        try:
            slots = [slot for j, (reference, hyps) in enumerate(zip(references, items)) for slot in self._keys_with(reference, hyps, j)]
        finally:
            self._fitting = False
        for slot in slots:
            x = slot[0]
            given[x] += 1
            total += 1
            keys.add(x)
            for i in range(m):
                pairs[i][(slot[i + 1], x)] += 1
                keys.add(slot[i + 1])
        if not total:
            raise ValueError("the items have no token")
        self.accuracies = tuple(sum(n for (c, x), n in p.items() if c == x) / total for p in pairs)
        self.voter = NaiveBayesVoter(pairs, given, total, len(keys), self.smoothing)
        return self

    def vote(self, network):
        if self.voter is None:
            raise ValueError("call fit() first")
        return super().vote(network)

    def _decide(self, network):
        result = super()._decide(network)
        for d in result.decisions:
            if d.margin != d.margin:  # two candidates at -inf
                d.margin = 0.0
        return result
