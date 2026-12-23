from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence
from operator import itemgetter

from pyrover.reliability import _check_rounds, _distinct, _Fitted
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import _is_number
from pyrover.voting import Candidate, Voter

__all__ = ["DawidSkeneROVER", "DawidSkeneVoter"]

Row = Mapping[Hashable, float]
Columns = dict[tuple[Hashable, Hashable], dict[Hashable, float]]  # (observer, response) -> true key -> error rate


class DawidSkeneVoter(Voter):
    """The score of a key is the probability that it is the true key of the slot (Eq. 2.5 of Dawid and Skene 1979).

    `marginals[j]` is p_j. `error_rates[k][j][l]` is the probability that source k gives the key l when j is the true
    key, with k an index of the caller, or a `Hypothesis.source` when `error_rates` is a mapping. A key that is not in
    a row has the probability 0. A missing or empty row is a row with no data. The scores are the vote shares when a
    source of the slot has no data for a key that the slot holds, and when no key has a positive probability."""

    def __init__(self, marginals: Row, error_rates: Sequence[Mapping[Hashable, Row]] | Mapping[str, Mapping[Hashable, Row]]):
        super().__init__()
        by_name = isinstance(error_rates, Mapping)
        rows = [marginals, *(row for table in (error_rates.values() if by_name else error_rates) for row in table.values())]
        if not all(_is_number(x) and 0 <= x <= 1 for row in rows for x in row.values()):
            raise ValueError("every marginal and error rate must be a number from 0 to 1")
        self.marginals = marginals
        self.error_rates = error_rates
        self._with_data: set[tuple[Hashable, Hashable]] = set()  # (observer, true key)
        self._columns: Columns = defaultdict(dict)
        for k, table in error_rates.items() if by_name else enumerate(error_rates):
            for j, row in table.items():
                for response, rate in row.items():
                    if rate > 0:
                        self._with_data.add((k, j))
                        if marginals.get(j, 0) > 0:
                            self._columns[k, response][j] = rate

    def score(self, candidates: list[Candidate], slot, net) -> None:
        """A key that no source gave is a candidate too, with no source and the weight 0.0."""
        posterior = self.posterior(candidates, net)
        answers = sum(len(c.sources) for c in candidates)
        for c in candidates:
            c.score = posterior.get(c.key, 0.0) if posterior else len(c.sources) / answers
        given = {c.key for c in candidates}
        candidates.extend(Candidate(key, 0.0, (), p) for key, p in posterior.items() if key not in given)

    def posterior(self, candidates: list[Candidate], net) -> dict[Hashable, float]:
        """Eq. 2.5 for the slot of the candidates: the probability of each possible key. Empty when the scores are the vote shares."""
        observers = self._observers(net)
        answers = [(observers[s], c.key) for c in candidates for s in c.sources]
        given = {key for _, key in answers}
        if any((k, key) not in self._with_data for k, _ in answers for key in given):
            return {}
        return _posterior(answers, self.marginals, self._columns)[0]

    def _observers(self, net) -> Sequence:
        if not isinstance(self.error_rates, Mapping):
            if len(net.sources) != len(self.error_rates):
                raise ValueError(f"error rates of {len(self.error_rates)} sources, {len(net.sources)} sources given")
            return range(len(net.sources))
        names = [h.source for h in net.sources]
        _distinct(names, "the vote")
        for name in names:
            if name not in self.error_rates:
                raise ValueError(f"no error rates for the source {name!r}")
        return names


class DawidSkeneROVER(_Fitted, ROVER):
    """ROVER whose vote is Eq. 2.5 of Dawid and Skene 1979, with one table of error rates for each source, learned
    without references by EM."""

    def __init__(self, *, by: str = "index", max_iter: int = 100, tol: float = 1e-6, min_items: float = 0.5, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if "weights" in rover_kwargs:
            raise TypeError(NO_WEIGHTS)
        if by not in ("index", "source"):
            raise ValueError(f"by must be 'index' or 'source', got {by!r}")
        _check_rounds(max_iter, tol)
        if not _is_number(min_items) or min_items < 0:
            raise ValueError(f"min_items must be a finite number of at least 0, got {min_items!r}")
        super().__init__(**rover_kwargs)
        self.voter = None
        self.by = by
        self.max_iter = max_iter
        self.tol = tol
        self.min_items = min_items
        self.row_items: tuple[dict, ...] | dict[str, dict] | None = None
        self.iterations: int | None = None
        self.converged: bool | None = None
        self.log_likelihood: float | None = None

    @property
    def marginals(self) -> dict[Hashable, float] | None:
        return None if self.voter is None else self.voter.marginals

    @property
    def error_rates(self) -> tuple[dict, ...] | dict[str, dict] | None:
        return None if self.voter is None else self.voter.error_rates

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(NO_WEIGHTS)
        return super().align(hyps)

    def fit(self, hyps_list) -> DawidSkeneROVER:
        """Set the marginals and the error rates by EM (Eq. 2.3 to 2.5) over the slots of all items.

        `row_items[k][j]` is the expected number of slots with the true key j that source k answered. A row of
        `error_rates` with less than `min_items` of them is empty: it has no data."""
        items = self._items(hyps_list)
        patterns: Counter = Counter()
        for j, hyps in enumerate(items):
            observers = self._workers(hyps, j)
            for slot in self._keys(hyps):
                patterns[tuple(sorted(((observers[i], key) for i, key in slot.items()), key=itemgetter(0)))] += 1
        del patterns[()]  # the slots where every source is silent
        seen = {k for pattern in patterns for k, _ in pattern}
        if not seen:
            raise ValueError("no source has a cell in any slot")
        if self.by == "index":
            for i in range(len(items[0])):
                if i not in seen:
                    raise ValueError(f"source {i} has no cell in any slot")
        marginals, columns, weights, self.iterations, self.converged, self.log_likelihood = _em(patterns, self.max_iter, self.tol)
        items_of = {k: {j: weights.get((k, j), 0.0) for j in marginals} for k in sorted(seen)}
        tables = {k: {j: {} for j in marginals} for k in items_of}
        for (k, response), column in columns.items():
            for j, rate in column.items():
                if items_of[k][j] >= self.min_items:
                    tables[k][j][response] = rate
        by_index = self.by == "index"
        self.row_items = tuple(items_of.values()) if by_index else items_of
        self.voter = DawidSkeneVoter(marginals, tuple(tables.values()) if by_index else tables)
        return self

    def vote(self, network):
        if self.voter is None:
            raise ValueError("call fit() first")
        return super().vote(network)

    def _decide(self, network):
        result = super()._decide(network)
        for d in result.decisions:
            if not d.candidates[0].sources:
                d.flags.add("unproposed")
            if not self.voter.posterior(d.candidates, network):
                d.flags.add("vote_shares")
        return result


NO_WEIGHTS = "DawidSkeneROVER takes no weights: the error rates are the weights"


def _posterior(answers: Sequence[tuple], marginals: Row, columns: Columns) -> tuple[dict[Hashable, float], float]:
    """Eq. 2.5 for one slot, and the logarithm of its denominator (Eq. 2.6). The keys with the probability 0 are left out."""
    found = [columns.get(answer, {}) for answer in answers]
    scores = {
        j: math.fsum([math.log(marginals[j]), *(math.log(column[j]) for column in found)])
        for j in min(found, key=len)
        if all(j in column for column in found)
    }
    if not scores:
        return {}, -math.inf
    top = max(scores.values())
    terms = {j: math.exp(s - top) for j, s in scores.items()}
    total = math.fsum(terms.values())
    return {j: x / total for j, x in terms.items() if x >= sys.float_info.min}, top + math.log(total)


def _maximise(patterns: Counter, estimates: list[dict]) -> tuple[dict[Hashable, float], Columns, dict]:
    """The marginals (Eq. 2.4) and the error rates (Eq. 2.3) from the estimate of the true key of each slot. The third
    value has the denominator of Eq. 2.3 for each (observer, true key)."""
    given, asked, true = defaultdict(list), defaultdict(list), defaultdict(list)
    for (pattern, n), estimate in zip(patterns.items(), estimates):
        for j, t in estimate.items():
            true[j].append(n * t)
            for k, response in pattern:
                given[k, response, j].append(n * t)
                asked[k, j].append(n * t)
    bases = {pair: math.fsum(terms) for pair, terms in asked.items()}
    columns: Columns = defaultdict(dict)
    for (k, response, j), terms in given.items():
        if rate := math.fsum(terms) / bases[k, j]:
            columns[k, response][j] = rate
    return {j: math.fsum(terms) / patterns.total() for j, terms in true.items()}, columns, bases


def _em(patterns: Counter, max_iter: int, tol: float):
    """The steps (i) to (iv) of pp. 23 and 24, with the vote shares (Eq. 3.1) as the first estimates.

    A pattern is the tuple of the pairs (observer, response) of a slot, and an observer can be in it more than once.
    Returns the marginals, the error rates, the denominators of Eq. 2.3, the number of rounds, whether the largest change of a parameter fell to
    `tol`, and the log-likelihood (Eq. 2.7)."""
    estimates = [
        {key: n / len(pattern) for key, n in Counter(response for _, response in pattern).items()} for pattern in patterns
    ]
    previous: dict = {}
    for iteration in range(1, max_iter + 1):
        marginals, columns, bases = _maximise(patterns, estimates)
        posteriors = [_posterior(pattern, marginals, columns) for pattern in patterns]
        estimates = [estimate for estimate, _ in posteriors]
        log_likelihood = math.fsum(n * ll for n, (_, ll) in zip(patterns.values(), posteriors))
        parameters = {(j,): p for j, p in marginals.items()}
        parameters |= {(*answer, j): rate for answer, column in columns.items() for j, rate in column.items()}
        converged = max(abs(parameters.get(x, 0.0) - previous.get(x, 0.0)) for x in {**previous, **parameters}) <= tol
        if converged:
            break
        previous = parameters
    return marginals, columns, bases, iteration, converged, log_likelihood
