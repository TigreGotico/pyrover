from __future__ import annotations

import copy
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from itertools import combinations
from statistics import NormalDist

from pyrover.costs import UntimedSource
from pyrover.policies import Classes, _member, _values
from pyrover.rover import ROVER, _refuse
from pyrover.tokens import Hypothesis, _check_classes, _is_number, _item_lists, _source_list
from pyrover.voting import Candidate, FrequencyVoter, Voter

__all__ = [
    "AgreementROVER",
    "BayesROVER",
    "CATD",
    "ClassAwareROVER",
    "ClassReliabilityVoter",
    "OneCoinROVER",
    "ReliabilityVoter",
]

CLIP = 1e-6  # fit keeps each accuracy in [CLIP, 1 - CLIP]
OTHER, NULL = "other", "null"  # the class of a value in no class, and of the null


def _check_labels(labels) -> None:
    if not isinstance(labels, int) or labels < 2:  # a bool is 0 or 1
        raise ValueError(f"labels must be an integer of at least 2, got {labels!r}")


def _check_rounds(max_iter, tol) -> None:
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer of at least 1, got {max_iter!r}")
    if not _is_number(tol) or tol < 0:
        raise ValueError(f"tol must be a finite number of at least 0, got {tol!r}")


def _posterior(
    given: Sequence[tuple[int, int]], p: Sequence[float], labels: int, label_p: Sequence[Sequence[float]] | None = None
) -> tuple[list[float], float]:
    """Eq. 14 of Zhang et al. 2016 for one slot.

    `given` holds one pair (source, label) for each source that has a cell. The labels given are
    0 to c - 1. The slot has k = max(labels, c) labels in all; the other k - c labels were given by nobody.
    `p[i]` is the accuracy of source i. `label_p[l][i]`, when given, replaces it for the label l that a source gave;
    `p` stays the accuracy for the labels that nobody gave.
    Returns q for the c labels, and the log of the mean over the k labels of the product of the
    likelihoods of the sources."""
    c = max(g for _, g in given) + 1
    k = max(labels, c)
    label_p = label_p or [p] * c

    def wrong(q: Sequence[float]) -> dict[int, float]:
        return {i: math.log((1 - q[i]) / (k - 1)) for i, _ in given}

    miss_of_nobody = wrong(p)
    scores = []
    for label, q in enumerate(label_p):
        miss = miss_of_nobody if q is p else wrong(q)
        scores.append(math.fsum(math.log(q[i]) if g == label else miss[i] for i, g in given))
    nobody = math.fsum(miss_of_nobody.values())
    top = max(*scores, nobody)
    weights = [math.exp(s - top) for s in scores]
    total = math.fsum([*weights, (k - c) * math.exp(nobody - top)])
    q = [w / total for w in weights]
    low = sorted({s for s, x in zip(scores, q) if x < sys.float_info.min})
    if low:  # q has lost the order of these labels: give them the smallest floats, in the order of the log scores
        q = [x if x >= sys.float_info.min else (low.index(s) + 1) * math.ulp(0.0) for s, x in zip(scores, q)]
    return q, top + math.log(total) - math.log(k)


def _pairs(net, candidates) -> tuple[list[tuple[int, int]], dict[int, int]]:
    """The pair (source, label) of each source with a cell in the slot, and the label of each candidate.
    The labels are numbered by the first source in the order of the caller."""
    owner = {s: i for i, c in enumerate(candidates) for s in c.sources}
    numbers: dict[int, int] = {}
    pairs = [(s, numbers.setdefault(owner[s], len(numbers))) for s in range(len(net.sources)) if s in owner]
    return pairs, numbers


def _check_accuracy(p) -> float:
    if not (_is_number(p) and 0 < p < 1):
        raise ValueError(f"an accuracy must be a number with 0 < p < 1, got {p!r}")
    return float(p)


def _distinct(names: Sequence[str], where: str) -> None:
    for name, n in Counter(names).items():
        if n > 1:
            raise ValueError(f"{where} has {n} sources with the name {name!r}")


class ReliabilityVoter(Voter):
    """The score of a candidate is its posterior probability (Eq. 14 of Zhang et al. 2016), from one accuracy for each source.

    With a sequence, `accuracies[i]` belongs to the source at index i of the caller. With a mapping, the accuracy of a
    source is the value of its `Hypothesis.source`, and `default` is the accuracy of a name that the mapping lacks;
    with `default=None`, a vote over such a name raises `ValueError`. Two sources of one vote must not share a name.
    `labels` is the number k of labels that a slot has."""

    def __init__(
        self,
        accuracies: Sequence[float] | Mapping[str, float],
        labels: int = 10,
        tie_break=None,
        *,
        default: float | None = None,
    ):
        super().__init__(tie_break)
        if isinstance(accuracies, Mapping):
            if not accuracies and default is None:
                raise ValueError("accuracies must not be empty without a default")
            self.accuracies = {name: _check_accuracy(p) for name, p in accuracies.items()}
            self.default = None if default is None else _check_accuracy(default)
        else:
            if default is not None:
                raise TypeError("default needs accuracies that are a mapping")
            accuracies = tuple(accuracies)
            if not accuracies or not all(_is_number(p) and 0 < p < 1 for p in accuracies):
                raise ValueError(f"accuracies must be a non-empty sequence of numbers with 0 < p < 1, got {accuracies!r}")
            self.accuracies = tuple(float(p) for p in accuracies)
            self.default = None
        _check_labels(labels)
        self.labels = labels

    def _p(self, net) -> Sequence[float]:
        """The accuracy of each source of the network, by index."""
        if isinstance(self.accuracies, tuple):
            if len(net.sources) != len(self.accuracies):
                raise ValueError(f"{len(self.accuracies)} accuracies for {len(net.sources)} sources")
            return self.accuracies
        names = [h.source for h in net.sources]
        _distinct(names, "the vote")
        unknown = [name for name in names if name not in self.accuracies]
        if unknown and self.default is None:
            raise ValueError(f"no accuracy for the source {unknown[0]!r}")
        return [self.accuracies.get(name, self.default) for name in names]

    def score(self, candidates: list[Candidate], slot, net) -> None:
        p = self._p(net)
        pairs, numbers = _pairs(net, candidates)
        q, _ = _posterior(pairs, p, self.labels)
        for i, number in numbers.items():
            candidates[i].score = q[number]


class ClassReliabilityVoter(Voter):
    """The score of a candidate is its posterior probability (Eq. 14 of Zhang et al. 2016), from one accuracy for each source and class.

    `accuracies[i]` maps each class to the accuracy of the source at index i of the caller, and every source has the
    same classes, with `"other"` among them. `classify` maps a candidate key to its class. A candidate takes the
    accuracies of its own class. The labels that no source gave count as class `"other"`."""

    def __init__(
        self,
        accuracies: Sequence[Mapping[str, float]],
        classify: Callable[[Hashable], str],
        labels: int = 10,
        tie_break=None,
    ):
        super().__init__(tie_break)
        accuracies = tuple({name: float(p) for name, p in row.items()} for row in accuracies)
        if not accuracies or not all(_is_number(p) and 0 < p < 1 for row in accuracies for p in row.values()):
            raise ValueError(f"accuracies must be a non-empty sequence of mappings of numbers with 0 < p < 1, got {accuracies!r}")
        if any(row.keys() != accuracies[0].keys() for row in accuracies) or OTHER not in accuracies[0]:
            raise ValueError(f"every source needs the same classes, with {OTHER!r} among them, got {accuracies!r}")
        _check_labels(labels)
        self.accuracies = accuracies
        self.classify = classify
        self.labels = labels

    def score(self, candidates: list[Candidate], slot, net) -> None:
        if len(net.sources) != len(self.accuracies):
            raise ValueError(f"{len(self.accuracies)} accuracies for {len(net.sources)} sources")
        pairs, numbers = _pairs(net, candidates)
        classes = [self.classify(candidates[i].key) for i in numbers]
        missing = sorted({c for c in classes if c not in self.accuracies[0]})
        if missing:
            raise ValueError(f"no accuracy for the classes {missing}")
        label_p = [[row[c] for row in self.accuracies] for c in classes]
        q, _ = _posterior(pairs, [row[OTHER] for row in self.accuracies], self.labels, label_p)
        for i, number in numbers.items():
            candidates[i].score = q[number]


class _Items:
    """The items of a fit class, and the key of each source of an item."""

    by = "index"

    def _items(self, hyps_list) -> list[list]:
        items = _item_lists(hyps_list)
        if not items:
            raise ValueError("hyps_list is empty")
        if not items[0]:
            raise ValueError("item 0 has no source")
        for i, hyps in enumerate(items):
            if self.by == "index" and len(hyps) != len(items[0]):
                raise ValueError(f"item {i} has {len(hyps)} sources, item 0 has {len(items[0])}")
            if not hyps:
                raise ValueError(f"item {i} has no source")
        return items

    def _workers(self, hyps, item: int) -> Sequence:
        """The worker key of each source of an item: its index, or its name."""
        if self.by == "index":
            return range(len(hyps))
        names = [h.source if isinstance(h, Hypothesis) else "" for h in hyps]
        _distinct(names, f"item {item}")
        return names


class _Fitted(_Items):
    """A class whose `fit` builds the voter: it takes no weights, and it does not vote before the fit. The methods count
    the slots of the sources aligned with a reference."""

    _no_weights = "takes no weights"
    _unfitted = "call fit() first"

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(f"{type(self).__name__} {self._no_weights}")
        return super().align(hyps)

    def vote(self, network):
        if self.voter is None:
            raise ValueError(self._unfitted)
        return super().vote(network)

    def _unweighted(self, hyps):
        """The network of one item of a fit."""
        return self.align(hyps)

    def _scored(self, references, items):
        """For each slot of each item, aligned with its reference: the key of the reference, and for each source
        with a cell (its worker key) whether the cell has that key. The reference is never silent."""
        for j, (reference, hyps) in enumerate(zip(references, items)):
            workers = self._workers(hyps, j)
            for slot in self._keys_with(reference, hyps, j):
                yield slot[0], {workers[i - 1]: key == slot[0] for i, key in slot.items() if i}

    def _keys_with(self, reference, hyps, item: int) -> list[dict]:
        """`_keys` of an item with its reference as source 0. An error names the reference or the source of the caller."""
        try:
            return self._keys([reference, *hyps], reference=0)
        except UntimedSource as error:
            where = f"item {item}, source {error.source - 1}" if error.source else f"the reference of item {item}"
            raise ValueError(f"{where}, {error.detail}") from error

    def _keys(self, hyps, reference: int | None = None) -> list[dict]:
        """For each slot of the network: source index -> key, without the sources that the gap rule silences.

        The source `reference` is never silent. A vote has no slot for a word that only the reference has,
        so such a slot does not count in the length of a gap."""
        net = self._unweighted(hyps)
        silent = set()
        if self.gaps:
            voted = [j for j, slot in enumerate(net.slots) if any(c for s, c in slot.cells.items() if s != reference)]
            heard = copy.copy(net)
            heard.slots = [net.slots[j] for j in voted]
            silent = {
                (s, j)
                for s, first, last in self.gaps.find(heard)
                if s != reference
                for j in range(voted[first], voted[last] + 1)
            }
        return [
            {s: net.key(net.values_of(s, cell)) for s, cell in slot.cells.items() if (s, j) not in silent}
            for j, slot in enumerate(net.slots)
        ]


class _ReliabilityROVER(_Fitted, ROVER):
    """A ROVER whose voter is a `ReliabilityVoter` and whose accuracies come from `fit` or from the caller."""

    _no_weights = "takes no weights: the accuracies are the weights"
    _unfitted = "call fit() first or give accuracies"

    def __init__(self, accuracies, labels, rover_kwargs):
        _refuse(self, rover_kwargs, "voter")
        _refuse(self, rover_kwargs, "weights", why=self._no_weights)
        super().__init__(**rover_kwargs)
        self.voter = None
        self.labels = labels
        self.accuracies = accuracies

    @property
    def labels(self) -> int:
        return self.__dict__["labels"]  # under its public name, so that `describe` lists it

    @labels.setter
    def labels(self, value) -> None:
        _check_labels(value)
        self.__dict__["labels"] = value
        self.accuracies = self.accuracies

    @property
    def accuracies(self) -> tuple[float, ...] | None:
        return None if self.voter is None else self.voter.accuracies

    @accuracies.setter
    def accuracies(self, value) -> None:
        self.voter = None if value is None else self._voter(value)

    def _voter(self, accuracies) -> Voter:
        return ReliabilityVoter(accuracies, self.labels)


PRIOR = 10  # the default of `prior`


class _WorkerKeyed(_ReliabilityROVER):
    """A reliability ROVER whose accuracies are keyed by the index of a source (`by="index"`) or by its name (`by="source"`)."""

    def __init__(self, accuracies, labels, rover_kwargs, by, default, prior):
        if by not in ("index", "source"):
            raise ValueError(f"by must be 'index' or 'source', got {by!r}")
        if not _is_number(prior) or prior < 0:
            raise ValueError(f"prior must be a finite number of at least 0, got {prior!r}")
        if default is not None:
            _check_accuracy(default)
        if by == "index" and (prior != PRIOR or default is not None or isinstance(accuracies, Mapping)):
            raise TypeError("prior, default and a mapping of accuracies need by='source'")
        if by == "source" and accuracies is not None and not isinstance(accuracies, Mapping):
            raise TypeError("by='source' needs accuracies that are a mapping from a source name to an accuracy")
        self.by = by
        self.prior = prior
        self.__dict__["default"] = default
        super().__init__(accuracies, labels, rover_kwargs)

    @property
    def default(self) -> float | None:
        """The accuracy of a source name that `accuracies` lacks; `fit` sets the pooled accuracy."""
        return self.__dict__["default"]

    @default.setter
    def default(self, value) -> None:
        if value is not None:
            _check_accuracy(value)
        self.__dict__["default"] = value
        self.accuracies = self.accuracies

    def _voter(self, accuracies) -> Voter:
        return ReliabilityVoter(accuracies, self.labels, default=self.default)

    def _estimate(self, hits, slots, m: int) -> None:
        """Set the accuracies from the hits and the slots of each worker: (h + 1) / (n + 2) by index; by name,
        (h + k p) / (n + k) with p = (H + 1) / (N + 2) over all workers, and `default` = p."""
        if self.by == "index":
            self.accuracies = tuple((hits[i] + 1) / (slots[i] + 2) for i in range(m))
            return
        pooled = (sum(hits.values()) + 1) / (sum(slots.values()) + 2)
        k = self.prior
        self._set_table({w: _clip((hits[w] + k * pooled) / (slots[w] + k)) for w in sorted(slots)}, pooled)

    def _set_table(self, table: dict[str, float], pooled: float) -> None:
        self.__dict__["default"] = pooled
        self.accuracies = table


def _clip(p: float) -> float:
    return min(max(p, CLIP), 1 - CLIP)


class BayesROVER(_WorkerKeyed):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016, with the accuracy of each source counted on a development set.

    With `by="source"`, the key of a source is its `Hypothesis.source`, `accuracies` is a dict from a name to an
    accuracy, and `default` is the accuracy of a name that it lacks (see `ReliabilityVoter`). `prior` is the weight k
    of the pooled accuracy in the accuracy of a worker with few answers."""

    def __init__(
        self,
        accuracies: Sequence[float] | Mapping[str, float] | None = None,
        *,
        labels: int = 10,
        by: str = "index",
        default: float | None = None,
        prior: float = PRIOR,
        **rover_kwargs,
    ):
        super().__init__(accuracies, labels, rover_kwargs, by, default, prior)

    def fit(self, hyps_list, references) -> BayesROVER:
        """Set the accuracies from items with a reference.

        `hyps_list[j]` holds the sources of item j and `references[j]` its reference. The accuracy of a
        source is (hits + 1) / (slots + 2): the share of the slots where it has the key of the reference.
        With `by="source"`, the accuracy of a worker is (hits + k p) / (slots + k), with k = `prior`,
        p = (H + 1) / (N + 2) the pooled accuracy and H, N the sums over all workers; `default` is p."""
        items = self._items(hyps_list)
        references = _source_list(references, "references")
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        hits, slots = defaultdict(int), defaultdict(int)
        for _, hit in self._scored(references, items):
            for i, h in hit.items():
                slots[i] += 1
                hits[i] += h
        self._estimate(hits, slots, len(items[0]))
        return self


class ClassAwareROVER(_ReliabilityROVER):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016 with one accuracy for each source and class of word.

    `classes` maps a class name to a collection of values or to a predicate on a value, as `Protect` does.
    A value in no class has the class `"other"`, a value in two classes takes the first, and the null has the
    class `"null"`. The class of a key of two or more values is the class of its first value."""

    def __init__(self, classes: Classes, *, k: float = 10.0, labels: int = 10, **rover_kwargs):
        _check_classes(classes)
        reserved = [name for name in (OTHER, NULL) if name in classes]
        if reserved:
            raise ValueError(f"the class name {reserved[0]!r} is reserved")
        if not _is_number(k) or k < 0:
            raise ValueError(f"k must be a finite number of at least 0, got {k!r}")
        self.classes = classes
        self.k = k
        super().__init__(None, labels, rover_kwargs)

    def class_of(self, key: Hashable) -> str:
        values = _values(key)
        if not values:
            return NULL
        return next((name for name, members in self.classes.items() if _member(members, values[0])), OTHER)

    def _voter(self, accuracies) -> ClassReliabilityVoter:
        wanted = {*self.classes, OTHER, NULL}
        if any(set(row) != wanted for row in accuracies):
            raise ValueError(f"every source needs an accuracy for exactly the classes {sorted(wanted)}, got {list(accuracies)!r}")
        return ClassReliabilityVoter(accuracies, self.class_of, self.labels)

    def fit(self, hyps_list, references) -> ClassAwareROVER:
        """Set one accuracy for each source and class from items with a reference.

        The class of a slot is the class of the key of the reference. Source i has `hits` of `slots` in a class,
        and p_i = (hits + 1) / (slots + 2) over all classes. The accuracy of the class is
        (hits + k * p_i) / (slots + k), and p_i for a class with no slot. Each is kept in [CLIP, 1 - CLIP]."""
        items = self._items(hyps_list)
        references = _source_list(references, "references")
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        names = [*self.classes, OTHER, NULL]
        hits = [dict.fromkeys(names, 0) for _ in items[0]]
        slots = [dict.fromkeys(names, 0) for _ in items[0]]
        for key, hit in self._scored(references, items):
            name = self.class_of(key)
            for i, h in hit.items():
                slots[i][name] += 1
                hits[i][name] += h
        table = []
        for h, n in zip(hits, slots):
            pooled = (sum(h.values()) + 1) / (sum(n.values()) + 2)
            table.append({
                name: pooled if n[name] == 0 else min(max((h[name] + self.k * pooled) / (n[name] + self.k), CLIP), 1 - CLIP)
                for name in names
            })
        self.accuracies = tuple(table)
        return self


class AgreementROVER(_WorkerKeyed):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016, with accuracies counted against the consensus of the sources.

    A hard-consensus analogue of `OneCoinROVER`: each slot has one consensus label, not a posterior.
    The fit counts against the vote before the policies, so the policies change only the output."""

    def __init__(
        self,
        accuracies: Sequence[float] | Mapping[str, float] | None = None,
        *,
        rounds: int = 10,
        labels: int = 10,
        by: str = "index",
        default: float | None = None,
        prior: float = PRIOR,
        **rover_kwargs,
    ):
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError(f"rounds must be an integer of at least 1, got {rounds!r}")
        super().__init__(accuracies, labels, rover_kwargs, by, default, prior)
        self.rounds = rounds
        self._start = ROVER(**{k: v for k, v in rover_kwargs.items() if k not in ("policies", "normalizer")})
        self.rounds_run: int | None = None
        self.converged: bool | None = None

    def fit(self, hyps_list) -> AgreementROVER:
        """Set the accuracies from the agreement of each source with the consensus of the items, without references.

        Round 0 takes the vote with equal weights as the consensus. Each round then counts
        (agreements + 1) / (slots + 2) for each source, votes again with these accuracies, and stops when
        no consensus changes or after `rounds` rounds."""
        # Normalise here, once: the consensus holds normalised tokens, and the count aligns it with the sources
        items = [self._sources(hyps, None) for hyps in self._items(hyps_list)]
        policies, self.policies = self.policies, ()
        normalizer, self.normalizer = self.normalizer, None
        try:
            self._agree(items)
        finally:
            self.policies, self.normalizer = policies, normalizer
        return self

    def _agree(self, items) -> None:
        consensus = [self._start.combine(hyps, [1.0] * len(hyps)).tokens for hyps in items]
        for rounds_run in range(1, self.rounds + 1):
            hits, slots = defaultdict(int), defaultdict(int)
            for _, hit in self._scored(consensus, items):
                for i, h in hit.items():
                    slots[i] += 1
                    hits[i] += h
            self._estimate(hits, slots, len(items[0]))
            voted = [self.combine(hyps).tokens for hyps in items]
            self.rounds_run = rounds_run
            self.converged = [[t.value for t in a] for a in voted] == [[t.value for t in b] for b in consensus]
            if self.converged:
                break
            consensus = voted


EM_STARTS = ("vote", "moments")


class OneCoinROVER(_WorkerKeyed):
    """ROVER with the one-coin model of Zhang et al. 2016: the vote is Eq. 14, and EM learns the accuracies without references.

    `start` is the start of EM: `"vote"` takes the vote shares, and `"moments"` the agreement of the pairs of sources (Eq. 13)."""

    def __init__(
        self,
        accuracies: Sequence[float] | Mapping[str, float] | None = None,
        *,
        labels: int = 10,
        max_iter: int = 100,
        tol: float = 1e-6,
        start: str = "vote",
        by: str = "index",
        default: float | None = None,
        prior: float = PRIOR,
        **rover_kwargs,
    ):
        _check_rounds(max_iter, tol)
        if start not in EM_STARTS:
            raise ValueError(f"unknown start {start!r}; allowed: {', '.join(EM_STARTS)}")
        super().__init__(accuracies, labels, rover_kwargs, by, default, prior)
        self.max_iter = max_iter
        self.tol = tol
        self.start = start
        self.iterations: int | None = None
        self.converged: bool | None = None
        self.log_likelihood: float | None = None

    def fit(self, hyps_list) -> OneCoinROVER:
        """Set the accuracies by EM (Zhang et al. 2016, Eq. 14 and 15) over the slots of all items.

        With `by="source"`, items may have different numbers of sources, and each M step shrinks the accuracy of a
        worker towards the pooled accuracy as `BayesROVER.fit` does; `default` becomes the pooled accuracy of the last step."""
        items = self._items(hyps_list)
        patterns: Counter = Counter()
        for j, hyps in enumerate(items):
            workers = self._workers(hyps, j)
            for slot in self._keys(hyps):
                numbers: dict = {}  # key -> label, by first appearance in caller order
                pairs = [(workers[i], numbers.setdefault(slot[i], len(numbers))) for i in range(len(hyps)) if i in slot]
                patterns[tuple(sorted(pairs))] += 1
        if self.by == "index":
            p, self.iterations, self.converged, self.log_likelihood, _ = _em(
                patterns, len(items[0]), self.labels, self.max_iter, self.tol, start=self._first(patterns, range(len(items[0])))
            )
            self.accuracies = tuple(p)
            return self
        names = sorted({w for pattern in patterns for w, _ in pattern})
        if not names:
            raise ValueError("no source has a cell in any slot")
        index = {w: i for i, w in enumerate(names)}
        dense: Counter = Counter()
        for pattern, n in patterns.items():
            dense[tuple((index[w], g) for w, g in pattern)] += n
        p, self.iterations, self.converged, self.log_likelihood, pooled = _em(
            dense, len(names), self.labels, self.max_iter, self.tol, self.prior, self._first(dense, names)
        )
        self._set_table(dict(zip(names, p)), pooled)
        return self

    def _first(self, patterns: Counter, names: Sequence) -> list[float] | None:
        return _moments(patterns, names, self.labels) if self.start == "moments" else None


def _moments(patterns: Counter, names: Sequence, k: int) -> list[float]:
    """The start accuracies of Algorithm 2 of Zhang et al. 2016, steps (1) and (2). `names` holds the names of the sources."""
    m = len(names)
    if m < 3:
        raise ValueError(f"start='moments' needs at least 3 sources, got {m}")
    same, common = Counter(), Counter()
    for pattern, n in patterns.items():
        for (a, x), (b, y) in combinations(pattern, 2):
            common[a, b] += n
            same[a, b] += n * (x == y)
    moment = {}  # N_ab for a < b, with n the slots where both sources have a cell
    for a, b in combinations(range(m), 2):
        n = common[a, b]
        if n == 0:
            raise ValueError(f"start='moments' needs a common slot of each two sources: {names[a]!r} and {names[b]!r} have none")
        moment[a, b] = moment[b, a] = (k - 1) * (k * same[a, b] - n) / (k * k * n)
    ranked = sorted(combinations(range(m), 2), key=lambda pair: -abs(moment[pair]))
    best = [next(pair for pair in ranked if i not in pair) for i in range(m)]
    gaps = []  # the accuracy of each source minus 1 / k
    for i, (a, b) in enumerate(best):
        if moment[a, b] == 0:
            raise ValueError(f"start='moments' has no start for {names[i]!r}: each two of the other sources agree as often as chance")
        gap = math.sqrt(abs(moment[i, a] * moment[i, b] / moment[a, b]))
        first = best[0][0]
        gaps.append(-gap if i != first and moment[i, first] < 0 else gap)
    if math.fsum(gaps) < 0:
        gaps = [-gap for gap in gaps]
    return [_clip(1 / k + gap) for gap in gaps]


def _em(
    counts: Counter, m: int, labels: int, max_iter: int, tol: float, prior: float | None = None, start: Sequence[float] | None = None
):
    """EM over slot patterns: M step first, from the vote shares (Dawid and Skene 1979, Eq. 3.1), then E step.
    With the accuracies `start`, an E step on them replaces the vote shares.

    A pattern is the tuple of the pairs (source, label) of the sources with a cell, in the order of the sources.
    With `prior` None the M step is the share of the slots of a source (the index case). With a number k, it is
    (h + k p) / (n + k) with p = (H + 1) / (N + 2) the pooled accuracy; k = 0 gives the share.
    Returns the accuracies, the number of rounds, whether the largest change of an accuracy fell to `tol`,
    the log-likelihood, and the pooled accuracy of the last M step (None without `prior`)."""
    items = list(counts.items())
    slots = [0] * m
    for pattern, n in items:
        for i, _ in pattern:
            slots[i] += n
    for i, n in enumerate(slots):
        if n == 0:
            raise ValueError(f"source {i} has no cell in any slot")
    q = []
    for pattern, _ in items:
        if start is not None:
            q.append(_posterior(pattern, start, labels)[0])
            continue
        given = [g for _, g in pattern]
        q.append([given.count(label) / len(given) for label in range(max(given) + 1)])
    previous = None
    for iteration in range(1, max_iter + 1):
        terms: list[list[float]] = [[] for _ in range(m)]
        for (pattern, n), qj in zip(items, q):
            for i, g in pattern:
                terms[i].append(n * qj[g])
        hits = [math.fsum(t) for t in terms]
        pooled = None
        if prior is None:
            p = [_clip(h / n) for h, n in zip(hits, slots)]
        else:
            pooled = (math.fsum(hits) + 1) / (sum(slots) + 2)
            p = [_clip((h + prior * pooled) / (n + prior)) for h, n in zip(hits, slots)]
        posteriors = [_posterior(pattern, p, labels) for pattern, _ in items]
        q = [qj for qj, _ in posteriors]
        log_likelihood = math.fsum(n * ll for (_, n), (_, ll) in zip(items, posteriors))
        if previous is not None and max(abs(a - b) for a, b in zip(p, previous)) <= tol:
            return p, iteration, True, log_likelihood, pooled
        previous = p
    return p, max_iter, False, log_likelihood, pooled


STARTS = ("mean", "mode")
FLOOR = 1e-5  # the default of `floor`


class CATD(_Fitted, ROVER):
    """ROVER with the source weights of CATD (Li et al. 2014, Algorithm 1): the weight of a source is the lower
    `alpha / 2` quantile of a chi-square variable with one degree of freedom for each slot of the source, divided by the
    sum of its squared errors (Eq. 7). `fit` learns the weights without references, and they add up to 1.

    `reliabilities[i]` is the weight of the source at index i of the caller. With `by="source"`, `reliabilities` is a
    dict from `Hypothesis.source` to a weight."""

    _no_weights = "takes no weights: the reliabilities are the weights"

    def __init__(
        self,
        reliabilities: Sequence[float] | Mapping[str, float] | None = None,
        *,
        by: str = "index",
        alpha: float = 0.05,
        start: str = "mean",
        rounds: int = 1,
        floor: float = FLOOR,
        **rover_kwargs,
    ):
        _refuse(self, rover_kwargs, "voter")
        _refuse(self, rover_kwargs, "weights", why=self._no_weights)
        if by not in ("index", "source"):
            raise ValueError(f"by must be 'index' or 'source', got {by!r}")
        if reliabilities is not None:
            if isinstance(reliabilities, Mapping) != (by == "source"):
                raise TypeError("reliabilities is a mapping from a source name with by='source', and a sequence with by='index'")
            reliabilities = dict(reliabilities) if by == "source" else tuple(reliabilities)
            for r in reliabilities.values() if by == "source" else reliabilities:
                if not _is_number(r) or r <= 0:
                    raise ValueError(f"a reliability must be a finite number greater than 0, got {r!r}")
        if not _is_number(alpha) or not 1e-6 <= alpha < 1:  # below, the rounding of 1 - alpha / 2 stops the steps of the quantile
            raise ValueError(f"alpha must be a number with 1e-6 <= alpha < 1, got {alpha!r}")
        if start not in STARTS:
            raise ValueError(f"unknown start {start!r}; allowed: {', '.join(STARTS)}")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError(f"rounds must be an integer of at least 1, got {rounds!r}")
        if not _is_number(floor) or floor < 1e-100:  # a quantile divided by the floor stays finite
            raise ValueError(f"floor must be a finite number of at least 1e-100, got {floor!r}")
        super().__init__(voter=FrequencyVoter(), **rover_kwargs)
        self.reliabilities = reliabilities
        self.by = by
        self.alpha = alpha
        self.start = start
        self.rounds = rounds
        self.floor = floor

    def align(self, hyps, weights=None):
        """The network of the sources, with their reliabilities as weights."""
        if weights is not None:
            raise TypeError(f"{type(self).__name__} {self._no_weights}")
        if self.reliabilities is None:
            raise ValueError("call fit() first or give reliabilities")
        hyps = _source_list(hyps)
        if self.by == "index":
            if len(hyps) != len(self.reliabilities):
                raise ValueError(f"{len(self.reliabilities)} reliabilities for {len(hyps)} sources")
            return ROVER.align(self, hyps, self.reliabilities)
        names = [h.source if isinstance(h, Hypothesis) else "" for h in hyps]
        _distinct(names, "the vote")
        for name in names:
            if name not in self.reliabilities:
                raise ValueError(f"no reliability for the source {name!r}")
        return ROVER.align(self, hyps, [self.reliabilities[name] for name in names])

    def _unweighted(self, hyps):
        return ROVER.align(self, hyps, [1.0] * len(hyps))

    def fit(self, hyps_list) -> CATD:
        """Set the reliabilities from the slots of all items. A key is a vector with one 1, and the truth of a slot is a
        vector with one share for each key (section 3.2.4 of the paper)."""
        items = self._items(hyps_list)
        patterns: Counter = Counter()  # the pairs (worker, key) of a slot, in the order of the caller
        for j, hyps in enumerate(items):
            workers = self._workers(hyps, j)
            for slot in self._keys(hyps):
                patterns[tuple((workers[i], slot[i]) for i in sorted(slot))] += 1
        del patterns[()]  # the slots where every source is silent
        claims: Counter = Counter()
        for pattern, n in patterns.items():
            for w, _ in pattern:
                claims[w] += n
        if not claims:
            raise ValueError("no source has a cell in any slot")
        for i in range(len(items[0])) if self.by == "index" else ():
            if i not in claims:
                raise ValueError(f"source {i} has no cell in any slot")
        quantiles = {n: _chi2_isf(1 - self.alpha / 2, n) for n in set(claims.values())}
        truths = [_shares(pattern, dict.fromkeys(claims, 1.0)) for pattern in patterns]
        if self.start == "mode":
            truths = [{max(truth, key=truth.get): 1.0} for truth in truths]  # the first of equal shares
        for done in range(1, self.rounds + 1):
            errors = defaultdict(list)
            for (pattern, n), truth in zip(patterns.items(), truths):
                for w, key in pattern:
                    others = [q * q for value, q in truth.items() if value != key]
                    errors[w].append(n * math.fsum([(1 - truth.get(key, 0.0)) ** 2, *others]))
            weights = {w: quantiles[n] / max(math.fsum(errors[w]), self.floor) for w, n in claims.items()}
            if done < self.rounds:
                truths = [_shares(pattern, weights) for pattern in patterns]
        total = math.fsum(weights.values())
        self.reliabilities = {w: weights[w] / total for w in sorted(weights)}
        if self.by == "index":
            self.reliabilities = tuple(self.reliabilities.values())
        return self


def _shares(pattern: Sequence[tuple], weights: Mapping) -> dict[Hashable, float]:
    """The share of the weight of the slot that each key has (Eq. 1 of Li et al. 2014)."""
    terms = defaultdict(list)
    for w, key in pattern:
        terms[key].append(weights[w])
    total = math.fsum(weights[w] for w, _ in pattern)
    return {key: math.fsum(ws) / total for key, ws in terms.items()}


def _chi2_isf(q: float, n: int) -> float:
    """The x with P(X > x) = q, for a chi-square variable X with n degrees of freedom.

    For an integer n, P(X > 2h) is a finite sum of h^s e^-h / Gamma(s + 1) over s = n/2 - 1, n/2 - 2, ... down to 0 or 1/2,
    plus erfc(sqrt(h)) when n is odd. Newton steps from log h to log P find h, from the start of Wilson and Hilferty (1931), or from
    the first term of the series near 0. A step out of the bracket becomes a bisection."""

    def tail(h: float) -> tuple[float, float]:
        """P(X > 2h), and h times the density at h."""
        term = math.exp((n / 2 - 1) * math.log(h) - h - math.lgamma(n / 2))
        slope, terms, s = h * term, [math.erfc(math.sqrt(h)) if n % 2 else 0.0], n / 2 - 1
        while s >= 0 and (s > h or term > 1e-20 * slope):  # below h, each term is smaller than the one before it
            terms.append(term)
            term *= s / h
            s -= 1
        return math.fsum(terms), slope

    cube = 1 - 2 / (9 * n) - NormalDist().inv_cdf(q) * math.sqrt(2 / (9 * n))
    near_0 = math.exp((math.log(1 - q) + math.lgamma(n / 2 + 1)) * 2 / n)
    h, low, high = max(n / 2 * cube**3, near_0), 0.0, math.inf
    for _ in range(100):
        p, slope = tail(h)
        if p > q:
            low = h
        else:
            high = h
        step = p / slope * math.log(p / q) if p and slope else math.inf
        h = h * math.exp(step) if step < 700 else math.inf
        if abs(step) < 1e-9:  # the next step is about its square
            break
        if not low < h < high:
            h = (low + high) / 2 if high < math.inf else 2 * low
    return 2 * h
