from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence

from pyrover.policies import Classes, _member, _values
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import _is_number
from pyrover.voting import Candidate, Voter, _add

CLIP = 1e-6  # fit keeps each accuracy in [CLIP, 1 - CLIP]
OTHER, NULL = "other", "null"  # the class of a value in no class, and of the null


def _check_labels(labels) -> None:
    if not isinstance(labels, int) or labels < 2:  # a bool is 0 or 1
        raise ValueError(f"labels must be an integer of at least 2, got {labels!r}")


def _posterior(
    given: Sequence[int | None], p: Sequence[float], labels: int, label_p: Sequence[Sequence[float]] | None = None
) -> tuple[list[float], float]:
    """Eq. 14 of Zhang et al. 2016 for one slot.

    `given[i]` is the label that source i gave, or None when it has no cell. The labels given are
    0 to c - 1. The slot has k = max(labels, c) labels in all; the other k - c labels were given by nobody.
    `p[i]` is the accuracy of source i. `label_p[l][i]`, when given, replaces it for the label l that a source gave;
    `p` stays the accuracy for the labels that nobody gave.
    Returns q for the c labels, and the log of the mean over the k labels of the product of the
    likelihoods of the sources."""
    c = max(g for g in given if g is not None) + 1
    k = max(labels, c)
    present = [i for i, g in enumerate(given) if g is not None]
    label_p = label_p or [p] * c

    def wrong(q: Sequence[float]) -> dict[int, float]:
        return {i: math.log((1 - q[i]) / (k - 1)) for i in present}

    miss_of_nobody = wrong(p)
    scores = []
    for label, q in enumerate(label_p):
        miss = miss_of_nobody if q is p else wrong(q)
        scores.append(math.fsum(math.log(q[i]) if given[i] == label else miss[i] for i in present))
    nobody = math.fsum(miss_of_nobody.values())
    top = max(*scores, nobody)
    weights = [math.exp(s - top) for s in scores]
    total = _add(weights) + (k - c) * math.exp(nobody - top)
    return [w / total for w in weights], top + math.log(total) - math.log(k)


class ReliabilityVoter(Voter):
    """The score of a candidate is its posterior probability (Eq. 14 of Zhang et al. 2016), from one accuracy for each source.

    `accuracies[i]` belongs to the source at index i of the caller. `labels` is the number k of labels that a slot has."""

    def __init__(self, accuracies: Sequence[float], labels: int = 10, tie_break=None):
        super().__init__(tie_break)
        accuracies = tuple(accuracies)
        if not accuracies or not all(_is_number(p) and 0 < p < 1 for p in accuracies):
            raise ValueError(f"accuracies must be a non-empty sequence of numbers with 0 < p < 1, got {accuracies!r}")
        _check_labels(labels)
        self.accuracies = tuple(float(p) for p in accuracies)
        self.labels = labels

    def score(self, candidates: list[Candidate], slot, net) -> None:
        if len(net.sources) != len(self.accuracies):
            raise ValueError(f"{len(self.accuracies)} accuracies for {len(net.sources)} sources")
        owner = {s: i for i, c in enumerate(candidates) for s in c.sources}
        numbers: dict[int, int] = {}  # candidate -> label, numbered by first source in caller order
        given = [None if s not in owner else numbers.setdefault(owner[s], len(numbers)) for s in range(len(net.sources))]
        q, _ = _posterior(given, self.accuracies, self.labels)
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
        owner = {s: i for i, c in enumerate(candidates) for s in c.sources}
        numbers: dict[int, int] = {}  # candidate -> label, numbered by first source in caller order
        given = [None if s not in owner else numbers.setdefault(owner[s], len(numbers)) for s in range(len(net.sources))]
        classes = [self.classify(candidates[i].key) for i in numbers]
        missing = sorted({c for c in classes if c not in self.accuracies[0]})
        if missing:
            raise ValueError(f"no accuracy for the classes {missing}")
        label_p = [[row[c] for row in self.accuracies] for c in classes]
        q, _ = _posterior(given, [row[OTHER] for row in self.accuracies], self.labels, label_p)
        for i, number in numbers.items():
            candidates[i].score = q[number]


class _Fitted:
    """The counting of a fit class: the items and the slots of the sources aligned with a reference."""

    @staticmethod
    def _items(hyps_list) -> list[list]:
        items = [list(hyps) for hyps in hyps_list]
        if not items:
            raise ValueError("hyps_list is empty")
        if not items[0]:
            raise ValueError("item 0 has no source")
        for i, hyps in enumerate(items):
            if len(hyps) != len(items[0]):
                raise ValueError(f"item {i} has {len(hyps)} sources, item 0 has {len(items[0])}")
        return items

    def _scored(self, references, items):
        """For each slot of each item, aligned with its reference: the key of the reference, and for each source
        with a cell (its index) whether the cell has that key. The reference is never silent."""
        for reference, hyps in zip(references, items):
            for slot in self._keys([reference, *hyps], reference=0):
                yield slot[0], {i - 1: key == slot[0] for i, key in slot.items() if i}

    def _keys(self, hyps, reference: int | None = None) -> list[dict]:
        """For each slot of the network: source index -> key, without the sources that the gap rule silences.

        The source `reference` is never silent. A vote has no slot for a word that only the reference has,
        so such a slot does not count in the length of a gap."""
        net = self.align(hyps)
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

    def __init__(self, accuracies, labels, rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if "weights" in rover_kwargs:
            raise TypeError(f"{type(self).__name__} takes no weights: the accuracies are the weights")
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

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(f"{type(self).__name__} takes no weights: the accuracies are the weights")
        return super().align(hyps)

    def vote(self, network):
        if self.voter is None:
            raise ValueError("call fit() first or give accuracies")
        return super().vote(network)


class BayesROVER(_ReliabilityROVER):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016, with the accuracy of each source counted on a development set."""

    def __init__(self, accuracies: Sequence[float] | None = None, *, labels: int = 10, **rover_kwargs):
        super().__init__(accuracies, labels, rover_kwargs)

    def fit(self, hyps_list, references) -> BayesROVER:
        """Set the accuracies from items with a reference.

        `hyps_list[j]` holds the sources of item j and `references[j]` its reference. The accuracy of a
        source is (hits + 1) / (slots + 2): the share of the slots where it has the key of the reference."""
        items = self._items(hyps_list)
        references = list(references)
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        hits = [0] * len(items[0])
        slots = [0] * len(items[0])
        for _, hit in self._scored(references, items):
            for i, h in hit.items():
                slots[i] += 1
                hits[i] += h
        self.accuracies = tuple((h + 1) / (n + 2) for h, n in zip(hits, slots))
        return self


class ClassAwareROVER(_ReliabilityROVER):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016 with one accuracy for each source and class of word.

    `classes` maps a class name to a collection of values or to a predicate on a value, as `Protect` does.
    A value in no class has the class `"other"`, a value in two classes takes the first, and the null has the
    class `"null"`. The class of a key of two or more values is the class of its first value."""

    def __init__(self, classes: Classes, *, k: float = 10.0, labels: int = 10, **rover_kwargs):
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
        references = list(references)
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


class AgreementROVER(_ReliabilityROVER):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016, with accuracies counted against the consensus of the sources.

    A hard-consensus analogue of `DawidSkeneROVER`: each slot has one consensus label, not a posterior.
    The fit counts against the vote before the policies, so the policies change only the output."""

    def __init__(
        self, accuracies: Sequence[float] | None = None, *, rounds: int = 10, labels: int = 10, **rover_kwargs
    ):
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError(f"rounds must be an integer of at least 1, got {rounds!r}")
        super().__init__(accuracies, labels, rover_kwargs)
        self.rounds = rounds
        self._start = ROVER(**{name: value for name, value in rover_kwargs.items() if name != "policies"})
        self.rounds_run: int | None = None
        self.converged: bool | None = None

    def fit(self, hyps_list) -> AgreementROVER:
        """Set the accuracies from the agreement of each source with the consensus of the items, without references.

        Round 0 takes the vote with equal weights as the consensus. Each round then counts
        (agreements + 1) / (slots + 2) for each source, votes again with these accuracies, and stops when
        no consensus changes or after `rounds` rounds."""
        items = self._items(hyps_list)
        policies, self.policies = self.policies, ()
        try:
            self._agree(items)
        finally:
            self.policies = policies
        return self

    def _agree(self, items) -> None:
        consensus = [self._start.combine(hyps).tokens for hyps in items]
        for rounds_run in range(1, self.rounds + 1):
            hits = [0] * len(items[0])
            slots = [0] * len(items[0])
            for _, hit in self._scored(consensus, items):
                for i, h in hit.items():
                    slots[i] += 1
                    hits[i] += h
            self.accuracies = tuple((h + 1) / (n + 2) for h, n in zip(hits, slots))
            voted = [self.combine(hyps).tokens for hyps in items]
            self.rounds_run = rounds_run
            self.converged = [[t.value for t in a] for a in voted] == [[t.value for t in b] for b in consensus]
            if self.converged:
                break
            consensus = voted


class DawidSkeneROVER(_ReliabilityROVER):
    """ROVER whose vote is Eq. 14 of Zhang et al. 2016, with the accuracies learned without references by EM."""

    def __init__(
        self,
        accuracies: Sequence[float] | None = None,
        *,
        labels: int = 10,
        max_iter: int = 100,
        tol: float = 1e-6,
        **rover_kwargs,
    ):
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be an integer of at least 1, got {max_iter!r}")
        if not _is_number(tol) or tol < 0:
            raise ValueError(f"tol must be a finite number of at least 0, got {tol!r}")
        super().__init__(accuracies, labels, rover_kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.iterations: int | None = None
        self.converged: bool | None = None
        self.log_likelihood: float | None = None

    def fit(self, hyps_list) -> DawidSkeneROVER:
        """Set the accuracies by EM (Zhang et al. 2016, Eq. 14 and 15) over the slots of all items."""
        items = self._items(hyps_list)
        m = len(items[0])
        patterns: Counter = Counter()
        for hyps in items:
            for slot in self._keys(hyps):
                numbers: dict = {}  # key -> label, by first appearance in caller order
                patterns[tuple(None if i not in slot else numbers.setdefault(slot[i], len(numbers)) for i in range(m))] += 1
        p, self.iterations, self.converged, self.log_likelihood = _em(patterns, m, self.labels, self.max_iter, self.tol)
        self.accuracies = tuple(p)
        return self


def _em(counts: Counter, m: int, labels: int, max_iter: int, tol: float):
    """EM over slot patterns: M step first, from the vote shares (Dawid and Skene 1979, Eq. 3.1), then E step.

    A pattern is the tuple of the labels of the sources, None for a silent source. Returns the accuracies,
    the number of rounds, whether the largest change of an accuracy fell to `tol`, and the log-likelihood."""
    items = list(counts.items())
    slots = [sum(n for pattern, n in items if pattern[i] is not None) for i in range(m)]
    for i, n in enumerate(slots):
        if n == 0:
            raise ValueError(f"source {i} has no cell in any slot")
    q = []
    for pattern, _ in items:
        given = [g for g in pattern if g is not None]
        q.append([given.count(label) / len(given) for label in range(max(given) + 1)])
    previous = None
    for iteration in range(1, max_iter + 1):
        p = [
            min(max(math.fsum(n * qj[pattern[i]] for (pattern, n), qj in zip(items, q) if pattern[i] is not None) / slots[i], CLIP), 1 - CLIP)
            for i in range(m)
        ]
        posteriors = [_posterior(pattern, p, labels) for pattern, _ in items]
        q = [qj for qj, _ in posteriors]
        log_likelihood = math.fsum(n * ll for (_, n), (_, ll) in zip(items, posteriors))
        if previous is not None and max(abs(a - b) for a, b in zip(p, previous)) <= tol:
            return p, iteration, True, log_likelihood
        previous = p
    return p, max_iter, False, log_likelihood
