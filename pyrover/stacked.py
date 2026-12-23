from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Hashable, Sequence
from operator import eq

from pyrover.align import PositionalAligner
from pyrover.labels import read_items
from pyrover.network import Network
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import Hypothesis, _source_list
from pyrover.voting import Candidate, Voter

__all__ = [
    "MemoryBasedROVER",
    "StackedROVER",
    "StackedVoter",
    "TagPairROVER",
    "WPDVContextROVER",
    "WPDVROVER",
    "WPDVWordROVER",
]


class StackedVoter(Voter):
    """Scores every tag that the model of the rover gives a positive score, not only the tags that a source proposed.
    `cases[j]` holds the features of token j. Without `cases`, the voter reads them from the tags of the network.

    A tag that no source proposed is a candidate with weight 0.0. It gets the first source of the network as a
    placeholder, so that `rank` can run; `StackedROVER._choose` clears it."""

    def __init__(self, rover: StackedROVER, cases: Sequence[tuple] | None = None):
        super().__init__()
        self.rover, self._cases = rover, cases

    def score(self, candidates: list[Candidate], slot, net: Network) -> None:
        if len(slot.cells) != len(net.sources) or any(len(cell) != 1 for cell in slot.cells.values()):
            raise ValueError("StackedVoter needs one single-token cell for each source in every slot")
        j = slot.cells[0][0]
        if self._cases is None:
            first = max(j - 1, 0)  # a case needs the token and its two neighbours at most
            case = self.rover._cases([[t.value for t in s.tokens[first : j + 2]] for s in net.sources])[j - first]
        else:
            case = self._cases[j]
        distribution = self.rover._distribution(case)
        scored = []
        for c in candidates:
            c.score = distribution.pop(c.key, 0.0)
            if c.score > 0:
                scored.append(c)
        scored.extend(Candidate(tag, 0.0, (net.order[0],), score) for tag, score in distribution.items())
        candidates[:] = scored


class StackedROVER(ROVER):
    """The common part of the classes that learn P(tag | case). The case of a token starts with the tags of the sources."""

    def __init__(self, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        for name in ("aligner", "order", "cost", "gaps"):
            if name in rover_kwargs:
                raise ValueError(f"{type(self).__name__} sets its own {name}")
        if "weights" in rover_kwargs:
            raise TypeError(f"{type(self).__name__} takes no weights")
        super().__init__(voter=StackedVoter(self), aligner=PositionalAligner(), **rover_kwargs)
        self._sources_fitted: int | None = None

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(f"{type(self).__name__} takes no weights")
        return super().align(hyps)

    def fit(self, hyps_list, references) -> StackedROVER:
        """Count the training data: `hyps_list[j]` holds one label sequence for each source of item j, and
        `references[j]` its reference of the same length."""
        m, rows = read_items(self, hyps_list, references)
        return self._learn(m, [(self._cases(tags), truth) for tags, truth in rows])

    def _learn(self, m: int, items: list[tuple[list[tuple], list]]) -> StackedROVER:
        tokens = [token for cases, truth in items for token in zip(cases, truth)]
        self._accuracy = [sum(case[i] == ref for case, ref in tokens) / len(tokens) for i in range(m)]
        by_accuracy = sorted(range(m), key=lambda i: -self._accuracy[i])  # stable: equal accuracy keeps caller order
        self._accuracy_rank = {s: r for r, s in enumerate(by_accuracy)}
        self._frequency = Counter(ref for _, ref in tokens)
        self._count(m, tokens)
        self._sources_fitted = m
        return self

    def vote(self, network: Network):
        return self._vote(network, self._cases(_tags(network)))

    def _vote(self, network: Network, cases: list[tuple]):
        if self._sources_fitted is None:
            raise ValueError("call fit() first")
        if len(network.sources) != self._sources_fitted:
            raise ValueError(f"fitted with {self._sources_fitted} sources, {len(network.sources)} sources given")
        rover = copy.copy(self)
        rover.voter = StackedVoter(self, cases)
        return ROVER.vote(rover, network)

    def _cases(self, tags: list[list]) -> list[tuple]:
        """The features of each token of an item, from the tags of each source. The tags of the token come first."""
        return list(zip(*tags))

    def _count(self, m: int, tokens: list[tuple[tuple, Hashable]]) -> None:
        raise NotImplementedError

    def _distribution(self, case: tuple) -> dict[Hashable, float]:
        """The tags with a score above 0, and their scores."""
        raise NotImplementedError

    def _choose(self, ranked_by_slot, network):
        """Rank by score, the most accurate source that proposed the tag, the training frequency of the tag, then
        `str(tag)`, then the type name and `repr(tag)` for tags that share `str`. A candidate that no source proposed
        loses the second level."""
        none = len(network.sources)

        def chain(c: Candidate):
            best = min((self._accuracy_rank[s] for s in c.sources), default=none)
            return -c.score, best, -self._frequency[c.key], str(c.key), type(c.key).__name__, repr(c.key)

        for ranked in ranked_by_slot:
            for c in ranked:
                if c.weight == 0.0:
                    c.sources = ()
            ranked.sort(key=chain)
        return [ranked[0] for ranked in ranked_by_slot]

    def _decide(self, network):
        result = super()._decide(network)
        for d in result.decisions:
            if d.candidates[0].weight == 0.0:
                d.flags.add("unproposed")
        return result


def _tags(network: Network) -> list[list]:
    return [[t.value for t in source.tokens] for source in network.sources]


class TagPairROVER(StackedROVER):
    """TagPair of van Halteren et al. 2001, Figure 2: every pair of sources votes with P(tag | tag of i, tag of j).

    A pair of tags that the training data never holds falls back to the half sum of the two single probabilities.
    The winner can be a tag that no source proposed."""

    def _count(self, m, tokens):
        self._single = [{} for _ in range(m)]
        self._pair = {}
        for case, ref in tokens:
            for i in range(m):
                self._single[i].setdefault(case[i], Counter())[ref] += 1
                for j in range(i + 1, m):
                    self._pair.setdefault((i, j), {}).setdefault((case[i], case[j]), Counter())[ref] += 1

    def _probabilities(self, i, tag):
        counts = self._single[i].get(tag)
        if counts is None:
            return {tag: 1.0}
        total = sum(counts.values())
        return {t: n / total for t, n in counts.items()}

    def _distribution(self, tags):
        m = len(tags)
        if m == 1:
            return self._probabilities(0, tags[0])
        votes: dict[Hashable, float] = {}
        for i in range(m):
            for j in range(i + 1, m):
                counts = self._pair[(i, j)].get((tags[i], tags[j]))
                if counts is not None:
                    total = sum(counts.values())
                    vote = {t: n / total for t, n in counts.items()}
                else:
                    a, b = self._probabilities(i, tags[i]), self._probabilities(j, tags[j])
                    vote = {t: 0.5 * a.get(t, 0.0) + 0.5 * b.get(t, 0.0) for t in {**a, **b}}
                for t, v in vote.items():
                    votes[t] = votes.get(t, 0.0) + v
        return votes


class WPDVROVER(StackedROVER):
    """WPDV of van Halteren et al. 2001, Figure 3, with the tags of the sources as the only features: WPDV(Tags).

    P(tag) is the sum over the subsets of the features of n! P(tag | subset), divided by the sum of the n!. A subset
    counts when the training data holds it at least `threshold` times. The empty subset always counts. The cost is
    2^n subsets for each token, for n features: one for each source."""

    def __init__(self, threshold: int = 5, **rover_kwargs):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError(f"threshold must be an integer of at least 1, got {threshold!r}")
        super().__init__(**rover_kwargs)
        self.threshold = threshold

    @staticmethod
    def _subsets(m):
        """The index sets of all subsets of m features, in a fixed order."""
        return [tuple(i for i in range(m) if mask >> i & 1) for mask in range(1 << m)]

    def _count(self, m, tokens):
        self._subset_indexes = self._subsets(len(tokens[0][0]))
        self._table: dict[tuple, Counter] = {}
        for case, ref in tokens:
            for indexes in self._subset_indexes:
                self._table.setdefault(tuple((i, case[i]) for i in indexes), Counter())[ref] += 1

    def _distribution(self, case):
        numerator: dict[Hashable, float] = {}
        norm = 0
        for indexes in self._subset_indexes:
            counts = self._table.get(tuple((i, case[i]) for i in indexes))
            if counts is None:
                continue
            total = sum(counts.values())
            if indexes and total < self.threshold:
                continue
            weight = math.factorial(len(indexes))
            norm += weight
            for t, n in counts.items():
                numerator[t] = numerator.get(t, 0.0) + weight * (n / total)
        return {t: v / norm for t, v in numerator.items()}


class WPDVWordROVER(WPDVROVER):
    """WPDV(Tags+Word) of van Halteren et al. 2001, Figure 4: the word that the tags are for is one more feature.

    `fit` takes the words of each item, and `combine` the words of its item: one word for each token of a source. The
    normalizer changes the tags only."""

    def fit(self, hyps_list, references, words) -> WPDVWordROVER:
        m, rows = read_items(self, hyps_list, references)
        words = _source_list(words, "word sequences")
        if len(words) != len(rows):
            raise ValueError(f"{len(words)} word sequences for {len(rows)} items")
        return self._learn(m, [(self._cases(tags, of_item), truth) for (tags, truth), of_item in zip(rows, words)])

    def combine(self, hyps, words):
        return self.vote(self.align(hyps), words)

    def __call__(self, hyps, words) -> str:
        return self.combine(hyps, words).text

    def vote(self, network: Network, words):
        return self._vote(network, self._cases(_tags(network), words))

    def _cases(self, tags, words=None):
        if words is None:
            raise ValueError("WPDVWordROVER needs the words of the item: call combine(hyps, words) of the fitted rover")
        words = [t.value for t in Hypothesis.of(words, tokenizer=self.tokenizer).tokens]
        for of_source in tags:
            if len(of_source) != len(words):
                raise ValueError(f"{len(words)} words for {len(of_source)} tokens")
        return list(zip(*tags, words))


class WPDVContextROVER(WPDVROVER):
    """WPDV(Tags+Context) of van Halteren et al. 2001, Figure 4: two more features, the tags of all sources for the
    previous token and those for the next token. Each of the two is one value, as in the paper. It is None at the edge
    of an item."""

    def _cases(self, tags):
        cases = list(zip(*tags))
        return [(*case, before, after) for case, before, after in zip(cases, [None, *cases], [*cases[1:], None])]


class MemoryBasedROVER(StackedROVER):
    """The memory-based combination of van Halteren et al. 2001, section 2.3, with the tags of the sources as the
    features: MBL(Tags).

    `fit` stores the case of each token, and the most frequent reference tag of the nearest cases wins. A case that was
    stored is its own nearest case. Else the nearest cases are all those with the most tags in common with the token.
    The score of a tag is its share of the nearest cases."""

    def _count(self, m, tokens):
        self._memory: dict[tuple, Counter] = {}
        for case, ref in tokens:
            self._memory.setdefault(case, Counter())[ref] += 1

    def _distribution(self, case):
        counts = self._memory.get(case)
        if counts is None:
            overlap = {stored: sum(map(eq, stored, case)) for stored in self._memory}
            most = max(overlap.values())
            counts = Counter()
            for stored, n in overlap.items():
                if n == most:
                    counts.update(self._memory[stored])
        total = sum(counts.values())
        return {t: n / total for t, n in counts.items()}
