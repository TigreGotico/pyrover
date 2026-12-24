"""Confusion network combination: align confusion networks, add their posteriors, take the best word per bin."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field

from pyrover.align import ProgressiveAligner
from pyrover.costs import Cost
from pyrover.network import Network, Slot
from pyrover.result import Result
from pyrover.rover import ROVER
from pyrover.tokens import Hypothesis, Token, _is_number, _source_list
from pyrover.voting import Candidate, Voter, _add, total_weight

__all__ = [
    "Bin",
    "BinCost",
    "ConfusionNetwork",
    "ConfusionNetworkCombination",
    "MaxPosteriorCombination",
    "MaxPosteriorVoter",
    "PosteriorVoter",
]

SUM_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True, init=False)
class Bin:
    """The posteriors of the words of one position. The key `None` is the null word.

    `entries` holds (value, posterior) pairs, largest posterior first, then by `repr` of the value, null last."""

    entries: tuple[tuple[Hashable, float], ...]
    start: float | None = None
    end: float | None = None
    own_times: bool = field(default=True, compare=False, hash=False, repr=False)  # as in Token
    _posterior: dict = field(compare=False, hash=False, repr=False)

    def __init__(self, posteriors, start=None, end=None, *, normalize: bool = False, own_times: bool = True):
        pairs = list(posteriors.items() if isinstance(posteriors, Mapping) else posteriors)
        if not pairs:
            raise ValueError("a Bin needs at least one entry")
        for value, p in pairs:
            if not _is_number(p):
                raise ValueError(f"the posterior of {value!r} must be a finite number, got {p!r}")
            if p < 0:
                raise ValueError(f"the posterior of {value!r} must not be negative, got {p!r}")
        if len({value for value, _ in pairs}) < len(pairs):
            raise ValueError("a value occurs twice in one Bin")
        try:
            total = math.fsum(p for _, p in pairs)
        except OverflowError:
            raise ValueError("the sum of the posteriors is not finite") from None
        if normalize:
            if not total > 0:
                raise ValueError("cannot normalize posteriors that sum to 0")
            pairs = [(value, p / total) for value, p in pairs]
        else:
            if any(p > 1 for _, p in pairs):
                raise ValueError("a posterior must be 1 or less")
            if abs(total - 1) > SUM_TOLERANCE:
                raise ValueError(f"the posteriors must sum to 1 within {SUM_TOLERANCE}, got {total}")
        for name, x in (("start", start), ("end", end)):
            if x is not None and not _is_number(x):
                raise ValueError(f"Bin.{name} must be a finite number or None, got {x!r}")
        if start is not None and end is not None and start > end:
            raise ValueError(f"Bin.start {start!r} is after Bin.end {end!r}")
        entries = tuple(sorted(((v, float(p)) for v, p in pairs), key=lambda e: (-e[1], e[0] is None, repr(e[0]))))
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "own_times", own_times)
        object.__setattr__(self, "_posterior", dict(entries))

    def posterior(self, value: Hashable) -> float:
        return self._posterior.get(value, 0.0)


NULL_BIN = Bin({None: 1.0})


@dataclass(frozen=True, slots=True)
class ConfusionNetwork:
    bins: tuple[Bin, ...]
    source: str = ""
    weight: float = 1.0

    def __post_init__(self):
        if not (_is_number(self.weight) and self.weight > 0):
            raise ValueError(f"weight must be a finite number greater than 0, got {self.weight!r}")
        if not all(isinstance(b, Bin) for b in self.bins):
            raise TypeError("bins must be Bin objects: ConfusionNetwork.of takes mappings and pairs")

    @classmethod
    def of(cls, data, *, source: str = "", weight: float = 1.0, normalize: bool = False) -> ConfusionNetwork:
        """`data` is a list of bins: each a `Bin`, a mapping or a list of (value, posterior) pairs."""
        bins = tuple(b if isinstance(b, Bin) else Bin(b, normalize=normalize) for b in data)
        return cls(bins, source, weight)

    @classmethod
    def from_hypothesis(cls, hypothesis: Hypothesis) -> ConfusionNetwork:
        """One bin `{value: 1.0}` for each token, with the times of the token."""
        bins = tuple(Bin({t.value: 1.0}, t.start, t.end, own_times=t.own_times) for t in hypothesis.tokens)
        return cls(bins, hypothesis.source, hypothesis.weight)

    def to_hypothesis(self) -> Hypothesis:
        """The alignment input: the value of each token is the `Bin`."""
        tokens = tuple(Token(b, b.start, b.end, own_times=b.own_times) for b in self.bins)
        return Hypothesis(tokens, self.source, self.weight)


def cell_bins(slot: Slot, net: Network) -> list[tuple[int, Bin]]:
    """(source, bin) of every source in the slot, in merge order. An empty cell is the null bin."""
    tokens = [(s, slot.cells[s]) for s in net.order if s in slot.cells]
    return [(s, net.sources[s].tokens[cell[0]].value if cell else NULL_BIN) for s, cell in tokens]


class BinCost(Cost):
    """The cost of a bin against a slot: 1 minus the overlap of the bin with the weighted mean of the slot.

    The overlap of two distributions is the sum over the words of the smaller posterior; the null word counts."""

    anchors = False  # two equal bins cost more than 0 in a slot of other bins

    def __init__(self):
        self._memo = None  # (network, (change count, merge order), {id(slot): (slot, mean)})

    def match(self, tokens, slot, net):
        return self._row(tokens[0], (slot,), net)[0]

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        return max(0.0, 1.0 - token.value.posterior(None))

    def delete(self, slot, net):
        return max(0.0, 1.0 - self._mean(slot, net).get(None, 0.0))

    def pair_row(self, token, slots, net):
        return self._row(token, slots, net)

    def _row(self, token, slots, net):
        entries = token.value.entries
        row = []
        for slot in slots:
            get = self._mean(slot, net).get
            overlap = 0.0
            for value, p in entries:
                q = get(value, 0.0)
                overlap += p if p < q else q
            row.append(max(0.0, 1.0 - overlap))
        return row

    def _mean(self, slot, net) -> dict:
        memo = self._memo
        state = net._changes, net.order
        if memo is None or memo[0] is not net or memo[1] != state:
            memo = self._memo = (net, state, {})
        found = memo[2]
        entry = found.get(id(slot))
        if entry is None:
            bins = cell_bins(slot, net)
            total = _add(net.weight(s) for s, _ in bins)
            mean: dict = {}
            for s, b in bins:
                weight = net.weight(s)
                for value, p in b.entries:
                    mean[value] = mean.get(value, 0.0) + weight * p
            entry = found[id(slot)] = (slot, {value: x / total for value, x in mean.items()})  # the slot stays alive: its id is not reused
        return entry[1]


class PosteriorVoter(Voter):
    """The score of a word is the weighted sum of its posteriors, divided by the summed source weight.

    The support (`vote_weight`) of a word is the weighted sum of its posteriors."""

    pool = staticmethod(_add)

    def score(self, candidates, slot, net):
        total = total_weight(net)
        bins = cell_bins(slot, net)
        for c in candidates:
            terms = [net.weight(s) * b.posterior(c.key) for s, b in bins]
            c.vote_weight = _add(terms)
            c.score = self.pool(terms) / total


class MaxPosteriorVoter(PosteriorVoter):
    """The score of a word is its largest weighted posterior, divided by the summed source weight."""

    pool = max


class _BinResult(Result):
    """A `Result` whose source tokens hold a `Bin`. A policy reads the best word of the bin, with its posterior as confidence."""

    def _words(self, tokens):
        best = ((t, *t.value.entries[0]) for t in tokens)
        return tuple(Token(word, t.start, t.end, p, own_times=t.own_times) for t, word, p in best if word is not None)

    def _form_sources(self, candidate):
        return ()  # the key is the word of the bin; a supporter can have another best word

    def _switch_tokens(self, candidate, slot):
        return ConfusionNetworkCombination._output_tokens(candidate, self.network.slots[slot], self.network)


class ConfusionNetworkCombination(ROVER):
    """Combine confusion networks as Hoffmeister et al. 2006: align them, add the posteriors of each word, take the best.

    A source is a `ConfusionNetwork`, a `Hypothesis` or text; the last two give one bin of one word per token."""

    voter_class = PosteriorVoter

    def __init__(
        self,
        *,
        weights: Sequence[float] | None = None,
        order="given",
        tokenizer: Callable[[str], Sequence] = str.split,
        detokenizer: Callable[[list[str]], str] = " ".join,
        policies: Sequence[Callable[[Result], None]] = (),
    ):
        super().__init__(
            voter=self.voter_class(),
            aligner=ProgressiveAligner(cost=BinCost(), order=order),
            policies=policies,
            weights=weights,
            tokenizer=tokenizer,
            detokenizer=detokenizer,
        )

    def _sources(self, hyps, weights: Sequence[float] | None) -> list[Hypothesis]:
        weights = weights if weights is not None else self.weights
        hyps = _source_list(hyps)
        if weights is not None and len(weights) != len(hyps):
            raise ValueError(f"{len(weights)} weights for {len(hyps)} sources")
        sources = []
        for i, h in enumerate(hyps):
            if not isinstance(h, ConfusionNetwork):
                h = ConfusionNetwork.from_hypothesis(Hypothesis.of(h, tokenizer=self.tokenizer))
            if weights is not None:
                h = dataclasses.replace(h, weight=weights[i])
            sources.append(h.to_hypothesis())
        return sources

    def _decide(self, network: Network) -> Result:
        result = super()._decide(network)
        return _BinResult(result.decisions, network, result.detokenizer, result.gaps, result.dropped)

    def _candidates(self, slot, network) -> list[Candidate]:
        """One candidate for each word with a posterior above 0 in any bin of the slot."""
        supporters: dict[Hashable, list[int]] = {}
        for s, b in cell_bins(slot, network):
            for value, p in b.entries:
                if p > 0:
                    supporters.setdefault(value, []).append(s)
        return [
            Candidate(value, _add(network.weight(s) for s in sources), tuple(sources))
            for value, sources in supporters.items()
        ]

    @staticmethod
    def _output_tokens(win, slot, network):
        """The winner with its score as confidence, timed as the bin of the supporter with the largest weighted posterior."""
        if win.key is None:
            return (), None, None
        bins = dict(cell_bins(slot, network))
        best = None
        for s in win.sources:
            b = bins[s]
            if b.start is not None and b.end is not None:
                weighted = network.weight(s) * b.posterior(win.key)
                if best is None or weighted > best[0]:
                    best = weighted, s, b
        if best is None:
            return (Token(win.key, conf=win.score),), None, None
        _, source, b = best
        return (Token(win.key, b.start, b.end, conf=win.score, own_times=b.own_times),), None, source


class MaxPosteriorCombination(ConfusionNetworkCombination):
    """`ConfusionNetworkCombination` that takes the word with the largest single posterior, not the largest sum."""

    voter_class = MaxPosteriorVoter
