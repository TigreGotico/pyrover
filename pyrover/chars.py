from __future__ import annotations

import dataclasses
from collections import Counter
from statistics import median

from pyrover.align import ProgressiveAligner
from pyrover.network import Network, Slot, Span, default_key
from pyrover.policies import _switch
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse
from pyrover.tokens import Hypothesis, Token, _is_number, _source_list
from pyrover.voting import Candidate, FrequencyVoter, _add, form, total_weight

__all__ = ["CharROVER", "ISRIVote", "TwoLevelROVER"]

CONTESTED = ("tie", "no_majority")
ALIGNS = ("aligned", "right", "left")


def _agrees(slot: Slot) -> bool:
    """Every source has the same key. Some source has a token, so the key is not null."""
    return len(slot.weights) == 1


class _CharacterEngine(ROVER):
    """The tokens are the characters of the sources, the space included."""

    def __init__(self, *, word_conf: bool = True, **rover_kwargs):
        _refuse(self, rover_kwargs, "tokenizer", "detokenizer", why="sets its own {}")
        super().__init__(tokenizer=list, detokenizer="".join, **rover_kwargs)
        self.word_conf = word_conf

    def _sources(self, hyps, weights):
        return super()._sources([self._explode(h) if isinstance(h, Hypothesis) else h for h in _source_list(hyps)], weights)

    def _explode(self, hyp: Hypothesis) -> Hypothesis:
        """A hypothesis of words as a hypothesis of characters. A character has the confidence and the times of its word.
        The space between two words has the confidence of the word before it, and the end of that word as start and end.
        No cost and no vote on times reads these times: `own_times` is False."""
        tokens: list[Token] = []
        for i, word in enumerate(hyp.tokens):
            conf = word.conf if self.word_conf else None
            if i:
                before = hyp.tokens[i - 1]
                tokens.append(Token(" ", before.end, before.end, before.conf if self.word_conf else None, own_times=before.end is None))
            untimed = word.start is None and word.end is None
            tokens.extend(Token(c, word.start, word.end, conf, own_times=untimed) for c in str(word.value))
        return dataclasses.replace(hyp, tokens=tuple(tokens))


class CharROVER(_CharacterEngine):
    """ROVER on characters: the network is aligned and voted character by character."""


@dataclasses.dataclass(frozen=True, slots=True)
class _Suspect(Token):
    """A character that has a suspect marker in front of it. The marker is not a token."""


def _without_marks(tokens: tuple[Token, ...]) -> tuple[Token, ...]:
    return tuple(Token(t.value, t.start, t.end, t.conf, t.meta, t.own_times) if isinstance(t, _Suspect) else t for t in tokens)


class ISRIVote(_CharacterEngine):
    """The region vote of the ISRI `vote` program: inside each disagreement region of the aligned characters, the
    sources vote round by round from the left.

    `suspect` is the marker in front of a suspect character of a source, and `suspect_weight` the fraction of a vote of
    such a character. A character of the output with no more than the share `suspect_limit` of all votes gets the flag
    `suspect`.

    With `nearest=n`, only n sources vote: those whose counts of neighbouring character pairs are nearest to the median
    counts of all sources, the nearest first. The ISRI program has n = 3 (its option -O)."""

    def __init__(
        self,
        *,
        reject: str | None = None,
        suspect: str | None = None,
        suspect_weight: float = 1.0,
        suspect_limit: float | None = None,
        nearest: int | None = None,
        word_conf: bool = True,
        **rover_kwargs,
    ):
        _refuse(self, rover_kwargs, "voter")
        _refuse(self, rover_kwargs, "gaps", why="takes no {}")
        for name, mark in (("reject", reject), ("suspect", suspect)):
            if mark is not None and not (isinstance(mark, str) and len(mark) == 1):
                raise ValueError(f"{name} must be one character or None, got {mark!r}")
        if suspect is not None and suspect == reject:
            raise ValueError(f"reject and suspect must be two characters, got {reject!r} for both")
        for name, x in (("suspect_weight", suspect_weight), ("suspect_limit", suspect_limit)):
            if not (_is_number(x) and 0 <= x <= 1) and not (name == "suspect_limit" and x is None):
                raise ValueError(f"{name} must be a number in [0, 1], got {x!r}")
        if suspect_weight != 1 and suspect is None:
            raise TypeError("suspect_weight needs suspect, the marker in front of a suspect character")
        if nearest is not None and (isinstance(nearest, bool) or not isinstance(nearest, int) or nearest < 1):
            raise ValueError(f"nearest must be None or an integer of at least 1, got {nearest!r}")
        super().__init__(voter=FrequencyVoter(), word_conf=word_conf, **rover_kwargs)
        self.reject = reject
        self.suspect = suspect
        self.suspect_weight = suspect_weight
        self.suspect_limit = suspect_limit
        self.nearest = nearest

    def _sources(self, hyps, weights):
        sources = super()._sources(hyps, weights)
        return sources if self.suspect is None else [dataclasses.replace(h, tokens=self._read_marks(h.tokens)) for h in sources]

    def _read_marks(self, tokens):
        """The tokens without the markers. A marker at the end marks nothing."""
        out, marked = [], False
        for t in tokens:
            if marked:
                out.append(_Suspect(t.value, t.start, t.end, t.conf, t.meta, t.own_times))
                marked = False
            elif t.value == self.suspect:
                marked = True
            else:
                out.append(t)
        return tuple(out)

    def _ranked(self, network: Network) -> list[int]:
        """The sources by the distance of their counts of character pairs from the median counts, then by index."""
        counts = []
        for h in network.sources:
            text = [t.value for t in h.tokens]
            counts.append(Counter(zip(text, text[1:])))
        # a pair with a reject character is an error in each text that has it
        middle = {pair: 0 if self.reject in pair else median(c[pair] for c in counts) for pair in set().union(*counts)}
        far = [sum(abs(c[pair] - n) for pair, n in middle.items()) for c in counts]
        return sorted(network.order, key=lambda s: (far[s], s))

    @staticmethod
    def _only(network: Network, voters: list[int]) -> Network:
        """The network without the other sources. The order of `voters` is the merge order."""
        kept = sorted(voters)
        out = Network([network.sources[s] for s in kept], network.key)
        out.order = tuple(kept.index(s) for s in voters)
        out.approximate = network.approximate
        out.dropped = tuple(h for s, h in enumerate(network.sources) if s not in voters)
        slots = [Slot({i: slot.cells[s] for i, s in enumerate(kept)}) for slot in network.slots]
        out.slots = [slot for slot in slots if any(slot.cells.values())]
        out._reweigh()
        return out

    def _decide(self, network: Network) -> Result:
        if self.nearest is not None:
            network = self._only(network, self._ranked(network)[: self.nearest])
        rounds, region_of = self._rounds(network)
        result = super()._decide(rounds)
        # a region ends in the round where the null candidate wins; the later rounds are not voted
        keep, stopped = [], None
        for j, d in enumerate(result.decisions):
            r = region_of[j]
            if r is not None and r == stopped:
                continue
            keep.append(j)
            if r is not None and d.key is None:
                stopped = r
        rounds.slots = [rounds.slots[j] for j in keep]
        result.decisions = [result.decisions[j] for j in keep]
        for i, d in enumerate(result.decisions):
            d.index = i
            d.tokens = _without_marks(d.tokens)
            # floats on both sides: a float is not equal to the Fraction 1/5
            if self.suspect_limit is not None and d.tokens and float(d.agreement) <= float(self.suspect_limit):
                if d.tokens[0].value != self.reject:
                    d.flags.add("suspect")
        rounds.sources = tuple(dataclasses.replace(h, tokens=_without_marks(h.tokens)) for h in rounds.sources)
        return result

    @staticmethod
    def _rounds(network: Network) -> tuple[Network, list[int | None]]:
        """A network with one slot for each vote: an agreement slot as it is, a disagreement region as one slot for
        each round, where each source gives the next character of its own text of the region."""
        rounds = Network(network.sources, network.key)
        rounds.order = network.order
        rounds.approximate = network.approximate
        rounds.dropped = network.dropped
        slots: list[Slot] = []
        region_of: list[int | None] = []
        pending: list[Slot] = []
        region = 0
        for slot in [*network.slots, None]:
            if slot is not None and not _agrees(slot):
                pending.append(slot)
                continue
            if pending:
                texts = {s: [i for p in pending for i in p.cells[s]] for s in network.order}
                for k in range(max(len(t) for t in texts.values())):
                    slots.append(Slot({s: tuple(t[k : k + 1]) for s, t in texts.items()}))
                    region_of.append(region)
                region += 1
                pending = []
            if slot is not None:
                slots.append(Slot(dict(slot.cells)))
                region_of.append(None)
        rounds.slots = slots
        rounds._reweigh()
        return rounds, region_of

    def _candidates(self, slot, network):
        voting: dict = {}
        rejected: dict = {}
        for s in network.order:
            values = network.values_of(s, slot.cells[s])
            group = rejected if values == (self.reject,) else voting
            group.setdefault(network.key(values), []).append(s)
        if not voting:  # every source gave the reject character
            voting = rejected

        def vote(s: int) -> float:
            tokens = network.sources[s].tokens
            marked = any(isinstance(tokens[i], _Suspect) for i in slot.cells[s])
            return network.weight(s) * self.suspect_weight if marked else network.weight(s)

        return [Candidate(key, _add(map(vote, sources)), tuple(sources)) for key, sources in voting.items()]


class TwoLevelROVER(ROVER):
    """A word vote, then a character vote in each slot that the word vote left open.

    The characters of the forms of the cells vote by their summed source weight. A tie goes to the first source in merge order."""

    def __init__(self, *, contested: str = "tie", align: str = "aligned", **rover_kwargs):
        if contested not in CONTESTED:
            raise ValueError(f"unknown contested {contested!r}; allowed: {', '.join(CONTESTED)}")
        if align not in ALIGNS:
            raise ValueError(f"unknown align {align!r}; allowed: {', '.join(ALIGNS)}")
        super().__init__(**rover_kwargs)
        self.contested = contested
        self.char_align = align
        self._char_aligner = ProgressiveAligner()

    def _decide(self, network: Network) -> Result:
        result = super()._decide(network)
        total = total_weight(network)
        for d in result.decisions:
            if self._is_contested(d) and any(c.sources for c in d.candidates):
                self._char_vote(d, result, total)
        return result

    def _is_contested(self, d) -> bool:
        if self.contested == "tie":
            return "tie" in d.flags
        winner = {c.key: c for c in d.candidates}[d.key]  # by hash: NaN is not equal to itself
        return winner.weight <= _add(c.weight for c in d.candidates) / 2

    def _char_vote(self, d, result: Result, total: float) -> None:
        network = result.network
        voters = [s for s in network.order if any(s in c.sources for c in d.candidates)]
        forms = [form(network.key(network.values_of(s, d.cells[s]))) for s in voters]
        weights = [network.weight(s) for s in voters]
        text = "".join(ch for ch in (self._winner(column, weights) for column in self._columns(forms, weights)) if ch)
        candidate = next((c for c in d.candidates if form(c.key) == text), None)
        if candidate is None:
            odd = [c.key for c in d.candidates if c.key is not None and not isinstance(c.key, (str, Span))]
            if odd and network.key is not default_key:
                raise TypeError(f"{type(self).__name__} writes a word from the text of the keys, and the key {odd[0]!r} is not a str")
            candidate = Candidate(text or None, 0.0, ())
            d.candidates.append(candidate)
        _switch(d, candidate, result)
        d.flags.add("char_vote")
        d.score = candidate.score
        rest = [c for c in d.candidates if c is not candidate]
        d.margin = candidate.score - rest[0].score if rest else None
        d.agreement = candidate.weight / total

    def _columns(self, forms: list[str], weights: list[float]) -> list[list[str | None]]:
        """The characters of the forms, one list for each position; None where a form has no character."""
        if self.char_align == "aligned":
            net = self._char_aligner.build(
                [Hypothesis(tuple(Token(c) for c in f), weight=w) for f, w in zip(forms, weights)]
            )
            return [
                [net.sources[i].tokens[slot.cells[i][0]].value if slot.cells[i] else None for i in range(len(forms))]
                for slot in net.slots
            ]
        width = max(len(f) for f in forms)
        if self.char_align == "right":
            return [[f[p - (width - len(f))] if p >= width - len(f) else None for f in forms] for p in range(width)]
        return [[f[p] if p < len(f) else None for f in forms] for p in range(width)]

    @staticmethod
    def _winner(column: list[str | None], weights: list[float]) -> str | None:
        tally: dict[str | None, float] = {}
        for ch, w in zip(column, weights):
            tally[ch] = tally.get(ch, 0.0) + w
        return max(tally, key=tally.get)  # the first of equal sums: the character of the first source
