from __future__ import annotations

import dataclasses

from pyrover.align import ProgressiveAligner
from pyrover.network import Network, Slot, Span, default_key
from pyrover.policies import _switch
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import Hypothesis, Token, _source_list
from pyrover.voting import Candidate, FrequencyVoter, _add, form, total_weight

__all__ = ["CharROVER", "ISRIVote", "TwoLevelROVER"]

CONTESTED = ("tie", "no_majority")
ALIGNS = ("aligned", "right", "left")


def _agrees(slot: Slot) -> bool:
    """Every source has the same key. Some source has a token, so the key is not null."""
    return len(slot.weights) == 1


def _refuse_tokenizer(engine, kwargs) -> None:
    for name in ("tokenizer", "detokenizer"):
        if name in kwargs:
            raise ValueError(f"{type(engine).__name__} sets its own {name}")


class _CharacterEngine(ROVER):
    """The tokens are the characters of the sources, the space included."""

    def __init__(self, *, word_conf: bool = True, **rover_kwargs):
        _refuse_tokenizer(self, rover_kwargs)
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


class ISRIVote(_CharacterEngine):
    """The region vote of the ISRI `vote` program: inside each disagreement region of the aligned characters, the
    sources vote round by round from the left."""

    def __init__(self, *, reject: str | None = None, word_conf: bool = True, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if "gaps" in rover_kwargs:
            raise ValueError("ISRIVote takes no gaps")
        if reject is not None and not (isinstance(reject, str) and len(reject) == 1):
            raise ValueError(f"reject must be one character or None, got {reject!r}")
        super().__init__(voter=FrequencyVoter(), word_conf=word_conf, **rover_kwargs)
        self.reject = reject

    def _decide(self, network: Network) -> Result:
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
        return [Candidate(key, _add(network.weight(s) for s in sources), tuple(sources)) for key, sources in voting.items()]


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
            if self._is_contested(d):
                self._char_vote(d, network, total)
        return result

    def _is_contested(self, d) -> bool:
        if self.contested == "tie":
            return "tie" in d.flags
        winner = {c.key: c for c in d.candidates}[d.key]  # by hash: NaN is not equal to itself
        return winner.weight <= _add(c.weight for c in d.candidates) / 2

    def _char_vote(self, d, network: Network, total: float) -> None:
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
        _switch(d, candidate, network)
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
