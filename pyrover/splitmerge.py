from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pyrover.align import ProgressiveAligner
from pyrover.crowdkit import CrowdKitROVER
from pyrover.costs import Cost
from pyrover.network import Network, Slot, Span
from pyrover.result import Result
from pyrover.rover import _timed
from pyrover.tokens import Hypothesis, Token
from pyrover.voting import MinRiskVoter, _add

__all__ = ["JoinSplits", "SplitMergeCost", "SplitMergeROVER"]


def _word(key) -> str:
    """The form of a candidate key, as in the `text` tie rule."""
    if key is None:
        return ""
    if isinstance(key, Span):
        return " ".join(str(v) for v in key)
    return str(key)


def distance(a: str, b: str) -> float:
    """Character edit distance of `a` and `b` without spaces, divided by the longer length (1 at least)."""
    a, b = a.replace(" ", ""), b.replace(" ", "")
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)


class JoinSplits:
    """Join runs of 2 to `max_n` `str` tokens of one source that another source wrote as one `str` token.

    `convention` maps a form to its canonical form. A run whose form is a key is joined whatever the
    other sources wrote, and the joined value is the canonical form.
    """

    def __init__(self, max_n: int = 3, convention: Mapping[str, str] | None = None):
        if max_n < 2:
            raise ValueError(f"max_n must be 2 or more, got {max_n}")
        self.max_n = max_n
        self.convention = dict(convention or {})
        for form, canonical in sorted(self.convention.items(), key=lambda item: str(item[0])):
            for word in (form, canonical):
                if not isinstance(word, str):
                    raise ValueError(f"convention holds {word!r}, which is not a string")
                if not word or word != word.strip(" ") or "  " in word:
                    raise ValueError(f"convention holds {word!r}: a form is not empty and has one space between words, none at the ends")
            if len(form.split(" ")) > max_n:
                raise ValueError(
                    f"a key of {len(form.split(' '))} words is longer than the longest run that SplitMergeROVER joins ({max_n})"
                )
            if canonical in self.convention and self.convention[canonical] != canonical:
                raise ValueError(f"convention must not chain: {form!r} -> {canonical!r} is a key")
        self._canonical = set(self.convention.values())

    def join(self, hypotheses: Sequence[Hypothesis]) -> list[Hypothesis]:
        """The hypotheses with the joins applied. A joined token is a `_Joined`."""
        vocab = [{t.value for t in h.tokens if isinstance(t.value, str)} for h in hypotheses]
        joined = []
        for i, hyp in enumerate(hypotheses):
            others = set().union(*(v for j, v in enumerate(vocab) if j != i)) - vocab[i]
            joined.append(self._scan(hyp, others))
        return joined

    @staticmethod
    def spellings(joined: Sequence[Hypothesis]) -> dict[str, str]:
        """The spelling of each joined value, from the output of `join`.

        A token that the table produced takes no part: the table writes its slot.
        """
        values = {t.value for h in joined for t in h.tokens if _is_joined(t) and not t.tabled}
        forms: dict[str, dict[str, float]] = {v: {} for v in values}
        for hyp in joined:
            for t in hyp.tokens:
                value = t.value
                if value in values and not (_is_joined(t) and t.tabled):
                    form = t.form if _is_joined(t) else value
                    forms[value][form] = forms[value].get(form, 0.0) + hyp.weight
        return {
            value: max(weights, key=lambda f: (weights[f], len(f), f))
            for value, weights in forms.items()
        }

    def _scan(self, hyp, others) -> Hypothesis:
        tokens, out, k = hyp.tokens, [], 0
        while k < len(tokens):
            for n in range(self.max_n, 1, -1):
                run = tokens[k : k + n]
                if len(run) < n or not all(isinstance(t.value, str) for t in run):
                    continue
                form = " ".join(t.value for t in run)
                if form in self.convention:
                    out.append(_join_tokens(self.convention[form], run, form, tabled=True))
                elif form in self._canonical:
                    out.append(_join_tokens(form, run, form, tabled=True))
                elif (value := "".join(t.value for t in run)) in others:
                    out.append(_join_tokens(self.convention.get(value, value), run, form, tabled=value in self.convention))
                else:
                    continue
                k += n
                break
            else:
                token = tokens[k]
                if isinstance(token.value, str) and token.value in self.convention:
                    token = _join_tokens(self.convention[token.value], (token,), token.value, tabled=True)
                out.append(token)
                k += 1
        return dataclasses.replace(hyp, tokens=tuple(out))


@dataclass(frozen=True, slots=True)
class _Joined(Token):
    """The token of a join: `form` is the split form, `parts` the tokens it replaces. Never in a result."""

    form: str = ""
    parts: tuple[Token, ...] = ()
    tabled: bool = False


def _is_joined(token: Token) -> bool:
    return isinstance(token, _Joined)


def _unjoin(hyp: Hypothesis) -> Hypothesis:
    """The source as it was before `JoinSplits.join`."""
    if not any(_is_joined(t) for t in hyp.tokens):
        return hyp
    return dataclasses.replace(hyp, tokens=tuple(p for t in hyp.tokens for p in (t.parts if _is_joined(t) else (t,))))


def _join_tokens(value: str, run: Sequence[Token], form: str, tabled: bool = False) -> Token:
    timed = _timed(run)
    conf = None if any(t.conf is None for t in run) else _add(t.conf for t in run) / len(run)
    return _Joined(
        value,
        run[0].start if timed else None,
        run[-1].end if timed else None,
        conf,
        own_times=all(t.own_times for t in run),
        form=form,
        parts=tuple(run),
        tabled=tabled,
    )


class SplitMergeCost(Cost):
    """Edit-distance cost with the 2:1 merge move (see docs/algorithms/SplitMergeROVER.md)."""

    span = 2

    def __init__(self, max21: float = 0.25):
        self.max21 = max21

    def match(self, tokens, slot: Slot, net: Network):
        if len(tokens) == 1:
            if net.key((tokens[0].value,)) in slot.weights:
                return 0.0
            return self._nearest(str(tokens[0].value), slot.weights)
        if not all(isinstance(t.value, str) for t in tokens):
            return None
        keys = [k for k in slot.weights if all(isinstance(v, str) for v in (k if isinstance(k, Span) else (k,)))]
        form = " ".join(t.value for t in tokens)
        if any(_word(k) == form for k in keys):
            c = 0.0
        else:
            c = self._nearest(form, keys)
        return c + 0.5 if c <= self.max21 else None

    def split(self, token, slots, net):
        return None

    def insert(self, token, net):
        return 1.0

    def delete(self, slot, net):
        return 0.0 if None in slot.weights else 1.0

    @staticmethod
    def _nearest(word: str, keys) -> float:
        return min((distance(word, _word(k)) for k in keys if k is not None), default=1.0)


class SplitMergeROVER(CrowdKitROVER):
    """`CrowdKitROVER` that first joins split words that another source wrote as one word."""

    def __init__(
        self,
        weights=None,
        null_penalty: float = 1.0,
        mbr: float = 0.0,
        align21: bool = False,
        max21: float = 0.25,
        convention: Mapping[str, str] | None = None,
        **rover_kwargs,
    ):
        if align21 and rover_kwargs.get("cost") is not None:
            raise ValueError("the split/merge aligner has its own cost: give no cost with align21=True")
        super().__init__(weights, null_penalty, mbr, **rover_kwargs)
        self.joiner = JoinSplits(convention=convention)
        if align21:
            if mbr > 0:
                self.voter = MinRiskVoter(mbr, null_penalty, tie_break=self.voter.tie_break, join="")
            self.aligner = ProgressiveAligner(cost=SplitMergeCost(max21), boundary="unit", order=self.aligner.order)

    def prepare(self, sources):
        return self.joiner.join(sources)

    def _decide(self, network) -> Result:
        result = super()._decide(network)
        spellings = self.joiner.spellings([network.sources[s] for s in network.order])
        for d in result.decisions:
            if _supported_by_join(d, network):
                d.flags.add("joined")
            single = len(d.tokens) == 1
            spelling = spellings.get(d.key) if single else None
            if single and _supported_by_table(d, network):
                # The value is the canonical form, whatever the weights; it can hold spaces.
                words = d.key.split(" ")
                d.tokens = _spell(d.tokens[0], words) if len(words) > 1 else (_plain(d.tokens[0]),)
                d.flags.add("convention")
            elif spelling is not None and spelling != d.key:
                d.tokens = _spell(d.tokens[0], spelling.split(" "))
                d.flags.add("split_merge")
            else:
                d.tokens = tuple(_plain(t) for t in d.tokens)
        return result


def _supported_by_join(decision, network: Network) -> bool:
    """True when a supporter of the winning key has a token joined from 2 or more tokens, or a cell of 2 or more tokens."""
    winner = {c.key: c for c in decision.candidates}[decision.key]  # by hash: NaN is not equal to itself
    return any(
        len(cell) > 1 or any(isinstance(t, _Joined) and len(t.parts) > 1 for t in cell)
        for cell in (network.tokens(decision.index, s) for s in winner.sources)
    )


def _supported_by_table(decision, network: Network) -> bool:
    """True when a source that supports the winning key wrote a token that the table produced."""
    winner = {c.key: c for c in decision.candidates}[decision.key]  # by hash: NaN is not equal to itself
    return any(is_tabled(network.tokens(decision.index, s)) for s in winner.sources)


def is_tabled(tokens: Sequence[Token]) -> bool:
    return any(isinstance(t, _Joined) and t.tabled for t in tokens)


def _plain(token: Token) -> Token:
    return Token(token.value, token.start, token.end, token.conf, token.meta, token.own_times) if _is_joined(token) else token


def _spell(token: Token, words: list[str]) -> tuple[Token, ...]:
    """The source's own parts when they spell `words` and all have times, else equal parts of the span."""
    parts = token.parts if _is_joined(token) else ()
    if [str(t.value) for t in parts] == words and _timed(parts):
        return tuple(_plain(t) for t in parts)
    n = len(words)
    timed = token.start is not None and token.end is not None
    step = (token.end - token.start) / n if timed else 0.0
    return tuple(
        Token(
            w,
            token.start + step * k if timed else None,
            (token.start + step * (k + 1) if k + 1 < n else token.end) if timed else None,
            token.conf,
            own_times=token.own_times,
        )
        for k, w in enumerate(words)
    )
