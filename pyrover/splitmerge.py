from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from pyrover.align import ProgressiveAligner
from pyrover.crowdkit import CrowdKitROVER
from pyrover.costs import Cost
from pyrover.network import Network, Slot, Span
from pyrover.result import Result
from pyrover.rover import _retime, _span
from pyrover.tokens import Hypothesis, JoinedToken, Token, _timed, spell, without_parts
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
        self._runs = {*self.convention, *self.convention.values()}

    def join(self, hypotheses: Sequence[Hypothesis]) -> list[Hypothesis]:
        """The hypotheses with the joins applied. A joined token is a `JoinedToken`."""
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
        values = {t.value for h in joined for t in h.tokens if t.parts and not t.tabled}
        forms: dict[str, dict[str, float]] = {v: {} for v in values}
        for hyp in joined:
            for t in hyp.tokens:
                value = t.value
                if value in values and not t.tabled:
                    form = " ".join(p.value for p in t.parts) if t.parts else value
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
                if form in self._runs:
                    out.append(_join_tokens(self.convention.get(form, form), run, tabled=True))
                elif (value := "".join(t.value for t in run)) in others:
                    out.append(_join_tokens(self.convention.get(value, value), run, tabled=value in self.convention))
                else:
                    continue
                k += n
                break
            else:
                token = tokens[k]
                if isinstance(token.value, str) and token.value in self.convention:
                    token = _join_tokens(self.convention[token.value], (token,), tabled=True)
                out.append(token)
                k += 1
        return replace(hyp, tokens=tuple(out))


def _join_tokens(value: str, run: Sequence[Token], tabled: bool) -> JoinedToken:
    timed = _timed(run)
    conf = None if any(t.conf is None for t in run) else _add(t.conf for t in run) / len(run)
    return JoinedToken(
        value,
        run[0].start if timed else None,
        run[-1].end if timed else None,
        conf,
        own_times=all(t.own_times for t in run),
        parts=tuple(run),
        tabled=tabled,
    )


def _write_canonical(tokens: tuple[Token, ...], cell: tuple[Token, ...]) -> tuple[Token, ...]:
    """The words of `cell`, with its canonical forms, in the times of `tokens`: token by token when the lengths are equal."""
    if len(tokens) == len(cell) > 1:
        return tuple(word for pair in zip(tokens, cell) for word in _write_canonical(pair[:1], pair[1:]))
    words = [w for t in cell for w in (t.value.split(" ") if t.tabled and " " in t.value else [t.value])]
    token = tokens[0] if len(tokens) == 1 else _join_tokens("", tokens, tabled=True)
    if len(words) > 1:
        return spell(token, words)
    return (without_parts(token if token.value == words[0] else replace(token, value=words[0])),)


class SplitMergeCost(Cost):
    """Edit-distance cost with the 2:1 merge move (see docs/algorithms/SplitMergeROVER.md)."""

    span = 2

    def __init__(self, max21: float = 0.25):
        self.max21 = max21

    def match(self, tokens, slot: Slot, net: Network):
        if len(tokens) == 1:
            key = net.key((tokens[0].value,))
            return 0.0 if key in slot.weights else self._nearest(_word(key), slot.weights)
        if not all(isinstance(t.value, str) for t in tokens):
            return None
        keys = [k for k in slot.weights if all(isinstance(v, str) for v in (k if isinstance(k, Span) else (k,)))]
        key = net.key(tuple(t.value for t in tokens))
        form = " ".join(key) if isinstance(key, Span) else _word(key)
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
            self.aligner = ProgressiveAligner(
                cost=SplitMergeCost(max21), order=self.aligner.order, key=self.aligner.key, boundary="unit"
            )

    def prepare(self, sources):
        return self.joiner.join(sources)

    def _decide(self, network) -> Result:
        result = super()._decide(network)
        spellings = self.joiner.spellings([network.sources[s] for s in network.order])
        for d in result.decisions:
            winner = {c.key: c for c in d.candidates}[d.key]  # by hash: NaN is not equal to itself
            cells = [network.tokens(d.index, s) for s in winner.sources]
            # a cell has two tokens after a 2:1 move of `SplitMergeCost`
            if any(len(cell) > 1 or any(len(t.parts) > 1 for t in cell) for cell in cells):
                d.flags.add("joined")
            canonical = [cell for cell in cells if any(t.tabled for t in cell)]
            spelling = spellings.get(d.tokens[0].value) if len(d.tokens) == 1 else None
            if canonical and d.tokens:
                # The canonical form wins whatever the weights. A key can put another form in front.
                front = [t.value for t in d.tokens]
                d.tokens = _write_canonical(d.tokens, next((c for c in canonical if [t.value for t in c] == front), canonical[0]))
                if "time_borrowed" in d.flags:  # equal parts for the words, not for the tokens of the cell
                    d.tokens = _retime(d.tokens, *_span(d.tokens))
                d.flags.add("convention")
            elif spelling is not None and spelling != d.tokens[0].value:
                d.tokens = spell(d.tokens[0], spelling.split(" "))
                d.flags.add("split_merge")
            else:
                d.tokens = tuple(without_parts(t) for t in d.tokens)
        return result
