from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

from pyrover.network import Network
from pyrover.tokens import Hypothesis, Token, _is_number, _timed
from pyrover.voting import Candidate, _add, form, total_weight

__all__ = ["Decision", "Result"]


def _is_pause(end: float, start: float, min_gap: float) -> bool:
    """`start - end >= min_gap`, with room for float rounding: 0.5 - 0.4 is a pause of 0.1."""
    tolerance = max(1e-9, 4 * math.ulp(max(abs(end), abs(start))))  # the float step grows with the times
    return start - end >= min_gap - tolerance


# "tokens": new output tokens remove the flag. "final": no later policy changes the decision. "kept": the flag stays.
FLAGS = {
    "tie": "kept",
    "approximate": "kept",
    "member_gap": "kept",
    "single_support": "kept",
    "vote_shares": "kept",
    "time_borrowed": "tokens",
    "time_interpolated": "tokens",
    "joined": "tokens",
    "split_merge": "tokens",
    "convention": "tokens",
    "class_choice": "tokens",
    "priority_choice": "tokens",
    "lm_choice": "tokens",
    "classifier_choice": "tokens",
    "poa_choice": "tokens",
    "char_vote": "tokens",
    "suspect": "tokens",
    "unproposed": "tokens",
    "oracle": "kept",
    "critical_disagreement": "kept",
    "critical_override": "kept",
    "scorer_blocked": "kept",
    "scorer_tiebreak": "kept",
    "scorer_override": "kept",
    "abstained": "final",
    "kept_anchor": "final",
    "arbitrated": "final",
}
TOKEN_FLAGS = {flag for flag, about in FLAGS.items() if about == "tokens"}
FINAL_FLAGS = {flag for flag, about in FLAGS.items() if about == "final"}


@dataclass(slots=True)
class Decision:
    index: int  # slot index
    key: Hashable  # winning key; None for null
    tokens: tuple[Token, ...]  # output tokens of the slot; () for null
    score: float
    margin: float | None  # winner score minus runner-up score; None with one candidate
    agreement: float  # winner weight / summed weight of all sources
    candidates: list[Candidate]  # ranked, winner first
    cells: dict[int, tuple[int, ...]]  # source index -> token indexes
    flags: set[str] = field(default_factory=set)
    weight: float = 1.0  # training weight; policies can set 0
    time_source: int | None = None  # index of the source whose times the output tokens carry


def replace_words(decision: Decision, key: Hashable, tokens: tuple[Token, ...], time_source: int | None = None) -> None:
    """Give the decision other output tokens. The flags about the earlier tokens go."""
    decision.key = key
    decision.tokens = tokens
    decision.time_source = time_source
    decision.flags -= TOKEN_FLAGS


def _bounds(start, end, k):
    """k + 1 boundaries of k equal parts; the last one is exactly `end`."""
    return [start + (end - start) * i / k for i in range(k)] + [end]


def _span(tokens):
    """(start, end, own_times) of timed tokens."""
    return tokens[0].start, tokens[-1].end, all(t.own_times for t in tokens)


def _retime(tokens, start, end, own_times):
    """The tokens with their times replaced by equal parts of [start, end]."""
    bounds = _bounds(start, end, len(tokens))
    return tuple(
        replace(t, start=bounds[i], end=bounds[i + 1], own_times=own_times) for i, t in enumerate(tokens)
    )


def _output_tokens(win, slot, network):
    """Output tokens, time flag and time source of one slot (contract 6, rules 1, 2 and 5)."""
    if win.key is None:
        return (), None, None
    cells = {s: tuple(network.sources[s].tokens[i] for i in slot.cells[s]) for s in network.order if s in slot.cells}
    if not win.sources:  # a key that no source proposed: one token with the span of the timed cell of the largest weight
        donors = sorted((s for s in cells if cells[s] and _timed(cells[s])), key=lambda s: -network.weight(s))
        if not donors:
            return (Token(win.key),), None, None
        donor = cells[donors[0]]
        return _retime((Token(win.key),), *_span(donor)), "time_borrowed", donors[0]
    by_weight = sorted(win.sources, key=lambda s: -network.weight(s))
    values = {s: tuple(t.value for t in cells[s]) for s in win.sources}
    forms: dict[tuple, list[int]] = {}
    for s in win.sources:
        forms.setdefault(values[s], []).append(s)
    weight = {f: _add(network.weight(s) for s in group) for f, group in forms.items()}
    top = max(weight.values())
    form = next(values[s] for s in by_weight if weight[values[s]] == top)
    supporters = [s for s in by_weight if values[s] == form]
    for s in supporters:
        if _timed(cells[s]):
            return cells[s], None, s
    donors = sorted(
        (s for s in cells if s not in supporters and cells[s] and _timed(cells[s])),
        key=lambda s: -network.weight(s),
    )
    if not donors:
        return cells[supporters[0]], None, None
    donor = cells[donors[0]]
    return _retime(cells[supporters[0]], *_span(donor)), "time_borrowed", donors[0]


@dataclass(slots=True)
class Result:
    decisions: list[Decision]
    network: Network
    detokenizer: Callable[[list[str]], str] = " ".join
    gaps: list[tuple[int, int, int]] = field(default_factory=list)  # (source, first slot, last slot)
    dropped: tuple[Hypothesis, ...] = ()  # prepared sources that the engine left out of the network
    span: tuple[int, int, float | None, float | None] | None = None  # (first slot, end slot, t0, t1) of a chunk
    lost_words: tuple[tuple[str | int, Any], ...] = ()  # (source, protected word), filled by `Protect`

    @property
    def tokens(self) -> list[Token]:
        return [t for d in self.decisions for t in d.tokens]

    @property
    def values(self) -> list[Any]:
        return [t.value for t in self.tokens]

    @property
    def text(self) -> str:
        return self.detokenizer([str(v) for v in self.values])

    # A policy reads the words of cells and candidates through these three methods.
    # The defaults are for tokens whose value is a word.

    def _words(self, tokens: tuple[Token, ...]) -> tuple[Token, ...]:
        """The tokens of a source as words."""
        return tokens

    def _form_sources(self, candidate: Candidate) -> tuple[int, ...]:
        """The supporters whose cell can hold another form of the candidate than its key."""
        return candidate.sources

    def _switch_tokens(self, candidate: Candidate, slot: int):
        """Output tokens, time flag and time source of the slot when `candidate` wins it."""
        return _output_tokens(candidate, self.network.slots[slot], self.network)

    def to_dict(self) -> dict:
        """A record of the result for `json.dumps`, when the token values are str, int or float."""
        total = total_weight(self.network)
        return {
            "text": self.text,
            "sources": [
                {"index": i, "name": h.source, "weight": _record_number(h.weight)} for i, h in enumerate(self.network.sources)
            ],
            "decisions": [_decision_record(d, self.network, total) for d in self.decisions],
            "gaps": [list(g) for g in self.gaps],
            "span": None if self.span is None else [_record_number(x) for x in self.span],
            "dropped": [h.source for h in self.dropped],
            "lost_words": [list(pair) for pair in self.lost_words],
        }

    def chunks(self, max_len: float, *, min_gap: float = 0.0, measure: str = "tokens") -> list[Result]:
        """Cut the result into independent results at slots where every source agrees or is silent."""
        _check_number("max_len", max_len, 0, strict=True)
        _check_number("min_gap", min_gap, 0, strict=False)
        if measure not in ("tokens", "seconds"):
            raise ValueError(f"measure must be 'tokens' or 'seconds', got {measure!r}")
        n = len(self.decisions)
        if n == 0:
            return []
        low, high = [], []  # per decision: smallest start and largest end of its timed output tokens
        for d in self.decisions:
            timed = [t for t in d.tokens if t.start is not None and t.end is not None]
            low.append(min(t.start for t in timed) if timed else None)
            high.append(max(t.end for t in timed) if timed else None)
        if measure == "seconds" and all(t is None for t in low):
            raise ValueError("measure='seconds' needs at least one output token with times")
        allowed = self._allowed_cuts(min_gap)
        count = [0]  # count[b]: output tokens of decisions < b
        for d in self.decisions:
            count.append(count[-1] + len(d.tokens))
        grown = [-1, 0, math.inf, -math.inf]  # start, end, smallest start, largest end of the chunk so far

        def length(s: int, b: int) -> float:
            if measure == "tokens":
                return count[b] - count[s]
            if grown[0] != s:  # the ends of one chunk only grow, so the bounds grow with them
                grown[:] = [s, s, math.inf, -math.inf]
            for d in range(grown[1], b):
                if low[d] is not None:
                    grown[2], grown[3] = min(grown[2], low[d]), max(grown[3], high[d])
            grown[1] = b
            return grown[3] - grown[2] if grown[2] < math.inf else 0.0

        options = allowed + [n]  # ascending; the end of the result is always an allowed end
        chunks = []
        s, k = 0, 0  # options[k] is the smallest allowed end after s
        while s < n:
            if length(s, options[k]) <= max_len:
                while k + 1 < len(options) and length(s, options[k + 1]) <= max_len:
                    k += 1
            chunks.append(self._chunk(s, options[k], low, high))
            s = options[k]
            k += 1
        return chunks

    def _allowed_cuts(self, min_gap: float) -> list[int]:
        n = len(self.decisions)
        silent = _silent_sources(self)
        agreed = [self._agreed(j, silent.get(j, ())) for j in range(n)]
        cuts = [b for b in range(1, n) if agreed[b - 1] and agreed[b]]
        if min_gap <= 0:
            return cuts
        inf = math.inf
        end_before = [-inf] * (n + 1)  # largest source end in slots < b
        start_from = [inf] * (n + 1)  # smallest source start in slots >= b
        sources = self.network.sources
        for j, slot in enumerate(self.network.slots):
            end_before[j + 1] = end_before[j]
            for s, indexes in slot.cells.items():
                for i in indexes:
                    t = sources[s].tokens[i]
                    if t.start is not None and t.end is not None:
                        end_before[j + 1] = max(end_before[j + 1], t.end)
        for j in range(n - 1, -1, -1):
            start_from[j] = start_from[j + 1]
            for s, indexes in self.network.slots[j].cells.items():
                for i in indexes:
                    t = sources[s].tokens[i]
                    if t.start is not None and t.end is not None:
                        start_from[j] = min(start_from[j], t.start)
        return [b for b in cuts if end_before[b] > -inf and start_from[b] < inf and _is_pause(end_before[b], start_from[b], min_gap)]

    def _agreed(self, j: int, silent) -> bool:
        """The slot has one candidate, and no source that is not silent wrote anything else."""
        d = self.decisions[j]
        if len(d.candidates) != 1:
            return False
        heard = [s for s in d.cells if s not in silent]
        if len(d.candidates[0].sources) == len(heard):
            return True
        net = self.network
        return len({net.key(net.values_of(s, d.cells[s])) for s in heard}) == 1

    def _chunk(self, s: int, b: int, low: list, high: list) -> Result:
        parent = self.network
        network = Network(parent.sources, parent.key)
        network.order = parent.order
        network.approximate = parent.approximate
        network.dropped = parent.dropped
        network.reordered = parent.reordered
        network.slots = parent.slots[s:b]
        decisions = [
            replace(
                d,
                index=d.index - s,
                candidates=list(d.candidates),
                cells=dict(d.cells),
                flags=set(d.flags),
            )
            for d in self.decisions[s:b]
        ]
        gaps = [
            (src, max(first, s) - s, min(last, b - 1) - s)
            for src, first, last in self.gaps
            if first < b and last >= s
        ]
        starts = [t for t in low[s:b] if t is not None]
        ends = [t for t in high[s:b] if t is not None]
        span = (s, b, min(starts), max(ends)) if starts else (s, b, None, None)
        return type(self)(decisions, network, self.detokenizer, gaps, self.dropped, span)


def _silent_sources(result: Result) -> dict[int, set[int]]:
    """Slot index -> the sources that are silent in it (the member gaps of the result)."""
    silent: dict[int, set[int]] = {}
    for source, first, last in result.gaps:
        for j in range(first, last + 1):
            silent.setdefault(j, set()).add(source)
    return silent


def _check_number(name: str, value: Any, low: float, *, strict: bool) -> None:
    if not _is_number(value) or (value <= low if strict else value < low):
        bound = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be a finite number {bound} {low}, got {value!r}")


def _refuse_result(seq) -> None:
    """A `Result` is no sequence of words: after a vote on characters its tokens are not its words, so the caller chooses."""
    if isinstance(seq, Result):
        raise TypeError("expected a text or a sequence of tokens, got a Result: pass result.text for its words, or result.tokens for its tokens")


def _form(key: Hashable) -> str | None:
    return None if key is None else form(key)


def _time_kind(d: Decision) -> str | None:
    if not d.tokens or any(t.start is None or t.end is None for t in d.tokens):
        return None
    if "time_borrowed" in d.flags:
        return "borrowed"
    if "time_interpolated" in d.flags:
        return "interpolated"
    return "own" if d.time_source is not None else "span"


def _record_number(x):
    """`json.dumps` takes no Fraction."""
    return float(x) if isinstance(x, Fraction) else x


def _decision_record(d: Decision, network: Network, total: float) -> dict:
    winner = {c.key: c for c in d.candidates}.get(d.key)  # by hash: NaN is not equal to itself
    return {
        "index": d.index,
        "form": _form(d.key),
        "tokens": [
            {"value": t.value, "start": _record_number(t.start), "end": _record_number(t.end), "conf": _record_number(t.conf)}
            for t in d.tokens
        ],
        "time_source": d.time_source,
        "time_kind": _time_kind(d),
        "score": _record_number(d.score),
        "margin": _record_number(d.margin),
        "agreement": _record_number(d.agreement),
        "weight": _record_number(d.weight),
        "flags": sorted(d.flags),
        "supporters": [] if winner is None else [{"source": s, "share": _record_number(network.weight(s) / total)} for s in winner.sources],
        "candidates": [
            {
                "form": _form(c.key),
                "weight": _record_number(c.weight),
                "vote_weight": _record_number(c.vote_weight),
                "score": _record_number(c.score),
                "sources": list(c.sources),
            }
            for c in d.candidates
        ],
    }
