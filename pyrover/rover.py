from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Sequence

from pyrover.align import IterativeAligner, PositionalAligner, ProgressiveAligner, StarAligner, TreeAligner
from pyrover.costs import Cost, TimeCost, UntimedSource
from pyrover.gaps import MemberGaps, without
from pyrover.network import Network
from pyrover.result import Decision, Result, _refuse_result
from pyrover.tokens import Hypothesis, Token, _check_total, _check_weight_list, _is_number, _source_list, _timed
from pyrover.voting import (
    AcousticVoter,
    Candidate,
    ConfidenceVoter,
    FrequencyVoter,
    MinRiskVoter,
    SystemWeightedConfidenceVoter,
    Voter,
    build_candidates,
    _add,
    rank,
    total_weight,
)

__all__ = [
    "AcousticROVER",
    "AvgConfidenceROVER",
    "IterativeROVER",
    "MaxConfidenceROVER",
    "MinRiskROVER",
    "ROVER",
    "SCTKROVER",
    "StarROVER",
    "SystemWeightedConfidenceROVER",
    "TimeROVER",
    "WeightedROVER",
]


class _NotThatObject(TypeError):
    """An argument that takes an object got another thing. The command line tells it from a refusal of the class."""


def _shallow_copy(obj):
    """What `copy.copy` gives without the `__copy__` of the class: `__copy__` calls it."""
    state = object.__getstate__(obj)
    fields, slots = state if isinstance(state, tuple) else (state, {})
    other = object.__new__(type(obj))
    other.__dict__.update(fields)
    for name, value in slots.items():
        setattr(other, name, value)
    return other


class ROVER:
    """Align the sources into a network, vote slot by slot, then run the policies."""

    choice_flag = "class_choice"  # the flag of a decision whose winner `_choose` took from another place than the first

    def __init__(
        self,
        *,
        voter: Voter | None = None,
        aligner: ProgressiveAligner | PositionalAligner | StarAligner | IterativeAligner | TreeAligner | None = None,
        order="given",
        cost: Cost | None = None,
        policies: Sequence[Callable[[Result], None]] = (),
        weights: Sequence[float] | None = None,
        tokenizer: Callable[[str], Sequence] = str.split,
        detokenizer: Callable[[list[str]], str] = " ".join,
        normalizer: Callable | None = None,
        gaps: MemberGaps | None = None,
        segment_bounds: bool = False,
    ):
        if voter is not None and not isinstance(voter, Voter):
            raise _NotThatObject(f"voter takes a Voter object, for example FrequencyVoter(), not {voter!r}")
        self.voter = FrequencyVoter() if voter is None else voter
        if aligner is not None and (order != "given" or cost is not None):
            raise ValueError("give order and cost to the aligner, or give no aligner")
        if aligner is not None and (isinstance(aligner, type) or not hasattr(aligner, "build")):
            raise _NotThatObject(f"aligner takes an object with a build method, for example ProgressiveAligner(), not {aligner!r}")
        self.aligner = ProgressiveAligner(cost=cost, order=order) if aligner is None else aligner
        if not isinstance(policies, Iterable):
            raise TypeError(f"policies takes a list of objects, for example [Abstain()], not {policies!r}")
        self.policies = tuple(policies)
        for policy in self.policies:
            if isinstance(policy, type):  # a call of the class would build an object and change no result
                raise TypeError(f"policies takes objects, not classes: write {policy.__name__}(), with its arguments")
        self.weights = weights
        self.tokenizer = tokenizer
        self.detokenizer = detokenizer
        self.normalizer = normalizer
        if gaps is not None and not isinstance(gaps, MemberGaps):
            raise _NotThatObject(f"gaps takes a MemberGaps object, for example MemberGaps(), not {gaps!r}")
        self.gaps = gaps
        self.segment_bounds = segment_bounds

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        return self.aligner.build(self.prepare(self._sources(hyps, weights)))

    def _sources(self, hyps, weights: Sequence[float] | None) -> list[Hypothesis]:
        weights = weights if weights is not None else self.weights
        hyps = _source_list(hyps)
        for h in hyps:
            _refuse_result(h)
        if weights is not None:
            _check_weight_list(weights, len(hyps))
        sources = [
            Hypothesis.of(h, weight=None if weights is None else weights[i], tokenizer=self.tokenizer)
            for i, h in enumerate(hyps)
        ]
        _check_total(h.weight for h in sources)
        if self.normalizer is not None:
            sources = [
                dataclasses.replace(h, tokens=tuple(_with_mark(t, self.normalizer(t)) for t in h.tokens))
                for h in sources
            ]
        return sources

    def prepare(self, sources: list[Hypothesis]) -> list[Hypothesis]:
        """Hook: sees all sources after normalisation, before alignment. The default changes nothing."""
        return sources

    def vote(self, network: Network) -> Result:
        result = self._decide(network)
        self._interpolate(result.decisions, _segment_span(network) if self.segment_bounds else None)
        for policy in self.policies:
            policy(result)
        return result

    def _decide(self, network: Network) -> Result:
        """The decisions of the vote, before the policies."""
        total = total_weight(network)
        runs = self.gaps.find(network) if self.gaps else []
        silent: dict[int, set[int]] = {}
        for s, first, last in runs:
            for j in range(first, last + 1):
                silent.setdefault(j, set()).add(s)
        slots, ranked_by_slot = [], []
        for j, full in enumerate(network.slots):
            slot = without(full, network, silent[j]) if j in silent else full
            candidates = self._candidates(slot, network)
            self.voter.score(candidates, slot, network)
            slots.append(slot)
            ranked_by_slot.append(rank(candidates, self.voter.tie_break, network))
        wins = self._choose(ranked_by_slot, network)
        decisions = []
        for j, full in enumerate(network.slots):
            slot, ranked, win = slots[j], ranked_by_slot[j], wins[j]
            flags = set()
            margin = None
            if len(ranked) > 1:
                if ranked[0].score == ranked[1].score:
                    flags.add("tie")
                rival = ranked[1] if win is ranked[0] else ranked[0]
                margin = 0.0 if win.score == rival.score else win.score - rival.score  # both can be -inf
            if win is not ranked[0]:
                flags.add(self.choice_flag)
            if not win.sources and any(win is c for c in ranked):  # the voter added it, not `_choose`
                flags.add("unproposed")
            if network.approximate:
                flags.add("approximate")
            if j in silent:
                flags.add("member_gap")
                if len(win.sources) == 1:
                    flags.add("single_support")
            tokens, time_flag, time_source = self._output_tokens(win, slot, network)
            if time_flag:
                flags.add(time_flag)
            decisions.append(
                Decision(
                    index=j,
                    key=win.key,
                    tokens=tokens,
                    score=win.score,
                    margin=margin,
                    agreement=win.weight / total,
                    candidates=ranked,
                    cells=dict(full.cells),
                    flags=flags,
                    time_source=time_source,
                )
            )
        return Result(decisions, network, self.detokenizer, runs, network.dropped)

    def _candidates(self, slot, network) -> list[Candidate]:
        return build_candidates(slot, network)

    def _choose(self, ranked_by_slot: list[list[Candidate]], network: Network) -> list[Candidate]:
        """Hook: the winner of each slot, from the ranked candidates of every slot. The default is the vote winner."""
        return [ranked[0] for ranked in ranked_by_slot]

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Result:
        return self.vote(self.align(hyps, weights))

    def __call__(self, hyps, weights: Sequence[float] | None = None) -> str:
        return self.combine(hyps, weights).text

    @staticmethod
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

    @staticmethod
    def _interpolate(decisions, span):
        """Rule 3: a run of untimed decisions shares the gap between its timed neighbours.

        With a segment `span`, one missing neighbour is replaced by the span edge. A run with no
        timed neighbour keeps no times."""
        with_tokens = [d for d in decisions if d.tokens]
        i = 0
        while i < len(with_tokens):
            if _timed(with_tokens[i].tokens):
                i += 1
                continue
            j = i
            while j < len(with_tokens) and not _timed(with_tokens[j].tokens):
                j += 1
            has_before, has_after = 0 < i, j < len(with_tokens)
            if (has_before and has_after) or (span is not None and (has_before or has_after)):
                gap_start = with_tokens[i - 1].tokens[-1].end if has_before else span[0]
                gap_end = with_tokens[j].tokens[0].start if has_after else span[1]
                own = (not has_before or with_tokens[i - 1].tokens[-1].own_times) and (not has_after or with_tokens[j].tokens[0].own_times)
                if gap_start <= gap_end:
                    bounds = _bounds(gap_start, gap_end, j - i)
                    for d, (start, end) in zip(with_tokens[i:j], zip(bounds, bounds[1:])):
                        d.tokens = _retime(d.tokens, start, end, own)
                        d.flags.add("time_interpolated")
            i = j


def _segment_span(network):
    """(min start, max end) of the sources whose `meta` has numeric `start` and `end`; None when no source has them."""
    spans = []
    for h in network.sources:
        meta = h.meta
        if meta is not None and _is_number(meta.get("start")) and _is_number(meta.get("end")):
            spans.append((meta["start"], meta["end"]))
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def _bounds(start, end, k):
    """k + 1 boundaries of k equal parts; the last one is exactly `end`."""
    return [start + (end - start) * i / k for i in range(k)] + [end]


def _span(tokens):
    """(start, end, own_times) of timed tokens."""
    return tokens[0].start, tokens[-1].end, all(t.own_times for t in tokens)


def _with_mark(token, normalized):
    """The normalized token. It keeps `own_times=False` of `token`, also with other times."""
    if not isinstance(normalized, Token):
        raise TypeError(f"normalizer takes a Token and returns a Token, not {normalized!r}")
    if token.own_times:
        return normalized
    return dataclasses.replace(normalized, own_times=False)


def _retime(tokens, start, end, own_times):
    """The tokens with their times replaced by equal parts of [start, end]."""
    bounds = _bounds(start, end, len(tokens))
    return tuple(
        dataclasses.replace(t, start=bounds[i], end=bounds[i + 1], own_times=own_times) for i, t in enumerate(tokens)
    )


def _refuse(engine, kwargs, *names, why="sets its own {0}; use ROVER({0}=...) for another {0}"):
    """An argument that the class does not take is a `TypeError`, as an unexpected keyword is in Python."""
    for name in names:
        if name in kwargs:
            raise TypeError(f"{type(engine).__name__} {why.format(name)}")


class AvgConfidenceROVER(ROVER):
    def __init__(self, alpha: float = 0.2, null_conf: float = 0.8, default_conf=None, **kwargs):
        _refuse(self, kwargs, "voter")
        voter = ConfidenceVoter("avg", alpha, null_conf, default_conf=default_conf)
        super().__init__(voter=voter, **kwargs)


class AcousticROVER(ROVER):
    """The vote share mixed with an outside score of each candidate (`AcousticVoter`)."""

    def __init__(self, scorer, alpha: float = 0.5, temperature: float = 1.0, margin: float = 0.0,
                 null_first: bool = False, **kwargs):
        _refuse(self, kwargs, "voter")
        voter = AcousticVoter(scorer, alpha, temperature, margin, null_first)
        super().__init__(voter=voter, **kwargs)


class MaxConfidenceROVER(ROVER):
    def __init__(self, alpha: float = 0.7, null_conf: float = 0.6, default_conf=None, **kwargs):
        _refuse(self, kwargs, "voter")
        voter = ConfidenceVoter("max", alpha, null_conf, default_conf=default_conf)
        super().__init__(voter=voter, **kwargs)


class SystemWeightedConfidenceROVER(ROVER):
    """The weighted ROVER of Hoffmeister et al. 2006 (`SystemWeightedConfidenceVoter`)."""

    def __init__(
        self, system_weights: Sequence[float], alpha: float, null_conf: float, default_conf=None, **kwargs,
    ):
        _refuse(self, kwargs, "voter")
        voter = SystemWeightedConfidenceVoter(system_weights, alpha, null_conf, default_conf)
        super().__init__(voter=voter, **kwargs)


class SCTKROVER(ROVER):
    METHODS = {
        "meth1": ("avg", "fixed"),
        "avgconf": ("share", "fixed"),
        "maxconf": ("max", "fixed"),
        "maxconfa": ("max", "fraction"),
    }

    def __init__(
        self, method: str = "avgconf", alpha: float = 1.0, null_conf: float = 0.0,
        default_conf=None, time_align: bool = False, **kwargs,
    ):
        _refuse(self, kwargs, "voter")
        if time_align:
            if kwargs.get("cost") is not None:
                raise ValueError("give time_align or cost, not both")
            kwargs["cost"] = TimeCost()
        if method not in self.METHODS:
            raise ValueError(f"unknown method {method!r}; allowed: {', '.join(self.METHODS)}")
        mode, null_mode = self.METHODS[method]
        voter = ConfidenceVoter(mode, alpha, null_conf, null_mode, default_conf)
        super().__init__(voter=voter, **kwargs)


class TimeROVER(ROVER):
    """`ROVER` with the time distance of SCTK `rover -T`: words that start and end together share a slot."""

    def __init__(self, mismatch: float = 0.001, untimed: float | None = None, **kwargs):
        super().__init__(cost=TimeCost(mismatch, untimed), **kwargs)

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        try:
            return super().align(hyps, weights)
        except UntimedSource as e:
            if e.detail.endswith("has no times"):  # a character with the times of its word needs another choice
                e.args = (f"{e}: give each token as Token(word, start, end), or use TimeROVER(untimed=COST)",)
            raise


class WeightedROVER(ROVER):
    def __init__(self, weights: Sequence[float], null_penalty: float = 1.0, **kwargs):
        _refuse(self, kwargs, "voter")
        super().__init__(voter=FrequencyVoter(null_penalty), weights=weights, **kwargs)


class MinRiskROVER(ROVER):
    def __init__(self, mbr: float = 0.5, null_penalty: float = 0.8, **kwargs):
        _refuse(self, kwargs, "voter")
        super().__init__(voter=MinRiskVoter(mbr, null_penalty), **kwargs)


class StarROVER(ROVER):
    """`ROVER` on a centre-star alignment: every source is aligned to the central source (`StarAligner`)."""

    def __init__(self, *, cost: Cost | None = None, anchor: int | str = 0, exact_cells: int = 4_000_000, **kwargs):
        _refuse(self, kwargs, "order", "aligner", why="chooses the merge order itself and takes no {}")
        super().__init__(aligner=StarAligner(cost, anchor=anchor, exact_cells=exact_cells), **kwargs)


class IterativeROVER(ROVER):
    """`ROVER` on a refined network: each source is realigned with the others (`IterativeAligner`)."""

    def __init__(self, *, base=None, rounds: int = 2, until: str = "rounds", keep: str = "always",
                 order="given", cost: Cost | None = None, **kwargs):
        _refuse(self, kwargs, "aligner", why="builds its {0}: give base, or ROVER({0}=IterativeAligner(...))")
        if base is not None and (order != "given" or cost is not None):
            raise ValueError("give order and cost to the base aligner, or give no base")
        base = base or ProgressiveAligner(cost=cost, order=order)
        super().__init__(aligner=IterativeAligner(base, rounds, until, keep), **kwargs)
