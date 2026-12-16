from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

from pyrover.align import ProgressiveAligner
from pyrover.network import Network
from pyrover.result import Decision, Result
from pyrover.tokens import Hypothesis
from pyrover.voting import (
    ConfidenceVoter,
    FrequencyVoter,
    MinRiskVoter,
    Voter,
    build_candidates,
    rank,
    total_weight,
)


class ROVER:
    """Align the sources into a network, vote slot by slot, then run the policies."""

    def __init__(
        self,
        *,
        voter: Voter | None = None,
        aligner: ProgressiveAligner | None = None,
        policies: Sequence[Callable[[Result], None]] = (),
        weights: Sequence[float] | None = None,
        tokenizer: Callable[[str], Sequence] = str.split,
        detokenizer: Callable[[list[str]], str] = " ".join,
        normalizer: Callable | None = None,
    ):
        self.voter = voter or FrequencyVoter()
        self.aligner = aligner or ProgressiveAligner()
        self.policies = tuple(policies)
        self.weights = weights
        self.tokenizer = tokenizer
        self.detokenizer = detokenizer
        self.normalizer = normalizer

    def align(self, hyps, weights: Sequence[float] | None = None) -> Network:
        weights = weights if weights is not None else self.weights
        hyps = list(hyps)
        if weights is not None and len(weights) != len(hyps):
            raise ValueError(f"{len(weights)} weights for {len(hyps)} sources")
        sources = [
            Hypothesis.of(h, weight=None if weights is None else weights[i], tokenizer=self.tokenizer)
            for i, h in enumerate(hyps)
        ]
        if self.normalizer is not None:
            sources = [
                dataclasses.replace(h, tokens=tuple(self.normalizer(t) for t in h.tokens))
                for h in sources
            ]
        return self.aligner.build(sources)

    def vote(self, network: Network) -> Result:
        total = total_weight(network)
        decisions = []
        for j, slot in enumerate(network.slots):
            candidates = build_candidates(slot, network)
            self.voter.score(candidates, slot, network)
            ranked = rank(candidates, self.voter.tie_break, network)
            win = ranked[0]
            flags = set()
            margin = None
            if len(ranked) > 1:
                margin = win.score - ranked[1].score
                if margin == 0:
                    flags.add("tie")
            if network.approximate:
                flags.add("approximate")
            decisions.append(
                Decision(
                    index=j,
                    key=win.key,
                    tokens=self._output_tokens(win, slot, network),
                    score=win.score,
                    margin=margin,
                    agreement=win.weight / total,
                    candidates=ranked,
                    cells=dict(slot.cells),
                    flags=flags,
                )
            )
        result = Result(decisions, network, self.detokenizer)
        for policy in self.policies:
            policy(result)
        return result

    def combine(self, hyps, weights: Sequence[float] | None = None) -> Result:
        return self.vote(self.align(hyps, weights))

    def __call__(self, hyps, weights: Sequence[float] | None = None) -> str:
        return self.combine(hyps, weights).text

    @staticmethod
    def _output_tokens(win, slot, network):
        """Tokens of the best supporter: one with times first, then weight, then merge order."""
        if win.key is None:
            return ()
        by_weight = sorted(win.sources, key=lambda s: -network.weight(s))
        tokens = {s: tuple(network.sources[s].tokens[i] for i in slot.cells[s]) for s in by_weight}
        timed = [
            s for s in by_weight
            if all(t.start is not None and t.end is not None for t in tokens[s])
        ]
        return tokens[(timed or by_weight)[0]]


class AvgConfidenceROVER(ROVER):
    def __init__(self, alpha: float = 0.2, null_conf: float = 0.8, default_conf=None, **kwargs):
        voter = ConfidenceVoter("avg", alpha, null_conf, default_conf=default_conf)
        super().__init__(voter=voter, **kwargs)


class MaxConfidenceROVER(ROVER):
    def __init__(self, alpha: float = 0.7, null_conf: float = 0.6, default_conf=None, **kwargs):
        voter = ConfidenceVoter("max", alpha, null_conf, default_conf=default_conf)
        super().__init__(voter=voter, **kwargs)


class SCTKROVER(ROVER):
    METHODS = {
        "meth1": ("avg", "fixed"),
        "avgconf": ("avg", "fixed"),
        "maxconf": ("max", "fixed"),
        "maxconfa": ("max", "fraction"),
    }

    def __init__(
        self, method: str = "avgconf", alpha: float = 1.0, null_conf: float = 0.0,
        default_conf=None, **kwargs,
    ):
        if method not in self.METHODS:
            raise ValueError(f"unknown method {method!r}; allowed: {', '.join(self.METHODS)}")
        mode, null_mode = self.METHODS[method]
        voter = ConfidenceVoter(mode, alpha, null_conf, null_mode, default_conf)
        super().__init__(voter=voter, **kwargs)


class WeightedROVER(ROVER):
    def __init__(self, weights: Sequence[float], null_penalty: float = 1.0, **kwargs):
        super().__init__(voter=FrequencyVoter(null_penalty), weights=weights, **kwargs)


class MinRiskROVER(ROVER):
    def __init__(self, mbr: float = 0.5, null_penalty: float = 0.8, **kwargs):
        super().__init__(voter=MinRiskVoter(mbr, null_penalty), **kwargs)
