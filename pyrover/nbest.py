from __future__ import annotations

import math
from collections.abc import Sequence

from pyrover.network import Network
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import Hypothesis, _is_number, _source_list
from pyrover.voting import FrequencyVoter

__all__ = ["NBestList", "NBestROVER"]


class NBestList:
    """The N-best hypotheses of one system with their log scores s_j(h|X)."""

    def __init__(self, hypotheses, scores: Sequence[Sequence[float]], lambdas: Sequence[float] | None = None, source: str = ""):
        hypotheses = _source_list(hypotheses)
        scores = [list(row) for row in scores]
        if not hypotheses:
            raise ValueError("an N-best list needs at least one hypothesis")
        if len(scores) != len(hypotheses):
            raise ValueError(f"{len(scores)} score rows for {len(hypotheses)} hypotheses")
        width = len(scores[0])
        if width < 1 or any(len(row) != width for row in scores):
            raise ValueError("every hypothesis needs the same number of scores, at least 1")
        lambdas = [1.0] * width if lambdas is None else list(lambdas)
        if len(lambdas) != width:
            raise ValueError(f"{len(lambdas)} lambdas for {width} scores")
        if not all(_is_number(x) for row in scores for x in row):
            raise ValueError("every score must be a finite real number")
        if not all(_is_number(x) for x in lambdas):
            raise ValueError("every lambda must be a finite real number")
        self.hypotheses = hypotheses
        self.scores = scores
        self.lambdas = lambdas
        self.source = source

    def posteriors(self) -> list[float]:
        """P(h) = exp(a_h) / sum of exp(a_h') with a_h = sum_j lambda_j s_j(h): eq. (1) of Stolcke et al. 2000."""
        try:
            a = [math.fsum(l * s for l, s in zip(self.lambdas, row)) for row in self.scores]
        except OverflowError:
            a = [math.inf]
        if not all(math.isfinite(x) for x in a):
            raise ValueError("a weighted score sum_j lambda_j * s_j(h) is not finite")
        top = max(a)
        e = [math.exp(x - top) for x in a]
        total = math.fsum(e)
        return [x / total for x in e]


class NBestROVER(ROVER):
    """N-best ROVER (Stolcke et al. 2000, section 5.2): all hypotheses of all systems vote, each with weight mu_i * P_i(h)."""

    def __init__(self, weights: Sequence[float] | None = None, *, order=None, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if order is None:
            order = "given" if "aligner" in rover_kwargs else "weight"
        super().__init__(voter=FrequencyVoter(), order=order, weights=weights, **rover_kwargs)

    def align(self, nbest_lists, weights: Sequence[float] | None = None) -> Network:
        kept, dropped = self._split(_source_list(nbest_lists), weights)
        network = self.aligner.build(self.prepare(kept))
        network.dropped = dropped
        return network

    def _decide(self, network: Network) -> Result:
        result = super()._decide(network)
        result.dropped = network.dropped
        return result

    def _split(self, nbest_lists, weights) -> tuple[list[Hypothesis], tuple[Hypothesis, ...]]:
        """The sources with weight mu_i * P_i(h) > 0, and the hypotheses with weight 0.0 (they keep mu_i)."""
        mu = weights if weights is not None else self.weights
        if mu is not None and len(mu) != len(nbest_lists):
            raise ValueError(f"{len(mu)} weights for {len(nbest_lists)} systems")
        if mu is not None and not all(_is_number(m) and m > 0 for m in mu):
            raise ValueError(f"every system weight must be a finite number greater than 0, got {list(mu)!r}")
        kept, kept_weights, dropped, dropped_weights = [], [], [], []
        for i, nbest in enumerate(nbest_lists):
            factor = 1.0 if mu is None else mu[i]
            for rank, (h, p) in enumerate(zip(nbest.hypotheses, nbest.posteriors()), 1):
                hyp = Hypothesis.of(h, source=f"{nbest.source}#{rank}", tokenizer=self.tokenizer)
                weight = factor * p
                if weight == 0.0:
                    dropped.append(hyp)
                    dropped_weights.append(factor)
                else:
                    kept.append(hyp)
                    kept_weights.append(weight)
        sources = self._sources(kept, kept_weights)
        return sources, tuple(self._sources(dropped, dropped_weights))
