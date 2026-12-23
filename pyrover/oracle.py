from __future__ import annotations

from collections.abc import Sequence

from pyrover.metrics import _oracle_forms
from pyrover.policies import REPLACED_FLAGS, _own_words, take_cell
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse_voter, _segment_span

__all__ = ["OracleROVER"]


class OracleROVER(ROVER):
    """The path through the network with the fewest errors against a reference: a bound for evaluation."""

    def __init__(self, **kwargs):
        _refuse_voter(self, kwargs)
        if "policies" in kwargs:
            raise ValueError("OracleROVER does not vote: it takes no policies")
        super().__init__(**kwargs)

    def combine(self, hyps, reference, weights: Sequence[float] | None = None) -> Result:
        network = self.align(hyps, weights)
        ref = [t.value for t in self._sources([reference], [1.0])[0].tokens]
        _, forms = _oracle_forms(network, ref)
        result = self._decide(network)
        for decision, chosen in zip(result.decisions, forms):
            cells = {s: network.tokens(decision.index, s) for s in network.order}
            source = next(s for s in network.order if tuple(t.value for t in _own_words(cells[s])) == chosen)
            decision.flags -= REPLACED_FLAGS
            decision.flags.add("oracle")
            take_cell(decision, source, cells, network)
        self._interpolate(result.decisions, _segment_span(network) if self.segment_bounds else None)
        return result

    def __call__(self, hyps, reference, weights: Sequence[float] | None = None) -> str:
        return self.combine(hyps, reference, weights).text

