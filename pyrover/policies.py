from __future__ import annotations

from pyrover.result import Result
from pyrover.rover import _retime, _timed
from pyrover.splitmerge import _Joined
from pyrover.tokens import Token
from pyrover.voting import total_weight

OUTCOMES = ("mask", "null", "keep_anchor")
# flags that describe the tokens of the vote, which a policy replaces
REPLACED_FLAGS = {"time_borrowed", "time_interpolated", "split_merge"}


class Abstain:
    """Replace the vote of a contested slot by a mask, by nothing, or by the anchor's word."""

    def __init__(
        self,
        min_margin: float = 0.0,
        min_agreement: float | None = None,
        outcome: str = "mask",
        mask: str = "<?>",
        anchor: int | str = 0,
    ):
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}; allowed: {', '.join(OUTCOMES)}")
        self.min_margin = min_margin
        self.min_agreement = min_agreement
        self.outcome = outcome
        self.mask = mask
        self.anchor = anchor

    def __call__(self, result: Result) -> None:
        network = result.network
        total = total_weight(network)
        anchor = self._anchor_index(network) if self.outcome == "keep_anchor" else None
        for decision in result.decisions:
            if len(decision.candidates) < 2:
                continue
            w1, w2 = sorted((c.vote_weight for c in decision.candidates), reverse=True)[:2]
            contested = (w1 - w2) / total <= self.min_margin or (
                self.min_agreement is not None and w1 / total < self.min_agreement
            )
            if not contested:
                continue
            cells = {s: network.tokens(decision.index, s) for s in network.order}
            decision.flags -= REPLACED_FLAGS
            if self.outcome == "mask":
                decision.key = self.mask
                decision.tokens = (self._mask_token(cells),)
                decision.flags.add("abstained")
            elif self.outcome == "null":
                decision.key = None
                decision.tokens = ()
                decision.flags.add("abstained")
            else:
                self._keep_anchor(decision, anchor, cells, network)

    def _anchor_index(self, network) -> int:
        if isinstance(self.anchor, int):
            if not 0 <= self.anchor < len(network.sources):
                raise ValueError(f"anchor {self.anchor} is not a source index")
            return self.anchor
        found = [i for i, h in enumerate(network.sources) if h.source == self.anchor]
        if len(found) != 1:
            raise ValueError(f"anchor {self.anchor!r} names {len(found)} sources, need exactly 1")
        return found[0]

    def _mask_token(self, cells) -> Token:
        timed = [c for c in cells.values() if c and _timed(c)]
        if not timed:
            return Token(self.mask)
        return Token(self.mask, min(c[0].start for c in timed), max(c[-1].end for c in timed))

    @staticmethod
    def _keep_anchor(decision, anchor, cells, network) -> None:
        cell = cells[anchor]
        decision.weight = 0.0
        decision.flags.add("kept_anchor")
        decision.key = network.key(tuple(t.value for t in cell))
        own = tuple(p for t in cell for p in (t.parts if isinstance(t, _Joined) else (t,)))
        decision.tokens = own
        if not own or _timed(own):
            return
        donors = sorted(
            (s for s in network.order if cells[s] and _timed(cells[s])),
            key=lambda s: -network.weight(s),
        )
        if donors:
            donor = cells[donors[0]]
            decision.tokens = _retime(own, donor[0].start, donor[-1].end)
            decision.flags.add("time_borrowed")
