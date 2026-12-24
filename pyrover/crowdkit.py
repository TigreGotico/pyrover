from __future__ import annotations

from pyrover.align import PREFER, ProgressiveAligner
from pyrover.result import Result
from pyrover.rover import ROVER, _refuse
from pyrover.voting import FrequencyVoter, MinRiskVoter, Voter

__all__ = ["CrowdKitROVER"]


class CrowdKitROVER(ROVER):
    """The ROVER of Crowd-Kit, with optional source weights and a minimum-risk vote."""

    def __init__(
        self,
        weights=None,
        null_penalty: float = 1.0,
        mbr: float = 0.0,
        keep_empty: bool = False,
        order="given",
        cost=None,
        voter: Voter | None = None,
        key=None,
        prefer=PREFER,
        **rover_kwargs,
    ):
        _refuse(self, rover_kwargs, "aligner", why="takes no {}: its aligner is part of the cited method")
        if not 0 <= mbr <= 1:
            raise ValueError(f"mbr must be in [0, 1], got {mbr}")
        if voter is not None:
            if mbr != 0.0 or null_penalty != 1.0:
                raise ValueError("give mbr and null_penalty to the voter, or give no voter")
        elif mbr > 0:
            voter = MinRiskVoter(mbr, null_penalty, tie_break=("score", "vote_weight", "length", "text"))
        else:
            voter = FrequencyVoter(null_penalty, tie_break=("score", "length", "text_desc"))
        super().__init__(
            voter=voter,
            aligner=ProgressiveAligner(cost=cost, order=order, prefer=prefer, key=key, boundary="unit"),
            weights=weights,
            **rover_kwargs,
        )
        self.keep_empty = keep_empty

    def _decide(self, network) -> Result:
        result = super()._decide(network)
        if self.keep_empty:
            return _FullResult(result.decisions, result.network, result.detokenizer, result.gaps)
        return result


class _FullResult(Result):
    """A result whose text holds the tokens of every decision, with "" for an empty one."""

    __slots__ = ()

    @property
    def text(self) -> str:
        return self.detokenizer([" ".join(str(t.value) for t in d.tokens) for d in self.decisions])
