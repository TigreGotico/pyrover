from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Container

from pyrover.align import PositionalAligner
from pyrover.network import Network
from pyrover.result import Decision, Result
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import Hypothesis
from pyrover.voting import Candidate, total_weight

__all__ = ["LVROVER"]


class LVROVER(ROVER):
    """LV-ROVER (Stuner et al. 2017): count vote, positional alignment, lexicon-verified path vote."""

    def __init__(self, lexicon: Container | Callable | None = None, *, weights=None, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        if "aligner" in rover_kwargs:
            raise TypeError(f"{type(self).__name__} takes no aligner: its aligner is part of the cited method")
        for name in ("order", "cost", "gaps"):
            if name in rover_kwargs:
                raise ValueError(f"LVROVER sets its own {name}")
        super().__init__(aligner=PositionalAligner(), weights=weights, **rover_kwargs)
        self.lexicon = lexicon

    def align(self, hyps, weights=None) -> Network:
        sources = self._sources(hyps, weights)
        kept = self.prepare(sources)
        network = self.aligner.build(kept)
        network.dropped = tuple(h for h in sources if not any(h is k for k in kept))
        return network

    def prepare(self, sources: list[Hypothesis]) -> list[Hypothesis]:
        """Keep the sources whose token count has the largest summed weight; a tie goes to the smaller count."""
        votes: dict[int, float] = defaultdict(float)
        for h in sources:
            votes[len(h.tokens)] += h.weight
        if not votes:
            return []
        count = max(votes, key=lambda n: (votes[n], -n))
        return [h for h in sources if len(h.tokens) == count]

    def _decide(self, network: Network) -> Result:
        total = total_weight(network)
        width = len(network.slots)
        verified: dict = {}
        forward = self._pass(network, range(width), 1, verified)
        backward = self._pass(network, reversed(range(width)), -1, verified)
        ranked = backward if _in_lexicon(backward) > _in_lexicon(forward) else forward
        decisions = []
        for j, (candidates, _) in enumerate(ranked):
            win = candidates[0]
            margin = win.score - candidates[1].score if len(candidates) > 1 else None
            flags = set()
            if margin == 0 and verified[win.key] == verified[candidates[1].key]:
                flags.add("tie")
            tokens, time_flag, time_source = self._output_tokens(win, network.slots[j], network)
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
                    candidates=candidates,
                    cells=dict(network.slots[j].cells),
                    flags=flags,
                    time_source=time_source,
                )
            )
        return Result(decisions, network, self.detokenizer, dropped=network.dropped)

    def _pass(self, network, slots, step, verified) -> list[tuple[list[Candidate], bool]]:
        """One walk over the slots; `step` is 1 forward, -1 backward. Returns (ranked candidates, winner in lexicon) by slot."""
        total = total_weight(network)
        width = len(network.slots)
        out: list[tuple[list[Candidate], bool] | None] = [None] * width
        allowed = None  # None: every token counts
        for j in slots:
            groups: dict = {}
            for s in network.order:
                value = network.sources[s].tokens[j].value
                if allowed is not None and value not in allowed:
                    continue
                group = groups.setdefault(value, [0.0, [], set()])
                group[0] += network.weight(s)
                group[1].append(s)
                if 0 <= j + step < width:
                    group[2].add(network.sources[s].tokens[j + step].value)
            for value in groups:
                if value not in verified:
                    verified[value] = self._in_lexicon(value)
            order = sorted(groups, key=lambda v: (not verified[v], -groups[v][0], groups[v][1][0]))
            candidates = [Candidate(v, groups[v][0], tuple(groups[v][1]), groups[v][0] / total) for v in order]
            out[j] = (candidates, verified[order[0]])
            allowed = groups[order[0]][2]
        return out

    def _in_lexicon(self, value) -> bool:
        if self.lexicon is None:
            return False
        if callable(self.lexicon):
            return bool(self.lexicon(value))
        return value in self.lexicon


def _in_lexicon(ranked) -> int:
    return sum(1 for _, verified in ranked if verified)
