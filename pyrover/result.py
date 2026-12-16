from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any

from pyrover.network import Network
from pyrover.tokens import Hypothesis, Token
from pyrover.voting import Candidate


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


@dataclass(slots=True)
class Result:
    decisions: list[Decision]
    network: Network
    detokenizer: Callable[[list[str]], str] = " ".join
    gaps: list[tuple[int, int, int]] = field(default_factory=list)  # (source, first slot, last slot)
    dropped: tuple[Hypothesis, ...] = ()  # prepared sources that the engine left out of the network

    @property
    def tokens(self) -> list[Token]:
        return [t for d in self.decisions for t in d.tokens]

    @property
    def values(self) -> list[Any]:
        return [t.value for t in self.tokens]

    @property
    def text(self) -> str:
        return self.detokenizer([str(v) for v in self.values])
