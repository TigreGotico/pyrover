"""Channel simulator: synthetic sources made from a reference."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.tokens import _is_number

__all__ = ["Channel", "corrupt", "simulate"]


@dataclass(frozen=True, slots=True)
class Channel:
    substitution: float = 0.1
    deletion: float = 0.05
    insertion: float = 0.05
    confidence: str = "informative"
    """Confidence of an item:
    "informative": right in 0.6 to 1.0, wrong in 0.0 to 0.6, uniform;
    "overlap": right in 0.3 to 1.0, wrong in 0.0 to 0.7, so the two ranges overlap;
    "noise": 0.0 to 1.0, whatever the item; "none": no confidence."""

    def __post_init__(self):
        if self.confidence not in _RANGES:
            raise ValueError(f"confidence must be one of {sorted(_RANGES)}, got {self.confidence!r}")
        # each rate is the probability of its own draw (see `_position`), so any three rates go together
        for name in ("substitution", "deletion", "insertion"):
            rate = getattr(self, name)
            if not (_is_number(rate) and 0 <= rate <= 1):
                raise ValueError(f"{name} must be a number in 0 to 1, got {rate!r}")


_RANGES = {
    "informative": ((0.6, 1.0), (0.0, 0.6)),  # (right, wrong)
    "overlap": ((0.3, 1.0), (0.0, 0.7)),
    "noise": ((0.0, 1.0), (0.0, 1.0)),
    "none": None,
}


def _confidence(kind: str, good: bool, rng: random.Random) -> float | None:
    ranges = _RANGES[kind]
    return None if ranges is None else rng.uniform(*ranges[0 if good else 1])


def _position(
    item: Any, channel: Channel, vocabulary: Sequence, rng: random.Random
) -> list[tuple[Any, float | None]]:
    """Draw order: deletion, substitution, [substitute item, confidence],
    kept confidence, insertion, [inserted item, confidence]."""
    out: list[tuple[Any, float | None]] = []
    if rng.random() >= channel.deletion:
        if rng.random() < channel.substitution:
            wrong = [v for v in vocabulary if v != item]
            if not wrong:
                raise ValueError(f"a substitution of {item!r} needs a vocabulary with another item")
            value = wrong[rng.randrange(len(wrong))]
            out.append((value, _confidence(channel.confidence, False, rng)))
        else:
            out.append((item, _confidence(channel.confidence, True, rng)))
    if rng.random() < channel.insertion:
        extra = vocabulary[rng.randrange(len(vocabulary))]
        out.append((extra, _confidence(channel.confidence, False, rng)))
    return out


def corrupt(
    reference: Sequence, channel: Channel, vocabulary: Sequence, rng: random.Random
) -> tuple[list, list[float | None]]:
    """Per reference item, in order: drop with `deletion`; else replace by a
    different vocabulary item with `substitution`; else keep. Then insert a
    vocabulary item with `insertion`. See `_position` for the draw order."""
    items: list = []
    confs: list[float | None] = []
    for item in reference:
        for value, conf in _position(item, channel, vocabulary, rng):
            items.append(value)
            confs.append(conf)
    return items, confs


def simulate(
    reference: Sequence,
    channels: Sequence[Channel],
    vocabulary: Sequence,
    *,
    seed: int,
    correlation: float | Sequence[float] = 0.0,
) -> list[tuple[list, list[float | None]]]:
    """One (items, confidences) pair per channel.

    A master stream draws one number u per position. Channel k uses the
    position's shared stream (so equal channels make equal errors) when
    u < correlation[k], else its own persistent stream. `correlation` is one
    number for all channels or one number for each channel, each finite and in
    0 to 1, else ValueError.
    """
    if isinstance(correlation, Sequence):
        shares = list(correlation)
        if len(shares) != len(channels):
            raise ValueError(f"{len(shares)} correlations for {len(channels)} channels")
    else:
        shares = [correlation] * len(channels)
    for c in shares:
        if not 0 <= c <= 1:
            raise ValueError(f"correlation must be a finite number in 0 to 1, got {c!r}")
    master = random.Random(f"{seed}:master")
    own = [random.Random(f"{seed}:channel:{k}") for k in range(len(channels))]
    results: list[tuple[list, list[float | None]]] = [([], []) for _ in channels]
    for pos, item in enumerate(reference):
        u = master.random()
        for k, channel in enumerate(channels):
            rng = random.Random(f"{seed}:shared:{pos}") if u < shares[k] else own[k]
            for value, conf in _position(item, channel, vocabulary, rng):
                results[k][0].append(value)
                results[k][1].append(conf)
    return results
