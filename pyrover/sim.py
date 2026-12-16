"""Channel simulator: synthetic sources made from a reference."""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Channel:
    substitution: float = 0.1
    deletion: float = 0.05
    insertion: float = 0.05
    confidence: str = "informative"  # "informative", "noise" or "none"


def _confidence(kind: str, good: bool, rng: random.Random) -> float | None:
    if kind == "none":
        return None
    if kind == "noise":
        return rng.uniform(0.0, 1.0)
    return rng.uniform(0.6, 1.0) if good else rng.uniform(0.0, 0.6)


def _position(
    item: Any, channel: Channel, vocabulary: Sequence, rng: random.Random
) -> list[tuple[Any, float | None]]:
    """Draw order: deletion, substitution, [substitute item, confidence],
    kept confidence, insertion, [inserted item, confidence]."""
    out: list[tuple[Any, float | None]] = []
    if rng.random() >= channel.deletion:
        if rng.random() < channel.substitution:
            wrong = [v for v in vocabulary if v != item]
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
    correlation: float = 0.0,
) -> list[tuple[list, list[float | None]]]:
    """One (items, confidences) pair per channel.

    A master stream draws one number per position; below `correlation` every
    channel uses the position's shared stream (so equal channels make equal
    errors), else each channel uses its own persistent stream.
    """
    master = random.Random(f"{seed}:master")
    own = [random.Random(f"{seed}:channel:{k}") for k in range(len(channels))]
    results: list[tuple[list, list[float | None]]] = [([], []) for _ in channels]
    for pos, item in enumerate(reference):
        shared = master.random() < correlation
        for k, channel in enumerate(channels):
            rng = random.Random(f"{seed}:shared:{pos}") if shared else own[k]
            for value, conf in _position(item, channel, vocabulary, rng):
                results[k][0].append(value)
                results[k][1].append(conf)
    return results
