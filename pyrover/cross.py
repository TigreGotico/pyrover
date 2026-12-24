"""Cross-scoring: a matrix of model scores to one posterior for each hypothesis."""
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral

from pyrover.llm import FLOOR
from pyrover.tokens import _check_weight_list, _is_number

__all__ = ["cross_posteriors"]


def cross_posteriors(
    scores: Sequence[Sequence[float | None]],
    lengths: Sequence[int],
    *,
    length_power: float = 1.0,
    temperature: float = 1.0,
    model_weights: Sequence[float] | None = None,
    pool: str = "mean",
) -> list[float]:
    """The posterior of each hypothesis, for a `weights=` argument.

    `scores[m][h]` is the log score of hypothesis `h` under model `m` (higher is better), -inf for probability 0,
    or None when the model did not score it: it then gets the lowest score of that model.
    A score is divided by `max(length, 1) ** length_power`. `pool` is "mean" or "product" of the model posteriors.
    A posterior is never below the smallest normal float: a source weight must be greater than 0, and a product with a
    smaller float loses its digits."""
    lengths = list(lengths)
    rows = [list(row) for row in scores]
    if not rows:
        raise ValueError("no model")
    if pool not in ("mean", "product"):
        raise ValueError(f"pool must be 'mean' or 'product', got {pool!r}")
    if not (_is_number(temperature) and temperature > 0):
        raise ValueError(f"temperature must be a finite number greater than 0, got {temperature!r}")
    if not (_is_number(length_power) and length_power >= 0):
        raise ValueError(f"length_power must be a finite number of 0 or more, got {length_power!r}")
    if model_weights is not None:
        _check_weight_list(model_weights, len(rows), "model", "model_weights")
    weights = [1.0] * len(rows) if model_weights is None else list(model_weights)
    if not all(_is_number(w) and w > 0 for w in weights):
        raise ValueError(f"every model weight must be a finite number greater than 0, got {weights!r}")
    for row in rows:
        if len(row) != len(lengths):
            raise ValueError(f"{len(row)} scores for {len(lengths)} lengths")
        if not all(x is None or x == -math.inf or _is_number(x) for x in row):
            raise ValueError(f"a score must be a finite number, -inf or None, got {row!r}")
    if not lengths:
        raise ValueError("no hypothesis")
    if not all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 0 for n in lengths):
        raise ValueError(f"every length must be an integer of 0 or more, got {lengths!r}")

    try:
        divisors = [float(max(n, 1)) ** length_power for n in lengths]
    except OverflowError:
        raise ValueError(f"a length or length_power {length_power!r} is too large for a float") from None
    used, used_weights = [], []
    for row, weight in zip(rows, weights):
        calibrated = [None if x is None else x / d for x, d in zip(row, divisors)]
        lowest = min((x for x in calibrated if x is not None), default=-math.inf)
        filled = [lowest if x is None else x for x in calibrated]
        if max(filled) > -math.inf:
            used.append(filled)
            used_weights.append(weight)
    if not used:
        raise ValueError("no model gives a hypothesis a probability above 0")

    largest = max(used_weights)
    scaled = [w / largest for w in used_weights]  # the sum of the given weights can overflow
    total = math.fsum(scaled)
    shares = [w / total for w in scaled]
    if pool == "mean":
        posteriors = [_softmax(row, temperature) for row in used]
        out = [math.fsum(s * p[h] for s, p in zip(shares, posteriors)) for h in range(len(lengths))]
    else:
        try:
            logs = [
                -math.inf if -math.inf in column else math.fsum(s * x for s, x in zip(shares, column))
                for column in zip(*used)
            ]
        except OverflowError:
            raise ValueError("the scores are too large for the product pool") from None
        if max(logs) == -math.inf:
            raise ValueError("every hypothesis has probability 0 under some model: use pool='mean'")
        out = _softmax(logs, temperature)
    return [max(p, FLOOR) for p in out]


def _softmax(scores: list[float], temperature: float) -> list[float]:
    """As `voting.softmax`, with a total that does not depend on the order: equal hypotheses stay exactly equal."""
    top = max(scores)
    exps = [math.exp((x - top) / temperature) for x in scores]
    total = math.fsum(exps)
    return [x / total for x in exps]
