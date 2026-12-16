from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from numbers import Real
from typing import Any


def _is_number(x) -> bool:
    """A finite real number; a bool is not one."""
    if type(x) is float:
        return x - x == 0.0  # False for nan and inf
    if isinstance(x, bool) or not isinstance(x, Real):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:  # an int too large for a float
        return False


@dataclass(frozen=True, slots=True)
class Token:
    value: Hashable
    start: float | None = None
    end: float | None = None
    conf: float | None = None
    meta: Any = field(default=None, compare=False, hash=False)

    def __post_init__(self):
        if self.value is None:
            raise ValueError("Token.value must not be None")
        for name in ("start", "end"):
            x = getattr(self, name)
            if x is not None and not _is_number(x):
                raise ValueError(f"Token.{name} must be a finite number or None, got {x!r}")


@dataclass(frozen=True, slots=True)
class Hypothesis:
    tokens: tuple[Token, ...]
    source: str = ""
    weight: float = 1.0
    meta: dict | None = field(default=None, compare=False, hash=False)

    def __post_init__(self):
        if not (math.isfinite(self.weight) and self.weight > 0):
            raise ValueError(f"weight must be finite and greater than 0, got {self.weight!r}")

    @classmethod
    def of(
        cls,
        data,
        *,
        source: str = "",
        weight: float | None = None,
        tokenizer: Callable[[str], Any] = str.split,
    ) -> Hypothesis:
        """A given `Hypothesis` keeps its source and weight unless `source` is not empty or `weight` is given."""
        if isinstance(data, Hypothesis):
            if not source and weight is None:
                return data
            return dataclasses.replace(
                data,
                source=source or data.source,
                weight=data.weight if weight is None else weight,
            )
        items = tokenizer(data) if isinstance(data, str) else data
        tokens = tuple(t if isinstance(t, Token) else Token(t) for t in items)
        return cls(tokens, source, 1.0 if weight is None else weight)
