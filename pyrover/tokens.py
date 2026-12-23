from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Integral, Real
from typing import Any

__all__ = ["Hypothesis", "Token"]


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


def _plain(x):
    """An int, a float or a Fraction as it is, another integer as an int, another number as a float.

    A narrow type, such as numpy.float32 or numpy.uint8, would round, wrap or overflow in a sum."""
    if type(x) in (float, int, Fraction):
        return x
    if isinstance(x, (str, bytes)):  # float() would read it
        raise TypeError(f"expected a number, got {x!r}")
    return int(x) if isinstance(x, Integral) else float(x)


def _source_list(hyps, what: str = "sources") -> list:
    """A list of sources as a `list`. A `str` is refused: it would be one source per character."""
    if isinstance(hyps, str):
        raise TypeError(f"expected a list of {what}, got the str {hyps!r}: pass a list, for example [text]")
    return list(hyps)


def _check_total(sources) -> None:
    if not math.isfinite(sum(float(h.weight) for h in sources)):
        raise ValueError("the sum of the source weights is too large for a float")


@dataclass(frozen=True, slots=True)
class Token:
    value: Hashable
    start: float | None = None
    end: float | None = None
    conf: float | None = None
    meta: Any = field(default=None, compare=False, hash=False)
    own_times: bool = field(default=True, compare=False, hash=False, repr=False)  # False: a character with the times of its word

    def __post_init__(self):
        if self.value is None:
            raise ValueError("Token.value must not be None")
        for name in ("start", "end", "conf"):
            x = getattr(self, name)
            if x is None or (type(x) is float and x - x == 0.0):  # the common cases, without a call
                continue
            if not _is_number(x):
                raise ValueError(f"Token.{name} must be a finite number or None, got {x!r}")
            if type(x) is not int:
                object.__setattr__(self, name, _plain(x))


@dataclass(frozen=True, slots=True)
class Hypothesis:
    tokens: tuple[Token, ...]
    source: str = ""
    weight: float = 1.0
    meta: dict | None = field(default=None, compare=False, hash=False)

    def __post_init__(self):
        if not (_is_number(self.weight) and self.weight > 0):
            raise ValueError(f"weight must be finite and greater than 0, got {self.weight!r}")
        object.__setattr__(self, "weight", _plain(self.weight))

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
