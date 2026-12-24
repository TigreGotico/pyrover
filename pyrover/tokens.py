from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import wraps
from numbers import Integral, Number, Real
from typing import Any, ClassVar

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


def _refuse_mapping(data, what: str) -> None:
    if isinstance(data, Mapping):
        raise TypeError(f"{what} is a {type(data).__name__}, which would be read as its keys: pass a list, for example list(d.values())")


def _refuse_unordered(data, what: str) -> None:
    """The order of a set can change from run to run."""
    _refuse_mapping(data, what)
    if isinstance(data, (set, frozenset)):
        raise TypeError(f"{what} is a {type(data).__name__}, which has no order: pass a list")


def _check_weight_list(weights, n: int, of: str = "sources") -> None:
    """`weights` is read by index: one number for each source."""
    if type(weights) not in (list, tuple) and (  # the common cases, without the checks below
        isinstance(weights, (str, bytes, Mapping, Number)) or not hasattr(type(weights), "__getitem__")
    ):
        raise TypeError(f"weights takes a list with one number for each source, not a {type(weights).__name__}")
    if len(weights) != n:
        raise ValueError(f"{len(weights)} weights for {n} {of}")


def _names_the_class(init):
    """The error of an unknown argument names the class of the object: Python names the class that defines `init`."""
    names = frozenset(inspect.signature(init).parameters)

    @wraps(init)  # `inspect.signature` gives the signature of `init`
    def checked(self, *args, **kwargs):
        if not names.issuperset(kwargs):
            unknown = next(name for name in kwargs if name not in names)
            raise TypeError(f"{type(self).__name__}() got an unexpected keyword argument {unknown!r}")
        init(self, *args, **kwargs)

    return checked


def _source_list(hyps, what: str = "sources", *, sets: bool = False) -> list:
    """A list of sources as a `list`. A `str` is refused: it would be one source per character. `sets`: a source can be a set."""
    if isinstance(hyps, str):
        raise TypeError(f"expected a list of {what}, got the str {hyps!r}: pass a list, for example [text]")
    _refuse_unordered(hyps, f"the list of {what}")
    hyps = list(hyps)
    for i, h in enumerate(hyps):
        (_refuse_mapping if sets else _refuse_unordered)(h, f"{what}[{i}]")
        if h is None or isinstance(h, (int, float)):
            raise TypeError(f'{what}[{i}] is {h!r}: give a text, a list of tokens or a Hypothesis, and "" for no words')
        if isinstance(h, (bytes, bytearray)):
            raise TypeError(f"{what}[{i}] is {type(h).__name__}, which would vote on numbers: decode it to a str")
    return hyps


def _item_lists(hyps_list) -> list[list]:
    """The sources of each item of a `fit`."""
    _refuse_unordered(hyps_list, "hyps_list")
    return [_source_list(hyps) for hyps in hyps_list]


def _check_classes(classes) -> None:
    """A str as the values of a class would be read as its characters."""
    if not isinstance(classes, Mapping) or any(isinstance(members, str) for members in classes.values()):
        raise TypeError(
            f"classes maps a name to a list of values or to a predicate, for example {{'negation': ['not']}}, "
            f"or {{'vowel': list('aeiou')}} for single characters, got {classes!r}"
        )


def _timed(tokens) -> bool:
    return all(t.start is not None and t.end is not None for t in tokens)


def _check_total(weights) -> None:
    try:
        finite = math.isfinite(sum(float(w) for w in weights))
    except OverflowError:  # the product of two int weights
        finite = False
    if not finite:
        raise ValueError("the sum of the source weights is too large for a float")


@dataclass(frozen=True, slots=True)
class Token:
    value: Hashable
    start: float | None = None
    end: float | None = None
    conf: float | None = None
    meta: Any = field(default=None, compare=False, hash=False)
    own_times: bool = field(default=True, compare=False, hash=False, repr=False)  # False: a character with the times of its word
    parts: ClassVar[tuple[Token, ...]] = ()  # only a JoinedToken has parts
    tabled: ClassVar[bool] = False

    def __post_init__(self):
        if self.value is None:
            raise ValueError("Token.value must not be None")
        for name, x in (("start", self.start), ("end", self.end), ("conf", self.conf)):
            if x is None or (type(x) is float and x - x == 0.0):  # the common cases, without a call
                continue
            if not _is_number(x):
                raise ValueError(f"Token.{name} must be a finite number or None, got {x!r}")
            if type(x) is not int:
                object.__setattr__(self, name, _plain(x))


@dataclass(frozen=True, slots=True)
class JoinedToken(Token):
    """One token of a source in place of `parts`, the tokens that the source wrote.

    `tabled`: the value is a canonical form of a convention table, and it can hold spaces."""

    parts: tuple[Token, ...] = ()
    tabled: bool = False


def without_parts(token: Token) -> Token:
    """A joined token as an ordinary token with the same value."""
    return Token(token.value, token.start, token.end, token.conf, token.meta, token.own_times) if token.parts else token


def spell(token: Token, words: list[str]) -> tuple[Token, ...]:
    """The parts of the token when they spell `words` and all have times, else equal parts of its span."""
    if [str(t.value) for t in token.parts] == words and _timed(token.parts):
        return tuple(without_parts(t) for t in token.parts)
    n = len(words)
    timed = _timed((token,))
    step = (token.end - token.start) / n if timed else 0.0
    return tuple(
        Token(
            w,
            token.start + step * k if timed else None,
            (token.start + step * (k + 1) if k + 1 < n else token.end) if timed else None,
            token.conf,
            own_times=token.own_times,
        )
        for k, w in enumerate(words)
    )


def own_words(tokens: Iterable[Token]) -> tuple[Token, ...]:
    """A joined token becomes the words that its source wrote; a tabled token, the words of its canonical form."""
    return tuple(p for t in tokens for p in (spell(t, str(t.value).split(" ")) if t.tabled else t.parts or (t,)))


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
        _refuse_unordered(data, "the source")
        items = tokenizer(data) if isinstance(data, str) else data
        tokens = tuple(t if isinstance(t, Token) else Token(t) for t in items)
        return cls(tokens, source, 1.0 if weight is None else weight)
