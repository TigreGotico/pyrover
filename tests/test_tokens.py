from __future__ import annotations

import dataclasses
import math

from decimal import Decimal
from fractions import Fraction

import pytest

from pyrover import Hypothesis, Token


def test_token_defaults():
    t = Token("a")
    assert (t.value, t.start, t.end, t.conf, t.meta) == ("a", None, None, None, None)


def test_token_none_value_raises():
    with pytest.raises(ValueError):
        Token(None)


def test_token_meta_excluded_from_eq_and_hash():
    a, b = Token("x", 0.0, 1.0, 0.5, meta="one"), Token("x", 0.0, 1.0, 0.5, meta="two")
    assert a == b
    assert hash(a) == hash(b)
    assert Token("x", conf=0.5) != Token("x", conf=0.6)


def test_token_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Token("a").value = "b"


def test_of_str_splits_on_whitespace():
    h = Hypothesis.of("the cat sat")
    assert h.tokens == (Token("the"), Token("cat"), Token("sat"))
    assert (h.source, h.weight) == ("", 1.0)


def test_of_str_with_tokenizer_source_weight():
    h = Hypothesis.of("abc", tokenizer=list, source="s1", weight=2.5)
    assert [t.value for t in h.tokens] == ["a", "b", "c"]
    assert (h.source, h.weight) == ("s1", 2.5)


def test_of_iterable_keeps_tokens_and_wraps_values():
    kept = Token("a", conf=0.5)
    h = Hypothesis.of(iter([kept, "b", 3, ("x", "y")]))
    assert h.tokens[0] is kept
    assert [t.value for t in h.tokens] == ["a", "b", 3, ("x", "y")]
    assert h.tokens[0].conf == 0.5


def test_of_hypothesis_is_returned_as_it_is():
    h = Hypothesis.of("a b", weight=3.0)
    assert Hypothesis.of(h) is h


def test_of_hypothesis_replaces_only_given_fields():
    h = Hypothesis.of("a b", source="s", weight=3.0)
    assert Hypothesis.of(h, source="t") == Hypothesis(h.tokens, "t", 3.0)
    assert Hypothesis.of(h, weight=4.0) == Hypothesis(h.tokens, "s", 4.0)


@pytest.mark.parametrize("weight", [0, -1.0, math.nan, math.inf, -math.inf])
def test_weight_must_be_finite_and_positive(weight):
    with pytest.raises(ValueError):
        Hypothesis.of("a", weight=weight)
    with pytest.raises(ValueError):
        Hypothesis((Token("a"),), weight=weight)
    with pytest.raises(ValueError):
        Hypothesis.of(Hypothesis.of("a"), weight=weight)


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "0.5", 10**400, -(10**400), Decimal("0.5")])
def test_a_time_must_be_a_finite_number(field, bad):
    with pytest.raises(ValueError, match=f"{field} must be a finite number"):
        Token("a", **{field: bad})


def test_a_time_can_be_none_an_int_or_a_float():
    assert Token("a", start=0, end=1.5) == Token("a", 0, 1.5)
    assert Token("a", Fraction(1, 2), 1).start == 0.5
    assert Token("a").start is None and Token("a").end is None
