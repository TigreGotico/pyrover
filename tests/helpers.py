from __future__ import annotations

import importlib
import pkgutil
import random
import sys
from pathlib import Path

import pytest

import pyrover
from pyrover import Hypothesis, ProgressiveAligner, ZeroOne
from pyrover.network import Span
from pyrover.sim import Channel, simulate


def public_objects():
    """Name -> object, over the `__all__` of every module."""
    modules = [importlib.import_module(f"pyrover.{m.name}") for m in pkgutil.iter_modules(pyrover.__path__) if m.name not in ("__main__", "version")]
    return {name: getattr(module, name) for module in modules for name in module.__all__}


def hyps(texts, weights=None):
    weights = weights or [None] * len(texts)
    return [Hypothesis.of(t, weight=w) for t, w in zip(texts, weights)]


def build(texts, weights=None, **kwargs):
    return ProgressiveAligner(**kwargs).build(hyps(texts, weights))


def random_case(rng):
    """2 to 5 sources of 0 to 12 tokens from a 4-letter alphabet."""
    return [
        [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        for _ in range(rng.randint(2, 5))
    ]


def random_cases(count, seed=0):
    rng = random.Random(seed)
    return [random_case(rng) for _ in range(count)]


def expected_key(values):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return Span(values)


def check_invariant(net):
    """Contract 2.6, plus the weights recomputed from the cells."""
    merged = list(net.order)
    for slot in net.slots:
        assert list(slot.cells) == merged
    for s in merged:
        read = [i for slot in net.slots for i in slot.cells[s]]
        assert read == list(range(len(net.sources[s].tokens)))
    for j, slot in enumerate(net.slots):
        want = {}
        for s in merged:
            key = expected_key(tuple(t.value for t in net.tokens(j, s)))
            want[key] = want.get(key, 0.0) + net.sources[s].weight
        assert list(slot.weights.items()) == list(want.items())


class SpanCost(ZeroOne):
    """Merge of 2 tokens and split into 2 slots, both at cost 0.5."""

    span = 2

    def match(self, tokens, slot, net):
        if len(tokens) == 1:
            return super().match(tokens, slot, net)
        joined = "".join(str(t.value) for t in tokens)
        return 0.5 if joined in slot.weights else None

    def split(self, token, slots, net):
        keys = [list(s.weights) for s in slots]
        if any(len(k) != 1 for k in keys):
            return None
        joined = "".join(str(k[0]) for k in keys)
        return 0.5 if token.value == joined else None


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def make_items(accuracies, seed, items=60, length=20, correlation=0.0):
    """Sources from `pyrover.sim`; each item has its own references and its own seed."""
    vocabulary = [f"w{i}" for i in range(500)]
    rng = random.Random(seed)
    out = []
    for j in range(items):
        reference = [rng.choice(vocabulary) for _ in range(length)]
        channels = [Channel(1 - p, 0.02, 0.02, "none") for p in accuracies]
        made = simulate(reference, channels, vocabulary, seed=seed * 1000 + j, correlation=correlation)
        out.append((reference, [" ".join(m[0]) for m in made]))
    return out


def class_items(accuracies, seed, items=100, length=20):
    """Items of two kinds of word, digits ("0" to "99") and letters ("w0" to "w99"), one per position.

    `accuracies[s]` is the pair (on digits, on letters) of source s. A wrong source gives another word of the
    same kind. The sources have the length of the reference, so each position is one slot.
    Returns (reference words, source texts) for each item."""
    kinds = ([str(i) for i in range(100)], [f"w{i}" for i in range(100)])
    rng = random.Random(seed)
    out = []
    for _ in range(items):
        reference = [rng.choice(kinds[rng.randrange(2)]) for _ in range(length)]
        texts = []
        for p in accuracies:
            words = []
            for word in reference:
                kind = 0 if word.isdigit() else 1
                words.append(word if rng.random() < p[kind] else rng.choice([w for w in kinds[kind] if w != word]))
            texts.append(" ".join(words))
        out.append((reference, texts))
    return out


def bench(name):
    """The module bench/<name>.py. The scripts import each other by name."""
    path = str(Path(__file__).resolve().parent.parent / "bench")
    if path not in sys.path:
        sys.path.append(path)
    return importlib.import_module(name)


def close(a, b) -> bool:
    """Equal in structure, with floats that agree to 12 digits: `sum` rounds differently between versions of Python."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(map(str, a)) == list(map(str, b)) and all(map(close, a.values(), b.values()))
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(close, a, b))
    return a == pytest.approx(b, rel=1e-12, abs=1e-12) if isinstance(a, float) else a == b
