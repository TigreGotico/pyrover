from __future__ import annotations

import contextlib
import importlib
import io
import pkgutil
import random
import re
import sys
from pathlib import Path

import pytest

import pyrover
from pyrover import Hypothesis, ProgressiveAligner, ZeroOne
from pyrover.network import Span


def slow(value):
    """A parameter value that only `pytest -m slow` runs."""
    return pytest.param(value, marks=pytest.mark.slow)


def public_objects():
    """Name -> object, over the `__all__` of every module."""
    modules = [importlib.import_module(f"pyrover.{m.name}") for m in pkgutil.iter_modules(pyrover.__path__) if m.name not in ("__main__", "version")]
    return {name: getattr(module, name) for module in modules for name in module.__all__}


def flat(text):
    """`text` in one line, without the signs of list items."""
    return " ".join(re.sub(r"^\s*(?:- |\d+\. )", "", text, flags=re.M).split())


def pieces(text):
    """The parts of a generated text that a page must hold word for word: a table is one part, prose has one for each sentence."""
    return [text] if text.startswith("|") else re.split(r"(?<=[.:]) (?=[A-Z`\[])", flat(text))


def missing(text, content):
    """The first part of a generated text that `content` does not hold, in the order of the text. A page can break the paragraphs."""
    if text.startswith("|"):
        return None if text in content else text
    at, line = 0, flat(content)
    for piece in pieces(text):
        at = line.find(piece, at)
        if at < 0:
            return piece
        at += len(piece)
    return None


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


def slug(heading):
    """The anchor of a heading, as GitHub makes it."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def slugs(page):
    text = re.sub(r"^```.*?^```", "", page.read_text(), flags=re.M | re.S)
    return {slug(h) for h in re.findall(r"^#+ (.+)$", text, re.M)}


def docs_section(page, heading):
    """The text of one `## heading` section of a docs page."""
    text = (Path(__file__).resolve().parent.parent / "docs" / page).read_text(encoding="utf-8")
    return text.split(f"\n## {heading}\n")[1].split("\n## ")[0]


def fenced(text, kind="python"):
    return [part.split("```")[0] for part in text.split(f"```{kind}\n")[1:]]


def run_printed(code, namespace=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {} if namespace is None else namespace)
    return out.getvalue()


def assert_prints_its_comments(code, namespace=None):
    """The output of a block is what its comments show: a `# ...` line, or a comment behind a `print(...)`."""
    promised = re.findall(r"^(?:# |print\(.*\s# )(.*)$", code, re.M)
    assert promised and run_printed(code, namespace).splitlines() == promised
    return promised
