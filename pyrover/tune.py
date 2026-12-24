"""Choose the sources and the parameters of a vote by cross-validation over groups."""
from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.metrics import _prepare, edit_counts
from pyrover.tokens import Hypothesis, _refuse_unordered, _source_list

__all__ = ["Final", "Fold", "Item", "Selection", "select"]

MAX_ALL = 12


@dataclass(frozen=True)
class Item:
    """One utterance: `sources` in a fixed source order, the `reference`, and the `group` it belongs to."""

    sources: Sequence
    reference: Any
    group: Hashable


@dataclass(frozen=True)
class Fold:
    held_out_groups: tuple
    sources: tuple[int, ...]  # the chosen sources, best first
    params: dict
    train_errors: int
    train_words: int
    held_out_errors: int
    held_out_words: int


@dataclass(frozen=True)
class Final:
    sources: tuple[int, ...]
    params: dict
    errors: int
    words: int


@dataclass(frozen=True)
class Selection:
    folds: tuple[Fold, ...]
    held_out_wer: float
    in_sample_wer: float
    best_single_held_out_wer: float
    final: Final
    best_single: int  # the source with the fewest errors over all items


def _ratio(errors: int, words: int) -> float:
    """As `EditCounts.wer`: errors on an empty reference give inf."""
    if words:
        return errors / words
    return math.inf if errors else 0.0


def _source_values(source, words: bool) -> list:
    """A single source in the units of the reference, as `_combined_values`."""
    values = [t.value for t in Hypothesis.of(source).tokens]
    return " ".join(str(v) for v in values).split() if words else values


def _combined_values(engine, sources, words: bool) -> list:
    """The output in the units of the reference: the words of the text for a text reference, else the token values."""
    out = engine.combine(sources)
    if isinstance(out, str):
        return out.split()
    return out.text.split() if words else list(out.values)


def _check(items: Sequence[Item], ks, grid, subsets) -> tuple[int, tuple[int, ...]]:
    if not items:
        raise ValueError("no items")
    for i, item in enumerate(items):  # the sources are read more than once, by index
        _refuse_unordered(item.sources, f"items[{i}].sources")
        if not hasattr(type(item.sources), "__getitem__"):
            kind = type(item.sources).__name__
            raise TypeError(f"items[{i}].sources takes a list with one entry for each source, not a {kind}")
    n = len(_source_list(items[0].sources))
    if any(len(_source_list(it.sources)) != n for it in items):
        raise ValueError("the items have different numbers of sources")
    if subsets not in ("prefix", "all"):
        raise ValueError(f"unknown subsets {subsets!r}")
    ks = tuple(range(3, n + 1)) if ks is None else tuple(ks)
    if not ks:
        raise ValueError(f"no size to try for {n} sources: give ks")
    if any(k < 2 or k > n for k in ks):
        raise ValueError(f"every k must be from 2 to the number of sources ({n})")
    if any(len(values) == 0 for values in grid.values()):
        raise ValueError("every grid parameter needs at least one value")
    if subsets == "all" and n > MAX_ALL:
        raise ValueError(f"subsets='all' takes at most {MAX_ALL} sources, got {n}")
    return n, ks


def _folds(groups: list, folds: int | None) -> list[tuple]:
    ordered = sorted(groups, key=lambda g: hashlib.sha256(repr(g).encode()).hexdigest())
    if len(ordered) < 2:
        raise ValueError("at least 2 groups are needed")
    if folds is None:
        return [(g,) for g in ordered]
    if folds < 2:
        raise ValueError("folds must be None or at least 2")
    if len(ordered) < folds:
        raise ValueError(f"{len(ordered)} groups are fewer than {folds} folds")
    return [tuple(ordered[i::folds]) for i in range(folds)]


class _Run:
    def __init__(self, make, items, n, ks, grid, subsets, fit):
        self.make, self.items, self.n, self.ks, self.subsets, self.fit = make, items, n, ks, subsets, fit
        names = list(grid)
        self.params = [dict(zip(names, values)) for values in itertools.product(*(grid[k] for k in names))]
        self.references = [_prepare(it.reference, str.split, False) for it in items]
        self.words = [len(r) for r in self.references]
        self.single = [[edit_counts(r, _source_values(s, isinstance(it.reference, str))).errors for s in it.sources]
                       for r, it in zip(self.references, items)]
        self.cache: dict = {}
        self.engines: dict = {}

    def _errors(self, engine, order, index) -> int:
        out = _combined_values(engine, [self.items[index].sources[i] for i in order], isinstance(self.items[index].reference, str))
        return edit_counts(self.references[index], out).errors

    def _engine(self, order, p, train):
        engine = self.make(**self.params[p])
        engine.fit([[self.items[j].sources[i] for i in order] for j in train], [self.items[j].reference for j in train])
        return engine

    def score(self, order, p, indices, train) -> int:
        """Errors of the vote of `order` with parameters `p` on `indices`; `train` is the fit part."""
        if self.fit:
            engine = self._engine(order, p, train)
            return sum(self._errors(engine, order, j) for j in indices)
        if p not in self.engines:
            self.engines[p] = self.make(**self.params[p])
        total = 0
        for j in indices:
            key = (order, p, j)
            if key not in self.cache:
                self.cache[key] = self._errors(self.engines[p], order, j)
            total += self.cache[key]
        return total

    def choose(self, train) -> tuple[tuple[int, ...], int, int]:
        """The sources in vote order, the parameter index and the training errors."""
        totals = [sum(self.single[j][i] for j in train) for i in range(self.n)]
        rank = sorted(range(self.n), key=lambda i: (totals[i], i))
        position = {i: r for r, i in enumerate(rank)}
        if self.subsets == "prefix":
            orders = [tuple(rank[:k]) for k in self.ks]
        else:
            orders = [tuple(sorted(c, key=position.__getitem__)) for k in self.ks
                      for c in itertools.combinations(range(self.n), k)]
        best = None
        for order in orders:
            for p in range(len(self.params)):
                errors = self.score(order, p, train, train)
                key = (errors, len(order), p, tuple(sorted(order)))
                if best is None or key < best[0]:
                    best = (key, order)
        key, order = best
        return order, key[2], key[0]

    def words_of(self, indices) -> int:
        return sum(self.words[j] for j in indices)


def select(
    make: Callable[..., Any],
    items: Sequence[Item],
    *,
    ks: Sequence[int] | None = None,
    grid: dict[str, Sequence] | None = None,
    subsets: str = "prefix",
    folds: int | None = None,
    fit: bool = False,
) -> Selection:
    """Cross-validate the choice of sources, their number and the parameters of `make` over groups of items."""
    items = list(items)
    grid = {name: list(values) for name, values in (grid or {}).items()}
    n, ks = _check(items, ks, grid, subsets)
    run = _Run(make, items, n, ks, grid, subsets, fit)
    everything = list(range(len(items)))
    out = []
    for held_groups in _folds(list(dict.fromkeys(it.group for it in items)), folds):
        held = [j for j in everything if items[j].group in held_groups]
        train = [j for j in everything if items[j].group not in held_groups]
        order, p, train_errors = run.choose(train)
        out.append((held_groups, held, train, order, p, train_errors))
    fold_results = []
    single = 0
    for held_groups, held, train, order, p, train_errors in out:
        best = min(range(n), key=lambda i: (sum(run.single[j][i] for j in train), i))
        single += sum(run.single[j][best] for j in held)
        fold_results.append(Fold(
            held_groups, order, run.params[p], train_errors, run.words_of(train),
            run.score(order, p, held, train), run.words_of(held),
        ))
    order, p, errors = run.choose(everything)
    held_words = sum(f.held_out_words for f in fold_results)
    train_words = sum(f.train_words for f in fold_results)
    return Selection(
        tuple(fold_results),
        _ratio(sum(f.held_out_errors for f in fold_results), held_words),
        _ratio(sum(f.train_errors for f in fold_results), train_words),
        _ratio(single, held_words),
        Final(order, run.params[p], errors, run.words_of(everything)),
        min(range(n), key=lambda i: (sum(run.single[j][i] for j in everything), i)),
    )
