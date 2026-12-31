"""Why a combination helps or not: agreement and error overlap of the sources, and the contest of a vote."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from pyrover.metrics import _prepare, alignment, edit_counts
from pyrover.result import Result
from pyrover.tokens import Hypothesis, _refuse_unordered

__all__ = ["Contest", "PairAgreement", "PairErrors", "agreement", "contested", "error_overlap"]

_DELETED = object()  # the wrong output of a deleted reference word


@dataclass(frozen=True, slots=True)
class PairAgreement:
    a: int  # source index, a < b
    b: int
    names: tuple[str, str]
    hits: int  # words that the alignment of a to b matches, summed over the items
    tokens_a: int
    tokens_b: int
    agreement: float | None  # 2 * hits / (tokens_a + tokens_b); None when both sources have no token


@dataclass(frozen=True, slots=True)
class PairErrors:
    a: int  # source index, a < b
    b: int
    names: tuple[str, str]
    words: int  # reference words
    wrong_a: int
    wrong_b: int
    both: int  # wrong in a and in b
    same: int  # wrong in both, with the same wrong output
    a_only: int  # wrong in a, right in b
    b_only: int
    same_share: float | None  # same / both; None when both = 0
    joint_ratio: float | None  # both * words / (wrong_a * wrong_b); None when wrong_a or wrong_b = 0


@dataclass(frozen=True, slots=True)
class Contest:
    slots: int  # all decisions
    contested: int  # decisions with 2 or more candidates
    ties: int  # decisions with the flag "tie"
    wins: tuple[int, ...]  # per source: contested decisions where it supports the winner
    sole_wins: tuple[int, ...]  # per source: of those, the decisions where it is the only supporter
    names: tuple[str, ...]
    unmatched: int  # contested decisions with no winner among the sources: a key that is no candidate key, the flag "abstained", or a winner that no source proposed


def _values(data: Any, tokenizer: Callable[[str], list], lower: bool) -> list:
    """The token values of a text, a token list or a `Hypothesis`."""
    return _prepare([t.value for t in Hypothesis.of(data, tokenizer=tokenizer).tokens], tokenizer, lower)


def _names(first: Sequence) -> tuple[str, ...]:
    return tuple(h.source if isinstance(h, Hypothesis) and h.source else str(i) for i, h in enumerate(first))


def _columns(items: Sequence[Sequence], tokenizer: Callable[[str], list], lower: bool) -> tuple[tuple[str, ...], list[list[list]]]:
    """Source names, and per source the token lists of all items."""
    _refuse_unordered(items, "the list of items")
    if not items:
        return (), []
    for i, item in enumerate(items):
        _refuse_unordered(item, f"items[{i}]")
    if any(isinstance(item, str) for item in items):
        raise ValueError("each item is a list of hypotheses, one for each source, not a string")
    m = len(items[0])
    if any(len(item) != m for item in items):
        raise ValueError("every item needs the same number of hypotheses")
    columns = [[_values(item[s], tokenizer, lower) for item in items] for s in range(m)]
    return _names(items[0]), columns


def agreement(
    items: Sequence[Sequence],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> tuple[PairAgreement, ...]:
    """Agreement of each pair of sources, with no reference.

    Each item is a list of hypotheses in the same source order. The hits of a pair are the
    hits of `edit_counts(a, b)`, summed over the items. The count is the same with a and b swapped.
    """
    names, columns = _columns(items, tokenizer, lower)
    out = []
    for a, b in combinations(range(len(columns)), 2):
        hits = sum(edit_counts(x, y).hits for x, y in zip(columns[a], columns[b]))
        n_a = sum(map(len, columns[a]))
        n_b = sum(map(len, columns[b]))
        out.append(PairAgreement(a, b, (names[a], names[b]), hits, n_a, n_b, 2 * hits / (n_a + n_b) if n_a + n_b else None))
    return tuple(out)


def _wrong_outputs(ref: list, hyp: list) -> list:
    """Per reference word: the wrong output (a token, or _DELETED), or None when the word is right."""
    word = [None] * len(ref)
    for i, j in alignment(ref, hyp):
        if i is not None and (j is None or hyp[j] != ref[i]):
            word[i] = _DELETED if j is None else hyp[j]
    return word


def error_overlap(
    references: Sequence,
    items: Sequence[Sequence],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> tuple[PairErrors, ...]:
    """Overlap of the word errors of each pair of sources, against references.

    A reference word is wrong when its alignment deletes it or pairs it with another token.
    Inserted tokens are not reference words, so they are not in the map.
    """
    _refuse_unordered(references, "the list of references")
    if len(references) != len(items):
        raise ValueError("references and items differ in length")
    names, columns = _columns(items, tokenizer, lower)
    refs = [_values(r, tokenizer, lower) for r in references]
    words = sum(map(len, refs))
    wrong = [[w for ref, hyp in zip(refs, column) for w in _wrong_outputs(ref, hyp)] for column in columns]
    out = []
    for a, b in combinations(range(len(columns)), 2):
        both = same = 0
        for x, y in zip(wrong[a], wrong[b]):
            if x is not None and y is not None:
                both += 1
                same += x == y
        wrong_a = sum(x is not None for x in wrong[a])
        wrong_b = sum(x is not None for x in wrong[b])
        out.append(
            PairErrors(
                a, b, (names[a], names[b]), words, wrong_a, wrong_b, both, same, wrong_a - both, wrong_b - both,
                same / both if both else None,
                both * words / (wrong_a * wrong_b) if wrong_a and wrong_b else None,
            )
        )
    return tuple(out)


def contested(results: Sequence[Result]) -> Contest:
    """Who wins the slots with 2 or more candidates. A source is its index in `Result.network.sources`.

    A decision whose key is no candidate key, as after `Abstain(outcome="mask")`, or with the flag `abstained`,
    has no winner among the sources. Every result needs the same sources in the same order: the same names,
    and, when a result left a source out or changed the order of the sources, a name for every source.
    """
    if not results:
        return Contest(0, 0, 0, (), (), (), 0)
    names = _names(results[0].network.sources)
    for r in results:
        if _names(r.network.sources) != names:
            raise ValueError(f"every result needs the same sources in the same order, got {names} and {_names(r.network.sources)}")
        if (r.dropped or r.network.reordered) and any(not (isinstance(h, Hypothesis) and h.source) for h in r.network.sources):
            change = "left a source out" if r.dropped else "changed the order of the sources"
            raise ValueError(f"a result {change}, so every source needs a name to match the results")
    sources = results[0].network.sources
    wins = [0] * len(sources)
    sole = [0] * len(sources)
    slots = many = ties = unmatched = 0
    for result in results:
        for d in result.decisions:
            slots += 1
            ties += "tie" in d.flags
            if len(d.candidates) < 2:
                continue
            many += 1
            winner = None if "abstained" in d.flags else {c.key: c for c in d.candidates}.get(d.key)  # by hash: NaN is not equal to itself
            if winner is None or not winner.sources:
                unmatched += 1
                continue
            for s in winner.sources:
                wins[s] += 1
                sole[s] += len(winner.sources) == 1
    return Contest(slots, many, ties, tuple(wins), tuple(sole), names, unmatched)
