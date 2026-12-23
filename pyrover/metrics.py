"""Edit counts and word error rate over plain sequences."""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyrover.network import Network
from pyrover.result import Result
from pyrover.tokens import Hypothesis, Token, _source_list

__all__ = [
    "ClassCounts",
    "EditCounts",
    "OracleResult",
    "alignment",
    "class_counts",
    "edit_counts",
    "oracle_wer",
    "sum_of_pairs",
    "wer",
]


@dataclass(frozen=True, slots=True)
class EditCounts:
    hits: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def reference_length(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def wer(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else math.inf
        return self.errors / self.reference_length

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.hits + other.hits,
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
        )


def sum_of_pairs(net: Network) -> int:
    """Sum-of-pairs score under unit cost: over all pairs of sources, the slots where the two keys differ.

    A null key is a key, so a slot where both sources are null does not count."""
    total = 0
    for j in range(len(net.slots)):
        counts: dict = {}
        for s in net.order:
            key = net.key(net.values(j, s))
            counts[key] = counts.get(key, 0) + 1
        k = len(net.order)
        total += k * (k - 1) // 2 - sum(n * (n - 1) // 2 for n in counts.values())
    return total


def _prepare(seq: str | Hypothesis | Sequence[Any], tokenizer: Callable[[str], list], lower: bool) -> list:
    """The values to compare. A `Token` counts by its value."""
    if isinstance(seq, Result):  # its tokens are not its words after a vote on characters, so the caller chooses
        raise TypeError("expected a text or a sequence of tokens, got a Result: pass result.text for its words, or result.tokens for its tokens")
    if isinstance(seq, Hypothesis):
        seq = seq.tokens
    items = tokenizer(seq) if isinstance(seq, str) else seq
    items = [x.value if isinstance(x, Token) else x for x in items]
    if lower:
        items = [x.lower() if isinstance(x, str) else x for x in items]
    return items


def _next_row(prev: list[int], r: Any, hyp: list, i: int, big: int) -> list[int]:
    """Row i of the table from row i - 1. One integer per cell: cost * big - hits,
    so the lowest value has the lowest cost, then the most hits."""
    left = i * big
    cur = [left]
    for h, diag, up in zip(hyp, prev, prev[1:]):
        low = diag - 1 if h == r else diag + big
        x = up + big
        if x < low:
            low = x
        x = left + big
        if x < low:
            low = x
        left = low
        cur.append(low)
    return cur


# Up to this many cells, `alignment` keeps every row; above it, one row in about sqrt(n).
FULL_TABLE_CELLS = 4_000_000


def _pairs(ref: list, hyp: list) -> list[tuple[int | None, int | None]]:
    """Optimal alignment. Up to FULL_TABLE_CELLS cells the table is kept whole. Above that, only every
    k-th row is kept, and the backtrace rebuilds one block of k rows at a time."""
    n, m = len(ref), len(hyp)
    big = n + m + 1
    whole = (n + 1) * (m + 1) <= FULL_TABLE_CELLS
    k = math.isqrt(n) + 1
    row = [j * big for j in range(m + 1)]
    table = [row]  # every row when whole; else rows 0 and each k-th
    for i in range(1, n + 1):
        row = _next_row(row, ref[i - 1], hyp, i, big)
        if whole or i % k == 0:
            table.append(row)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i:
        if whole:
            start, rows = 0, table
        else:
            start = (i - 1) // k * k
            rows = [table[start // k]]
            for x in range(start + 1, i + 1):
                rows.append(_next_row(rows[-1], ref[x - 1], hyp, x, big))
        while i > start:
            here = rows[i - start][j]
            if j:
                diag = rows[i - start - 1][j - 1]
                same = ref[i - 1] == hyp[j - 1]
                if here == (diag - 1 if same else diag + big):
                    pairs.append((i - 1, j - 1))
                    i, j = i - 1, j - 1
                    continue
            if here == rows[i - start - 1][j] + big:
                pairs.append((i - 1, None))
                i -= 1
            else:
                pairs.append((None, j - 1))
                j -= 1
    pairs.extend((None, x) for x in range(j - 1, -1, -1))
    pairs.reverse()
    return pairs


def alignment(
    reference: str | Sequence[Any],
    hypothesis: str | Sequence[Any],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> list[tuple[int | None, int | None]]:
    """An optimal alignment as (reference index, hypothesis index) pairs in order.

    (i, j) is a hit or a substitution, (i, None) a deletion, (None, j) an insertion.
    Lowest cost wins, then most hits (the counts of `edit_counts`). Remaining ties
    backtrace from the end, preferring a pair, then a deletion, then an insertion.
    """
    return _pairs(_prepare(reference, tokenizer, lower), _prepare(hypothesis, tokenizer, lower))


def edit_counts(
    reference: str | Sequence[Any],
    hypothesis: str | Sequence[Any],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> EditCounts:
    ref = _prepare(reference, tokenizer, lower)
    hyp = _prepare(hypothesis, tokenizer, lower)
    n, m = len(ref), len(hyp)
    big = n + m + 1
    prev = [j * big for j in range(m + 1)]
    for i in range(1, n + 1):
        prev = _next_row(prev, ref[i - 1], hyp, i, big)
    cost = -(-prev[m] // big)
    hits = cost * big - prev[m]
    # With cost C and hits H on every best path: S = N + M - 2H - C, D = N - H - S, I = M - H - S.
    subs = n + m - 2 * hits - cost
    return EditCounts(hits, subs, n - hits - subs, m - hits - subs)


def wer(references: Sequence, hypotheses: Sequence, **kwargs: Any) -> float:
    """Corpus WER: summed counts over all pairs, then errors / reference length."""
    references, hypotheses = _source_list(references, "references"), _source_list(hypotheses, "hypotheses")
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in length")
    total = EditCounts(0, 0, 0, 0)
    for ref, hyp in zip(references, hypotheses):
        total = total + edit_counts(ref, hyp, **kwargs)
    return total.wer


@dataclass(frozen=True, slots=True)
class ClassCounts:
    ref: int  # reference tokens of the class
    hits: int
    substitutions: int  # reference tokens of the class replaced by another value
    deletions: int  # reference tokens of the class deleted
    insertions: int  # hypothesis tokens of the class inserted
    confusions: int  # substitutions into the class from a value outside it

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float | None:
        return self.errors / self.ref if self.ref else None


def class_counts(
    reference: str | Sequence[Any],
    hypothesis: str | Sequence[Any],
    classes: Mapping[str, Collection | Callable[[Any], bool]],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> dict[str, ClassCounts]:
    """Edit counts of each class of tokens, read from `alignment`.

    A class is a collection of values or a predicate, which is tested by truthiness. A token counts in
    every class that holds it.
    """
    ref = _prepare(reference, tokenizer, lower)
    hyp = _prepare(hypothesis, tokenizer, lower)
    pairs = _pairs(ref, hyp)
    out = {}
    for name, members in classes.items():
        holds = members if callable(members) else members.__contains__
        n = hits = subs = dels = ins = conf = 0
        for i, j in pairs:
            in_ref = i is not None and bool(holds(ref[i]))
            n += in_ref
            if i is None:
                ins += bool(holds(hyp[j]))
            elif j is None:
                dels += in_ref
            elif ref[i] == hyp[j]:
                hits += in_ref
            else:
                subs += in_ref
                conf += bool(holds(hyp[j])) and not in_ref
        out[name] = ClassCounts(n, hits, subs, dels, ins, conf)
    return out


@dataclass(frozen=True, slots=True)
class OracleResult:
    errors: int
    ref: int  # reference length
    path: tuple[Any, ...]  # the chosen form of each slot: a value, a tuple of values, or None for no token

    @property
    def rate(self) -> float | None:
        return self.errors / self.ref if self.ref else None


def oracle_wer(
    network: Network | Result,
    reference: str | Sequence[Any],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> OracleResult:
    """The lowest error count of any path of one output form per slot, against `reference`.

    A form is the tuple of token values of a cell (a joined token counts as the words of its
    source). The table has one row per form position and one column per reference position,
    so a form of k tokens costs k + 1 rows. Ties: the form that ranks earlier in the
    first-support order of its slot wins, from the last slot backwards.
    """
    net = network.network if isinstance(network, Result) else network
    ref = _prepare(reference, tokenizer, lower)
    errors, forms = _oracle_forms(net, ref, lower)
    path = tuple(f[0] if len(f) == 1 else f or None for f in forms)
    return OracleResult(errors, len(ref), path)


def _oracle_forms(net: Network, ref: list, lower: bool = False) -> tuple[int, list[tuple]]:
    """The oracle error count and the chosen form of each slot, as a tuple of token values."""
    n = len(ref)
    inf = math.inf
    best = [float(p) for p in range(n + 1)]  # best[p]: errors with p reference tokens consumed
    chosen: list[list[int]] = []  # chosen[slot][p]: index of the winning candidate
    origin: list[list[list[int]]] = []  # origin[slot][c][p]: reference position at which the candidate began
    forms_of: list[list[tuple]] = []
    for j in range(len(net.slots)):
        cands = _forms(net, j)
        forms_of.append(cands)
        win = [0] * (n + 1)
        top = [inf] * (n + 1)
        starts = []
        for c, values in enumerate(cands):
            if lower:
                values = tuple(v.lower() if isinstance(v, str) else v for v in values)
            row, began = _walk(best, values, ref)
            starts.append(began)
            for p in range(n + 1):
                if row[p] < top[p]:
                    top[p], win[p] = row[p], c
        best = top
        chosen.append(win)
        origin.append(starts)
    forms: list[tuple] = []
    p = n
    for j in range(len(net.slots) - 1, -1, -1):
        c = chosen[j][p]
        forms.append(forms_of[j][c])
        p = origin[j][c][p]
    forms.reverse()
    return int(best[n]), forms


def _forms(net: Network, j: int) -> list[tuple]:
    """The distinct output forms of slot j, in first-support order."""
    from pyrover.policies import _own_words  # policies imports align, which imports this module

    forms: dict[tuple, None] = {}
    for s in net.order:
        forms[tuple(t.value for t in _own_words(net.tokens(j, s)))] = None
    return list(forms)


def _walk(start: list[float], values: tuple, ref: list) -> tuple[list[float], list[int]]:
    """Rows of one candidate. `start[p]` is the cost of entering at reference position p.
    Returns the cost at the end of the candidate for each position, and the entry position of that cost."""
    n = len(ref)
    cost = list(start)
    began = list(range(n + 1))
    for p in range(1, n + 1):  # reference tokens deleted before the first value
        if cost[p - 1] + 1 < cost[p]:
            cost[p], began[p] = cost[p - 1] + 1, began[p - 1]
    for v in values:
        new = [0.0] * (n + 1)
        new_began = [0] * (n + 1)
        new[0], new_began[0] = cost[0] + 1, began[0]  # insertion of v
        for p in range(1, n + 1):
            low, src = cost[p - 1] + (v != ref[p - 1]), began[p - 1]
            if cost[p] + 1 < low:
                low, src = cost[p] + 1, began[p]
            if new[p - 1] + 1 < low:
                low, src = new[p - 1] + 1, new_began[p - 1]
            new[p], new_began[p] = low, src
        cost, began = new, new_began
    return cost, began
