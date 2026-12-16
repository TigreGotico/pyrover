"""Edit counts and word error rate over plain sequences."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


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


def _prepare(seq: str | Sequence[Any], tokenizer: Callable[[str], list], lower: bool) -> list:
    items = tokenizer(seq) if isinstance(seq, str) else list(seq)
    if lower:
        items = [x.lower() if isinstance(x, str) else x for x in items]
    return items


def alignment(
    reference: str | Sequence[Any],
    hypothesis: str | Sequence[Any],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> list[tuple[str, int | None, int | None]]:
    """(operation, ref index, hyp index) triples in order; operation is "hit", "sub", "del" or "ins".

    Lowest cost wins, then most hits; remaining ties backtrace from the end
    preferring diagonal, then deletion, then insertion.
    """
    ref = _prepare(reference, tokenizer, lower)
    hyp = _prepare(hypothesis, tokenizer, lower)
    n, m = len(ref), len(hyp)
    # table[i][j] = (cost, -hits) for ref[:i] against hyp[:j]
    table = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        table[i][0] = (i, 0)
    for j in range(1, m + 1):
        table[0][j] = (j, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            pc, ph = table[i - 1][j - 1]
            diag = (pc, ph - 1) if ref[i - 1] == hyp[j - 1] else (pc + 1, ph)
            dc, dh = table[i - 1][j]
            ic, ih = table[i][j - 1]
            table[i][j] = min(diag, (dc + 1, dh), (ic + 1, ih))

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i or j:
        cost, hits = table[i][j]
        if i and j:
            pc, ph = table[i - 1][j - 1]
            same = ref[i - 1] == hyp[j - 1]
            if (pc, ph - 1) == (cost, hits) and same:
                ops.append(("hit", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
            if (pc + 1, ph) == (cost, hits) and not same:
                ops.append(("sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i and (table[i - 1][j][0] + 1, table[i - 1][j][1]) == (cost, hits):
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def edit_counts(
    reference: str | Sequence[Any],
    hypothesis: str | Sequence[Any],
    *,
    tokenizer: Callable[[str], list] = str.split,
    lower: bool = False,
) -> EditCounts:
    kinds = [op for op, _, _ in alignment(reference, hypothesis, tokenizer=tokenizer, lower=lower)]
    return EditCounts(kinds.count("hit"), kinds.count("sub"), kinds.count("del"), kinds.count("ins"))


def wer(references: Sequence, hypotheses: Sequence, **kwargs: Any) -> float:
    """Corpus WER: summed counts over all pairs, then errors / reference length."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in length")
    total = EditCounts(0, 0, 0, 0)
    for ref, hyp in zip(references, hypotheses):
        total = total + edit_counts(ref, hyp, **kwargs)
    return total.wer
