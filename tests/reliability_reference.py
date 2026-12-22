"""Frozen copy of `_posterior` and `_em` of pyrover.reliability before the worker keys, with patterns of one cell for
each source (None for a silent source); the differential tests compare the sparse code against it."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

CLIP = 1e-6
from pyrover.voting import _add


def posterior(
    given: Sequence[int | None], p: Sequence[float], labels: int, label_p: Sequence[Sequence[float]] | None = None
) -> tuple[list[float], float]:
    """Eq. 14 of Zhang et al. 2016 for one slot.

    `given[i]` is the label that source i gave, or None when it has no cell. The labels given are
    0 to c - 1. The slot has k = max(labels, c) labels in all; the other k - c labels were given by nobody.
    `p[i]` is the accuracy of source i. `label_p[l][i]`, when given, replaces it for the label l that a source gave;
    `p` stays the accuracy for the labels that nobody gave.
    Returns q for the c labels, and the log of the mean over the k labels of the product of the
    likelihoods of the sources."""
    c = max(g for g in given if g is not None) + 1
    k = max(labels, c)
    present = [i for i, g in enumerate(given) if g is not None]
    label_p = label_p or [p] * c

    def wrong(q: Sequence[float]) -> dict[int, float]:
        return {i: math.log((1 - q[i]) / (k - 1)) for i in present}

    miss_of_nobody = wrong(p)
    scores = []
    for label, q in enumerate(label_p):
        miss = miss_of_nobody if q is p else wrong(q)
        scores.append(math.fsum(math.log(q[i]) if given[i] == label else miss[i] for i in present))
    nobody = math.fsum(miss_of_nobody.values())
    top = max(*scores, nobody)
    weights = [math.exp(s - top) for s in scores]
    total = _add(weights) + (k - c) * math.exp(nobody - top)
    return [w / total for w in weights], top + math.log(total) - math.log(k)


def em(counts: Counter, m: int, labels: int, max_iter: int, tol: float):
    """EM over slot patterns: M step first, from the vote shares (Dawid and Skene 1979, Eq. 3.1), then E step.

    A pattern is the tuple of the labels of the sources, None for a silent source. Returns the accuracies,
    the number of rounds, whether the largest change of an accuracy fell to `tol`, and the log-likelihood."""
    items = list(counts.items())
    slots = [sum(n for pattern, n in items if pattern[i] is not None) for i in range(m)]
    for i, n in enumerate(slots):
        if n == 0:
            raise ValueError(f"source {i} has no cell in any slot")
    q = []
    for pattern, _ in items:
        given = [g for g in pattern if g is not None]
        q.append([given.count(label) / len(given) for label in range(max(given) + 1)])
    previous = None
    for iteration in range(1, max_iter + 1):
        p = [
            min(max(math.fsum(n * qj[pattern[i]] for (pattern, n), qj in zip(items, q) if pattern[i] is not None) / slots[i], CLIP), 1 - CLIP)
            for i in range(m)
        ]
        posteriors = [posterior(pattern, p, labels) for pattern, _ in items]
        q = [qj for qj, _ in posteriors]
        log_likelihood = math.fsum(n * ll for (_, n), (_, ll) in zip(items, posteriors))
        if previous is not None and max(abs(a - b) for a, b in zip(p, previous)) <= tol:
            return p, iteration, True, log_likelihood
        previous = p
    return p, max_iter, False, log_likelihood
