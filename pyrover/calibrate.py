"""Confidence measures (NCE, ECE) and calibration of word confidences."""
from __future__ import annotations

import copy
import dataclasses
import math
from bisect import bisect_left
from collections.abc import Callable, Sequence
from typing import Any

from pyrover.metrics import alignment
from pyrover.tokens import Hypothesis, Token, _is_number, _item_lists, _plain, _refuse_unordered, _source_list

__all__ = ["Calibrate", "HistogramBinning", "PlattScaling", "carry", "ece", "nce", "word_labels"]

FLOOR = 1e-7  # sclite clamps a confidence to [FLOOR, 1 - FLOOR]
CEILING = 1 - FLOOR


def _values(seq: Any, tokenizer: Callable[[str], list]) -> list:
    if isinstance(seq, str):
        return list(tokenizer(seq))
    tokens = seq.tokens if isinstance(seq, Hypothesis) else seq
    return [t.value if isinstance(t, Token) else t for t in tokens]


def word_labels(reference, hypothesis, *, tokenizer: Callable[[str], list] = str.split) -> list[int]:
    """Per hypothesis token: 1 for a hit, 0 for a substitution or an insertion, in the alignment of `alignment`."""
    _refuse_unordered(reference, "the reference")
    _refuse_unordered(hypothesis, "the hypothesis")
    ref = _values(reference, tokenizer)
    hyp = _values(hypothesis, tokenizer)
    labels = [0] * len(hyp)
    for i, j in alignment(ref, hyp):
        if i is not None and j is not None and ref[i] == hyp[j]:
            labels[j] = 1
    return labels


def _check(confidences: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[int]]:
    """The confidences and the labels as Python numbers: a sum in a narrow type would round or wrap."""
    if len(confidences) != len(labels):
        raise ValueError(f"{len(confidences)} confidences for {len(labels)} labels")
    for c in confidences:
        if not (_is_number(c) and 0 <= c <= 1):
            raise ValueError(f"a confidence must be a number in 0 to 1, got {c!r}")
    for y in labels:
        if y not in (0, 1):
            raise ValueError(f"a label must be 0 or 1, got {y!r}")
    return [_plain(c) for c in confidences], [int(y) for y in labels]


def _check_fit(confidences: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[int]]:
    confidences, labels = _check(confidences, labels)
    if not labels:
        raise ValueError("fit needs at least one word")
    return confidences, labels


def _check_bins(bins) -> None:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be an integer of at least 1, got {bins!r}")


def _clamp(c: float) -> float:
    return min(max(c, FLOOR), CEILING)


def nce(confidences: Sequence[float], labels: Sequence[int]) -> float | None:
    """Normalised cross entropy as computed by `compute_SCORE_nce` of NIST sclite, in bits.

    NCE = (H(C) + sum over hits of log2 c + sum over errors of log2 (1 - c)) / H(C),
    H(C) = -(n log2 p + (N - n) log2 (1 - p)), n hits among N words, p = n / N.
    The result is 1 for a perfect confidence, 0 for the constant p, below 0 for a worse one.
    Returns None when H(C) is 0 (no hit, no error or no word): sclite divides by 0 there.
    Unlike sclite, which only counts and warns, a confidence outside 0 to 1 raises ValueError."""
    confidences, labels = _check(confidences, labels)
    n_words = len(labels)
    hits = sum(labels)
    if hits in (0, n_words):
        return None
    p = hits / n_words
    entropy = -(hits * math.log2(p) + (n_words - hits) * math.log2(1 - p))
    total = math.fsum(
        math.log2(_clamp(c)) if y else math.log2(1 - _clamp(c)) for c, y in zip(confidences, labels)
    )
    return (entropy + total) / entropy


def ece(confidences: Sequence[float], labels: Sequence[int], bins: int = 15) -> float:
    """Expected calibration error (Guo et al. 2017, Eq. 3) with `bins` equal-width bins.

    The bin m holds the confidences in ((m - 1) / M, m / M], with the float m / M as upper edge;
    a confidence of 0 is in the first bin. acc is the share of hits in a bin and conf the mean confidence."""
    confidences, labels = _check(confidences, labels)
    _check_bins(bins)
    if not labels:
        raise ValueError("ece needs at least one word")
    edges = [m / bins for m in range(1, bins + 1)]
    hits = [0] * bins
    sums: list[list[float]] = [[] for _ in range(bins)]
    for c, y in zip(confidences, labels):
        m = bisect_left(edges, c)
        hits[m] += y
        sums[m].append(c)
    return math.fsum(abs(h - math.fsum(s)) for h, s in zip(hits, sums)) / len(labels)


class HistogramBinning:
    """Zadrozny and Elkan 2001, section 2.5: equal-size bins over the sorted scores; a score gets the share of hits of its bin."""

    def __init__(self, bins: int = 10):
        _check_bins(bins)
        self.bins = bins
        self.boundaries: list[float] = []
        self.shares: list[float] = []

    def fit(self, confidences: Sequence[float], labels: Sequence[int]) -> HistogramBinning:
        confidences, labels = _check_fit(confidences, labels)
        order = sorted(range(len(labels)), key=lambda i: confidences[i])
        groups = min(self.bins, len(order))
        size, extra = divmod(len(order), groups)
        self.boundaries, self.shares = [], []
        start = cut = 0
        for g in range(groups):
            cut += size + (g < extra)
            stop = cut
            # equal confidences share one bin: a cut inside a run of ties moves to the end of the run
            while stop < len(order) and confidences[order[stop]] == confidences[order[stop - 1]]:
                stop += 1
            if stop <= start:
                continue
            members = order[start:stop]
            self.boundaries.append(confidences[members[-1]])
            self.shares.append(sum(labels[i] for i in members) / len(members))
            start = stop
        return self

    def __call__(self, conf: float) -> float:
        return self.shares[min(bisect_left(self.boundaries, _plain(conf)), len(self.shares) - 1)]


def _softplus_terms(z: float, t: float) -> float:
    """-(t log p + (1 - t) log (1 - p)) for p = 1 / (1 + exp z): Eq. 5 and 6 of Lin, Lin and Weng 2007."""
    if z >= 0:
        return t * z + math.log1p(math.exp(-z))
    return (t - 1) * z + math.log1p(math.exp(z))


def _sigmoid(z: float) -> tuple[float, float]:
    """(p, 1 - p) for p = 1 / (1 + exp z), without cancellation."""
    if z >= 0:
        e = math.exp(-z)
        return e / (1 + e), 1 / (1 + e)
    e = math.exp(z)
    return 1 / (1 + e), e / (1 + e)


class PlattScaling:
    """A sigmoid P(1) = 1 / (1 + exp(A f + B)) of a feature f of the confidence c.

    The form is Platt's, as written by Lin, Lin and Weng 2007 (Eq. 1 and 2); A and B come from their
    Newton method with backtracking line search (Algorithm 1, Appendix C). `on="logit"` uses
    f = log(c / (1 - c)) with c clamped as in sclite, so A = -1 and B = 0 leave a calibrated score as it is;
    `on="conf"` uses f = c. The choice of f is pyrover's."""

    MAX_ITER = 100
    MIN_STEP = 1e-10
    SIGMA = 1e-12
    TOLERANCE = 1e-10  # on both gradient components; Lin et al. stop at 1e-5

    def __init__(self, on: str = "logit"):
        if on not in ("logit", "conf"):
            raise ValueError(f"on must be 'logit' or 'conf', got {on!r}")
        self.on = on
        self.a: float | None = None
        self.b: float | None = None
        self.history: list[float] = []

    def _feature(self, c: float) -> float:
        if self.on == "conf":
            return c
        c = _clamp(c)
        return math.log(c / (1 - c))

    def fit(self, confidences: Sequence[float], labels: Sequence[int]) -> PlattScaling:
        confidences, labels = _check_fit(confidences, labels)
        f = [self._feature(c) for c in confidences]
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        hi, lo = (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2)
        t = [hi if y else lo for y in labels]

        def objective(a: float, b: float) -> float:
            return math.fsum(_softplus_terms(a * fi + b, ti) for fi, ti in zip(f, t))

        a, b = 0.0, math.log((n_neg + 1) / (n_pos + 1))
        value = objective(a, b)
        self.history = [value]
        for _ in range(self.MAX_ITER):
            h11 = h22 = self.SIGMA
            h21 = g1 = g2 = 0.0
            for fi, ti in zip(f, t):
                p, q = _sigmoid(a * fi + b)
                d2 = p * q
                h11 += fi * fi * d2
                h22 += d2
                h21 += fi * d2
                g1 += fi * (ti - p)
                g2 += ti - p
            if abs(g1) < self.TOLERANCE and abs(g2) < self.TOLERANCE:
                break
            det = h11 * h22 - h21 * h21
            da = -(h22 * g1 - h21 * g2) / det
            db = -(-h21 * g1 + h11 * g2) / det
            slope = g1 * da + g2 * db
            step = 1.0
            while step >= self.MIN_STEP:
                new_a, new_b = a + step * da, b + step * db
                new_value = objective(new_a, new_b)
                if new_value < value + 0.0001 * step * slope:
                    a, b, value = new_a, new_b, new_value
                    self.history.append(value)
                    break
                step /= 2
            else:
                break
        self.a, self.b = a, b
        return self

    def __call__(self, conf: float) -> float:
        return _sigmoid(self.a * self._feature(_plain(conf)) + self.b)[0]


class Calibrate:
    """One calibrator for each source, fitted on items with a reference.

    `calibrator` is a `HistogramBinning` (the default), a `PlattScaling`, or an object with the same `fit` and call.
    `fit` leaves it as it is: `calibrators[i]` is a copy, fitted on the tokens of source i that have `conf`, or None
    when it has none. `report[i]` holds NCE and ECE before and after on the data of `fit` (in-sample), or None."""

    def __init__(self, calibrator: HistogramBinning | PlattScaling | None = None):
        if isinstance(calibrator, (str, type)):
            raise TypeError(f"calibrator is an object such as HistogramBinning() or PlattScaling(), got {calibrator!r}")
        self.calibrator = HistogramBinning() if calibrator is None else calibrator
        self.calibrators: list[HistogramBinning | PlattScaling | None] | None = None
        self.report: list[dict | None] | None = None

    def fit(self, hyps_list, references, *, tokenizer: Callable[[str], list] = str.split) -> Calibrate:
        """`hyps_list[j]` holds the sources of item j and `references[j]` its reference."""
        items = [[Hypothesis.of(h) for h in hyps] for hyps in _item_lists(hyps_list)]
        references = _source_list(references, "references")
        if len(references) != len(items):
            raise ValueError(f"{len(references)} references for {len(items)} items")
        if not items:
            raise ValueError("hyps_list is empty")
        count = len(items[0])
        for j, hyps in enumerate(items):
            if len(hyps) != count:
                raise ValueError(f"item {j} has {len(hyps)} sources, item 0 has {count}")
        confs: list[list[float]] = [[] for _ in range(count)]
        labels: list[list[int]] = [[] for _ in range(count)]
        for reference, hyps in zip(references, items):
            for i, hyp in enumerate(hyps):
                for token, label in zip(hyp.tokens, word_labels(reference, hyp, tokenizer=tokenizer)):
                    if token.conf is not None:
                        confs[i].append(token.conf)
                        labels[i].append(label)
        calibrators, report = [], []
        for c, y in zip(confs, labels):
            if not c:
                calibrators.append(None)
                report.append(None)
                continue
            fitted = copy.deepcopy(self.calibrator).fit(c, y)
            after = [fitted(x) for x in c]
            calibrators.append(fitted)
            report.append(
                {
                    "n": len(c),
                    "nce_before": nce(c, y),
                    "nce_after": nce(after, y),
                    "ece_before": ece(c, y),
                    "ece_after": ece(after, y),
                }
            )
        self.calibrators, self.report = calibrators, report
        return self

    def apply(self, hyps) -> list[Hypothesis]:
        """New hypotheses with calibrated `conf`. A token without `conf` and a source without calibrator stay as they are."""
        if self.calibrators is None:
            raise ValueError("call fit() first")
        hyps = [Hypothesis.of(h) for h in _source_list(hyps)]
        if len(hyps) != len(self.calibrators):
            raise ValueError(f"{len(hyps)} sources, but {len(self.calibrators)} at fit")
        out = []
        for hyp, calibrator in zip(hyps, self.calibrators):
            if calibrator is None:
                out.append(hyp)
                continue
            tokens = tuple(
                t if t.conf is None else dataclasses.replace(t, conf=calibrator(t.conf)) for t in hyp.tokens
            )
            out.append(dataclasses.replace(hyp, tokens=tokens))
        return out


def carry(source, target, *, default: float | None = 0.0) -> Hypothesis:
    """`target` with the `conf` of the equal aligned tokens of `source`; every other token gets `default`.

    The alignment is `alignment` on the token values, `source` as the reference. A token keeps its value,
    times and meta. The result has the source name and weight of `target` if it is a `Hypothesis`, else of `source`."""
    if default is not None and not (_is_number(default) and 0 <= default <= 1):
        raise ValueError(f"default must be None or a number in 0 to 1, got {default!r}")
    src = Hypothesis.of(source)
    tgt = Hypothesis.of(target)
    if not isinstance(target, Hypothesis):
        tgt = dataclasses.replace(tgt, source=src.source, weight=src.weight)
    from_values = [t.value for t in src.tokens]
    confs = [default] * len(tgt.tokens)
    for i, j in alignment(from_values, [t.value for t in tgt.tokens]):
        if i is not None and j is not None and from_values[i] == tgt.tokens[j].value:
            confs[j] = src.tokens[i].conf
    tokens = tuple(dataclasses.replace(t, conf=c) for t, c in zip(tgt.tokens, confs))
    return dataclasses.replace(tgt, tokens=tokens)
