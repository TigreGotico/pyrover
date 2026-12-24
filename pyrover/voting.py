from __future__ import annotations

import math
import sys
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from pyrover.edits import edit_distance
from pyrover.network import Network, Slot, Span
from pyrover.tokens import _is_number, _plain

__all__ = [
    "AcousticVoter",
    "Candidate",
    "ConfidenceVoter",
    "FrequencyVoter",
    "MinRiskVoter",
    "SystemWeightedConfidenceVoter",
    "Voter",
    "build_candidates",
    "form",
    "rank",
    "total_weight",
]


@dataclass(slots=True)
class Candidate:
    key: Hashable
    weight: float  # summed source weight
    sources: tuple[int, ...]  # supporters, in merge order
    score: float = 0.0
    vote_weight: float | None = None  # support: `weight`, times the voter's `null_penalty` for null

    def __post_init__(self):
        if self.vote_weight is None:
            self.vote_weight = self.weight


def form(key: Hashable) -> str:
    if key is None:
        return ""
    if isinstance(key, Span):
        return " ".join(str(v) for v in key)
    return str(key)


def build_candidates(slot: Slot, net: Network) -> list[Candidate]:
    """One candidate per key of the slot, in first-support order."""
    supporters: dict[Hashable, list[int]] = {}
    for s in net.order:
        if s not in slot.cells:
            continue
        key = net.key(net.values_of(s, slot.cells[s]))
        supporters.setdefault(key, []).append(s)
    return [Candidate(key, weight, tuple(supporters[key])) for key, weight in slot.weights.items()]


def rank(candidates: list[Candidate], tie_break: tuple[str, ...], net: Network) -> list[Candidate]:
    """Sort by the tie chain (contract 5.3). The chain always ends with `order`, then `text`."""
    position = {s: i for i, s in enumerate(net.order)}
    keys = {
        "score": lambda c: -c.score,
        "weight": lambda c: -c.weight,
        "vote_weight": lambda c: -c.vote_weight,
        "order": lambda c: position[c.sources[0]] if c.sources else len(position),
        "length": lambda c: -len(form(c.key)),
        "text": lambda c: form(c.key),
        "text_desc": lambda c: [-ord(ch) for ch in form(c.key)] + [1],
    }
    chain = [*tie_break, *(k for k in ("order", "text") if k not in tie_break)]
    unknown = [k for k in chain if k not in keys]
    if unknown:
        raise ValueError(f"unknown tie_break key {unknown[0]!r}; allowed: {', '.join(keys)}")
    return sorted(candidates, key=lambda c: tuple(keys[k](c) for k in chain))


class Voter:
    tie_break: tuple[str, ...] = ("score", "weight", "order")

    def __init__(self, tie_break: tuple[str, ...] | None = None):
        if isinstance(tie_break, str):
            raise TypeError(f"tie_break is a sequence of keys, got the text {tie_break!r}")
        if tie_break is not None:
            self.tie_break = tuple(tie_break)

    def score(self, candidates: list[Candidate], slot: Slot, net: Network) -> None:
        raise NotImplementedError


TIE = 1e-12  # relative: two float results that differ by less differ by their rounding only


def _add(values) -> float:
    """Add floats one by one: the same bits on every Python version (`sum` is compensated since 3.12)."""
    total = 0  # as sum(): no terms give the int 0
    for v in values:
        total += v
    return total


def _check_null_penalty(null_penalty) -> None:
    if not (_is_number(null_penalty) and null_penalty >= 0):
        raise ValueError(f"null_penalty must be a finite number, 0 or greater, got {null_penalty!r}")


def total_weight(net: Network) -> float:
    return _add(net.weight(s) for s in net.order)


class FrequencyVoter(Voter):
    def __init__(self, null_penalty: float = 1.0, tie_break=None):
        super().__init__(tie_break)
        _check_null_penalty(null_penalty)
        self.null_penalty = null_penalty

    def vote_weight(self, candidate: Candidate, slot: Slot, net: Network) -> float:
        """The weight that the candidate votes with. A subclass can change it."""
        return candidate.weight * (self.null_penalty if candidate.key is None else 1.0)

    def score(self, candidates, slot, net):
        total = total_weight(net)
        for c in candidates:
            c.vote_weight = self.vote_weight(c, slot, net)
            c.score = c.vote_weight / total


class _MissingConfidence(ValueError):
    """A token has no confidence and there is no default. `source` counts from 0; `name` is its `Hypothesis.source`."""

    def __init__(self, source: int, name: str):
        who = f"source {source} ({name!r})" if name else f"source {source}"
        super().__init__(f"{who} has a token without confidence and default_conf is None: give default_conf=VALUE")
        self.name = name


def cell_conf(
    net: Network, slot: Slot, source: int, null_conf: float, default_conf: float | None
) -> float:
    """Contract 5.4: mean token confidence of the cell, `null_conf` for a null cell."""
    indexes = slot.cells[source]
    if not indexes:
        return null_conf
    confs = []
    for i in indexes:
        t = net.sources[source].tokens[i]
        if t.conf is None:
            if default_conf is None:
                raise _MissingConfidence(source, net.sources[source].source)
            confs.append(default_conf)
        else:
            confs.append(t.conf)
    return _add(confs) / len(confs)


TINY_WEIGHT = sys.float_info.min / sys.float_info.epsilon  # below it, a float product with a confidence can lose digits


class ConfidenceVoter(Voter):
    """Fiscus 1997: Score(w) = alpha * N(w) / Ns + (1 - alpha) * C(w).

    C(w) is the mean ("avg") or the largest ("max") confidence of w. "share" is the `avgconf` of SCTK `rover`:
    the confidence of w divided by the confidence of all cells of the slot, 0 when that sum is 0."""

    def __init__(
        self,
        mode: str = "avg",
        alpha: float = 1.0,
        null_conf: float = 0.0,
        null_conf_mode: str = "fixed",
        default_conf: float | None = None,
        tie_break=None,
    ):
        super().__init__(tie_break)
        if mode not in ("avg", "max", "share"):
            raise ValueError(f"mode must be 'avg', 'max' or 'share', got {mode!r}")
        if null_conf_mode not in ("fixed", "fraction"):
            raise ValueError(f"null_conf_mode must be 'fixed' or 'fraction', got {null_conf_mode!r}")
        if not (_is_number(alpha) and 0 <= alpha <= 1):
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
        if not _is_number(null_conf):
            raise ValueError(f"null_conf must be a finite number, got {null_conf!r}")
        if default_conf is not None and not _is_number(default_conf):
            raise ValueError(f"default_conf must be None or a finite number, got {default_conf!r}")
        self.mode = mode
        self.alpha = alpha
        self.null_conf = _plain(null_conf)
        self.null_conf_mode = null_conf_mode
        self.default_conf = None if default_conf is None else _plain(default_conf)

    def score(self, candidates, slot, net):
        total = total_weight(net)
        confs = [0.0] * len(candidates) if self.alpha == 1.0 else [self._conf(c, slot, net, total) for c in candidates]
        if self.mode == "share":
            slot_conf = _add(confs)
            confs = [x / slot_conf if slot_conf > 0 else 0.0 for x in confs]
            if not all(_is_number(x) for x in confs):
                raise ValueError("the positive and negative confidences of a slot cancel: a share is too large for a float")
        for c, conf in zip(candidates, confs):
            c.score = self.alpha * (c.weight / total) + (1 - self.alpha) * conf

    def _conf(self, c, slot, net, total):
        """The mean or the largest confidence of the candidate; its weighted sum in the mode "share"."""
        if c.key is None and self.null_conf_mode == "fraction":
            fraction = c.weight / total
            if self.mode != "share":
                return fraction
            weights, confs = [c.weight], [fraction]
        else:
            weights = [net.weight(s) for s in c.sources]
            confs = [cell_conf(net, slot, s, self.null_conf, self.default_conf) for s in c.sources]
        if self.mode == "max":
            return max(confs)
        weight = c.weight
        if any(net.weight(s) < TINY_WEIGHT for s in net.order):
            weights, confs = [Fraction(w) for w in weights], [Fraction(x) for x in confs]
            weight = sum(weights)
        weighted = _add(w * x for w, x in zip(weights, confs))
        return weighted if self.mode == "share" else weighted / weight


class SystemWeightedConfidenceVoter(ConfidenceVoter):
    """Hoffmeister et al. 2006, Eq. 2: score(w) = 1/L * sum_l [alpha * delta(w, w_l) + (1 - alpha) * lambda_l * conf_l(w)].

    `system_weights` holds lambda_l, one for each source index. conf_l(w) is 0 when source l does not have w, and
    `null_conf` for the null word of a source that has a null cell."""

    def __init__(
        self,
        system_weights: Sequence[float],
        alpha: float,
        null_conf: float,
        default_conf: float | None = None,
        tie_break=None,
    ):
        super().__init__("avg", alpha, null_conf, default_conf=default_conf, tie_break=tie_break)
        system_weights = tuple(system_weights)
        if not all(_is_number(x) and x >= 0 for x in system_weights):
            raise ValueError(f"system_weights must be finite numbers, 0 or greater, got {system_weights!r}")
        self.system_weights = tuple(_plain(x) for x in system_weights)

    def score(self, candidates, slot, net):
        if len(self.system_weights) != len(net.sources):
            raise ValueError(f"{len(self.system_weights)} system weights for {len(net.sources)} sources")
        super().score(candidates, slot, net)

    def _conf(self, c, slot, net, total):
        """The sum over all sources, so a source without the candidate lowers it."""
        return _add(
            net.weight(s) * self.system_weights[s] * cell_conf(net, slot, s, self.null_conf, self.default_conf)
            for s in c.sources
        ) / total


class MinRiskVoter(Voter):
    """The candidate with the lowest expected distance to the other candidates.

    `join` joins the values of a `Span` key for the distance.
    """

    tie_break = ("score", "vote_weight", "length", "text")

    def __init__(
        self,
        mbr: float = 0.5,
        null_penalty: float = 0.8,
        distance: Callable[[str, str], float] | None = None,
        tie_break=None,
        join: str = " ",
    ):
        super().__init__(tie_break)
        if not 0 <= mbr <= 1:
            raise ValueError(f"mbr must be in [0, 1], got {mbr}")
        _check_null_penalty(null_penalty)
        self.mbr = mbr
        self.null_penalty = null_penalty
        self.distance = distance or edit_distance
        self.join = join

    def vote_weight(self, candidate: Candidate, slot: Slot, net: Network) -> float:
        """The weight that the candidate votes with in the risk and the tie key. A subclass can change it."""
        return candidate.weight * (self.null_penalty if candidate.key is None else 1.0)

    def score(self, candidates, slot, net):
        for c in candidates:
            c.vote_weight = self.vote_weight(c, slot, net)
        weight = [c.vote_weight for c in candidates]
        forms = [self.join.join(str(v) for v in c.key) if isinstance(c.key, Span) else form(c.key) for c in candidates]
        for a, c in enumerate(candidates):
            risk = _add(
                weight[b] * ((1 - self.mbr) + self.mbr * self.distance(forms[a], forms[b]))
                for b in range(len(candidates))
                if b != a
            )
            c.score = -risk


def softmax(scores: Sequence[float], temperature: float) -> list[float]:
    top = max(scores)
    exps = [math.exp((x - top) / temperature) for x in scores]
    total = _add(exps)
    return [x / total for x in exps]


class AcousticVoter(Voter):
    """The vote share mixed with an outside score of each candidate in one window of the input (for speech: the
    log-likelihood ratio of a forced alignment of the window with that candidate, against a free phone loop).

    `scorer(candidates, slot, net)` returns one score per candidate (higher is better), or `None` when it cannot
    score the slot. A list of another length raises `ValueError`. The scores of one slot must come from the same
    window, so that they compare.

    score(k) = alpha * W(k) / W + (1 - alpha) * softmax(score / temperature)(k)

    A slot falls back to the plain share when the scorer gives `None` (for the slot or for one candidate), when a
    score is NaN or positive infinity, when all scores are negative infinity, or when the best outside score leads
    the second by less than `margin`. One negative-infinity score remains usable and gets zero acoustic weight when
    another score is finite. With `null_first`, the slot also falls back when no word has a finite score. The null
    candidate is then decided first: null against the best word, by the same mix over two classes (the null keeps
    its own share, the word share is the share of all words); the words are then ranked among themselves, and the best word gets the score of the word
    class. The candidate scores are ranking scores and do not sum to 1."""

    def __init__(
        self,
        scorer: Callable[[list[Candidate], Slot, Network], Sequence[float | None] | None],
        alpha: float = 0.5,
        temperature: float = 1.0,
        margin: float = 0.0,
        null_first: bool = False,
        tie_break=None,
    ):
        super().__init__(tie_break)
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be finite and greater than 0, got {temperature}")
        if not math.isfinite(margin) or margin < 0:
            raise ValueError(f"margin must be finite and 0 or greater, got {margin}")
        self.scorer = scorer
        self.alpha = alpha
        self.temperature = temperature
        self.margin = margin
        self.null_first = null_first

    def score(self, candidates, slot, net):
        total = total_weight(net)
        shares = [c.weight / total for c in candidates]
        for c, share in zip(candidates, shares):
            c.score = share
        if len(candidates) < 2 or self.alpha == 1.0:
            return
        outside = self.scorer(candidates, slot, net)
        if outside is None:
            return
        if len(outside) != len(candidates):
            raise ValueError("scorer must return one score per candidate")
        if any(x is None for x in outside):
            return
        if any(math.isnan(x) or x == math.inf for x in outside):
            return
        if max(outside) == -math.inf:
            return
        top = sorted(outside, reverse=True)
        if top[0] - top[1] < self.margin:
            return
        words = [i for i, c in enumerate(candidates) if c.key is not None]
        nulls = [i for i, c in enumerate(candidates) if c.key is None]
        if not (self.null_first and nulls and words):
            for c, share, p in zip(candidates, shares, softmax(outside, self.temperature)):
                c.score = self.alpha * share + (1 - self.alpha) * p
            return
        if max(outside[i] for i in words) == -math.inf:
            return
        null = nulls[0]
        best = max(words, key=lambda i: outside[i])
        p_word = softmax([outside[best], outside[null]], self.temperature)[0]
        share_word = _add(shares[i] for i in words)
        word_class = self.alpha * share_word + (1 - self.alpha) * p_word
        candidates[null].score = self.alpha * shares[null] + (1 - self.alpha) * (1 - p_word)
        within = softmax([outside[i] for i in words], self.temperature)
        if share_word < sys.float_info.min:  # the shares have lost digits, or are all 0
            exact = [sum(Fraction(net.weight(s)) for s in c.sources) for c in candidates]
            total = sum(exact[i] for i in words)
            shares, share_word = [float(w / total) if i in words else 0.0 for i, w in enumerate(exact)], 1.0
        mixed = [self.alpha * shares[i] / share_word + (1 - self.alpha) * p for i, p in zip(words, within)]
        top_mixed = max(mixed)
        for i, m in zip(words, mixed):
            candidates[i].score = word_class * m / top_mixed
