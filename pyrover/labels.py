from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

from pyrover.align import PositionalAligner
from pyrover.network import Network
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import _is_number, _source_list
from pyrover.voting import Candidate, Voter, _add

SCHEMES = ("majority", "tot_precision", "tag_precision", "precision_recall")
TIES = ("accuracy", "order")


@dataclass(frozen=True, slots=True)
class LabelQualities:
    """The quality of each source, from a set with references.

    `accuracy[i]` is Prec(T_i), the share of the tokens that source i labels right.
    `precision[i][tag]` is Prec(T_i, tag) and `recall[i][tag]` is Rec(T_i, tag). A tag that a mapping lacks
    takes `accuracy[i]`: with no tag in view, precision and recall are equal (van Halteren et al. 2001, p. 203)."""

    accuracy: tuple[float, ...]
    precision: tuple[Mapping[Hashable, float], ...]
    recall: tuple[Mapping[Hashable, float], ...]

    def __post_init__(self):
        object.__setattr__(self, "accuracy", tuple(self.accuracy))
        object.__setattr__(self, "precision", tuple(self.precision))
        object.__setattr__(self, "recall", tuple(self.recall))
        if not self.accuracy:
            raise ValueError("qualities need at least one source")
        if not len(self.accuracy) == len(self.precision) == len(self.recall):
            raise ValueError(
                f"accuracy, precision and recall differ in length: "
                f"{len(self.accuracy)}, {len(self.precision)}, {len(self.recall)}"
            )
        values = [*self.accuracy, *(v for row in (*self.precision, *self.recall) for v in row.values())]
        for v in values:
            if not _is_number(v) or not 0 <= v <= 1:
                raise ValueError(f"a quality must be a number in [0, 1], got {v!r}")


class LabelVoter(Voter):
    """V(tag, token) of van Halteren et al. 2001, Figure 1, summed over the sources of the slot.

    Needs a network of single-token cells with no null candidate, as `PositionalAligner` builds."""

    tie_break = ("score", "order")

    def __init__(self, scheme: str = "majority", qualities: LabelQualities | None = None, tie_break=None):
        super().__init__(tie_break)
        if scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {scheme!r}; allowed: {', '.join(SCHEMES)}")
        self.scheme = scheme
        self.qualities = qualities

    def score(self, candidates: list[Candidate], slot, net: Network) -> None:
        m = len(net.sources)
        if any(len(cell) != 1 for cell in slot.cells.values()):
            raise ValueError("LabelVoter needs one single-token cell for each source in every slot")
        q = self.qualities
        if self.scheme != "majority":
            if q is None:
                raise ValueError("call fit() first or give qualities")
            if len(q.accuracy) != m:
                raise ValueError(f"qualities for {len(q.accuracy)} sources, {m} sources given")
        for c in candidates:
            c.score = _add(self._term(c, i, q) for i in range(m))

    def _term(self, c: Candidate, i: int, q: LabelQualities | None) -> float:
        tag = c.key
        proposed = i in c.sources
        if self.scheme == "majority":
            return 1.0 if proposed else 0.0
        if self.scheme == "tot_precision":
            return q.accuracy[i] if proposed else 0.0
        if proposed:
            return q.precision[i].get(tag, q.accuracy[i])
        if self.scheme == "tag_precision":
            return 0.0
        return 1.0 - q.recall[i].get(tag, q.accuracy[i])


class LabelROVER(ROVER):
    """Weighted voting of label sequences that are already aligned (van Halteren et al. 2001, Figure 1).

    Every source has the same number of tokens, and token j of each source is one slot. The sources are the
    taggers, the tokens are tags. `scheme` is one of "majority", "tot_precision", "tag_precision" and
    "precision_recall". `ties="accuracy"` gives a tie to the candidate of the source with the highest accuracy
    (Brill and Wu 1998, p. 194), `ties="order"` to the first source in caller order."""

    def __init__(
        self,
        scheme: str = "majority",
        qualities: LabelQualities | None = None,
        *,
        ties: str = "accuracy",
        **rover_kwargs,
    ):
        _refuse_voter(self, rover_kwargs)
        for name in ("aligner", "order", "cost", "gaps"):
            if name in rover_kwargs:
                raise ValueError(f"LabelROVER sets its own {name}")
        if "weights" in rover_kwargs:
            raise TypeError("LabelROVER takes no weights: the qualities are the weights")
        if ties not in TIES:
            raise ValueError(f"unknown ties {ties!r}; allowed: {', '.join(TIES)}")
        super().__init__(voter=LabelVoter(scheme), aligner=PositionalAligner(), **rover_kwargs)
        self.ties = ties
        self.qualities = qualities

    @property
    def scheme(self) -> str:
        return self.voter.scheme

    @property
    def qualities(self) -> LabelQualities | None:
        return self.voter.qualities

    @qualities.setter
    def qualities(self, value: LabelQualities | None) -> None:
        if value is not None and not isinstance(value, LabelQualities):
            raise TypeError(f"qualities must be a LabelQualities, got {type(value).__name__}")
        self.voter = copy.copy(self.voter)  # a copy of the rover shares the voter of the original
        self.voter.qualities = value

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError("LabelROVER takes no weights: the qualities are the weights")
        return super().align(hyps)

    def vote(self, network: Network):
        q = self.qualities
        if self.ties == "accuracy" and q is not None:
            if len(q.accuracy) != len(network.sources):
                raise ValueError(f"qualities for {len(q.accuracy)} sources, {len(network.sources)} sources given")
            network = copy.copy(network)
            network.order = tuple(sorted(network.order, key=lambda s: -q.accuracy[s]))  # stable: equal accuracy keeps caller order
        return super().vote(network)

    def fit(self, hyps_list, references) -> LabelROVER:
        """Set the qualities from items with a reference.

        `hyps_list[j]` holds the label sequences of item j, one for each source, and `references[j]` its
        reference of the same length. For source i and tag t: Prec(i, t) = correct / proposed,
        Rec(i, t) = correct / reference(t), and Prec(i) is the share of all tokens that source i labels right.
        A tag that source i never proposed has no precision, and a tag that is never in a reference has no recall:
        both take Prec(i)."""
        m, rows = read_items(self, hyps_list, references)
        proposed = [Counter() for _ in range(m)]
        correct = [Counter() for _ in range(m)]
        reference = [Counter() for _ in range(m)]
        tokens = 0
        for sources, truth in rows:
            for i, tags in enumerate(sources):
                proposed[i].update(tags)
                reference[i].update(truth)
                correct[i].update(t for t, r in zip(tags, truth) if t == r)
            tokens += len(truth)
        self.qualities = LabelQualities(
            tuple(sum(c.values()) / tokens for c in correct),
            tuple({t: correct[i][t] / n for t, n in proposed[i].items()} for i in range(m)),
            tuple({t: correct[i][t] / n for t, n in reference[i].items()} for i in range(m)),
        )
        return self


def read_items(rover: ROVER, hyps_list, references):
    """Check the items of a `fit` and read their tags, with the normalizer of the rover.

    Returns the number of sources and, for each item, the tag lists of its sources and its reference tags."""
    items = [_source_list(hyps) for hyps in hyps_list]
    references = list(references)
    if not items:
        raise ValueError("hyps_list is empty")
    if len(references) != len(items):
        raise ValueError(f"{len(references)} references for {len(items)} items")
    m = len(items[0])
    if m == 0:
        raise ValueError("item 0 has no source")
    rows = []
    for j, (hyps, ref) in enumerate(zip(items, references)):
        if len(hyps) != m:
            raise ValueError(f"item {j} has {len(hyps)} sources, item 0 has {m}")
        truth = [t.value for t in rover._sources([ref], None)[0].tokens]
        sources = []
        for i, hyp in enumerate(rover._sources(hyps, None)):
            tags = [t.value for t in hyp.tokens]
            if len(tags) != len(truth):
                raise ValueError(f"item {j}, source {i} has {len(tags)} tokens, the reference has {len(truth)}")
            sources.append(tags)
        rows.append((sources, truth))
    if not any(truth for _, truth in rows):
        raise ValueError("the references have no token")
    return m, rows
