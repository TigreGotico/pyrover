from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from pyrover.align import PositionalAligner
from pyrover.network import Network
from pyrover.rover import ROVER, _refuse_voter
from pyrover.tokens import _is_number, _source_list
from pyrover.voting import Candidate, Voter, _add

__all__ = [
    "LabelQualities",
    "LabelROVER",
    "LabelVoter",
    "PrecisionRecallROVER",
    "PrecisionRecallVoter",
    "TagPrecisionROVER",
    "TagPrecisionVoter",
    "TotPrecisionROVER",
    "TotPrecisionVoter",
]

TIES = ("accuracy", "order")


@dataclass(frozen=True, slots=True)
class LabelQualities:
    """The quality of each source, from a set with references.

    `accuracy[i]` is Prec(T_i), the share of the tokens that source i labels right.
    `precision[i][tag]` is Prec(T_i, tag) and `recall[i][tag]` is Rec(T_i, tag). A tag that a mapping lacks
    takes `accuracy[i]`: with no tag in view, precision and recall are equal (van Halteren et al. 2001, p. 203)."""

    accuracy: tuple[Fraction | float, ...]
    precision: tuple[Mapping[Hashable, Fraction | float], ...]
    recall: tuple[Mapping[Hashable, Fraction | float], ...]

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


def _check_sources(qualities: LabelQualities, m: int) -> None:
    if len(qualities.accuracy) != m:
        raise ValueError(f"qualities for {len(qualities.accuracy)} sources, {m} sources given")


class LabelVoter(Voter):
    """Majority of van Halteren et al. 2001, Figure 1, and the base of the other three voters of the figure.

    V(tag, token) = sum over the sources i of (1 if S_i(token) = tag else 0).
    Needs a network of single-token cells with no null candidate, as `PositionalAligner` builds."""

    tie_break = ("score", "order")
    _needs_qualities = False

    def __init__(self, qualities: LabelQualities | None = None, tie_break=None):
        super().__init__(tie_break)
        self.qualities = qualities

    def score(self, candidates: list[Candidate], slot, net: Network) -> None:
        m = len(net.sources)
        if any(len(cell) != 1 for cell in slot.cells.values()):
            raise ValueError(f"{type(self).__name__} needs one single-token cell for each source in every slot")
        if self._needs_qualities:
            if self.qualities is None:
                raise ValueError("call fit() first or give qualities")
            _check_sources(self.qualities, m)
        for c in candidates:
            # the qualities of a `fit` are fractions: their sum is exact, so equal votes are equal floats
            c.score = float(_add(filter(None, (self._term(c.key, i, i in c.sources) for i in range(m)))))

    def _term(self, tag: Hashable, i: int, proposed: bool) -> Fraction | float:
        """What source i adds to V(tag, token); `proposed` says that S_i(token) = tag."""
        return 1 if proposed else 0


class TotPrecisionVoter(LabelVoter):
    """TotPrecision of Figure 1: V(tag, token) = sum over i of (Prec(T_i) if S_i(token) = tag else 0)."""

    _needs_qualities = True

    def _term(self, tag: Hashable, i: int, proposed: bool) -> Fraction | float:
        return self.qualities.accuracy[i] if proposed else 0


class TagPrecisionVoter(LabelVoter):
    """TagPrecision of Figure 1: V(tag, token) = sum over i of (Prec(T_i, tag) if S_i(token) = tag else 0)."""

    _needs_qualities = True

    def _term(self, tag: Hashable, i: int, proposed: bool) -> Fraction | float:
        return self.qualities.precision[i].get(tag, self.qualities.accuracy[i]) if proposed else 0


class PrecisionRecallVoter(LabelVoter):
    """Precision-Recall of Figure 1: V(tag, token) = sum over i of
    (Prec(T_i, tag) if S_i(token) = tag else 1 - Rec(T_i, tag))."""

    _needs_qualities = True

    def _term(self, tag: Hashable, i: int, proposed: bool) -> Fraction | float:
        if proposed:
            return self.qualities.precision[i].get(tag, self.qualities.accuracy[i])
        return 1 - self.qualities.recall[i].get(tag, self.qualities.accuracy[i])


class PositionalROVER(ROVER):
    """A vote on label sequences that are already aligned: token j of each source is slot j. It takes no source weights."""

    def __init__(self, voter: Voter, /, **rover_kwargs):
        _refuse_voter(self, rover_kwargs)
        for name in ("aligner", "order", "cost", "gaps"):
            if name in rover_kwargs:
                raise ValueError(f"{type(self).__name__} sets its own {name}")
        if "weights" in rover_kwargs:
            raise TypeError(f"{type(self).__name__} takes no weights")
        super().__init__(voter=voter, aligner=PositionalAligner(), **rover_kwargs)

    def align(self, hyps, weights=None):
        if weights is not None:
            raise TypeError(f"{type(self).__name__} takes no weights")
        return super().align(hyps)


class LabelROVER(PositionalROVER):
    """Majority voting of label sequences that are already aligned (van Halteren et al. 2001, Figure 1: Majority).

    The sources are the taggers, the tokens are tags, and each source has one vote (`LabelVoter`). `ties="accuracy"` gives a tie to
    the candidate of the source with the highest accuracy (Brill and Wu 1998, p. 194), when the rover has
    qualities; `ties="order"` gives it to the first source in caller order.

    It is the base of the weighted votes of the figure: `TotPrecisionROVER`, `TagPrecisionROVER` and
    `PrecisionRecallROVER`."""

    _voter_class = LabelVoter

    def __init__(
        self,
        qualities: LabelQualities | None = None,
        *,
        ties: str = "accuracy",
        **rover_kwargs,
    ):
        if ties not in TIES:
            raise ValueError(f"unknown ties {ties!r}; allowed: {', '.join(TIES)}")
        super().__init__(self._voter_class(), **rover_kwargs)
        self.ties = ties
        self.qualities = qualities

    @property
    def qualities(self) -> LabelQualities | None:
        return self.voter.qualities

    @qualities.setter
    def qualities(self, value: LabelQualities | None) -> None:
        if value is not None and not isinstance(value, LabelQualities):
            raise TypeError(f"qualities must be a LabelQualities, got {type(value).__name__}")
        self.voter = copy.copy(self.voter)  # a copy of the rover shares the voter of the original
        self.voter.qualities = value

    def vote(self, network: Network):
        q = self.qualities
        if self.ties == "accuracy" and q is not None:
            _check_sources(q, len(network.sources))
            network = copy.copy(network)
            network.order = tuple(sorted(network.order, key=lambda s: -q.accuracy[s]))  # stable: equal accuracy keeps caller order
        return super().vote(network)

    def fit(self, hyps_list, references) -> LabelROVER:
        """Set the qualities from items with a reference.

        `hyps_list[j]` holds the label sequences of item j, one for each source, and `references[j]` its
        reference of the same length. For source i and tag t: Prec(i, t) = correct / proposed,
        Rec(i, t) = correct / reference(t), and Prec(i) is the share of all tokens that source i labels right, each as a `Fraction`.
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
            tuple(Fraction(sum(c.values()), tokens) for c in correct),
            tuple({t: Fraction(correct[i][t], n) for t, n in proposed[i].items()} for i in range(m)),
            tuple({t: Fraction(correct[i][t], n) for t, n in reference[i].items()} for i in range(m)),
        )
        return self


class TotPrecisionROVER(LabelROVER):
    """TotPrecision of van Halteren et al. 2001, Figure 1: each source votes for its tag with its overall precision
    (`TotPrecisionVoter`). Needs qualities, from `fit` or given."""

    _voter_class = TotPrecisionVoter


class TagPrecisionROVER(LabelROVER):
    """TagPrecision of van Halteren et al. 2001, Figure 1: each source votes for its tag with its precision on that tag
    (`TagPrecisionVoter`). Needs qualities, from `fit` or given."""

    _voter_class = TagPrecisionVoter


class PrecisionRecallROVER(LabelROVER):
    """Precision-Recall of van Halteren et al. 2001, Figure 1: a source also adds 1 - its recall on a tag to the vote
    for a tag that it does not propose (`PrecisionRecallVoter`). Needs qualities, from `fit` or given."""

    _voter_class = PrecisionRecallVoter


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
