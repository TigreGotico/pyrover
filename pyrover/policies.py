from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import groupby, islice

from pyrover.network import Network, Span, default_key
from pyrover.result import FINAL_FLAGS, Decision, Result, _retime, _silent_sources, _span, replace_words
from pyrover.tokens import Token, _check_classes, _is_number, _timed, own_words
from pyrover.voting import Candidate, _add, total_weight

__all__ = ["Abstain", "Arbitrate", "Blend", "ContestedSpan", "Protect", "SpanForm"]

OUTCOMES = ("mask", "null", "keep_anchor")
Classes = Mapping[str, "Collection | Callable[[object], bool]"]


def _source_index(result: Result, anchor: int | str) -> int | None:
    """Index into `network.sources`; None for a named source that the engine dropped (silent in every slot)."""
    network = result.network
    if isinstance(anchor, int):
        if not 0 <= anchor < len(network.sources):
            raise ValueError(f"anchor {anchor} is not a source index")
        return anchor
    found = [i for i, h in enumerate(network.sources) if h.source == anchor]
    dropped = sum(h.source == anchor for h in result.dropped)
    if len(found) + dropped != 1:
        raise ValueError(f"anchor {anchor!r} names {len(found) + dropped} sources, need exactly 1")
    return found[0] if found else None


def _check_limits(min_margin, min_agreement) -> None:
    if not _is_number(min_margin):
        raise ValueError(f"min_margin must be a finite number, got {min_margin!r}")
    if min_agreement is not None and not _is_number(min_agreement):
        raise ValueError(f"min_agreement must be None or a finite number, got {min_agreement!r}")


def _contested(decision: Decision, total: float, min_margin: float, min_agreement: float | None) -> bool:
    """The two strongest candidates are close in support, or the strongest has a small part of the total weight."""
    if len(decision.candidates) < 2:
        return False
    w1, w2 = sorted((c.vote_weight for c in decision.candidates), reverse=True)[:2]
    return (w1 - w2) / total <= min_margin or (min_agreement is not None and w1 / total < min_agreement)


def _donor(cells: Mapping[int, tuple[Token, ...]], network: Network) -> int | None:
    """The source of the timed cell with the largest weight, then the earliest in merge order."""
    timed = (s for s in network.order if cells[s] and _timed(cells[s]))
    return max(timed, key=network.weight, default=None)


def _mask_decision(decision: Decision, network: Network, mask: str) -> None:
    """Replace the decision by one mask token that spans the timed cells of its slot."""
    cells = [network.tokens(decision.index, s) for s in network.order]
    timed = [c for c in cells if c and _timed(c)]
    start = min(c[0].start for c in timed) if timed else None
    end = max(c[-1].end for c in timed) if timed else None
    token = Token(mask, start, end, own_times=all(t.own_times for c in timed for t in c))
    replace_words(decision, mask, (token,))
    decision.flags.add("abstained")


def _switch(decision: Decision, candidate: Candidate, result: Result) -> str | None:
    """Make `candidate` the winner of the decision. Returns the time flag of the new tokens."""
    tokens, time_flag, time_source = result._switch_tokens(candidate, decision.index)
    own = own_words(tokens)
    if time_flag:  # equal parts for the words, not for the tokens of the cell
        own = _retime(own, *_span(tokens))
    replace_words(decision, candidate.key, own, time_source)
    if not candidate.sources:
        decision.flags.add("unproposed")
    if any(t.tabled for t in tokens):
        decision.flags.add("convention")
    if time_flag:
        decision.flags.add(time_flag)
    return time_flag


def _values(key: Hashable) -> tuple:
    if key is None:
        return ()
    return tuple(key) if isinstance(key, Span) else (key,)


def _member(members: "Collection | Callable[[object], bool]", value) -> bool:
    return members(value) if callable(members) else value in members


class _Protected(dict):
    """`protected[value]`: the value is in a class. A `str` is tested once; other values can be equal and differ in type."""

    def __init__(self, classes: Classes):
        self.classes = tuple(classes.values())

    def __missing__(self, value) -> bool:
        found = any(_member(members, value) for members in self.classes)
        if isinstance(value, str):
            self[value] = found
        return found

    def key(self, key: Hashable) -> bool:
        return any(self[value] for value in _values(key))


def _written(token: Token) -> list:
    """The words of a token before a join, and the canonical words of a tabled token."""
    return [p.value for p in token.parts or (token,)] + (token.value.split(" ") if token.tabled else [])


def _marks(protected: _Protected, result: Result) -> list[set[int]]:
    """For each source, the indexes of the tokens with a protected value, as written or after a join."""
    return [
        {
            i
            for i, token in enumerate(h.tokens)
            for t in result._words((token,))
            if protected[t.value] or (t.parts and any(protected[w] for w in _written(t)))
        }
        for h in result.network.sources
    ]


def _marked(sources: Iterable[int], cells: Mapping[int, tuple[int, ...]], marks: list[set[int]]) -> bool:
    """One of `sources` wrote a protected word in the slot with these `cells`."""
    for s in sources:
        for i in cells[s]:
            if i in marks[s]:
                return True
    return False


def _mixed(protected: _Protected, decision: Decision, network: Network) -> bool:
    """The sources of the one candidate wrote different protected words, or a join took one out of the output."""
    candidate = decision.candidates[0]
    cells = [network.tokens(decision.index, s) for s in candidate.sources]
    if "split_merge" in decision.flags or any(t.parts for cell in cells for t in cell):
        words = [{w for t in cell for w in _written(t) if protected[w]} for cell in cells]
        output = {t.value for t in decision.tokens}
        return any(w != words[0] or not w <= output for w in words)
    if network.key is default_key or protected.key(candidate.key):
        return False
    return len({any(protected[t.value] for t in cell) for cell in cells}) == 2


class Abstain:
    """Replace the vote of a contested slot by a mask, by nothing, or by the anchor's word.

    With `keep_anchor`, a slot where the anchor is silent (a member gap) keeps the vote.
    """

    def __init__(
        self,
        min_margin: float = 0.0,
        min_agreement: float | None = None,
        outcome: str = "mask",
        mask: str = "<?>",
        anchor: int | str = 0,
    ):
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}; allowed: {', '.join(OUTCOMES)}")
        _check_limits(min_margin, min_agreement)
        self.min_margin = min_margin
        self.min_agreement = min_agreement
        self.outcome = outcome
        self.mask = mask
        self.anchor = anchor

    def __call__(self, result: Result) -> None:
        network = result.network
        total = total_weight(network)
        if not result.decisions:
            return
        keep = self.outcome == "keep_anchor"
        anchor = _source_index(result, self.anchor) if keep else None
        silent = _silent_sources(result)
        for decision in result.decisions:
            if decision.flags & FINAL_FLAGS or not _contested(decision, total, self.min_margin, self.min_agreement):
                continue
            if self.outcome == "mask":
                _mask_decision(decision, network, self.mask)
                continue
            if keep and (anchor is None or anchor in silent.get(decision.index, ())):
                continue
            if self.outcome == "null":
                replace_words(decision, None, ())
                decision.flags.add("abstained")
            else:
                decision.weight = 0.0
                decision.flags.add("kept_anchor")
                take_cell(decision, anchor, result)


def take_cell(decision, source, result) -> None:
    """Give the decision the own words of the cell of `source`, with its times, or borrowed times."""
    network = result.network
    cell = result._words(network.tokens(decision.index, source))
    own = own_words(cell)
    timed = _timed(own)
    replace_words(decision, network.key(tuple(t.value for t in cell)), own, source if own and timed else None)
    if any(t.tabled for t in cell):
        decision.flags.add("convention")
    if not timed:
        _borrow(decision, own, network)


def _borrow(decision, tokens, network) -> None:
    """Give the untimed `tokens` of the decision the span of the donor cell, when the slot has a timed cell."""
    cells = {s: network.tokens(decision.index, s) for s in network.order}
    donor = _donor(cells, network)
    if donor is not None:
        decision.tokens = _retime(tokens, *_span(cells[donor]))
        decision.time_source = donor
        decision.flags.add("time_borrowed")


@dataclass(frozen=True, slots=True)
class SpanForm:
    """The words that one or more sources wrote over a whole span."""

    values: tuple
    sources: tuple[int, ...]  # indexes into network.sources, in merge order
    weight: float  # summed source weight


@dataclass(frozen=True, slots=True)
class ContestedSpan:
    """A run of contested slots, as the judge of `Arbitrate` sees it."""

    left: tuple  # token values of the output before the span
    right: tuple  # token values of the output after the span
    forms: tuple[SpanForm, ...]  # heaviest first, then merge order


class Arbitrate:
    """Let a judge choose the words of each run of contested slots.

    `judge(span)` returns the values of one form of `span.forms`, or None to keep the vote. With
    `free_form`, it can return any tuple of values. Without `free_form`, a span with no form is not judged.
    """

    def __init__(
        self,
        judge: Callable[[ContestedSpan], tuple | None],
        min_margin: float = 0.0,
        min_agreement: float | None = None,
        context: int = 3,
        free_form: bool = False,
    ):
        if isinstance(context, bool) or not isinstance(context, int) or context < 0:
            raise ValueError(f"context must be an int of at least 0, got {context!r}")
        _check_limits(min_margin, min_agreement)
        self.judge = judge
        self.min_margin = min_margin
        self.min_agreement = min_agreement
        self.context = context
        self.free_form = free_form

    def __call__(self, result: Result) -> None:
        total = total_weight(result.network)
        silent = _silent_sources(result)

        def open_to_judge(decision):
            return not decision.flags & FINAL_FLAGS and _contested(decision, total, self.min_margin, self.min_agreement)

        for contested, run in groupby(result.decisions, open_to_judge):
            if contested:
                self._settle(result, list(run), silent)

    def _settle(self, result: Result, run: list[Decision], silent: dict[int, set[int]]) -> None:
        network = result.network
        forms = self._forms(result, run, silent)
        if not forms and not self.free_form:
            return
        decisions = result.decisions
        before = (t.value for j in range(run[0].index - 1, -1, -1) for t in reversed(decisions[j].tokens))
        after = (t.value for j in range(run[-1].index + 1, len(decisions)) for t in decisions[j].tokens)
        left = tuple(islice(before, self.context))[::-1]
        answer = self.judge(ContestedSpan(left, tuple(islice(after, self.context)), forms))
        if answer is None:
            return
        if not isinstance(answer, tuple):
            raise ValueError(f"the judge must return a tuple of values or None, got {answer!r}")
        chosen = next((f for f in forms if f.values == answer), None)
        if chosen is None and not self.free_form:
            raise ValueError(f"the judge returned {answer!r}, which is not an offered form or None")
        if answer != tuple(t.value for d in run for t in d.tokens):
            if chosen is None:
                self._write_free(run, answer, network)
            else:
                self._write_source(run, max(chosen.sources, key=network.weight), result)
        for decision in run:
            decision.flags.add("arbitrated")

    @staticmethod
    def _forms(result: Result, run: list[Decision], silent: dict[int, set[int]]) -> tuple[SpanForm, ...]:
        network = result.network
        supporters: dict[tuple, list[int]] = {}
        for s in network.order:
            if any(s in silent.get(d.index, ()) for d in run):
                continue
            values = tuple(t.value for d in run for t in own_words(result._words(network.tokens(d.index, s))))
            supporters.setdefault(values, []).append(s)
        forms = [SpanForm(v, tuple(group), _add(network.weight(s) for s in group)) for v, group in supporters.items()]
        return tuple(sorted(forms, key=lambda f: -f.weight))  # a stable sort keeps the merge order

    @staticmethod
    def _write_source(run: list[Decision], source: int, result: Result) -> None:
        """Each decision takes the cell of `source` in its slot, when that changes its key or words."""
        for decision in run:
            cell = result._words(result.network.tokens(decision.index, source))
            words = tuple(t.value for t in own_words(cell))
            key = result.network.key(tuple(t.value for t in cell))
            if key == decision.key and words == tuple(t.value for t in decision.tokens):
                continue
            take_cell(decision, source, result)

    @staticmethod
    def _write_free(run: list[Decision], words: tuple, network: Network) -> None:
        """Slot i of n takes the words ceil(i * k / n) to ceil((i + 1) * k / n) - 1 of the k words."""
        n, k = len(run), len(words)
        cuts = [-(-i * k // n) for i in range(n + 1)]
        pieces = [words[a:b] for a, b in zip(cuts, cuts[1:])]
        # every key and token is made before a slot changes, so a bad value leaves the result whole
        made = [(network.key(piece), tuple(Token(w) for w in piece)) for piece in pieces]
        for decision, piece, (key, tokens) in zip(run, pieces, made):
            if key == decision.key and piece == tuple(t.value for t in decision.tokens):
                continue
            replace_words(decision, key, tokens)
            decision.flags.add("unproposed")
            if piece:
                _borrow(decision, decision.tokens, network)


class Protect:
    """Flag, or settle by the reference source, a slot where a protected word is in dispute.

    A candidate is protected when one of its values is in a class of `classes`. A class is a
    collection of values or a predicate. `anchor` names the reference source: "heaviest", a
    source index or a source name.
    """

    ACTIONS = ("flag", "keep_anchor", "abstain")

    def __init__(
        self, classes: Classes, action: str = "flag", anchor: int | str = "heaviest", mask: str = "<?>"
    ):
        if action not in self.ACTIONS:
            raise ValueError(f"unknown action {action!r}; allowed: {', '.join(self.ACTIONS)}")
        _check_classes(classes)
        self.classes = classes
        self.action = action
        self.mask = mask
        self.anchor = anchor

    def __call__(self, result: Result) -> None:
        network = result.network
        reference = self._reference(result)
        silent = _silent_sources(result)
        protected = _Protected(self.classes)
        marks = _marks(protected, result)
        for decision in result.decisions:
            if not self._disputed(protected, decision, result, marks):
                continue
            decision.flags.add("critical_disagreement")
            if decision.flags & FINAL_FLAGS:
                continue
            has_reference = reference is not None and reference not in silent.get(decision.index, ())
            ref_cell = result._words(network.tokens(decision.index, reference)) if has_reference else ()
            ref_key = network.key(tuple(t.value for t in ref_cell))
            candidates = {c.key: c for c in decision.candidates}  # by hash: NaN is not equal to itself
            if has_reference and ref_key not in candidates:
                # LVROVER counts only the tokens on the path: the reference token can be off it
                has_reference = False
            if has_reference and ref_key is None and _marked((reference,), decision.cells, marks):
                # the key takes the protected word of the reference for no word
                has_reference = False
            overrides = has_reference and candidates[ref_key] is not candidates.get(decision.key)
            if overrides and self.action != "keep_anchor":
                decision.flags.add("critical_override")
            if self.action == "abstain":
                _mask_decision(decision, network, self.mask)
            elif self.action == "keep_anchor" and has_reference:
                self._settle(protected, decision, candidates[ref_key], result, reference, overrides)
                decision.flags.add("kept_anchor")
        self._record_lost(protected, result)

    @staticmethod
    def _record_lost(protected: _Protected, result: Result) -> None:
        """Add to `result.lost_words` each protected word that a source wrote more times than the output and
        the flagged decisions hold it."""
        network = result.network

        def keyed(word):
            key = network.key((word,))
            return word if key is None else key

        def wrote(token):
            """Times that the token writes each word: the words before a join, or the canonical words of a table."""
            words = Counter(p.value for p in token.parts or (token,))
            return words | Counter(token.value.split(" ")) if token.tabled else words

        def written(tokens):
            return Counter(keyed(word) for token in tokens for word in wrote(token).elements())

        held = Counter()
        for decision in result.decisions:
            here = Counter(keyed(t.value) for t in decision.tokens)
            if "critical_disagreement" in decision.flags:
                for s in decision.cells:
                    here |= written(result._words(network.tokens(decision.index, s)))
            held += here
        lost = dict.fromkeys(result.lost_words)  # ordered, each pair once
        chunk = result.span is not None  # a whole source is more than a chunk: only its cells count there
        sources = (*network.sources, *result.dropped)
        names = Counter(source.source for source in sources)
        for i, source in enumerate(network.sources if chunk else sources):
            tokens = [t for d in result.decisions for t in network.tokens(d.index, i)] if chunk else source.tokens
            tokens = result._words(tokens)
            missing = written(tokens) - held
            if not missing:
                continue
            for word in (word for token in tokens for word in wrote(token)):
                key = keyed(word)
                if key in missing and (protected[word] or protected.key(key)):
                    lost[source.source if source.source and names[source.source] == 1 else i, word] = None
                    del missing[key]
        result.lost_words = tuple(lost)

    @staticmethod
    def _disputed(protected: _Protected, decision: Decision, result: Result, marks: list[set[int]]) -> bool:
        candidates, cells, network = decision.candidates, decision.cells, result.network
        if len(candidates) == 1:
            disputed = _marked(candidates[0].sources, cells, marks) and _mixed(protected, decision, network)
        else:
            disputed = any([_marked(c.sources, cells, marks) or protected.key(c.key) for c in candidates])
        if disputed or not _marked(cells, cells, marks):
            return disputed
        # a class can leave the word of a source out of the candidates
        counted = {s for c in candidates for s in c.sources}
        output = {t.value for t in decision.tokens}
        left_out = [t for s in cells if s not in counted for t in result._words(network.tokens(decision.index, s))]
        words = [w for t in left_out for w in _written(t)]
        return any(protected[w] and w not in output for w in words)

    def _settle(
        self, protected: _Protected, decision: Decision, candidate: Candidate, result: Result, reference: int, switch: bool
    ) -> None:
        """Switch to the candidate of the reference. Its output form must not lose a protected word that the reference wrote."""
        if switch:
            _switch(decision, candidate, result)
        form = self._form(decision, reference, result)
        output = {t.value for t in decision.tokens}
        if any(protected[w] and w not in output for w in form):
            same = tuple(s for s in candidate.sources if self._form(decision, s, result) == form)
            _switch(decision, replace(candidate, sources=same), result)

    @staticmethod
    def _form(decision: Decision, source: int, result: Result) -> tuple:
        """The words that a switch to the cell of `source` gives."""
        return tuple(t.value for t in own_words(result._words(result.network.tokens(decision.index, source))))

    def _reference(self, result: Result) -> int | None:
        """The source of the reference cell; None when two sources share the top weight."""
        if self.anchor != "heaviest":
            return _source_index(result, self.anchor)
        network = result.network
        top = max((network.weight(s) for s in network.order), default=None)
        heaviest = [s for s in network.order if network.weight(s) == top]
        return heaviest[0] if len(heaviest) == 1 else None


class Blend:
    """Let an external scorer change the vote when the votes tie or the scores differ enough.

    `scorer(decision, network)` returns a mapping from candidate key to a score; higher is better.
    """

    def __init__(
        self,
        scorer: Callable[[Decision, Network], Mapping[Hashable, float]],
        threshold: float = 5.0,
        protect: Classes | None = None,
    ):
        if not (_is_number(threshold) or threshold == float("inf")):
            raise ValueError(f"threshold must be a finite number or infinity, got {threshold!r}")
        self.scorer = scorer
        self.threshold = threshold
        if protect is not None:
            _check_classes(protect)
        self.protect = protect

    def __call__(self, result: Result) -> None:
        network = result.network
        if self.protect is not None:
            protected = _Protected(self.protect)
            marks = _marks(protected, result)
        for decision in result.decisions:
            if len(decision.candidates) < 2 or decision.flags & FINAL_FLAGS:
                continue
            scores = self.scorer(decision, network)
            scored = [c for c in decision.candidates if c.key in scores]
            if not scored:
                continue
            best = max(scored, key=lambda c: scores[c.key])  # max keeps the first of equals
            if best.key == decision.key:
                continue
            if self.protect is not None and self._blocked(protected, decision, best, result, marks):
                decision.flags.add("scorer_blocked")
                continue
            w1, w2 = sorted((c.vote_weight for c in decision.candidates), reverse=True)[:2]
            if w1 == w2 and best.vote_weight == w1:
                flag = "scorer_tiebreak"
            elif scores[best.key] - scores.get(decision.key, float("-inf")) >= self.threshold:
                flag = "scorer_override"
            else:
                continue
            _switch(decision, best, result)
            decision.flags.add(flag)

    @staticmethod
    def _blocked(
        protected: _Protected, decision: Decision, best: Candidate, result: Result, marks: list[set[int]]
    ) -> bool:
        winner = {c.key: c for c in decision.candidates}.get(decision.key)  # by hash: NaN is not equal to itself
        if protected.key(decision.key) or protected.key(best.key):
            return True
        return any(_marked(result._form_sources(c), decision.cells, marks) for c in (winner, best) if c)
