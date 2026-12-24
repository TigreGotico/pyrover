from __future__ import annotations

import io
import math
import os
import re
import sys
from collections.abc import Callable, Iterable
from typing import Protocol

from pyrover.io import _read_text
from pyrover.rover import ROVER
from pyrover.tokens import _is_number
from pyrover.voting import Candidate

__all__ = ["ArpaLM", "LM", "LMNetworkROVER", "LMROVER", "LMSearchROVER"]


class LM(Protocol):
    """An n-gram language model."""

    order: int  # the n of the n-gram
    bos: str
    eos: str

    def logprob(self, context: tuple, value) -> float:
        """log10 P(value | context), a finite number. The context holds the last `order - 1` values, fewer at the start, and begins with `bos`."""


_BYTES = "ArpaLM.parse takes the lines of the file as str, not bytes: decode them, or call ArpaLM.read(path)"


class ArpaLM:
    """A back-off n-gram model in ARPA format, read into memory."""

    def __init__(self, probs: dict, backoffs: dict, order: int, *, unk_logprob: float = -99.0):
        self.order = order
        self.bos = "<s>"
        self.eos = "</s>"
        self._probs = probs
        self._backoffs = backoffs
        self._unk = probs.get(("<unk>",), unk_logprob)
        self.unk_logprob = unk_logprob

    @classmethod
    def read(cls, path, *, unk_logprob: float = -99.0) -> ArpaLM:
        return cls.parse(io.StringIO(_read_text(path), newline=None), unk_logprob=unk_logprob)

    @classmethod
    def parse(cls, lines: Iterable[str], *, unk_logprob: float = -99.0) -> ArpaLM:
        if isinstance(lines, (str, os.PathLike)):
            raise TypeError("ArpaLM.parse takes the lines of the file; for a path, call ArpaLM.read(path)")
        if isinstance(lines, (bytes, bytearray)):
            raise TypeError(_BYTES)
        counts: dict[int, int] = {}
        found: dict[int, int] = {}
        probs: dict[tuple, float] = {}
        backoffs: dict[tuple, float] = {}
        in_data = False
        n = 0  # the n of the section being read; 0 before the first section
        for number, line in enumerate(lines, 1):
            fields = line.split()
            if not fields:
                continue
            head = fields[0]
            if not in_data:  # any text can precede the header
                if isinstance(line, (bytes, bytearray)):  # no line of bytes is equal to the header
                    raise TypeError(_BYTES)
                in_data = head == "\\data\\"
            elif head == "\\end\\":
                break
            elif head.startswith("\\") and head.endswith("-grams:"):
                n = _int(head[1:-7], number)
                if n not in counts:
                    raise ValueError(f"line {number}: {head} is not in the \\data\\ section")
            elif n == 0:
                if head == "\\data\\":  # the marker can occur again before the sections
                    continue
                header = re.fullmatch(r"ngram\s+(\d+)\s*=\s*(\d+)", line.strip())
                if header is None:
                    raise ValueError(f"line {number}: expected an ngram count or a section, got {line.strip()!r}")
                counts[int(header[1])] = int(header[2])
            else:
                if len(fields) not in (n + 1, n + 2):
                    raise ValueError(f"line {number}: {n}-gram needs {n + 1} or {n + 2} fields, got {len(fields)}")
                words = tuple(fields[1 : n + 1])
                probs[words] = _float(fields[0], number)
                if len(fields) == n + 2:
                    backoffs[words] = _float(fields[-1], number)
                found[n] = found.get(n, 0) + 1
        if not counts:
            raise ValueError("no \\data\\ section with ngram counts")
        for k, count in counts.items():
            if found.get(k, 0) != count:
                raise ValueError(f"the header says ngram {k}={count}, the file has {found.get(k, 0)} entries")
        return cls(probs, backoffs, max(counts), unk_logprob=unk_logprob)

    def logprob(self, context: tuple, value) -> float:
        if ("<unk>",) in self._probs:
            *context, value = (w if (w,) in self._probs else "<unk>" for w in (*context, value))
        total = 0.0
        for i in range(len(context) + 1):
            history = tuple(context[i:])
            listed = self._probs.get((*history, value))
            if listed is not None:
                return total + listed
            if history:
                total += self._backoffs.get(history, 0.0)
        return total + self._unk


def _int(text: str, number: int) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"line {number}: {text!r} is not an integer") from None


def _float(text: str, number: int) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"line {number}: {text!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"line {number}: {text!r} is not a finite number")
    return value


def _lm_score(lp: float, candidate: Candidate | None) -> float:
    """The path score is the LM score alone."""
    return lp


class LMROVER(ROVER):
    """ROVER that breaks the ties of the vote with an n-gram model (Schwenk and Gauvain 2000, section 4).

    The words that tie in the vote of a slot are its options. The path with the best LM score wins."""

    choice_flag = "lm_choice"

    def __init__(self, lm: LM, *, null_penalty: float = 0.0, beam: int | None = None, **rover_kwargs):
        if not _is_number(null_penalty):
            raise ValueError(f"null_penalty must be a finite number, got {null_penalty!r}")
        if beam is not None and (isinstance(beam, bool) or not isinstance(beam, int) or beam < 1):
            raise ValueError(f"beam must be None or an integer of at least 1, got {beam!r}")
        if isinstance(lm, (str, os.PathLike)):
            raise TypeError(f"lm is a language model, not a path: pass ArpaLM.read({str(lm)!r})")
        super().__init__(**rover_kwargs)
        self.lm = lm
        self.null_penalty = null_penalty
        self.beam = beam

    def _choose(self, ranked_by_slot, network) -> list[Candidate]:
        return self._path([[c for c in ranked if c.score == ranked[0].score] for ranked in ranked_by_slot], _lm_score)

    def _path(self, options: list[list[Candidate]], score_of: Callable) -> list[Candidate]:
        """The option of each slot on the best path. `score_of(lp, candidate)` is what a candidate with the LM score `lp`
        adds to the score of a path; the end of the sentence has the candidate None."""
        start = (self.lm.bos,)[: self.lm.order - 1]
        live: dict[tuple, float] = {start: 0.0}
        layers: list[dict[tuple, tuple]] = []  # state -> (score, previous state, candidate)
        for slot in options:
            # one state and one option: the LM term is the same for every later path
            fixed = len(live) == 1 and len(slot) == 1
            layer: dict[tuple, tuple] = {}
            for state, base in live.items():
                for candidate in slot:
                    new_state, step = self._advance(state, candidate, None if fixed else score_of)
                    score = base + step
                    if new_state not in layer or score > layer[new_state][0]:
                        layer[new_state] = (score, state, candidate)
            if self.beam is not None and len(layer) > self.beam:
                kept = set(sorted(layer, key=lambda s: -layer[s][0])[: self.beam])
                layer = {s: v for s, v in layer.items() if s in kept}
            layers.append(layer)
            live = {s: v[0] for s, v in layer.items()}
        state = self._best_final(live, score_of)
        wins = []
        for layer in reversed(layers):
            _, previous, candidate = layer[state]
            wins.append(candidate)
            state = previous
        return wins[::-1]

    def _advance(self, state: tuple, candidate: Candidate, score_of: Callable | None) -> tuple[tuple, float]:
        """The state after the candidate and the score that it adds."""
        key = candidate.key
        values = () if key is None else key if isinstance(key, tuple) else (key,)
        if score_of is None:
            return self._extend(state, values), 0.0
        lp = -self.null_penalty if key is None else 0.0
        for value in values:
            lp += self.lm.logprob(state, value)
            state = self._extend(state, (value,))
        return state, score_of(lp, candidate)

    def _extend(self, state: tuple, values: tuple) -> tuple:
        for value in values:
            state = (*state, value)[max(0, len(state) + 2 - self.lm.order):]
        return state

    def _best_final(self, live: dict[tuple, float], score_of: Callable) -> tuple:
        if len(live) == 1:
            return next(iter(live))
        best, best_score = None, -math.inf
        for state, score in live.items():
            total = score + score_of(self.lm.logprob(state, self.lm.eos), None)
            if best is None or total > best_score:
                best, best_score = state, total
        return best


class LMNetworkROVER(LMROVER):
    """The n-gram model on the whole network: every word of every slot is an option. The vote counts decide only
    between paths with the same LM score. This is the comparison method of section 5 of Schwenk and Gauvain 2000."""

    def _choose(self, ranked_by_slot, network) -> list[Candidate]:
        return self._path(ranked_by_slot, _lm_score)


class LMSearchROVER(LMNetworkROVER):
    """Every word of every slot is an option, and a path scores `lm_weight` times the LM score plus the log10 of the
    vote scores. Original to pyrover."""

    def __init__(self, lm: LM, *, lm_weight: float = 1.0, **kwargs):
        if not _is_number(lm_weight):
            raise ValueError(f"lm_weight must be a finite number, got {lm_weight!r}")
        super().__init__(lm, **kwargs)
        self.lm_weight = lm_weight

    def _choose(self, ranked_by_slot, network) -> list[Candidate]:
        # below the normal floats a score keeps the order of the candidates, not their ratios
        if any(c.score < sys.float_info.min for ranked in ranked_by_slot for c in ranked):
            raise ValueError("LMSearchROVER needs a vote score above 0 for every candidate")
        return self._path(ranked_by_slot, self._score)

    def _score(self, lp: float, candidate: Candidate | None) -> float:
        return self.lm_weight * lp + (math.log10(candidate.score) if candidate else 0.0)
