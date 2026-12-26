"""Fuzz of the network invariants.

Run: python bench/fuzz.py --cases 100000 --seed 0
A seeded generator makes sources, an engine and its settings. Each case runs the engine and checks the
invariants of docs/robustness.md. A failure is shrunk (sources, then tokens) while it holds. Standard library only.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pyrover  # noqa: E402
import pyrover.cli  # noqa: E402
from pyrover import (  # noqa: E402
    ROVER, Abstain, Arbitrate, Blend, Hypothesis, PositionalAligner, ProgressiveAligner, Protect, Token,
)
from pyrover.cli import accepted_classes
from pyrover.align import align  # noqa: E402
from pyrover.cn import Bin  # noqa: E402
from pyrover.sim import Channel, corrupt  # noqa: E402

CASE_SECONDS = 20
# The ceiling for the share of refused cases of one class is our own choice, not a rule of the contract:
# the largest measured share is 0.40 (WPDVContextROVER), and the margin is 0.10.
REFUSED_CEILING = 0.5
MIN_CASES = 200  # a class with fewer cases is too small for a share
FIRST = 300  # the result file names the refused cases among the first ones, and tests/test_fuzz.py runs these cases again
CLASSES = sorted(set(accepted_classes("text")) | set(accepted_classes("ctm")))
ORDERS = ("given", "weight", "canonical", "centroid")
ALIGNERS = ("progressive", "anchored", "exact", "unit", "positional")
POA_COSTS = {"zero_one": pyrover.ZeroOne(), "char": pyrover.CharCost(), "time": pyrover.TimeCost(untimed=1.0)}
KINDS = ("equal", "one", "edits", "random")
# Classes that build forms: their output tokens need not be a value of the slot (docs/contract.md, flags).
FORM_FLAGS = {"unproposed", "joined", "convention", "split_merge"}


@dataclasses.dataclass(frozen=True)
class Val:
    x: int


VALUES = ["a", "b", "c", "é", "e\u0301", "漢", "字", "😀", "", " ", 0, 1, 7, -3, ("a",), (1, 2), (), Val(1), Val(2)]

# A refusal is a documented ValueError: (class pattern, message pattern, condition on the sources).
def _any_missing(hyps, field):
    return any(getattr(t, field) is None for h in hyps for t in h.tokens)


def _unequal(hyps):
    return len({len(h.tokens) for h in hyps}) > 1


MASK = "<?>"
NEEDS_CONF = ("AvgConfidenceROVER", "MaxConfidenceROVER", "ConfidenceSelect")
FIT_CLASSES = sorted(pyrover.cli.fit_classes("text"))
LABEL_CLASSES = (
    "MemoryBasedROVER", "PrecisionRecallROVER", "TagPairROVER", "TagPrecisionROVER", "TotPrecisionROVER", "WPDVContextROVER", "WPDVROVER",
)


def bad_anchor(anchor, hyps):
    """True when `anchor` is not exactly one source of `hyps`."""
    if anchor == "heaviest":
        return False
    if isinstance(anchor, int):
        return not 0 <= anchor < len(hyps)
    return sum(h.source == anchor for h in hyps) != 1


def anchor_refusal(hyps, spec, error):
    """True when `error` names an anchor of a policy that checks it, and that anchor is bad."""
    if spec[0] != "policy":
        return False
    for p in spec[3]:
        if p[0] == "abstain" and p[3] == "keep_anchor" and any(h.tokens for h in hyps):
            anchor = p[4]
        elif p[0] == "protect":
            anchor = p[3]
        else:
            continue
        name = f"anchor {anchor!r} names" if isinstance(anchor, str) else f"anchor {anchor} is not a source index"
        if bad_anchor(anchor, hyps) and name in str(error):
            return True
    return False


# (pattern for the label of the engine, pattern for the message, condition on the sources and the spec).
# The condition gets the sources, the spec and the error.
REFUSALS = [
    (r"(Avg|Max)ConfidenceROVER|ConfidenceSelect", r"conf", lambda h, spec, e: _any_missing(h, "conf")),
    (r"TimeROVER|FrameROVER", r"has no times", lambda h, spec, e: _any_missing(h, "start") or _any_missing(h, "end")),
    (r"(Label|TotPrecision|TagPrecision|PrecisionRecall|TagPair|WPDV|WPDVContext|MemoryBased)ROVER", r"token count", lambda h, spec, e: _unequal(h)),
    (r"(TotPrecision|TagPrecision|PrecisionRecall|TagPair|WPDV|WPDVContext|MemoryBased)ROVER", r"tokens, the reference has", lambda h, spec, e: train_unequal(spec, len(h))),
    (r"positional", r"token count|same|equal", lambda h, spec, e: _unequal(h)),
    (r"IROVER\(fit\)", r"no slot with disagreement", lambda h, spec, e: not trained_disagreement(spec, len(h))),
    (r"Select|FrameROVER|CharVote", r"no source to choose from", lambda h, spec, e: not h),
    (r"policy", r"anchor ", anchor_refusal),
]


def make_token(rng, value, t, conf_mode, half_timed=True):
    start = end = None
    if t is not None:
        start, end = t
        if half_timed and rng.random() < 0.03:  # a token with one time only: docs/contract.md, output times, rule 4
            end = None
    conf = None if conf_mode is None else rng.choice([0.0, 0.25, 0.5, 1.0, rng.random()])
    return Token(value, start, end, conf)


def times_for(rng, n):
    """Increasing times, zero-length tokens allowed."""
    now = rng.choice([0, 0.0, 1.5, 100])
    out = []
    for _ in range(n):
        now += rng.choice([0, 0, 0.1, 0.5, 2])
        length = rng.choice([0, 0.2, 0.7, 1])
        out.append((now, now + length))
        now += length
    return out


def generate(rng):
    """One case: (sources, engine spec). Everything comes from `rng`."""
    kind = rng.choice(KINDS)
    nsrc = rng.choice([0, 1, 2, 2, 3, 3, 4, 5, 6])
    vocab = rng.sample(VALUES, rng.choice([2, 3, 5, 8, len(VALUES)]))
    if kind == "one":
        nsrc = 1
    spec = generate_spec(rng, vocab, nsrc)
    timed_mode = rng.choice(["none", "all", "mix"])
    conf_mode = rng.choice(["none", "all", "mix"])
    if spec[0] == "class" and spec[1] in NEEDS_CONF and rng.random() < 0.8:
        conf_mode = "all"
    half_timed = True
    if spec[0] == "class" and spec[1] in ("TimeROVER", "FrameROVER") and rng.random() < 0.8:
        timed_mode, half_timed = "all", False
    base_n = rng.randint(0, 40)
    base = [rng.choice(vocab) for _ in range(base_n)]
    if kind == "random" or kind == "one":
        values = [[rng.choice(vocab) for _ in range(rng.randint(0, 40))] for _ in range(nsrc)]
    elif kind == "equal":
        values = [list(base) for _ in range(nsrc)]
    else:
        ch = Channel(rng.choice([0.0, 0.1, 0.3]), rng.choice([0.0, 0.1, 0.2]), rng.choice([0.0, 0.1, 0.2]), "none")
        pool = vocab if len(vocab) > 1 else vocab + ["z"]
        values = [corrupt(base, ch, pool, rng)[0] for _ in range(nsrc)]
    weight_mode = rng.choice(["equal", "random"])
    named = rng.random() < 0.3
    shared_times = kind == "equal" and timed_mode == "all" and rng.random() < 0.5
    first_times = None
    sources = []
    for k, vals in enumerate(values):
        timed = {"none": False, "all": True, "mix": rng.random() < 0.5}[timed_mode]
        confed = {"none": False, "all": True, "mix": rng.random() < 0.5}[conf_mode]
        times = times_for(rng, len(vals)) if timed else [None] * len(vals)
        if shared_times:
            first_times = first_times or times_for(rng, len(vals))
            times = first_times
        tokens = tuple(make_token(rng, v, t, "x" if confed else None, half_timed) for v, t in zip(vals, times))
        weight = 1.0 if weight_mode == "equal" else rng.uniform(0.001, 5.0)
        sources.append(Hypothesis(tokens, f"s{k}" if named else "", weight))
    return kind, sources, spec


def generate_spec(rng, vocab, nsrc):
    r = rng.random()
    if r < 0.35:
        return ("class", rng.choice(CLASSES))
    if r < 0.40:
        return ("kw", "TwoLevelROVER", (("align", rng.choice(["aligned", "right", "left"])), ("contested", rng.choice(["tie", "no_majority"]))))
    if r < 0.45 and nsrc > 0:
        return ("fit", rng.choice(FIT_CLASSES), rng.randrange(10**6), tuple(vocab))
    if r < 0.75:
        return ("rover", rng.choice(ORDERS), rng.choice(ALIGNERS), rng.choice([2, 3]))
    if r < 0.80:
        return ("poa", rng.choice(sorted(POA_COSTS)), rng.choice(["path", "vote"]))
    policies = []
    for _ in range(rng.randint(1, 3)):
        p = rng.choice(["abstain", "protect", "blend", "arbitrate"])
        if p == "abstain":
            policies.append((p, rng.choice([0.0, 0.1, 0.5, 1.0]), rng.choice([None, 0.5, 0.9]),
                             rng.choice(["mask", "null", "keep_anchor"]), rng.choice([0, 0, 1, 1, 2, 5, "s0", "s1"])))
        elif p == "protect":
            members = tuple(rng.sample(vocab, rng.randint(0, min(3, len(vocab)))))
            policies.append((p, members, rng.choice(["flag", "keep_anchor", "abstain"]),
                             rng.choice(["heaviest", 0, 1, 4])))
        elif p == "arbitrate":
            free = tuple(vocab) if rng.random() < 0.5 else ()
            policies.append((p, rng.randrange(1000), rng.choice([0.0, 0.5, 1.0]), rng.choice([None, 0.9]),
                             rng.choice([0, 1, 3]), free))
        else:
            policies.append((p, rng.randrange(1000), rng.choice([0.0, 1.0, 5.0]), rng.random() < 0.3))
    return ("policy", rng.choice(["ROVER", "MinRiskROVER"]), rng.choice(ORDERS), tuple(policies))


def _aligner(kind, order, span=2):
    if kind == "positional":
        return PositionalAligner()
    if kind == "anchored":
        return ProgressiveAligner(order=order, anchor=span, exact_cells=1)
    if kind == "unit":
        return ProgressiveAligner(order=order, boundary="unit")
    return ProgressiveAligner(order=order)


def _scorer(seed):
    def score(decision, network):
        return {c.key: (zlib.crc32(repr(c.key).encode()) ^ seed) % 9 for c in decision.candidates}
    return score


def _judge(seed, free):
    """Keeps the vote, returns an offered form or, with words in `free`, a free form. The choice follows the span."""
    def judge(span):
        rng = random.Random(zlib.crc32(repr(span).encode()) ^ seed)
        if free and rng.random() < 0.5:
            return tuple(rng.choice(free) for _ in range(rng.randint(0, 6)))
        return rng.choice([None, *(f.values for f in span.forms)])
    return judge


def train_items(spec, nsrc):
    """Training items for a fit class: `nsrc` sources for each item, and one reference. The label classes get
    sequences of equal length."""
    _, name, seed, vocab = spec
    rng = random.Random(seed)
    items, references = [], []
    for _ in range(rng.randint(1, 4)):
        reference = [rng.choice(vocab) for _ in range(rng.randint(1, 8))]
        if name in LABEL_CLASSES:
            sources = [[v if rng.random() < 0.7 else rng.choice(vocab) for v in reference] for _ in range(nsrc)]
        else:
            channel = Channel(0.2, 0.1, 0.1, "none")
            sources = [corrupt(reference, channel, list(vocab) + ["z"], rng)[0] for _ in range(nsrc)]
        items.append([Hypothesis.of([Token(v, conf=rng.random()) for v in src]) for src in sources])
        references.append(reference)
    return items, references


def train_unequal(spec, nsrc):
    """True when a training source has another token count than its reference."""
    items, references = train_items(spec, nsrc)
    return any(len(src.tokens) != len(ref) for item, ref in zip(items, references) for src in item)


def trained_disagreement(spec, nsrc):
    """True when a training item has a slot with two or more candidates that the reference fills 1:1. This
    follows the rule of `IROVER.fit` with the public aligner, and does not call `IROVER`."""
    items, references = train_items(spec, nsrc)
    for item, reference in zip(items, references):
        net = ProgressiveAligner().build(item)
        steps = align(Hypothesis.of(reference).tokens, net.slots, pyrover.ZeroOne(), net)
        if any(len(net.slots[step.slots[0]].weights) >= 2 for step in steps if step.slots[1] - step.slots[0] == 1):
            return True
    return False


def build_engine(spec, nsrc=0):
    if spec[0] == "class":
        return getattr(pyrover, spec[1])()
    if spec[0] == "kw":
        return getattr(pyrover, spec[1])(**dict(spec[2]))
    if spec[0] == "fit":
        items, references = train_items(spec, nsrc)
        return getattr(pyrover, spec[1])().fit(items, references)
    if spec[0] == "rover":
        _, order, aligner, span = spec
        if aligner == "positional":
            return ROVER(aligner=PositionalAligner())
        return ROVER(aligner=_aligner(aligner, order, span))
    if spec[0] == "poa":
        cost = POA_COSTS[spec[1]]
        return pyrover.POAROVER(cost=cost) if spec[2] == "path" else ROVER(aligner=pyrover.POAligner(cost))
    _, base, order, policies = spec
    made = []
    for p in policies:
        if p[0] == "abstain":
            made.append(Abstain(p[1], p[2], p[3], anchor=p[4]))
        elif p[0] == "protect":
            made.append(Protect({"c": set(p[1])}, p[2], anchor=p[3]))
        elif p[0] == "arbitrate":
            made.append(Arbitrate(_judge(p[1], p[5]), p[2], p[3], p[4], free_form=bool(p[5])))
        else:
            protect = {"c": {"a", 1}} if p[3] else None
            made.append(Blend(_scorer(p[1]), p[2], protect))
    return getattr(pyrover, base)(order=order, policies=made)


def label(spec):
    if spec[0] == "class":
        return spec[1]
    if spec[0] == "kw":
        return f"{spec[1]}[{','.join(f'{k}={v}' for k, v in spec[2])}]"
    if spec[0] == "fit":
        return f"{spec[1]}(fit)"
    if spec[0] == "rover":
        return f"ROVER[order={spec[1]},aligner={spec[2]}]" if spec[2] != "positional" else "ROVER[aligner=positional]"
    if spec[0] == "poa":
        return f"POAROVER[cost={spec[1]}]" if spec[2] == "path" else f"ROVER[aligner=poa,cost={spec[1]}]"
    return f"{spec[1]}+{'+'.join(p[0].capitalize() for p in spec[3])}"


def refused(spec, hyps, error):
    for cls, message, condition in REFUSALS:
        if re.search(cls, label(spec) + str(spec[:3]), re.I) and re.search(message, str(error), re.I) and condition(hyps, spec, error):
            return True
    return False


# ---- invariants ----------------------------------------------------------------------------------------

class Violation(Exception):
    def __init__(self, name, detail):
        super().__init__(f"{name}: {detail}")
        self.name = name


def check_network(net, decisions=None):
    """I1 and I2. With `decisions`, the network is the round network of `ISRIVote`: a source lacks
    exactly the characters after the round where a region ends (see `check_cut`)."""
    n = len(net.sources)
    if sorted(net.order) != list(range(n)):
        raise Violation("I1 order", f"network.order {net.order} is not a permutation of {n} sources")
    for s in range(n):
        read = []
        for j, slot in enumerate(net.slots):
            if s not in slot.cells:
                raise Violation("I1 cells", f"slot {j} has no cell for source {s}")
            read.extend(slot.cells[s])
        whole = list(range(len(net.sources[s].tokens)))
        if read != whole:
            if decisions is None or read != sorted(set(read)) or not set(read) <= set(whole):
                raise Violation("I2 read-back", f"source {s} read along the slots gives {read}")
            check_cut(net, decisions, s, whole)
    for j, slot in enumerate(net.slots):
        if set(slot.cells) != set(range(n)):
            raise Violation("I1 cells", f"slot {j} has cells for {sorted(slot.cells)}")


def check_cut(net, decisions, s, whole):
    """Each run [a, b) of missing indexes of source `s` is the cut tail of a region. The null candidate won in the
    round of index a - 1, which is the last slot of the region. The next slot is an agreement slot that holds
    index b, or the network ends and b is the token count."""
    where = {i: j for j, slot in enumerate(net.slots) for i in slot.cells[s]}
    present = sorted(where)
    ends = [(a, b) for a, b in zip([-1, *present], [*present, len(whole)]) if b - a > 1]
    for last, nxt in ends:
        first = last + 1
        if last < 0:
            raise Violation("I2 cut", f"source {s} lacks the indexes {first}..{nxt - 1} before its first slot")
        j = where[last]
        if decisions[j].key is not None:
            raise Violation("I2 cut", f"source {s} lacks the indexes {first}..{nxt - 1}, but slot {j} has no null winner")
        if nxt < len(whole):
            if where[nxt] != j + 1 or len(net.slots[j + 1].weights) != 1 or None in net.slots[j + 1].weights:
                raise Violation("I2 cut", f"source {s} lacks the indexes {first}..{nxt - 1}, but index {nxt} is not in the agreement slot after slot {j}")
        elif j != len(net.slots) - 1:
            raise Violation("I2 cut", f"source {s} lacks its last indexes {first}.., but slot {j} is not the last slot")


def check_result(result, spec):
    net = result.network
    check_network(net, result.decisions if spec[:2] == ("class", "ISRIVote") else None)
    if len(result.decisions) != len(net.slots):
        raise Violation("I3 decisions", f"{len(result.decisions)} decisions for {len(net.slots)} slots")
    for j, d in enumerate(result.decisions):
        if d.index != j:
            raise Violation("I3 index", f"decision {j} has index {d.index}")
        if d.key is None and d.tokens != ():
            raise Violation("I3 null", f"decision {j} has key None and tokens {d.tokens}")
        if d.key is not None and not d.tokens and "abstained" not in d.flags and not _empty_key(d.key):
            raise Violation("I3 empty", f"decision {j} has key {d.key!r} and no tokens")
        for s, idx in d.cells.items():
            if not 0 <= s < len(net.sources) or any(not 0 <= i < len(net.sources[s].tokens) for i in idx):
                raise Violation("I5 cells", f"decision {j} cells {d.cells} point outside the sources")
        if d.cells != net.slots[j].cells:
            raise Violation("I5 cells", f"decision {j} cells {d.cells} differ from slot cells {net.slots[j].cells}")
        if d.flags & FORM_FLAGS:
            continue
        offered = _slot_values(net, j)
        for t in d.tokens:
            if t.value == MASK and "abstained" in d.flags:
                continue
            if t.value not in offered:
                raise Violation("I4 P4", f"decision {j} outputs {t.value!r}, not in {sorted(map(repr, offered))}")
    flat = [t for d in result.decisions for t in d.tokens]
    if result.tokens != flat:
        raise Violation("I3 tokens", "result.tokens differs from the tokens of the decisions")
    check_record(result)


# The flags that the built-in classes set. `class_choice` is absent: only a class of a caller sets it.
FLAGS = {"tie", "abstained", "kept_anchor", "time_borrowed", "time_interpolated", "split_merge",
         "convention", "joined", "lm_choice", "classifier_choice", "poa_choice", "priority_choice", "approximate", "member_gap", "single_support",
         "oracle", "unproposed", "vote_shares", "char_vote", "arbitrated", "critical_disagreement", "critical_override", "scorer_blocked", "scorer_tiebreak", "scorer_override"}


def check_record(result):
    """I9: flag names, agreement, `to_dict` and `chunks` keep the data of the result."""
    for d in result.decisions:
        if d.flags - FLAGS:
            raise Violation("I9 flags", f"decision {d.index} has flags {sorted(d.flags - FLAGS)} that no built-in class sets")
        floor = 0 if "unproposed" in d.flags else 1e-300  # no source proposes an unproposed winner
        if not floor <= d.agreement <= 1 + 1e-9:
            raise Violation("I9 agreement", f"decision {d.index} has agreement {d.agreement!r}")
        if d.time_source is not None and not 0 <= d.time_source < len(result.network.sources):
            raise Violation("I9 time_source", f"decision {d.index} has time_source {d.time_source}")
    if all(isinstance(v, (str, int)) for v in result.values):
        json.dumps(result.to_dict())
    parts = result.chunks(3) if result.decisions else []
    if [t for c in parts for t in c.tokens] != result.tokens:
        raise Violation("I9 chunks", "the chunks do not give back the output tokens")


def _empty_key(key):
    return key == ()


def _slot_values(net, j):
    out = set()
    for s, idx in net.slots[j].cells.items():
        for i in idx:
            value = net.sources[s].tokens[i].value
            if isinstance(value, Bin):  # ConfusionNetworkCombination: a token holds a bin of words
                out.update(w for w, _ in value.entries if w is not None)
            else:
                out.add(value)
    return out


def check_times(kind, hyps, spec, result):
    """I6: where `docs/times.md` promises order. Identical sources give rule 1 on every slot: the output
    is the tokens of one source, so its starts do not decrease."""
    if kind != "equal" or spec[0] == "policy":
        return
    if not all(h.tokens and all(t.start is not None and t.end is not None for t in h.tokens) for h in hyps):
        return
    if len({tuple((t.value, t.start, t.end) for t in h.tokens) for h in hyps}) != 1:
        return
    starts = [t.start for t in result.tokens]
    if any(b < a for a, b in zip(starts, starts[1:])):
        raise Violation("I6 times", f"output starts decrease: {starts}")


def run_case(kind, hyps, spec):
    """Returns the result, or None for a documented refusal. Raises on a defect."""
    try:
        engine = build_engine(spec, len(hyps))
        result = engine.combine(list(hyps))
    except ValueError as e:
        if refused(spec, hyps, e):
            return None
        raise
    if hasattr(result, "decisions"):
        check_result(result, spec)
        check_times(kind, hyps, spec, result)
    else:
        check_selection(result, hyps)
    return result


def check_selection(sel, hyps):
    if sel.index is not None and sel.hypothesis != sel.sources[sel.index]:
        raise Violation("I3 select", "the chosen hypothesis is not the indexed source")
    if sel.result is not None:
        check_network(sel.result.network)


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout()


def attempt(kind, hyps, spec):
    """('ok'|'refused', None) or ('fail', signature, message)."""
    signal.signal(signal.SIGPROF, _alarm)
    signal.setitimer(signal.ITIMER_PROF, CASE_SECONDS)  # CPU time, so that a loaded machine is not a hang
    try:
        result = run_case(kind, hyps, spec)
        return ("refused" if result is None else "ok"), None, None
    except Violation as e:
        return "fail", e.name, str(e)
    except _Timeout:
        return "fail", "hang", f"more than {CASE_SECONDS} s of CPU"
    except Exception as e:
        return "fail", f"{type(e).__name__}: {re.sub(r'[0-9]+', 'N', str(e))[:80]}", f"{type(e).__name__}: {e}"
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)


# ---- shrinking -------------------------------------------------------------------------------------------

# A hang costs CASE_SECONDS for each attempt that still hangs, so a hang gets 8 attempts (at most 160 s of CPU), then
# the shrink stops with the smallest case found.
HANG_ATTEMPTS = 8


def shrink(kind, hyps, spec, signature):
    hyps = list(hyps)
    left = HANG_ATTEMPTS

    def holds(candidate, cspec=spec):
        nonlocal left
        if signature == "hang":
            if not left:
                return False
            left -= 1
        status, sig, _ = attempt(kind, candidate, cspec)
        return status == "fail" and sig == signature

    changed = True
    while changed:
        changed = False
        for i in range(len(hyps)):
            trial = hyps[:i] + hyps[i + 1:]
            if holds(trial):
                hyps, changed = trial, True
                break
        if changed:
            continue
        for i, h in enumerate(hyps):
            n = len(h.tokens)
            for size in (n // 2, 1):
                for a in range(0, n, max(size, 1)):
                    if size == 0:
                        continue
                    toks = h.tokens[:a] + h.tokens[a + size:]
                    trial = hyps[:i] + [dataclasses.replace(h, tokens=toks)] + hyps[i + 1:]
                    if holds(trial):
                        hyps, changed = trial, True
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue
        for i, h in enumerate(hyps):  # drop times and confidences, then reset the weight
            plain = tuple(Token(t.value) for t in h.tokens)
            for new in (dataclasses.replace(h, tokens=plain), dataclasses.replace(h, weight=1.0, source="")):
                trial = hyps[:i] + [new] + hyps[i + 1:]
                if new != h and holds(trial):
                    hyps, changed = trial, True
                    break
            if changed:
                break
    return hyps


def show(hyps, spec):
    parts = []
    for h in hyps:
        toks = ", ".join(_tok(t) for t in h.tokens)
        extra = (f", weight={h.weight!r}" if h.weight != 1.0 else "") + (f", source={h.source!r}" if h.source else "")
        parts.append(f"Hypothesis(({toks}{',' if len(h.tokens) == 1 else ''}){extra})")
    return f"spec={spec!r}\nsources=[{', '.join(parts)}]"


def _tok(t):
    args = [repr(t.value)]
    if t.start is not None or t.end is not None or t.conf is not None:
        args += [repr(t.start), repr(t.end)]
    if t.conf is not None:
        args.append(repr(t.conf))
    return f"Token({', '.join(args)})"


# ---- determinism and permutation ------------------------------------------------------------------------------

def digest(result):
    if not hasattr(result, "decisions"):
        return repr((result.index, [(t.value, t.start, t.end, t.conf) for t in result.tokens]))
    return repr([
        (d.key, [(t.value, t.start, t.end, t.conf) for t in d.tokens], sorted(d.flags), d.score, d.margin,
         d.agreement, [(c.key, c.weight, c.score) for c in d.candidates], d.time_source)
        for d in result.decisions
    ])


def digest_run(cases, seed):
    """One line per case: a hash of the output. A subprocess runs this under two PYTHONHASHSEED values."""
    rng = random.Random(seed)
    for i in range(cases):
        kind, hyps, spec = generate(random.Random(rng.randrange(2**62)))
        try:
            result = build_engine(spec, len(hyps)).combine(list(hyps))
            text = digest(result)
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
        print(i, hashlib.sha1(text.encode()).hexdigest()[:12])


def hash_seed_check(cases, seed):
    outs = []
    for hs in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        done = subprocess.run([sys.executable, __file__, "--digest", "--cases", str(cases), "--seed", str(seed)],
                              capture_output=True, text=True, check=True, env=env)
        outs.append(done.stdout.splitlines())
    return len(outs[0]), [a.split()[0] for a, b in zip(*outs) if a != b]


def permutation_check(kind, hyps, order, rng):
    """I8: `order` canonical or centroid gives the same output for a permutation of the sources."""
    if len(hyps) < 2:
        return None
    engine = ROVER(order=order)
    base = _perm_digest(engine.combine(list(hyps)))
    perm = list(hyps)
    rng.shuffle(perm)
    again = _perm_digest(engine.combine(perm))
    return None if base == again else (perm, base, again)


def _perm_digest(result):
    return [(d.key, [(t.value, t.start, t.end, t.conf) for t in d.tokens], sorted(d.flags), d.score, d.margin,
             d.agreement, [(c.key, c.weight, c.score) for c in d.candidates]) for d in result.decisions]


def by_class(engines):
    """[cases, refused cases] of each class, summed over its settings and policies."""
    groups = {}
    for name, (n, count) in engines.items():
        total = groups.setdefault(re.split(r"[+(\[]", name)[0], [0, 0])
        total[0] += n
        total[1] += count
    return groups


# ---- main ----------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hash-cases", type=int, default=1000, help="cases for the PYTHONHASHSEED check; 0 skips it")
    ap.add_argument("--perm-every", type=int, default=10, help="check I8 on every n-th case; 0 skips it")
    ap.add_argument("--digest", action="store_true", help="print one hash per case (used by the hash seed check)")
    ap.add_argument("--out", type=Path, help="write the counts to this JSON file (docs/data/fuzz.json)")
    ap.add_argument("--max-print", type=int, default=3, help="failures to print for each signature")
    args = ap.parse_args(argv)
    if args.digest:
        digest_run(args.cases, args.seed)
        return 0
    started = time.time()
    rng = random.Random(args.seed)
    per_class, per_status, per_refused = Counter(), Counter(), Counter()
    failures: dict[tuple, list] = {}
    perm_fail, first_refused = [], []
    for i in range(args.cases):
        case_seed = rng.randrange(2**62)
        crng = random.Random(case_seed)
        kind, hyps, spec = generate(crng)
        status, sig, message = attempt(kind, hyps, spec)
        per_class[label(spec)] += 1
        per_status[status] += 1
        per_refused[label(spec)] += status == "refused"
        if status == "refused" and i < FIRST:
            first_refused.append(i)
        if status == "fail":
            failures.setdefault((label(spec).split("[")[0].split("+")[0], sig), []).append((i, case_seed, kind, hyps, spec, message))
        if args.perm_every and i % args.perm_every == 0:
            for order in ("canonical", "centroid"):
                try:
                    found = permutation_check(kind, hyps, order, crng)
                except Exception:  # already reported by the main run when the engine fails
                    found = None
                if found:
                    perm_fail.append((i, case_seed, order, hyps, found))
    print(f"cases in: {args.cases}  out: {sum(per_status.values())}  ({dict(per_status)})")
    print("cases per class:")
    for name, n in sorted(per_class.items()):
        print(f"  {n:6d}  {name}  (refused {per_refused[name]})")
    groups = by_class({name: [n, per_refused[name]] for name, n in per_class.items()})
    print(f"refused share per class (ceiling {REFUSED_CEILING}, set by the fuzz, for classes with {MIN_CASES} cases or more):")
    over = []
    for group, (n, count) in sorted(groups.items()):
        share = count / n
        print(f"  {share:5.2f}  {group}  ({count} of {n})")
        if n >= MIN_CASES and share > REFUSED_CEILING:
            over.append(group)
    unfuzzed = sorted(set(pyrover.catalogue()) - set(CLASSES) - set(FIT_CLASSES))
    print(f"catalogue classes that the fuzz does not run ({len(unfuzzed)}): {', '.join(unfuzzed)}")
    if over:
        print(f"REFUSED ABOVE THE CEILING: {', '.join(over)}")
    print(f"failures: {sum(len(v) for v in failures.values())} in {len(failures)} groups")
    for (cls, sig), items in sorted(failures.items()):
        i, case_seed, kind, hyps, spec, message = items[0]
        small = shrink(kind, hyps, spec, sig)
        print(f"\n== {cls} / {sig}: {len(items)} cases; first case {i} (case seed {case_seed}, kind {kind})")
        print(f"   {message[:300]}")
        print("   minimal repro:")
        print("   " + show(small, spec).replace("\n", "\n   "))
        for it in items[1: args.max_print]:
            print(f"   also case {it[0]} (case seed {it[1]})")
    print(f"\nI8 permutation failures: {len(perm_fail)}")
    for i, case_seed, order, hyps, (perm, base, again) in perm_fail[: args.max_print]:
        print(f"  case {i} seed {case_seed} order={order}")
        print("   " + show(hyps, ("ROVER", order)).replace("\n", "\n   "))
        print(f"   permuted source order: {[hyps.index(p) for p in perm] if len(set(map(id, hyps))) == len(hyps) else '?'}")
    hash_diffs = []
    if args.hash_cases:
        n, hash_diffs = hash_seed_check(args.hash_cases, args.seed)
        print(f"I7 PYTHONHASHSEED 0 vs 1: {n} cases, {len(hash_diffs)} differ {hash_diffs[:10]}")
    if args.out:
        args.out.write_text(json.dumps({
            "cases": args.cases, "seed": args.seed, "first_refused": first_refused,
            "engines": {name: [n, per_refused[name]] for name, n in sorted(per_class.items())},
            "status": dict(sorted(per_status.items())), "permutation_failures": len(perm_fail),
            "hash_cases": args.hash_cases, "hash_differences": len(hash_diffs),
        }, indent=1) + "\n")
    print(f"time: {time.time() - started:.1f} s")
    return 1 if failures or perm_fail or hash_diffs or over else 0


if __name__ == "__main__":
    sys.exit(main())
