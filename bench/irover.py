"""IROVER against votes that need no classifier.

Run: python bench/irover.py
The script writes docs/data/irover.json and prints the tables of docs/algorithms/IROVER.md.
"""
from __future__ import annotations

import argparse
import collections
import functools
import random

import pyrover
from pyrover import IROVER, ROVER, BayesROVER, Token
from pyrover.bootstrap import segment_counts
from pyrover.sim import Channel, simulate
from pyrover.voting import FrequencyVoter

from results import against, difference, load, report, save, table

WORDS = 15  # in each reference
PENALTY_ROWS = {"equal noise": "Equal, noise confidence", "unequal": "Unequal, no confidence"}
VOCAB = [f"w{i}" for i in range(40)]


def make_items(seed, count, channels, length=15, correlation=0.0):
    rng = random.Random(f"items:{seed}")
    items = []
    for k in range(count):
        reference = [rng.choice(VOCAB) for _ in range(length)]
        outs = simulate(reference, channels, VOCAB, seed=seed * 10000 + k, correlation=correlation)
        sources = [[Token(v, conf=c) for v, c in zip(values, confs)] for values, confs in outs]
        items.append((sources, reference))
    return items


def outputs_of(engine, items):
    return [engine.combine(sources).values for sources, _ in items]


def counts(engine, items):
    return segment_counts([r for _, r in items], outputs_of(engine, items))


def rate_of(c):
    return sum(e for _, e in c) / sum(n for n, _ in c)


def split_run(seed, channels, **kwargs):
    train = make_items(seed, 200, channels, **kwargs)
    test = make_items(seed + 1000, 200, channels, **kwargs)
    return train, test


def fit_irover(train, **kwargs):
    return IROVER(**kwargs).fit([s for s, _ in train], [r for _, r in train])


def strip_confidence(items):
    return [([[Token(t.value) for t in source] for source in sources], reference) for sources, reference in items]


CHANNELS = {
    "informative": [
        Channel(substitution=s, deletion=d, insertion=i, confidence="informative")
        for s, d, i in [(0.12, 0.04, 0.03), (0.15, 0.05, 0.04), (0.18, 0.05, 0.05), (0.2, 0.06, 0.05), (0.25, 0.06, 0.06)]
    ],
    "equal noise": [Channel(substitution=0.2, deletion=0.05, insertion=0.05, confidence="noise")] * 5,
    "unequal noise": [Channel(substitution=s, deletion=0.04, insertion=0.04, confidence="noise") for s in (0.05, 0.15, 0.3, 0.4, 0.5)],
    "unequal": [Channel(substitution=s, deletion=0.04, insertion=0.04, confidence="none") for s in (0.05, 0.12, 0.2, 0.3, 0.4)],
}
SEEDS = {"informative": (1,), "equal noise": range(21, 27), "unequal noise": (3,), "unequal": range(11, 16)}
PENALTIES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def penalised(p):
    return ROVER(voter=FrequencyVoter(null_penalty=p))


@functools.lru_cache(maxsize=None)
def study(name, seed):
    """The errors of each system on the 200 test items, and the settings that the training part chooses."""
    train, test = split_run(seed, CHANNELS[name])
    counted, chosen = {"ROVER": counts(ROVER(), test), "IROVER": counts(fit_irover(train), test)}, {}
    if name == "informative":
        rule = pyrover.MaxConfidenceROVER
        _, alpha, null_conf = min(
            (rate_of(counts(rule(alpha=a, null_conf=n), train)), a, n)
            for a in (0.1, 0.3, 0.5, 0.7, 0.9) for n in (0.2, 0.4, 0.6, 0.8)
        )
        chosen = {"alpha": alpha, "null_conf": null_conf}
        counted["MaxConfidenceROVER"] = counts(rule(), test)
        counted["MaxConfidenceROVER, chosen"] = counts(rule(**chosen), test)
    if name == "equal noise":
        counted["IROVER, no confidence"] = counts(fit_irover(strip_confidence(train)), strip_confidence(test))
    if name == "unequal":
        counted["BayesROVER"] = counts(BayesROVER().fit([s for s, _ in train], [r for _, r in train]), test)
    if name in ("equal noise", "unequal"):
        penalty = min(PENALTIES, key=lambda p: (rate_of(counts(penalised(p), train)), abs(p - 1)))
        chosen = {"null_penalty": penalty}
        counted["ROVER, null penalty"] = counts(penalised(penalty), test)
    return {system: [e for _, e in c] for system, c in counted.items()}, chosen


@functools.lru_cache(maxsize=None)
def changed_slots():
    """Seed 21, equal sources, no confidence: (a tie, `ROVER` gives null, the two vote counts, decisions) that `IROVER` changes."""
    train, test = split_run(21, CHANNELS["equal noise"])
    engine = fit_irover(strip_confidence(train))
    kinds = collections.Counter()
    for sources, _ in strip_confidence(test):
        for a, b in zip(ROVER().combine(sources).decisions, engine.combine(sources).decisions):
            if a.key != b.key:
                assert b.key is not None
                kinds["tie" in a.flags, a.key is None, *(round(c.weight) for c in a.candidates[:2])] += 1
    return [[*kind, n] for kind, n in kinds.most_common()]


def run(name: str, seed: int) -> dict:
    """The errors of each test item for each system, the chosen settings, and `IROVER` minus each other system."""
    errors, chosen = study(name, seed)
    counts = {system: [(WORDS, e) for e in row] for system, row in errors.items()}
    return {"errors": errors, "chosen": chosen, "against": {
        system: against(counts["IROVER"], c, seed=0, samples=1000) for system, c in counts.items() if system != "IROVER"}}


def wer(x: dict, system: str) -> float:
    return 100 * sum(x["errors"][system]) / (WORDS * len(x["errors"][system]))


def tables(data: dict) -> dict[str, str]:
    def rates(x, *systems):
        return [f"{wer(x, s):.2f}" for s in systems]

    def minus(x, *systems):
        return [difference(x["against"][s]) for s in systems]

    (informative,), equal, unequal = (data[k].values() for k in ("informative", "equal noise", "unequal"))
    alpha, null_conf = (informative["chosen"][k] for k in ("alpha", "null_conf"))
    rule = {"MaxConfidenceROVER": "defaults, `alpha=0.7`, `null_conf=0.6`",
            "MaxConfidenceROVER, chosen": f"chosen on the training part, `alpha={alpha}`, `null_conf={null_conf}`"}
    slots = [["tie" if tie else "no tie", f"{a} against {b}", "null" if null else "a word", "another word" if not null else "a word", n]
             for (tie, null, a, b, n) in data["changed slots"]]
    interval = "95 % interval"
    return {
        "informative": table(["System", "WER (%)"], "ll", [["`ROVER()`", *rates(informative, "ROVER")], ["`IROVER`", *rates(informative, "IROVER")]]),
        "rule": table(["`MaxConfidenceROVER`", "WER (%)", f"`IROVER` minus it, points, {interval}"], "lrl", [
            [label, *rates(informative, s), *minus(informative, s)] for s, label in rule.items()]),
        "equal noise": table(["Seed", "`ROVER()`", "`IROVER`", "`IROVER`, no confidence", f"`IROVER` minus `ROVER()`, {interval}"], "lllll", [
            [seed, *rates(x, "ROVER", "IROVER", "IROVER, no confidence"), *minus(x, "ROVER")] for seed, x in zip(data["equal noise"], equal)]),
        "changed slots": table(["Slot in `ROVER()`", "Votes", "`ROVER()` gives", "`IROVER` gives", "Decisions"], "llllr", slots),
        "unequal": table(["Seed", "`IROVER`", "`ROVER()`", "`BayesROVER`", f"`IROVER` minus `ROVER()`, {interval}", f"`IROVER` minus `BayesROVER`, {interval}"], "llllll", [
            [seed, *rates(x, "IROVER", "ROVER", "BayesROVER"), *minus(x, "ROVER", "BayesROVER")] for seed, x in zip(data["unequal"], unequal)]),
        "penalty": table(["Sources", "Seed", "Chosen `p`", "`ROVER`, null penalty `p`", "`IROVER`", f"`IROVER` minus the penalty, {interval}"], "lrrrrl", [
            [label, seed, x["chosen"]["null_penalty"], *rates(x, "ROVER, null penalty", "IROVER"), *minus(x, "ROVER, null penalty")]
            for name, label in PENALTY_ROWS.items() for seed, x in data[name].items()]),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("irover", {**{name: {seed: run(name, seed) for seed in seeds} for name, seeds in SEEDS.items()}, "changed slots": changed_slots()})
    report(tables(load("irover")))
