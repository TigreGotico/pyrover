"""Calibrated confidences on simulated sources.

Run: python bench/calibration.py
The script writes docs/data/calibration.json and prints the tables of docs/calibration.md.
"""
from __future__ import annotations

import argparse
import functools
import random

from pyrover import AvgConfidenceROVER, Calibrate, Hypothesis, Token
from pyrover.bootstrap import segment_counts
from pyrover.calibrate import HistogramBinning, PlattScaling, ece, nce, word_labels
from pyrover.sim import Channel, simulate

from results import against, difference, load, report, save, table

METHODS = {"histogram": "histogram", "platt": "Platt, logit"}
SOURCES = ("0 (cubed)", "1 (informative)", "2 (overlap)")
SEEDS, WORDS = range(1, 6), 20  # words in each reference
VOCAB = [f"w{i}" for i in range(30)]
CHANNELS = [
    Channel(substitution=0.15, deletion=0.03, insertion=0.03, confidence="informative"),
    Channel(substitution=0.2, deletion=0.03, insertion=0.03, confidence="informative"),
    Channel(substitution=0.25, deletion=0.03, insertion=0.03, confidence="overlap"),
]


def make_items(seed, count=150, length=20):
    """Items of three sources. Source 0 has its confidence cubed, so it is too low."""
    rng = random.Random(f"ref:{seed}")
    items, refs = [], []
    for j in range(count):
        ref = [rng.choice(VOCAB) for _ in range(length)]
        sims = simulate(ref, CHANNELS, VOCAB, seed=seed * 100000 + j)
        hyps = []
        for k, (words, confs) in enumerate(sims):
            if k == 0:
                confs = [c**3 for c in confs]
            hyps.append(Hypothesis(tuple(Token(w, conf=c) for w, c in zip(words, confs)), source=f"s{k}"))
        items.append(hyps)
        refs.append(" ".join(ref))
    return items, refs


def source_scores(items, refs, k):
    conf, label = [], []
    for hyps, ref in zip(items, refs):
        conf += [t.conf for t in hyps[k].tokens]
        label += word_labels(ref, hyps[k])
    return conf, label


CALIBRATORS = {"histogram": HistogramBinning, "platt": PlattScaling}


@functools.lru_cache(maxsize=None)
def held_out(method):
    """For each source: the raw and the calibrated ECE and NCE on 150 items that the fit did not see."""
    train, train_refs = make_items(1)
    test, test_refs = make_items(2)
    cal = Calibrate(CALIBRATORS[method]()).fit(train, train_refs)
    after = [cal.apply(h) for h in test]
    out = []
    for k in range(3):
        (raw, label), (calibrated, _) = source_scores(test, test_refs, k), source_scores(after, test_refs, k)
        out.append({"ece": [ece(raw, label), ece(calibrated, label)], "nce": [nce(raw, label), nce(calibrated, label)]})
    return out


@functools.lru_cache(maxsize=None)
def vote(seed):
    """The (words, errors) of each of 100 held-out items, with the raw and with the calibrated confidences."""
    train, train_refs = make_items(10 + seed)
    test, test_refs = make_items(20 + seed, count=100)
    cal = Calibrate().fit(train, train_refs)
    rover = AvgConfidenceROVER(alpha=0.2, null_conf=0.8)
    return [segment_counts(test_refs, [rover(h) for h in hyps]) for hyps in (test, [cal.apply(h) for h in test])]


def interval(raw: list[int], calibrated: list[int], seed: int) -> dict:
    """The WER of the raw run minus the WER of the calibrated run."""
    return against(*([(WORDS, e) for e in errors] for errors in (raw, calibrated)), seed=seed, samples=500)


def votes(seed: int) -> dict:
    raw, calibrated = ([e for _, e in counts] for counts in vote(seed))
    return {"raw": raw, "calibrated": calibrated, "delta": interval(raw, calibrated, seed)}


def tables(data: dict) -> dict[str, str]:
    def wer(errors):
        return f"{sum(errors) / (WORDS * len(errors)):.4f}"
    return {
        "scores": table(["Source", "Method", "ECE raw", "ECE calibrated", "NCE raw", "NCE calibrated"], "llrrrr", [
            [source, label, *(f"{x:.4f}" for metric in ("ece", "nce") for x in data["scores"][method][i][metric])]
            for i, source in enumerate(SOURCES) for method, label in METHODS.items()]),
        "vote": table(["Seed", "WER raw", "WER calibrated", "delta", "Interval"], "rrrrl", [
            [seed, wer(x["raw"]), wer(x["calibrated"]), *difference(x["delta"], 4, 1).split(" ", 1)] for seed, x in data["votes"].items()]),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("calibration", {"scores": {method: held_out(method) for method in METHODS}, "votes": {seed: votes(seed) for seed in SEEDS}})
    report(tables(load("calibration")))
