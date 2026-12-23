"""Calibrated confidences on simulated sources. The generator is in tests/test_calibrate.py.

Run: python bench/calibration.py
The script writes docs/data/calibration.json and prints the tables of docs/calibration.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from results import against, difference, load, report, save, table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_calibrate import held_out, vote  # noqa: E402

METHODS = {"histogram": "histogram", "platt": "Platt, logit"}
SOURCES = ("0 (cubed)", "1 (informative)", "2 (overlap)")
SEEDS, WORDS = range(1, 6), 20  # words in each reference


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
    save("calibration", {"scores": {method: held_out(method) for method in METHODS}, "votes": {seed: votes(seed) for seed in SEEDS}})
    report(tables(load("calibration")))
