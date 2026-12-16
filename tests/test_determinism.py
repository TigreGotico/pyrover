from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = """
import random
from pyrover import Hypothesis, ProgressiveAligner, Token, MinRiskROVER, AvgConfidenceROVER, ROVER

rng = random.Random(7)
for _ in range(50):
    sources = [
        " ".join(rng.choice("abcd") for _ in range(rng.randint(0, 12)))
        for _ in range(rng.randint(2, 5))
    ]
    hyps = [Hypothesis.of(s, weight=rng.choice([1, 1, 2])) for s in sources]
    for order in ("given", "weight"):
        print(ProgressiveAligner(order=order).build(hyps).pretty())
        print("--")
    toks = [
        Hypothesis.of([Token(w, conf=rng.random()) for w in s.split()], weight=h.weight)
        for s, h in zip(sources, hyps)
    ]
    for order in ("canonical", "centroid"):
        print(ProgressiveAligner(order=order).build(hyps).pretty())
        print("~~")
    for rover in (ROVER(), AvgConfidenceROVER(), MinRiskROVER(), ROVER(order="centroid")):
        result = rover.combine(toks)
        print(result.text)
        print([(d.key, d.score, d.margin, d.agreement, sorted(d.flags)) for d in result.decisions])
        print("==")
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=ROOT,
    )
    return done.stdout


def test_pretty_is_identical_for_three_hash_seeds():
    outputs = [run(seed) for seed in (0, 1, 2)]
    assert outputs[0].count("--") == 100
    assert outputs[0].count("~~") == 100
    assert outputs[0].count("==") == 200
    assert outputs[0] == outputs[1] == outputs[2]
