"""Anchored cost against the Myers distance on 1,000 long synthetic pairs. Run: python bench/anchors.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from test_anchors import optimal_rate  # noqa: E402

vocab = [f"w{i}" for i in range(2000)]
optimal, worst = optimal_rate(vocab, lambda rng: [rng.choice(vocab) for _ in range(2000)])
print(f"anchor=3: optimal on {optimal} of 1000 pairs")
print("(pair, anchored cost, optimal cost):", worst[:10])
