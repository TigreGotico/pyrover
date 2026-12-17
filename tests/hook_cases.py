"""Random inputs and engines for the comparison of the vote across versions (no language model needed)."""
from __future__ import annotations

import math
import random

from pyrover import (
    AvgConfidenceROVER,
    ConfusionNetwork,
    ConfusionNetworkCombination,
    CrowdKitROVER,
    Hypothesis,
    MinRiskROVER,
    NBestList,
    NBestROVER,
    ROVER,
    SplitMergeROVER,
    TimeROVER,
    Token,
    WeightedROVER,
)

WORDS = ["a", "b", "c", "d", "ab", "cd"]
NAMES = [
    "ROVER", "WeightedROVER", "AvgConfidenceROVER", "MinRiskROVER", "SplitMergeROVER",
    "CrowdKitROVER", "CrowdKitMBR", "TimeROVER", "NBestROVER", "ConfusionNetworkCombination",
]


def make_case(seed: int) -> dict:
    rng = random.Random(seed)
    n = rng.randint(2, 5)
    texts = [[rng.choice(WORDS) for _ in range(rng.randint(0, 9))] for _ in range(n)]
    case = {
        "texts": [" ".join(t) for t in texts],
        "weights": [rng.choice([1, 2, 3]) for _ in range(n)],
        "conf": [Hypothesis.of([Token(w, conf=rng.random()) for w in t]) for t in texts],
        "timed": [
            Hypothesis.of([Token(w, i + rng.random() * 0.4, i + 0.5 + rng.random() * 0.4) for i, w in enumerate(t)])
            for t in texts
        ],
        "nbest": [],
        "cn": [],
    }
    for k, t in enumerate(texts):
        variants = [t] + [[rng.choice(WORDS) if rng.random() < 0.3 else w for w in t] for _ in range(rng.randint(0, 2))]
        case["nbest"].append(NBestList([" ".join(v) for v in variants], [[-rng.random() * 3] for _ in variants], source=f"s{k}"))
        case["cn"].append(ConfusionNetwork.of(
            [{w: 0.7, rng.choice([x for x in WORDS if x != w]): 0.3} if rng.random() < 0.5 else {w: 1.0} for w in t], source=f"s{k}"
        ))
    return case


def make_engine(name: str):
    return {
        "ROVER": lambda: ROVER(),
        "WeightedROVER": lambda: WeightedROVER(weights=[1, 1, 1, 1, 1], null_penalty=1.0),
        "AvgConfidenceROVER": lambda: AvgConfidenceROVER(default_conf=0.5),
        "MinRiskROVER": lambda: MinRiskROVER(),
        "SplitMergeROVER": lambda: SplitMergeROVER(),
        "CrowdKitROVER": lambda: CrowdKitROVER(),
        "CrowdKitMBR": lambda: CrowdKitROVER(mbr=0.5),
        "TimeROVER": lambda: TimeROVER(),
        "NBestROVER": lambda: NBestROVER(),
        "ConfusionNetworkCombination": lambda: ConfusionNetworkCombination(),
    }[name]()


def run(name: str, case: dict) -> dict:
    engine = make_engine(name)
    n = len(case["texts"])
    if name == "WeightedROVER":
        return WeightedROVER(weights=case["weights"][:n]).combine(case["texts"]).to_dict()
    inputs = {
        "AvgConfidenceROVER": "conf", "TimeROVER": "timed", "NBestROVER": "nbest",
        "ConfusionNetworkCombination": "cn",
    }.get(name, "texts")
    return engine.combine(case[inputs]).to_dict()
