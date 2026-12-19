"""Study of shared errors on simulated sources.

Run: python bench/shared.py            writes docs/data/shared.json
     python bench/shared.py --plot     also writes docs/img/shared-errors.png (needs matplotlib)
The design is in docs/shared-errors.md.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from itertools import product
from pathlib import Path

from public import shared_errors

from pyrover import (
    ROVER,
    AvgConfidenceROVER,
    BayesROVER,
    DawidSkeneROVER,
    MaxConfidenceROVER,
    WeightedROVER,
    edit_counts,
    paired_bootstrap,
)
from pyrover.sim import Channel, simulate
from pyrover.tokens import Hypothesis, Token

REFERENCES, LENGTH, VOCABULARY, DEV = 400, 25, 500, 200
SOURCES = 5
SEEDS = range(5)
CORRELATIONS = (0.0, 0.1, 0.2, 0.3, 0.5)
DELETION = INSERTION = 0.02
SUBSTITUTION = {"equal": [0.08] * SOURCES, "one good": [0.04] + [0.14] * (SOURCES - 1)}
# scenario -> (source set, sharing model)
SCENARIOS = {
    "equal/all": ("equal", "all"),
    "one good/all": ("one good", "all"),
    "one good/weak": ("one good", "weak"),
}
ALPHAS = (0.2, 0.5, 0.8)
NULL_CONFS = (0.0, 0.3, 0.5)
LABELS = (3, 10, 100, 500)
ORDERS = 10
B, ALPHA, SEED = 2000, 0.025, 0
CLASSES = ("ROVER", "WeightedROVER", "AvgConfidenceROVER", "MaxConfidenceROVER", "BayesROVER", "DawidSkeneROVER")
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "shared.json"


def references(seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    return [[f"w{rng.randrange(VOCABULARY)}" for _ in range(LENGTH)] for _ in range(REFERENCES)]


def correlations(sharing: str, c: float) -> list[float]:
    return [0.0 if sharing == "weak" and k == 0 else c for k in range(SOURCES)]


def sources(refs: list[list[str]], source_set: str, sharing: str, c: float, seed: int) -> list[list[Hypothesis]]:
    """For each reference, the Hypothesis of each source."""
    channels = [Channel(s, DELETION, INSERTION, "overlap") for s in SUBSTITUTION[source_set]]
    vocabulary = [f"w{i}" for i in range(VOCABULARY)]
    out = []
    for i, ref in enumerate(refs):
        sims = simulate(ref, channels, vocabulary, seed=seed * 1000 + i, correlation=correlations(sharing, c))
        out.append([Hypothesis(tuple(Token(v, conf=x) for v, x in zip(items, confs))) for items, confs in sims])
    return out


def errors(ref: list[str], text: str) -> int:
    return edit_counts(" ".join(ref), text).errors


def text(hypothesis: Hypothesis) -> str:
    return " ".join(t.value for t in hypothesis.tokens)


def first_lowest(candidates: list, dev_errors: list[int]):
    """The candidate with the fewest errors; the first one on a tie."""
    return candidates[min(range(len(candidates)), key=lambda i: (dev_errors[i], i))]


def run_cell(source_set: str, sharing: str, c: float, seed: int) -> dict:
    """One seed of one cell. Every choice sees only the development part (the first DEV references)."""
    refs = references(seed)
    hyps = sources(refs, source_set, sharing, c, seed)
    dev_refs, test_refs = refs[:DEV], refs[DEV:]
    dev_hyps, test_hyps = hyps[:DEV], hyps[DEV:]
    base = ROVER()
    dev_nets = [base.align(h) for h in dev_hyps]
    test_nets = [base.align(h) for h in test_hyps]

    def total(rover, nets, rs):
        return sum(errors(r, rover.vote(n).text) for r, n in zip(rs, nets))

    single_dev = [sum(errors(r, text(h[k])) for r, h in zip(dev_refs, dev_hyps)) for k in range(SOURCES)]
    best = first_lowest(list(range(SOURCES)), single_dev)
    dev_wer = [e / (DEV * LENGTH) for e in single_dev]

    weights = [1 - w for w in dev_wer]
    chosen: dict = {"best single": best, "ROVER": None, "WeightedROVER": weights}
    rovers = {"ROVER": base, "WeightedROVER": WeightedROVER(weights)}
    for name, cls in (("AvgConfidenceROVER", AvgConfidenceROVER), ("MaxConfidenceROVER", MaxConfidenceROVER)):
        grid = list(product(ALPHAS, NULL_CONFS))
        scores = [total(cls(alpha, null_conf), dev_nets, dev_refs) for alpha, null_conf in grid]
        chosen[name] = first_lowest(grid, scores)
        rovers[name] = cls(*chosen[name])
    bayes = BayesROVER().fit(dev_hyps, [" ".join(r) for r in dev_refs])
    scores = []
    for labels in LABELS:
        bayes.labels = labels
        scores.append(total(bayes, dev_nets, dev_refs))
    chosen["BayesROVER"] = first_lowest(list(LABELS), scores)
    bayes.labels = chosen["BayesROVER"]
    rovers["BayesROVER"] = bayes
    fits = [DawidSkeneROVER(labels=labels).fit(dev_hyps) for labels in LABELS]
    chosen["DawidSkeneROVER"] = first_lowest(list(LABELS), [total(f, dev_nets, dev_refs) for f in fits])
    rovers["DawidSkeneROVER"] = fits[LABELS.index(chosen["DawidSkeneROVER"])]

    test_errors = {name: [errors(r, rovers[name].vote(n).text) for r, n in zip(test_refs, test_nets)] for name in CLASSES}
    # the weights of a source are set at alignment, so WeightedROVER aligns again
    test_errors["WeightedROVER"] = [errors(r, rovers["WeightedROVER"].combine(h).text) for r, h in zip(test_refs, test_hyps)]
    texts = [[text(h[k]) for h in test_hyps] for k in range(SOURCES)]
    source_errors = [[errors(r, t) for r, t in zip(test_refs, texts[k])] for k in range(SOURCES)]
    orders = []
    for o in range(ORDERS):
        rng = random.Random(f"{seed}:order:{o}")
        total_errors = 0
        for r, h in zip(test_refs, test_hyps):
            perm = list(range(SOURCES))
            rng.shuffle(perm)
            total_errors += errors(r, base.combine([h[i] for i in perm]).text)
        orders.append(total_errors)
    return {
        "chosen": chosen,
        "test_errors": test_errors,
        "source_errors": source_errors,
        "order_errors": orders,
        "refs": [" ".join(r) for r in test_refs],
        "texts": texts,
    }


def interval(a: list[int], b: list[int]) -> dict:
    """a minus b, in WER points, with the paired bootstrap of one group for each reference."""
    p = paired_bootstrap([(LENGTH, x) for x in a], [(LENGTH, y) for y in b], B=B, alpha=ALPHA, seed=SEED)
    return {"delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high, "poi": p.poi}


def wer(counts: list[int]) -> float:
    return 100 * sum(counts) / (LENGTH * len(counts))


def run_cell_pooled(source_set: str, sharing: str, c: float) -> dict:
    runs = [run_cell(source_set, sharing, c, seed) for seed in SEEDS]

    def pooled(get) -> list[int]:
        return [e for run in runs for e in get(run)]

    best_errors = pooled(lambda run: run["source_errors"][run["chosen"]["best single"]])
    rover_errors = pooled(lambda run: run["test_errors"]["ROVER"])
    classes = {}
    for name in CLASSES:
        errs = pooled(lambda run: run["test_errors"][name])
        entry = {"wer": wer(errs), "vs_best": interval(errs, best_errors),
                 "chosen": [run["chosen"][name] for run in runs]}
        if name != "ROVER":
            entry["vs_rover"] = interval(errs, rover_errors)
        classes[name] = entry
    order_wer = [100 * sum(run["order_errors"][o] for run in runs) / (LENGTH * len(runs) * (REFERENCES - DEV))
                 for o in range(ORDERS)]
    uids = [f"{s}:{i}" for s in SEEDS for i in range(REFERENCES - DEV)]
    refs = dict(zip(uids, pooled(lambda run: run["refs"])))
    names = [f"s{k}" for k in range(SOURCES)]
    hyps = {name: dict(zip(uids, pooled(lambda run: run["texts"][k]))) for k, name in enumerate(names)}
    shared = shared_errors(refs, hyps, uids, names)
    return {
        "best_single": {"wer": wer(best_errors), "source": [run["chosen"]["best single"] for run in runs]},
        "source_wer": [wer(pooled(lambda run: run["source_errors"][k])) for k in range(SOURCES)],
        "classes": classes,
        "order": {"lowest": min(order_wer), "highest": max(order_wer)},
        "joint_error_ratio": shared["joint_error_rate_ratio"]["median"],
        "same_output_share": shared["same_output_share"]["median"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    results = {
        "design": {"references": REFERENCES, "length": LENGTH, "vocabulary": VOCABULARY, "development": DEV,
                   "seeds": len(SEEDS), "B": B, "alpha": ALPHA, "seed": SEED, "orders": ORDERS,
                   "correlations": list(CORRELATIONS)},
        "scenarios": {},
    }
    for scenario, (source_set, sharing) in SCENARIOS.items():
        results["scenarios"][scenario] = {}
        for c in CORRELATIONS:
            t0 = time.perf_counter()
            cell = run_cell_pooled(source_set, sharing, c)
            results["scenarios"][scenario][str(c)] = cell
            print(f"{scenario} c={c}: best {cell['best_single']['wer']:.2f} ROVER {cell['classes']['ROVER']['wer']:.2f} "
                  f"({time.perf_counter() - t0:.0f} s)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    if a.plot:
        from report_shared import plot

        plot(results, a.out.parent.parent / "img" / "shared-errors.png")


if __name__ == "__main__":
    main()
