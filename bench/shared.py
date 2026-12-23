"""Study of shared errors on simulated sources.

Run: python bench/shared.py            writes docs/data/shared.json
     python bench/shared.py --system-weights     writes docs/data/system-weights.json
The design is in docs/shared-errors.md, and for the system weights in docs/algorithms/SystemWeightedConfidenceROVER.md.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from public import shared_errors
from results import difference, save, table

from pyrover import (
    ROVER,
    AvgConfidenceROVER,
    BayesROVER,
    DawidSkeneROVER,
    MaxConfidenceROVER,
    SystemWeightedConfidenceROVER,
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
# scenario -> (substitution of each source, confidence of each source), for the system weights
WEIGHT_SCENARIOS = {
    "equal": (SUBSTITUTION["equal"], ["overlap"] * SOURCES),
    "one good": (SUBSTITUTION["one good"], ["overlap"] * SOURCES),
    "two noise": ([0.12] * SOURCES, ["overlap"] * 3 + ["noise"] * 2),
}
WEIGHT_CORRELATIONS = (0.0, 0.2, 0.5)
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
WEIGHT_SEEDS = range(100, 120)
WEIGHT_JOBS = 3  # worker processes of the weight study; the numbers do not depend on it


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


def choose_system_weights(dev_errors) -> tuple:
    """(weights, alpha, null_conf) with the fewest development errors: alpha and null_conf at unit weights, then one
    weight at a time for at most two passes, then alpha and null_conf again. A change needs fewer errors."""
    grid = list(product(ALPHAS, NULL_CONFS))
    weights = (1.0,) * SOURCES
    alpha, null_conf = first_lowest(grid, [dev_errors(weights, *g) for g in grid])
    best = dev_errors(weights, alpha, null_conf)
    for _ in range(2):
        for k, value in product(range(SOURCES), LAMBDAS):
            trial = (*weights[:k], value, *weights[k + 1:])
            found = dev_errors(trial, alpha, null_conf)
            if found < best:
                weights, best = trial, found
    for g in grid:
        found = dev_errors(weights, *g)
        if found < best:
            (alpha, null_conf), best = g, found
    return weights, alpha, null_conf


def weight_nets(scenario: str, c: float, seed: int) -> tuple[list, list]:
    """The references of a seed and their networks."""
    refs = references(seed)
    vocabulary = [f"w{i}" for i in range(VOCABULARY)]
    channels = [Channel(s, DELETION, INSERTION, kind) for s, kind in zip(*WEIGHT_SCENARIOS[scenario])]
    base = ROVER()
    nets = []
    for i, ref in enumerate(refs):
        sims = simulate(ref, channels, vocabulary, seed=seed * 1000 + i, correlation=c)
        nets.append(base.align([Hypothesis(tuple(Token(v, conf=x) for v, x in zip(*sim))) for sim in sims]))
    return refs, nets


def run_weights_seed(scenario: str, c: float, seed: int) -> dict:
    """Test errors of each method. Every choice sees only the development part (the first DEV references)."""
    refs, nets = weight_nets(scenario, c, seed)
    base = ROVER()

    def test(rover) -> list[int]:
        return [errors(r, rover.vote(n).text) for r, n in zip(refs[DEV:], nets[DEV:])]

    def dev(rover) -> int:
        return sum(errors(r, rover.vote(n).text) for r, n in zip(refs[:DEV], nets[:DEV]))

    grid = list(product(ALPHAS, NULL_CONFS))
    out = {"ROVER": test(base)}
    for name, cls in (("AvgConfidenceROVER", AvgConfidenceROVER), ("MaxConfidenceROVER", MaxConfidenceROVER)):
        out[name] = test(cls(*first_lowest(grid, [dev(cls(*g)) for g in grid])))
    unit = first_lowest(grid, [dev(SystemWeightedConfidenceROVER([1] * SOURCES, *g)) for g in grid])
    out["unit weights"] = test(SystemWeightedConfidenceROVER([1] * SOURCES, *unit))
    weights, alpha, null_conf = choose_system_weights(lambda *p: dev(SystemWeightedConfidenceROVER(*p)))
    out["SystemWeightedConfidenceROVER"] = test(SystemWeightedConfidenceROVER(weights, alpha, null_conf))
    return {"test_errors": out, "chosen": [list(weights), alpha, null_conf]}


def run_system_weights() -> dict:
    results = {"design": {"references": REFERENCES, "length": LENGTH, "development": DEV, "seeds": list(WEIGHT_SEEDS),
                          "B": B, "alpha": ALPHA, "seed": SEED, "lambdas": list(LAMBDAS)},
               "scenarios": {}}
    cells = list(product(WEIGHT_SCENARIOS, WEIGHT_CORRELATIONS))
    with ProcessPoolExecutor(WEIGHT_JOBS) as pool:
        seeds = pool.map(run_weights_seed, *zip(*((*cell, seed) for cell in cells for seed in WEIGHT_SEEDS)))
        for scenario, c in cells:
            runs = [next(seeds) for _ in WEIGHT_SEEDS]
            errs = {name: [e for run in runs for e in run["test_errors"][name]] for name in runs[0]["test_errors"]}
            ours = errs["SystemWeightedConfidenceROVER"]
            cell = {"wer": {name: wer(e) for name, e in errs.items()},
                    "against": {name: interval(ours, e) for name, e in errs.items() if e is not ours},
                    "seed_errors": {name: [sum(run["test_errors"][name]) for run in runs] for name in errs},
                    "chosen": [run["chosen"] for run in runs]}
            results["scenarios"].setdefault(scenario, {})[str(c)] = cell
            print(scenario, c, " ".join(f"{name} {value:.2f}" for name, value in cell["wer"].items()), flush=True)
    return results


def system_weight_table(data: dict) -> str:
    names = ("ROVER", "AvgConfidenceROVER", "MaxConfidenceROVER", "unit weights", "SystemWeightedConfidenceROVER")
    header = ["Scenario", "Correlation", "`ROVER`", "`AvgConfidenceROVER`", "`MaxConfidenceROVER`", "Unit weights",
              "`SystemWeightedConfidenceROVER`", "Minus `MaxConfidenceROVER`", "Minus unit weights"]
    rows = [[scenario, c, *(f"{cell['wer'][name]:.2f}" for name in names),
             *(difference(cell["against"][name], 3, 1) for name in ("MaxConfidenceROVER", "unit weights"))]
            for scenario, cells in data["scenarios"].items() for c, cell in cells.items()]
    return table(header, "lrrrrrrll", rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system-weights", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.system_weights:
        data = run_system_weights()
        save("system-weights", data)
        print(system_weight_table(data))
        return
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


if __name__ == "__main__":
    main()
