"""Crowd aggregation on CrowdSpeech (Pavlichenko, Stelmakh and Ustalov 2021).

Run: python bench/crowd.py --data DIR [--splits dev-clean,dev-other,test-clean,test-other] [--out docs/data/crowd.json]
DIR holds crowdspeech-<split>-crowd.tsv and crowdspeech-<split>-gt.txt (Zenodo record 5574585, CC BY 4.0).
The normalisation and the metric are the evaluation rule of the CrowdSpeech code: it is the rule of the comparison,
not part of pyrover. The metric is the mean over recordings of the word error rate of each recording.
The design is in docs/domains/crowd.md.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from pyrover import (
    RASA,
    ROVER,
    AgreementROVER,
    BayesROVER,
    CharROVER,
    CrowdKitROVER,
    DawidSkeneROVER,
    HybridSelect,
    MajoritySelect,
    MBRSelect,
    OracleSelect,
    Select,
    SequenceMajorityVoting,
    SequenceMaximumSimilarity,
    TwoLevelROVER,
    edit_counts,
    paired_bootstrap,
    read_crowd,
)
from pyrover.selection import _chi2_isf

SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")
B, ALPHA, SEED = 2000, 0.025, 0
EXCLUDE = re.compile(r"(\s{2,})|([^\w' ]|^\s+|\s+$)")
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "crowd.json"

CLASSES = {
    "ROVER": lambda: ROVER(),
    "ROVER(centroid)": lambda: ROVER(order="centroid"),
    "CrowdKitROVER": lambda: CrowdKitROVER(),
    "MBRSelect": lambda: MBRSelect(),
    "MajoritySelect": lambda: MajoritySelect(),
    "HybridSelect": lambda: HybridSelect(),
    "CharROVER": lambda: CharROVER(),
    "TwoLevelROVER": lambda: TwoLevelROVER(),
}
WORKER_CLASSES = ("DawidSkeneROVER(by=source)", "AgreementROVER(by=source)", "BayesROVER(by=source)")
EMBEDDING_CLASSES = ("SequenceMajorityVoting", "SequenceMaximumSimilarity", "RASA(by=source)")
ALPHABET = {c: i for i, c in enumerate(" 'abcdefghijklmnopqrstuvwxyz")}  # any other character is one more symbol
PRIOR, PRIORS = 10, (0, 1, 3, 10, 30, 100)  # the prior of the page; the sweep on dev-clean
PUBLISHED = {  # Table 4 of the paper, WER in percent
    "dev-clean": {"Oracle": 3.81, "Random": 17.39, "ROVER": 6.76, "RASA": 7.50, "HRRASA": 7.45},
    "dev-other": {"Oracle": 8.26, "Random": 27.73, "ROVER": 13.19, "RASA": 14.21, "HRRASA": 14.20},
    "test-clean": {"Oracle": 4.32, "Random": 18.89, "ROVER": 7.29, "RASA": 8.60, "HRRASA": 8.59},
    "test-other": {"Oracle": 8.50, "Random": 27.28, "ROVER": 13.41, "RASA": 15.67, "HRRASA": 15.66},
}


def normalize(s: str) -> str:
    return EXCLUDE.sub("", s.lower().replace("ё", "е"))


def tokens(s: str) -> list[str]:
    return normalize(s).split()


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    """Independent edit distance, used to check `edit_counts`."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        new = [i]
        for j, h in enumerate(hyp, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (r != h)))
        row = new
    return row[-1]


def read_split(data: Path, split: str):
    crowd = read_crowd((data / f"crowdspeech-{split}-crowd.tsv").read_text(encoding="utf-8"), tokenizer=tokens)
    truth = {}
    for line in (data / f"crowdspeech-{split}-gt.txt").read_text(encoding="utf-8").splitlines():
        name, text = line.split("\t")
        truth[name] = tokens(text)
    return crowd, truth


def errors(ref: list[str], out: list[str]) -> int:
    return edit_counts(ref, out).errors


def score(counts: list[tuple[int, int]]) -> tuple[float, float]:
    """The mean per-recording WER, and the pooled WER, both in percent. A recording with no reference word
    counts 0 when the output is empty and 1 for each output word otherwise."""
    per = [e / n if n else float(e > 0) for n, e in counts]
    return 100 * sum(per) / len(per), 100 * sum(e for _, e in counts) / sum(n for n, _ in counts)


@functools.lru_cache(maxsize=None)
def bigrams(text: str) -> tuple[float, ...]:
    """The counts of the pairs of neighbouring characters, with a space at each end, scaled to length 1."""
    size = len(ALPHABET) + 1
    codes = [ALPHABET.get(c, size - 1) for c in f" {text} "]
    counts = Counter(a * size + b for a, b in zip(codes, codes[1:]))
    length = math.hypot(*counts.values())
    return tuple(counts[i] / length for i in range(size * size))


def embed(h) -> tuple[float, ...]:
    """The embedding of the page: a choice of pyrover that needs no model, not the encoder of a paper."""
    return bigrams(" ".join(t.value for t in h.tokens))


def run_class(make, crowd, truth) -> tuple[list[tuple[int, int]], float]:
    start = time.perf_counter()
    system = make()
    counts = []
    for name, hyps in crowd.items():
        if isinstance(system, Select):
            out = [t.value for t in system.combine(hyps).hypothesis.tokens]
        else:
            out = system(hyps).split()
        counts.append((len(truth[name]), errors(truth[name], out)))
    return counts, time.perf_counter() - start


def fit_unsupervised(cls, crowd, prior):
    """The crowd answers of the split are the fit data; there is no reference, as in crowd-kit."""
    return cls(by="source", prior=prior).fit(list(crowd.values()))


def fit_bayes(crowd, truth, names, prior):
    return BayesROVER(by="source", prior=prior).fit([crowd[n] for n in names], [truth[n] for n in names])


def worker_statistics(crowd, seen=None) -> dict:
    """The workers of a split and their answers; `seen` is the set of workers of dev-clean."""
    answers = Counter(h.source for hyps in crowd.values() for h in hyps)
    q1, median, q3 = statistics.quantiles(answers.values(), n=4, method="inclusive")
    stats = {"workers": len(answers), "answers_per_worker": {"median": median, "q1": q1, "q3": q3}}
    if seen is not None:
        stats["share_of_answers_by_workers_of_dev_clean"] = sum(n for w, n in answers.items() if w in seen) / sum(answers.values())
    return stats


def worker_report(data: Path, splits: list[str]) -> dict:
    """The worker-keyed classes. `DawidSkeneROVER` and `AgreementROVER` are fitted on the crowd answers of the
    split they vote on. `BayesROVER` is fitted with the references of dev-clean and votes on the other splits;
    a worker that dev-clean does not have gets the pooled accuracy."""
    clean, clean_truth = read_split(data, "dev-clean")
    seen = {h.source for hyps in clean.values() for h in hyps}
    start = time.perf_counter()
    bayes = fit_bayes(clean, clean_truth, list(clean), PRIOR)
    bayes_fit_seconds = time.perf_counter() - start
    out = {}
    for split in splits:
        crowd, truth = read_split(data, split)
        baselines = {n: run_class(CLASSES[n], crowd, truth)[0] for n in ("ROVER", "CrowdKitROVER")}
        report = {"workers": worker_statistics(crowd, None if split == "dev-clean" else seen), "classes": {}}
        systems = {
            WORKER_CLASSES[0]: lambda: fit_unsupervised(DawidSkeneROVER, crowd, PRIOR),
            WORKER_CLASSES[1]: lambda: fit_unsupervised(AgreementROVER, crowd, PRIOR),
        }
        if split != "dev-clean":
            systems[WORKER_CLASSES[2]] = lambda: bayes
        for name, make in systems.items():
            counts, seconds = run_class(make, crowd, truth)
            mean, pooled = score(counts)
            cell = {"mean_wer": mean, "pooled_wer": pooled, "seconds": seconds}
            for base, base_counts in baselines.items():
                p = paired_bootstrap(counts, base_counts, B=B, alpha=ALPHA, seed=SEED)
                cell[f"delta_pooled_vs_{base}"] = {"delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high}
            report["classes"][name] = cell
        if split != "dev-clean":
            report["classes"][WORKER_CLASSES[2]]["fit_seconds"] = bayes_fit_seconds
        out[split] = report
    return out


def embedding_report(data: Path, split: str) -> dict:
    """The classes that choose an answer by its embedding. `RASA` is fitted on the crowd answers of the split."""
    crowd, truth = read_split(data, split)
    rasa = RASA(embed, by="source")
    systems = {
        EMBEDDING_CLASSES[0]: lambda: SequenceMajorityVoting(embed),
        EMBEDDING_CLASSES[1]: lambda: SequenceMaximumSimilarity(embed),
        EMBEDDING_CLASSES[2]: lambda: rasa.fit(list(crowd.values())),
    }
    results = {name: run_class(make, crowd, truth) for name, make in systems.items()}
    bigrams.cache_clear()
    baselines = {"ROVER": run_class(CLASSES["ROVER"], crowd, truth)[0], EMBEDDING_CLASSES[0]: results[EMBEDDING_CLASSES[0]][0]}
    report = {}
    for name, (counts, seconds) in results.items():
        cell = dict(zip(("mean_wer", "pooled_wer"), score(counts)), seconds=seconds)
        for base, base_counts in baselines.items():
            if name != base:
                p = paired_bootstrap(counts, base_counts, B=B, alpha=ALPHA, seed=SEED)
                cell[f"delta_pooled_vs_{base}"] = {"delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high}
        report[name] = cell
    answers = Counter(h.source for hyps in crowd.values() for h in hyps)
    at_floor = {w for w, r in rasa.reliabilities.items() if _chi2_isf(rasa.alpha / 2, answers[w]) / r < 1.001 * rasa.floor}
    report[EMBEDDING_CLASSES[2]] |= {
        "iterations": rasa.iterations,
        "converged": rasa.converged,
        "workers_at_the_floor": len(at_floor),
        "answers_of_the_workers_at_the_floor": sum(answers[w] for w in at_floor),
        "recordings_with_a_worker_at_the_floor": sum(any(h.source in at_floor for h in hyps) for hyps in crowd.values()),
    }
    return report


def prior_sweep(data: Path) -> dict:
    """Mean and pooled WER on dev-clean for each prior. The two unsupervised classes are fitted on the split.
    `BayesROVER` has a reference, so it is cross-fitted: the recordings sorted by name, even ones fit and odd
    ones vote, then the other way round."""
    crowd, truth = read_split(data, "dev-clean")
    names = sorted(crowd)
    folds = (names[0::2], names[1::2])
    sweep = {}
    for k in PRIORS:
        row = {}
        for name, cls in zip(WORKER_CLASSES[:2], (DawidSkeneROVER, AgreementROVER)):
            row[name] = dict(zip(("mean_wer", "pooled_wer"), score(run_class(lambda: fit_unsupervised(cls, crowd, k), crowd, truth)[0])))
        counts = []
        for fit_names, vote_names in (folds, folds[::-1]):
            system = fit_bayes(crowd, truth, fit_names, k)
            counts += [(len(truth[n]), errors(truth[n], system(crowd[n]).split())) for n in vote_names]
        row[WORKER_CLASSES[2]] = dict(zip(("mean_wer", "pooled_wer"), score(counts)))
        sweep[str(k)] = row
    return sweep


def split_report(data: Path, split: str, names: list[str]) -> dict:
    crowd, truth = read_split(data, split)
    assert set(crowd) == set(truth)
    answers = sum(len(v) for v in crowd.values())
    for name in list(crowd)[:20]:
        for h in crowd[name]:
            assert errors(truth[name], [t.value for t in h.tokens]) == levenshtein(truth[name], [t.value for t in h.tokens])
    empty_gt = sum(1 for v in truth.values() if not v)
    oracle = [(len(truth[n]), min(errors(truth[n], [t.value for t in h.tokens]) for h in hyps)) for n, hyps in crowd.items()]
    random_per = [
        sum(e / len(truth[n]) if truth[n] else float(e > 0)
            for e in (errors(truth[n], [t.value for t in h.tokens]) for h in hyps)) / len(hyps)
        for n, hyps in crowd.items()
    ]
    report = {
        "recordings": len(crowd),
        "answers": answers,
        "empty_references": empty_gt,
        "empty_answers": sum(1 for v in crowd.values() for h in v if not h.tokens),
        "B": B,
        "alpha": ALPHA,
        "seed": SEED,
        "Oracle": dict(zip(("mean_wer", "pooled_wer"), score(oracle))),
        "Random": {"mean_wer": 100 * sum(random_per) / len(random_per)},
        "classes": {},
    }
    baseline, _ = run_class(CLASSES["ROVER"], crowd, truth)
    for name in names:
        counts, seconds = run_class(CLASSES[name], crowd, truth)
        mean, pooled = score(counts)
        cell = {"mean_wer": mean, "pooled_wer": pooled, "seconds": seconds}
        if name != "ROVER":
            p = paired_bootstrap(counts, baseline, B=B, alpha=ALPHA, seed=SEED)
            cell["delta_pooled_vs_ROVER"] = {"delta": 100 * p.delta, "low": 100 * p.low, "high": 100 * p.high}
        report["classes"][name] = cell
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--skip-workers", action="store_true", help="skip the worker-keyed classes and the prior sweep")
    ap.add_argument("--workers-only", action="store_true", help="add the worker-keyed results to the splits of the file --out")
    ap.add_argument("--embeddings-only", action="store_true", help="add the results of the embedding classes to the splits of the file --out")
    args = ap.parse_args()
    if args.workers_only or args.embeddings_only:
        result = json.loads(args.out.read_text())
        splits = [s for s in args.splits.split(",") if s in result["splits"]]
    else:
        result = {"design": {"B": B, "alpha": ALPHA, "metric": "mean per-recording WER in percent"}, "splits": {}}
        splits = args.splits.split(",")
    for split in [] if args.workers_only or args.embeddings_only else splits:
        r = split_report(args.data, split, args.classes.split(","))
        result["splits"][split] = r
        print(f"{split}: {r['recordings']} recordings, {r['answers']} answers, {r['empty_references']} empty references")
        print(f"  Oracle {r['Oracle']['mean_wer']:.2f} (published {PUBLISHED[split]['Oracle']})  Random {r['Random']['mean_wer']:.2f}")
        for name, c in r["classes"].items():
            d = c.get("delta_pooled_vs_ROVER")
            diff = f"  delta {d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]" if d else ""
            print(f"  {name:16s} mean {c['mean_wer']:.2f} pooled {c['pooled_wer']:.2f} {c['seconds']:.1f}s{diff}")
    if not args.workers_only:
        for split in splits:
            result["splits"][split]["embedding_classes"] = report = embedding_report(args.data, split)
            print(f"{split} embedding classes:")
            for name, c in report.items():
                d = c["delta_pooled_vs_ROVER"]
                print(f"  {name:28s} mean {c['mean_wer']:.2f} pooled {c['pooled_wer']:.2f} {c['seconds']:.1f}s  delta {d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
            print(f"  RASA: { {k: v for k, v in report[EMBEDDING_CLASSES[2]].items() if 'delta' not in k} }")
    if not args.skip_workers and not args.embeddings_only:
        for split, report in worker_report(args.data, splits).items():
            result["splits"][split]["worker_classes"] = report["classes"]
            result["splits"][split]["workers"] = report["workers"]
            print(f"{split} workers: {report['workers']}")
            for name, c in report["classes"].items():
                d = c["delta_pooled_vs_ROVER"]
                print(f"  {name:28s} mean {c['mean_wer']:.2f} pooled {c['pooled_wer']:.2f} {c['seconds']:.1f}s  delta {d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
        result["prior"] = PRIOR
        result["prior_sweep_dev_clean"] = prior_sweep(args.data)
        print(json.dumps(result["prior_sweep_dev_clean"], indent=1))
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
