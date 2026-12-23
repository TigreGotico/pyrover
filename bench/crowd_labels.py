"""DawidSkeneROVER on one part of the NetEaseCrowd labels.

Run: python bench/crowd_labels.py --data DIR --work DIR [--jobs 1] [--out docs/data/crowd-labels.json]
     python bench/crowd_labels.py --dry      the same steps on invented labels, in a temporary folder
The script gets NetEaseCrowd_part_1.csv (20 MB, CC BY-SA 4.0) from https://github.com/fuxiAIlab/NetEaseCrowd-Dataset
into the data folder. Each task is an item, each worker who answered it is a source with one token, the answer. The
classes are fitted by worker on the tasks that they vote on, without the true answers.
The true answers give the score only. The group of the bootstrap and of the sign-flip test is the task set. The main
comparison is DawidSkeneROVER against OneCoinROVER(labels=3), the number of choices of a task, by the share of wrong
tasks. OneCoinROVER with its default labels=10 is an exploratory row.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import tempfile
from multiprocessing import get_context
from pathlib import Path

from pyrover import ROVER, AgreementROVER, DawidSkeneROVER, Hypothesis, OneCoinROVER

import download
import main_comparisons
from results import code_digest, resume, write_whole
from significance import ALPHA, B, SEED, comparison, rows

FILE = "NetEaseCrowd_part_1.csv"
FILES = {FILE: (
    "https://raw.githubusercontent.com/fuxiAIlab/NetEaseCrowd-Dataset/2c3d461d8cfac70623da86110282876f6555121c/data/"
    + FILE, 20175369, "git:0ee4ea9d40d8bbe679ec9fe765960938a4c17557")}
CHOICES = {"0", "1", "2"}
FEWEST_GROUPS = 10  # the sign-flip test cannot pass the Holm correction with fewer
BASE, MEAN_WORKER = "OneCoinROVER(labels=3)", "mean worker"
CLASSES = {
    "DawidSkeneROVER": lambda items: DawidSkeneROVER(by="source").fit(items),
    BASE: lambda items: OneCoinROVER(by="source", labels=len(CHOICES)).fit(items),
    "OneCoinROVER(labels=10)": lambda items: OneCoinROVER(by="source").fit(items),
    "ROVER": lambda items: ROVER(),
    "AgreementROVER": lambda items: AgreementROVER(by="source").fit(items),
}
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "crowd-labels.json"


def read(path: Path) -> tuple[list[list[Hypothesis]], list[str], list[str]]:
    """The answers of each task as sources, its true answer and its task set, in the order of the file. A source
    takes the columns `workerId` and `answer` and nothing else."""
    answers, truth, task_set = {}, {}, {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            task = row["taskId"]
            if row["answer"] not in CHOICES or row["truth"] not in CHOICES:
                raise SystemExit(f"task {task}: an answer outside {sorted(CHOICES)}")
            if truth.setdefault(task, row["truth"]) != row["truth"]:
                raise SystemExit(f"task {task}: two true answers")
            if task_set.setdefault(task, row["tasksetId"]) != row["tasksetId"]:
                raise SystemExit(f"task {task}: two task sets")
            by_worker = answers.setdefault(task, {})
            if row["workerId"] in by_worker:
                raise SystemExit(f"task {task}: two answers of worker {row['workerId']}")
            by_worker[row["workerId"]] = row["answer"]
    items = [[Hypothesis.of(a, source=w) for w, a in by_worker.items()] for by_worker in answers.values()]
    return items, list(truth.values()), list(task_set.values())


_DATA: list = []  # the items, shared by the forked processes


def vote(name: str) -> dict:
    """The answer of a class for each task, and the end of its EM."""
    rover = CLASSES[name](_DATA)
    return {"answers": [rover.combine(item).text for item in _DATA],
            "em": {k: getattr(rover, k) for k in ("iterations", "converged") if k in vars(rover)}}


def execute(path: Path, work: Path, out: Path, jobs: int) -> dict:
    global _DATA
    _DATA, truth, task_sets = read(path)
    items = _DATA
    groups = sorted(set(task_sets))
    answers = sum(map(len, items))
    print(f"{answers} answers in, {len(items)} tasks out, {len(groups)} task sets, "
          f"{len({h.source for item in items for h in item})} workers", flush=True)
    if len(groups) < FEWEST_GROUPS:
        raise SystemExit(f"{len(groups)} task sets, fewer than {FEWEST_GROUPS}: the test cannot pass")

    key = [code_digest(__file__), download.md5(path)]
    voted = dict(zip(CLASSES, resume(work / "crowd-labels", key, vote, list(CLASSES), jobs, get_context("fork"))))

    # each task has the weight `unit`, so that the share of wrong answers of a task is a whole number too
    unit = math.lcm(*{len(item) for item in items})
    wrong = {name: [unit * (got != want) for got, want in zip(v["answers"], truth, strict=True)]
             for name, v in voted.items()}
    wrong[MEAN_WORKER] = [sum(h.tokens[0].value != want for h in item) * unit // len(item)
                          for item, want in zip(items, truth)]
    counts = {}
    for name, errors in wrong.items():
        sums = {g: [0, 0] for g in groups}
        for group, e in zip(task_sets, errors, strict=True):
            sums[group][0] += unit
            sums[group][1] += e
        counts[name] = [tuple(sums[g]) for g in groups]
    classes, _ = rows(counts, BASE, MEAN_WORKER, ())
    main = {"DawidSkeneROVER": comparison(BASE, counts["DawidSkeneROVER"], counts[BASE])}
    result = {
        "B": B, "alpha": ALPHA, "seed": SEED, "group_unit": "task set", "groups": len(groups), "base": BASE,
        "single": MEAN_WORKER, "answers": answers, "tasks": len(items),
        "em": {name: v["em"] for name, v in voted.items() if v["em"]},
        "fits_at_the_limit_of_rounds": [name for name, v in voted.items() if v["em"].get("converged") is False],
        "classes": classes, "main_comparisons": main,
    }
    write_whole(out, json.dumps(result, indent=1) + "\n")
    for name, r in classes.items():
        print(f"  {name}: error {r['error']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
    for name, em in result["em"].items():
        print(f"  {name}: {em}")
    for name in result["fits_at_the_limit_of_rounds"]:
        print(f"{name}: the fit stopped at its limit of rounds")
    for name, r in main.items():
        print(f"main comparison {name} against {r['against']}: {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
              f"p {r['p']:.6f}")
    return result


def invent(folder: Path, sets: int = 12, tasks: int = 30) -> Path:
    """Invented labels: 3 of 6 workers answer each task, and worker k is wrong at each (k + 2)th task."""
    lines = ["tasksetId,taskId,workerId,answer,completeTime,truth,capability"]
    rng = random.Random(SEED)
    for t in range(sets * tasks):
        truth = rng.randrange(3)
        for k in rng.sample(range(6), 3):
            answer = (truth + 1) % 3 if t % (k + 2) == 0 else truth
            lines.append(f"{t // tasks},t{t},w{k},{answer},{t},{truth},1")
    path = folder / FILE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="the folder for the file")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="invented labels in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            execute(invent(root), root / "work", root / "out" / "crowd-labels.json", args.jobs)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not (args.data and args.work):
        ap.error("--data and --work are needed")
    download.fetch(args.data, FILES)
    execute(args.data / FILE, args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
