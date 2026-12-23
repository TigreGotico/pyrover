"""NBestROVER inside the 5-best lists of one recogniser: the WSJ files of HyPoradise.

Run: python bench/nbest_lists.py --data DIR --work DIR [--jobs 2] [--out docs/data/nbest.json]
     python bench/nbest_lists.py --dry      the same steps on invented lists, in a temporary folder
The script gets test_wsj_score.json and train_wsj_score.json (30 MB) of the Hugging Face dataset
PeacefulData/HyPoradise-v0 (Chen et al. 2023, tagged MIT by the publisher) into the data folder. Each item has one
recogniser, so this is a vote inside one list and not a combination of systems. The factor of the score is chosen for
NBestROVER on 2,000 random training lists, and MBRDecoding and MBRSelect take the same weights. The reference gives
the choice of the factor on the training lists, the score and the group of the test lists only. The text is scored as
published. The group of the bootstrap and of the sign-flip test is the reference text, because the repeats of one
sentence are not independent. The files name no speaker, so an interval can be too narrow. The main
comparison is NBestROVER against the first hypothesis of the list, by the word error rate.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from multiprocessing import get_context
from pathlib import Path

from pyrover import MBRDecoding, MBRSelect, NBestList, NBestROVER, edit_counts

import download
import main_comparisons
from results import code_digest, resume, write_whole
from significance import ALPHA, B, SEED, comparison, rows

_RAW = "https://huggingface.co/datasets/PeacefulData/HyPoradise-v0/resolve/9c896c358dd3bcd7e856af879b31e4353d2a0294/"
TEST, TRAIN = "test_wsj_score.json", "train_wsj_score.json"
FILES = {
    TEST: (_RAW + "test/" + TEST, 632156, "git:3dfa3f4cbe689d7c5be7e27c1a2863324c1ae6b9"),
    TRAIN: (_RAW + "train/" + TRAIN, 29248058,
            "sha256:37d6b338d0c9d8b079ff9496f8dd65da7f5d32b4932b3e49599a1d86a0eccd34"),
}
# tokens of the first hypotheses of TEST: all, with a comma, a point or a dollar sign, and with one of these or a hyphen
TEST_TOKENS = (14038, 89, 163)
# the utterances of each file in the paper
PUBLISHED = {TEST: 836, TRAIN: 37514}
BEST_OF = 5
TUNING = 2000  # random training lists
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
FIRST, ORACLE = "the first hypothesis", "best hypothesis of the list"
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "nbest.json"


def read(path: Path, utterances: int) -> tuple[list[tuple[list[str], list[float]]], list[str]]:
    """The list of each utterance as (hypotheses, scores), and the references. A list takes the keys `input` and
    `score` and nothing else."""
    items = json.loads(path.read_text(encoding="utf-8"))
    if len(items) != utterances:
        raise SystemExit(f"{path.name}: {len(items)} utterances, expected {utterances}")
    for n, item in enumerate(items):
        if set(item) != {"input", "output", "score"} or not len(item["input"]) == len(item["score"]) == BEST_OF:
            raise SystemExit(f"{path.name}: utterance {n} is not {BEST_OF} hypotheses with scores and a reference")
    return [(item["input"], item["score"]) for item in items], [item["output"] for item in items]


def nbest(item: tuple, factor: float) -> NBestList:
    hypotheses, scores = item
    return NBestList(hypotheses, [[s] for s in scores], [factor])


def errors(ref: str, text: str) -> tuple[int, int]:
    counts = edit_counts(ref, text)
    return counts.reference_length, counts.errors


_DATA: dict = {}  # the lists and the references, shared by the forked processes


def tune(factor: float) -> int:
    """The word errors of NBestROVER with this factor on the training lists."""
    rover = NBestROVER()
    return sum(errors(ref, rover.combine([nbest(item, factor)]).text)[1] for item, ref in zip(*_DATA["train"]))


def score(task: tuple[str, float]) -> list[tuple[int, int]]:
    """(reference words, word errors) of a system on each test utterance."""
    name, factor = task
    out = []
    for item, ref in zip(*_DATA["test"]):
        if name == FIRST:
            out.append(errors(ref, item[0][0]))
        elif name == ORACLE:
            out.append(min((errors(ref, h) for h in item[0]), key=lambda c: c[1]))
        elif name == "MBRSelect":
            weighted = [(h, p) for h, p in zip(item[0], nbest(item, factor).posteriors()) if p > 0]
            hypotheses, weights = zip(*weighted)
            out.append(errors(ref, MBRSelect().combine(list(hypotheses), weights=list(weights)).text))
        else:
            cls = {"NBestROVER": NBestROVER, "MBRDecoding": MBRDecoding}[name]
            out.append(errors(ref, cls().combine([nbest(item, factor)]).text))
    return out


def execute(folder: Path, work: Path, out: Path, jobs: int, published: dict = PUBLISHED, tuning: int = TUNING) -> dict:
    test = read(folder / TEST, published[TEST])
    lists, refs = read(folder / TRAIN, published[TRAIN])
    drawn = random.Random(SEED).sample(range(len(lists)), tuning)
    _DATA.update(test=test, train=([lists[i] for i in drawn], [refs[i] for i in drawn]))
    unsorted = sum(scores[0] < max(scores) for _, scores in test[0])
    print(f"{len(lists)} training lists in, {tuning} drawn; {len(test[0])} test lists, "
          f"{unsorted} of them with a first hypothesis below the highest score", flush=True)

    key = [code_digest(__file__), download.md5(folder / TEST), download.md5(folder / TRAIN), tuning]
    fork = get_context("fork")
    tried = resume(work / "nbest-tune", key, tune, list(LAMBDAS), jobs, fork)
    factor = LAMBDAS[min(range(len(LAMBDAS)), key=lambda i: (tried[i], i))]  # the smallest factor on a tie
    at_edge = factor in (LAMBDAS[0], LAMBDAS[-1])
    print(f"factor of the score: {factor}{' (at an edge of the grid)' if at_edge else ''}", flush=True)

    names = (FIRST, "NBestROVER", "MBRDecoding", "MBRSelect", ORACLE)
    done = resume(work / "nbest", [*key, factor], score, [(name, factor) for name in names], jobs, fork)
    # one group for each reference text: the utterances of one sentence are added
    counts = {}
    for name, got in zip(names, done, strict=True):
        sums: dict = {}
        for ref, (words, wrong) in zip(test[1], got, strict=True):
            total = sums.setdefault(ref, [0, 0])
            total[0] += words
            total[1] += wrong
        counts[name] = [tuple(c) for c in sums.values()]
    utterances, groups = len(test[0]), len(set(test[1]))
    one_text = sum(len(set(hypotheses)) == 1 for hypotheses, _ in test[0])
    print(f"{utterances} test utterances in {groups} reference texts; {one_text} lists with one distinct text", flush=True)
    classes, _ = rows(counts, FIRST, FIRST, ())
    main = {"NBestROVER": comparison(FIRST, counts["NBestROVER"], counts[FIRST])}
    result = {
        "B": B, "alpha": ALPHA, "seed": SEED, "group_unit": "reference text", "groups": groups,
        "utterances": utterances, "lists_with_one_text": one_text, "base": FIRST,
        "single": FIRST, "tuning_lists": tuning, "lambdas": list(LAMBDAS), "tuning_errors": tried, "lambda": factor,
        "lambda_at_grid_edge": at_edge, "test_lists_not_sorted": unsorted, "classes": classes, "main_comparisons": main,
    }
    write_whole(out, json.dumps(result, indent=1) + "\n")
    for name, r in classes.items():
        print(f"  {name}: word error rate {r['error']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
    for name, r in main.items():
        print(f"main comparison {name} against {r['against']}: {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
              f"p {r['p']:.6f}")
    return result


def invent(folder: Path, test: int = 20, train: int = 40) -> dict:
    """Invented lists. The first hypothesis has one wrong word and the other four are right, at one score."""
    words = ["cat", "dog", "sun", "sea", "bread", "wine", "red", "green", "tall", "low"]
    rng = random.Random(SEED)
    published = {TEST: test, TRAIN: train}
    for name, n in published.items():
        items = []
        for _ in range(n):
            ref = [rng.choice(words) for _ in range(6)]
            first = ["salt", *ref[1:]]
            items.append({"input": [" ".join(first)] + [" ".join(ref)] * 4, "output": " ".join(ref), "score": [-0.2] * 5})
        (folder / name).write_text(json.dumps(items), encoding="utf-8")
    return published


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="the folder for the two files")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="invented lists in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            published = invent(root)
            execute(root, root / "work", root / "out" / "nbest.json", args.jobs, published, tuning=10)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not (args.data and args.work):
        ap.error("--data and --work are needed")
    download.fetch(args.data, FILES)
    execute(args.data, args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
