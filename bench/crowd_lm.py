"""The three language-model classes on CrowdSpeech, with the public LibriSpeech 3-gram model.

Run: python bench/crowd_lm.py --data DIR --lm FILE --work DIR [--jobs 2] [--out docs/data/crowd-lm.json]
     python bench/crowd_lm.py --dry      the same steps on invented data, in a temporary folder
DIR and FILE are those of bench/crowd_lm_data.py. dev-clean and dev-other choose the settings of each class from the
grid. test-clean and test-other together give the numbers: the pooled word error rate. The files name no speaker, so
the group of the bootstrap and of the sign-flip test is a block of 100 consecutive recording numbers inside one test
set. The main comparisons are LMROVER, LMNetworkROVER and LMSearchROVER against ROVER(). Every other number is
exploratory. Each recording is aligned once, and every setting votes on that network. Each result is on disk in the
work folder, so a second start repeats none, unless the code of pyrover or of this script changed.
"""
from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import json
import random
import re
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import pyrover
from pyrover import (
    ROVER, ArpaLM, CharVote, CrowdKitROVER, Hypothesis, LMNetworkROVER, LMROVER, LMSearchROVER, MBRDecoding,
    MBRSelect, OneCoinROVER, edit_counts,
)
from pyrover.bootstrap import bootstrap_wer

import crowd_lm_data
import main_comparisons
from crowd import PRIOR, fit_unsupervised, read_split
from results import in_order, read_jsonl, write_whole
from significance import ALPHA, B, SEED, comparison, interval

DEV, TEST = ("dev-clean", "dev-other"), ("test-clean", "test-other")
NULL_PENALTIES = (0, 0.5, 1, 2, 4)
LM_WEIGHTS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)  # of LMSearchROVER
LM_CLASSES = {"LMROVER": LMROVER, "LMNetworkROVER": LMNetworkROVER, "LMSearchROVER": LMSearchROVER}
OTHERS = {"MBRDecoding": MBRDecoding, "CharVote": CharVote, "CrowdKitROVER": CrowdKitROVER, "MBRSelect": MBRSelect}
CHUNK = 20
BLOCK = 100  # consecutive recording numbers in a group, a little more than the recordings of one speaker
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "crowd-lm.json"
NUMBER = re.compile(r"(?:^|/)(\d+)(?:\.\w+)?$")  # the number of a recording name such as .../test-clean/123.mp3


def grid() -> list[tuple[str, dict]]:
    """The settings that the development part chooses from, in the order that decides a tie."""
    out = [(name, {"null_penalty": p}) for name in ("LMROVER", "LMNetworkROVER") for p in NULL_PENALTIES]
    return out + [("LMSearchROVER", {"null_penalty": p, "lm_weight": w}) for p in NULL_PENALTIES for w in LM_WEIGHTS]


class Capitals:
    """A model whose words are in capitals, for words in lower case."""

    def __init__(self, lm: ArpaLM):
        self.lm, self.order, self.bos, self.eos = lm, lm.order, lm.bos, lm.eos
        self.logprob = functools.lru_cache(maxsize=500_000)(self._logprob)

    def _logprob(self, context: tuple, value) -> float:
        return self.lm.logprob(tuple(map(self._word, context)), self._word(value))

    def _word(self, word: str) -> str:
        return word if word in (self.bos, self.eos) else word.upper()


def load_lm(path: Path) -> Capitals:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        # pyrover reads the unknown word as <unk>
        return Capitals(ArpaLM.parse(line.replace("<UNK>", "<unk>") for line in f))


_LM: Capitals | None = None  # loaded once, and the forked processes share it


def make(name: str, params: dict):
    """The function sources -> text of one setting, and whether it votes on the network of ROVER()."""
    if name in LM_CLASSES:
        return LM_CLASSES[name](_LM, **params), True
    if name == "ROVER":
        return ROVER(), True
    return OTHERS[name](), False


def _run_chunk(args):
    settings, items = args
    engines = [make(name, params) for name, params in settings]
    aligner = ROVER()
    out = []
    for key, answers, ref in items:
        hyps = [Hypothesis.of(words, source=source) for source, words in answers]
        network = aligner.align(hyps)
        errors, raised = [], []
        for engine, shared in engines:
            try:
                text = engine.vote(network).text if shared else engine(hyps)
                errors.append(edit_counts(ref, text.split()).errors)
                raised.append(None)
            except Exception as exc:
                errors.append(None)
                raised.append(f"{type(exc).__name__}: {exc}")
        out.append([key, len(ref), errors, raised])
    return out


def code_digest() -> str:
    """A hash of the source of pyrover and of this script."""
    digest = hashlib.sha256()
    for path in [*sorted(Path(pyrover.__file__).parent.rglob("*.py")), Path(__file__)]:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def run(path: Path, settings, items, lm_digest: str, jobs: int) -> list[dict]:
    """For each setting, {recording: (reference words, errors)}; errors is None where the class raised.

    Cached as JSON lines in a file named by a hash of the code, the settings, the model and the items."""
    digest = hashlib.sha256(json.dumps([code_digest(), settings, lm_digest, items]).encode()).hexdigest()[:12]
    path = path.with_name(f"{path.name}.{digest}.jsonl")
    done = {r[0]: r for r in read_jsonl(path)}
    todo = [it for it in items if it[0] not in done]
    if todo:
        start = time.perf_counter()
        chunks = [(settings, todo[i : i + CHUNK]) for i in range(0, len(todo), CHUNK)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            for n, res in enumerate(in_order(_run_chunk, chunks, jobs, get_context("fork")), 1):
                for r in res:
                    f.write(json.dumps(r) + "\n")
                    done[r[0]] = r
                f.flush()
                if n % 10 == 0 or n == len(chunks):
                    print(f"  {path.name}: {n}/{len(chunks)} chunks, {time.perf_counter() - start:.0f} s", flush=True)
    out = [{} for _ in settings]
    for key, *_ in items:
        _, n, errors, raised = done[key]
        for s, (e, message) in enumerate(zip(errors, raised)):
            out[s][key] = (n, e)
            if message:
                print(f"  {settings[s][0]} {settings[s][1]} raised on {key}: {message}")
    return out


def total(counts: dict) -> int | None:
    """The errors of all recordings, None when one raised."""
    errors = [e for _, e in counts.values()]
    return None if None in errors else sum(errors)


def choose(settings, dev_errors) -> dict[str, int]:
    """{class: index of the setting with the fewest development errors}, the first of the grid on a tie.
    A setting that raised has no total and takes no part."""
    best = {}
    for i, ((name, _), errors) in enumerate(zip(settings, dev_errors, strict=True)):
        if errors is not None and (name not in best or errors < dev_errors[best[name]]):
            best[name] = i
    return best


def read_part(data: Path, splits) -> tuple[list, dict]:
    """The items (key, [(worker, words)], reference words) of the splits, and the split of each key."""
    items, split_of = [], {}
    for split in splits:
        crowd, truth = read_split(data, split)
        if set(crowd) != set(truth):
            raise SystemExit(f"{split}: the recordings of the answers and of the references differ")
        for name in sorted(crowd):
            key = f"{split}/{name}"
            items.append((key, [(h.source, [t.value for t in h.tokens]) for h in crowd[name]], truth[name]))
            split_of[key] = split
    return items, split_of


def groups_of(keys) -> dict[str, str]:
    """{key: "split/block"}: the block of BLOCK recording numbers, inside one split, that holds the recording."""
    groups = {}
    for key in keys:
        split, name = key.split("/", 1)
        found = NUMBER.search(name)
        if found is None:
            raise SystemExit(f"{key}: the recording name has no number")
        groups[key] = f"{split}/{int(found[1]) // BLOCK}"
    return groups


def group_sums(counts: dict, group: dict[str, str]) -> list[tuple[int, int]]:
    """(reference words, errors) of each group, in the order of the group names."""
    sums = {g: [0, 0] for g in sorted(set(group.values()))}
    for key, (n, e) in counts.items():
        sums[group[key]][0] += n
        sums[group[key]][1] += e
    return [(n, e) for n, e in sums.values()]


def one_coin(data: Path, items) -> dict:
    """Counts of OneCoinROVER, fitted on the answers of each split with no reference, as docs/domains/crowd.md."""
    out = {}
    for split in TEST:
        crowd, _ = read_split(data, split)
        engine = fit_unsupervised(OneCoinROVER, crowd, PRIOR)
        for key, _, ref in items:
            part, name = key.split("/", 1)
            if part == split:
                out[key] = (len(ref), edit_counts(ref, engine(crowd[name]).split()).errors)
        print(f"  OneCoinROVER: {split} done", flush=True)
    return out


def rate(counts) -> float:
    return 100 * sum(e for _, e in counts) / sum(n for n, _ in counts)


def execute(data: Path, lm_path: Path, work: Path, out: Path, jobs: int) -> dict:
    global _LM
    lm_digest = crowd_lm_data.md5(lm_path)
    _LM = load_lm(lm_path)
    has_unk = _LM.lm.logprob((), "<unk>") != _LM.lm.unk_logprob
    unknown = "the model has <UNK>" if has_unk else f"the model has no <UNK>: an unknown word costs {_LM.lm.unk_logprob}"
    print(f"model loaded: {lm_path.name}, {unknown}", flush=True)
    settings = grid()
    dev, _ = read_part(data, DEV)
    print(f"development: {len(dev)} recordings, {len(settings)} settings", flush=True)
    dev_counts = run(work / "dev", [("ROVER", {}), *settings], dev, lm_digest, jobs)
    dev_words = sum(len(ref) for _, _, ref in dev)
    dev_errors = [total(c) for c in dev_counts[1:]]
    chosen = choose(settings, dev_errors)
    for name, i in chosen.items():
        print(f"  {name}: {settings[i][1]}, development WER {100 * dev_errors[i] / dev_words:.3f}")

    test, split_of = read_part(data, TEST)
    at_test = [("ROVER", {}), *(settings[i] for i in chosen.values()), *((name, {}) for name in OTHERS)]
    print(f"test: {len(test)} recordings, {len(at_test)} classes", flush=True)
    counts = dict(zip((name for name, _ in at_test), run(work / "test", at_test, test, lm_digest, jobs)))
    counts["OneCoinROVER"] = one_coin(data, test)

    group = groups_of([key for key, _, _ in test])
    unit = f"block of {BLOCK} consecutive recording numbers inside one test set"
    print(f"test groups: {len(set(group.values()))}, each a {unit}")
    rover = group_sums(counts["ROVER"], group)
    classes, main = {}, {}
    for name, c in counts.items():
        if total(c) is None:
            classes[name] = {"raised": sum(e is None for _, e in c.values())}
            continue
        sums = group_sums(c, group)
        wer = bootstrap_wer(sums, B=B, alpha=ALPHA, seed=SEED)
        classes[name] = record = {
            "test_wer": 100 * wer.wer, "test_low": 100 * wer.low, "test_high": 100 * wer.high,
            "test_wer_by_split": {s: rate([v for k, v in c.items() if split_of[k] == s]) for s in TEST},
            "against_rover": {k: 100 * v for k, v in interval(sums, rover).items()},
        }
        if name in chosen:
            record |= {"setting": settings[chosen[name]][1], "dev_wer": 100 * dev_errors[chosen[name]] / dev_words}
        if name in LM_CLASSES:
            main[name] = comparison("ROVER()", sums, rover)
        print(f"  {name}: test WER {record['test_wer']:.3f} [{record['test_low']:.3f}, {record['test_high']:.3f}]")
    # in place of a best single source: each recording has 7 answers, and no worker answers all recordings
    answers = [
        (len(ref), sum(edit_counts(ref, words).errors for _, words in hyps) / len(hyps)) for _, hyps, ref in test
    ]
    result = {
        "B": B, "alpha": ALPHA, "seed": SEED, "model_md5": lm_digest, "model_has_unk": has_unk,
        "group_unit": unit, "group_size": BLOCK,
        "groups": len(set(group.values())), "recordings": {"dev": len(dev), "test": len(test)},
        "words": {"dev": dev_words, "test": sum(len(ref) for _, _, ref in test)},
        "rover_dev_wer": 100 * total(dev_counts[0]) / dev_words,
        "mean_answer_test_wer": rate(answers),
        "dev_wer_by_setting": [
            {"class": name, **params, "wer": None if e is None else 100 * e / dev_words}
            for (name, params), e in zip(settings, dev_errors)
        ],
        "classes": classes, "main_comparisons": main,
    }
    write_whole(out, json.dumps(result, indent=1) + "\n")
    for name, r in main.items():
        print(f"main comparison {name} against ROVER(): {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
              f"p {r['p']:.6f}")
    return result


def invent(folder: Path, recordings: int = 24) -> Path:
    """The eight data files and a model, with invented words. Returns the path of the model."""
    words = ["cat", "dog", "sun", "sea", "bread", "wine", "red", "green", "tall", "low"]
    for n, split in enumerate((*DEV, *TEST)):
        rng = random.Random(f"{SEED}{split}")
        rows, truth = ["INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id"], []
        for u in range(recordings):
            name = f"https://invented/{split}/{25 * u}.mp3"  # four recordings in each block
            ref = [rng.choice(words) for _ in range(5)]
            truth.append(f"{name}\t{' '.join(ref)}")
            for w in range(5):
                answer = [rng.choice(words) if rng.random() < 0.1 + 0.05 * w else x for x in ref]
                rows.append(f"{name}\t{' '.join(answer)}\tw{w}")
        (folder / f"crowdspeech-{split}-crowd.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (folder / f"crowdspeech-{split}-gt.txt").write_text("\n".join(truth) + "\n", encoding="utf-8")
    upper = [w.upper() for w in words]
    unigrams = ["-99\t<s>\t-0.3", "-1.0\t</s>", "-2.0\t<UNK>", *(f"-{1 + i / 20}\t{w}\t-0.3" for i, w in enumerate(upper))]
    bigrams = [f"-0.5\t<s> {w}\t-0.2" for w in upper[:3]] + [f"-0.6\t{a} {b}\t-0.2" for a, b in zip(upper, upper[1:])]
    trigrams = [f"-0.3\t<s> {upper[0]} {upper[1]}", f"-0.3\t{upper[0]} {upper[1]} {upper[2]}"]
    sections = (unigrams, bigrams, trigrams)
    text = "\\data\\\n" + "".join(f"ngram {i}={len(s)}\n" for i, s in enumerate(sections, 1))
    text += "".join(f"\n\\{i}-grams:\n" + "\n".join(s) + "\n" for i, s in enumerate(sections, 1)) + "\n\\end\\\n"
    model = folder / crowd_lm_data.MODEL
    with gzip.open(model, "wt", encoding="utf-8") as f:
        f.write(text)
    return model


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="the folder with the eight CrowdSpeech files")
    ap.add_argument("--lm", type=Path, help=crowd_lm_data.MODEL)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="invented data in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = invent(root)
            execute(root, model, root / "work", root / "out" / "crowd-lm.json", args.jobs)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not (args.data and args.lm and args.work):
        ap.error("--data, --lm and --work are needed")
    for name, (_, size, digest) in crowd_lm_data.FILES.items():
        crowd_lm_data.check(args.lm if name == crowd_lm_data.MODEL else args.data / name, size, digest)
    execute(args.data, args.lm, args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
