"""Public benchmark: pyrover classes on stored outputs of recognisers, six Italian sets.

Run: python bench/public.py --refs P --outputs R --work DIR [--sets fleurs] [--jobs 2] [--add]
Writes docs/data/public.json (numbers only). Every per-utterance result is cached in DIR, so a second run
repeats no alignment. With --add the run computes the classes of ADDED only and keeps every other number of the
file. It stops when the data does not give the stored split, ranking, WER of each system on both parts, or test WER
of the two comparators.
--dry does the same on invented data, in a temporary folder, and needs no text2spoken.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from pyrover import (
    ROVER, AgreementROVER, BayesROVER, CharVote, ClassAwareROVER, ConfusionNetworkCombination, CrowdKitROVER,
    OneCoinROVER, HybridSelect, LVROVER, MajoritySelect, MBRDecoding, MBRSelect, MinRiskROVER, OracleSelect,
    SplitMergeROVER, WeightedCharVote, WeightedROVER, WeightedWordVote, edit_counts, paired_bootstrap,
)
from pyrover.bootstrap import bootstrap_wer
from pyrover.diagnostics import error_overlap
from pyrover.metrics import oracle_wer

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the tests load this file by its path
import main_comparisons  # noqa: E402
from results import in_order, read_jsonl, write_whole  # noqa: E402
from significance import comparison  # noqa: E402

SETS = ("commonvoice", "fleurs", "minds14", "mls", "mtedx", "voxpopuli")
SYSTEMS = (
    "canary-1b-v2 fastconformer-it-ctc fastconformer-it-rnnt parakeet-tdt-v3 parakeet-ultra qwen3-asr-0.6b "
    "qwen3-asr-1.7b rumble-2-flash vosk-it-0.22 voxtral-mini-3b whisper-distil-it whisper-large-v3 "
    "whisper-large-v3-turbo"
).split()
KS = (3, 5, 7, 9, 11, 13)
LABELS = (3, 10, 100)  # the values of `labels` that the development part chooses from
SHRINKAGES = (1, 10, 100)  # the values of `k` of `ClassAwareROVER` that the development part chooses from
# the setting that the development part chooses for a learned class: (name in the record, values)
GRID = {"ClassAwareROVER": ("shrinkage", SHRINKAGES)}
B, ALPHA, SEED = 10000, 0.025, 0
WEAK_GROUPS = 10  # fewer test groups than this: the interval is marked weak
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "public.json"

# name -> factory(weights) -> function(sources, reference) -> (text or None, error count or None)


def _plain(make):
    def factory(weights):
        combine = make(weights)  # built once for a chunk of utterances
        return lambda srcs, ref: (combine(srcs), None)

    return factory


CLASSES = {
    "ROVER": _plain(lambda w: ROVER()),
    "WeightedROVER": _plain(lambda w: WeightedROVER([1 - x for x in w])),  # w: dev WER of each source
    "MinRiskROVER": _plain(lambda w: MinRiskROVER(mbr=0.5)),
    "CrowdKitROVER": _plain(lambda w: CrowdKitROVER()),
    "SplitMergeROVER": _plain(lambda w: SplitMergeROVER()),
    "LVROVER": _plain(lambda w: LVROVER()),
    "ConfusionNetworkCombination": _plain(lambda w: ConfusionNetworkCombination()),
    "MBRSelect": _plain(lambda w: MBRSelect()),
    "MajoritySelect": _plain(lambda w: MajoritySelect()),
    "HybridSelect": _plain(lambda w: HybridSelect()),
    "MBRDecoding": _plain(lambda w: MBRDecoding()),
    "CharVote": _plain(lambda w: CharVote()),
}
# name -> (class that ranks the sources on the development part, the smallest number of sources of its grid)
# `WeightedWordVote` with 3 sources always gives the text of the best one
RANKED = {"WeightedWordVote": (WeightedWordVote, 5), "WeightedCharVote": (WeightedCharVote, 3)}
ADDED = ("MBRDecoding", "CharVote", *RANKED)
# the main comparisons of the plan, both on the test part of MAIN_SET: class -> (comparator, its name in the record)
MAIN = {"MBRDecoding": ("ROVER", "ROVER()"), "WeightedWordVote": ("MajoritySelect", "MajoritySelect")}
MAIN_SET = "commonvoice"


def _class_aware(w):
    engine = ClassAwareROVER(speech_classes(), k=w["shrinkage"])
    engine.accuracies = w["accuracies"]
    return engine


# name -> (class or factory of the setting, fit on the items of the development part)
# w: {"accuracies": [...], "labels": n}, or {"accuracies": [...], "shrinkage": k} for the classes of GRID
LEARNED = {
    "AgreementROVER": (AgreementROVER, lambda engine, items: engine.fit([it[1] for it in items])),
    "ClassAwareROVER": (
        lambda shrinkage: ClassAwareROVER(speech_classes(), k=shrinkage),
        lambda engine, items: engine.fit([it[1] for it in items], [it[2] for it in items]),
    ),
    "BayesROVER": (BayesROVER, lambda engine, items: engine.fit([it[1] for it in items], [it[2] for it in items])),
    "OneCoinROVER": (OneCoinROVER, lambda engine, items: engine.fit([it[1] for it in items])),
}
EXTRA = {
    "AgreementROVER": _plain(lambda w: AgreementROVER(**w)),
    "ClassAwareROVER": _plain(_class_aware),
    "BayesROVER": _plain(lambda w: BayesROVER(**w)),
    "OneCoinROVER": _plain(lambda w: OneCoinROVER(**w)),
    "WeightedWordVote": _plain(lambda w: WeightedWordVote(**w)),
    "WeightedCharVote": _plain(lambda w: WeightedCharVote(**w)),
    "ROVER-centroid": _plain(lambda w: ROVER(order="centroid")),
    "OracleROVER": lambda w: lambda srcs, ref: (None, oracle_wer(ROVER().combine(srcs).network, ref).errors),
    "OracleSelect": lambda w: lambda srcs, ref: (None, edit_counts(ref, _ORACLE(srcs, ref)).errors),
}
_ORACLE = OracleSelect()


# ---------------------------------------------------------------- text

TENS = "venti trenta quaranta cinquanta sessanta settanta ottanta novanta".split()
UNITS = "uno due tre quattro cinque sei sette otto nove".split()


def _join_numbers(words: list[str]) -> list[str]:
    """Tens and unit written apart become one word; the tens loses its vowel before uno and otto."""
    out: list[str] = []
    for w in words:
        if out and out[-1] in TENS and w in UNITS:
            tens = out.pop()
            out.append((tens[:-1] if w in ("uno", "otto") else tens) + w)
        else:
            out.append(w)
    return out


def tidy(text: str) -> str:
    """Rules 2 and 3: case, apostrophes, separators, final tre, percento, joined numbers."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"(?:[^\w']|_)+", " ", text).strip()
    words = [w[:-1] + "e" if w.endswith("tr\u00e9") else w for w in text.split()]
    text = " ".join(words).replace("per cento", "percento")
    return " ".join(_join_numbers(text.split()))


def _text2spoken(text: str) -> str:
    from text2spoken import NormalizationParams, normalize

    params = NormalizationParams(leading_zeros="digits", numeric_date="numbers", decimal_fraction="number")
    return normalize(text, "it-IT", params)


def clean_one(text: str, normalizer=_text2spoken) -> tuple[str, bool]:
    """The cleaned text and whether the normaliser raised (then the text is kept as it is)."""
    try:
        text, failed = normalizer(text), False
    except Exception:
        failed = True
    return tidy(text), failed


def clean(text: str, normalizer=_text2spoken) -> str:
    return clean_one(text, normalizer)[0]


@functools.cache
def number_words(normalizer=_text2spoken) -> frozenset[str]:
    """The words that the normaliser writes for the integers 0 to 1000 and for 10^6 and 10^9, cleaned as the texts are."""
    words = set()
    for n in (*range(1001), 10**6, 10**9):
        words.update(clean(str(n), normalizer).split())
    return frozenset(words)


def speech_classes() -> dict:
    """Classes of the words of a speech text: a digit or a number word, and a word of 3 characters or fewer."""
    numbers = number_words()
    return {
        "number": lambda w: any(c.isdigit() for c in w) or w in numbers,
        "short": lambda w: len(w) <= 3,
    }


def _clean_chunk(args):
    texts, normalizer = args
    return [clean_one(t, normalizer) for t in texts]


def clean_texts(texts, cache_file: Path, jobs: int, normalizer=_text2spoken) -> tuple[dict[str, str], dict]:
    """Cleaned form of each distinct text, cached in `cache_file`: {text: [cleaned, failed]}."""
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    distinct = sorted(set(texts))
    todo = [t for t in distinct if t not in cache]
    chunks = [(todo[i : i + 200], normalizer) for i in range(0, len(todo), 200)]

    for n, ((chunk, _), res) in enumerate(zip(chunks, in_order(_clean_chunk, chunks, jobs)), 1):
        cache.update(zip(chunk, map(list, res)))
        if n % 20 == 0 or n == len(chunks):
            write_whole(cache_file, json.dumps(cache))
            print(f"  cleaning: {n}/{len(chunks)} chunks", flush=True)
    failures = sum(cache[t][1] for t in distinct)
    stats = {"texts_in": len(texts), "texts_distinct": len(distinct), "texts_out": len(distinct), "failures": failures}
    print(f"  cleaning: {stats['texts_in']} texts in, {stats['texts_distinct']} distinct, "
          f"{stats['texts_out']} cleaned out, {failures} normaliser failures")
    return {t: cache[t][0] for t in distinct}, stats


# ---------------------------------------------------------------- data and split


def read_refs(refs_dir: Path, name: str) -> dict[str, str]:
    out = {}
    with open(refs_dir / f"{name}.tsv", encoding="utf-8", newline="\n") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t", 4)
            out[cols[0]] = cols[4]
    return out


def read_hyp(outputs_dir: Path, name: str, system: str) -> dict[str, str]:
    out = {}
    with open(outputs_dir / name / f"{system}.hyp", encoding="utf-8", newline="\n") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t", 3)
            out[cols[0]] = cols[3]
    return out


def read_client_ids(refs_dir: Path) -> dict[str, str]:
    out = {}
    with open(refs_dir / "commonvoice-client-ids.tsv", encoding="utf-8", newline="\n") as f:
        next(f)
        for line in f:
            client, path = line.rstrip("\n").split("\t")
            out[path.removesuffix(".mp3")] = client
    return out


def group_of(name: str, uid: str, client_ids: dict[str, str] | None = None) -> str:
    if name == "commonvoice":
        return client_ids[uid]
    if name == "mls":
        return uid.split("_", 1)[0]
    if name in ("mtedx", "minds14"):
        return uid.rsplit("_", 1)[0]
    if name == "voxpopuli":
        return uid.split("-it_", 1)[0]
    return uid  # fleurs: no speaker id


def split_groups(groups: list[str]) -> tuple[list[str], list[str]]:
    """Sorted by sha256 of the name: the first half, rounded down, is the development part."""
    order = sorted(set(groups), key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    half = len(order) // 2
    return order[:half], order[half:]


# ---------------------------------------------------------------- ranking, choice, sums


def rank_systems(errors: dict[str, int]) -> list[str]:
    """Lowest dev errors first, ties by name (the reference length is the same for every system)."""
    return sorted(errors, key=lambda s: (errors[s], s))


def choose_k(dev_errors: dict[int, int | None]) -> int | None:
    """The k with the fewest dev errors, ties to the smaller k; None when no k has a score."""
    scored = {k: e for k, e in dev_errors.items() if e is not None}
    return min(scored, key=lambda k: (scored[k], k)) if scored else None


def group_sums(counts: dict[str, tuple[int, int]], group: dict[str, str], groups: list[str]):
    """(reference words, errors) summed for each group, in the order of `groups`."""
    sums = {g: [0, 0] for g in groups}
    for uid, (n, e) in counts.items():
        s = sums[group[uid]]
        s[0] += n
        s[1] += e
    return [(n, e) for n, e in (sums[g] for g in groups)]


# ---------------------------------------------------------------- cached runs


def _run_chunk(args):
    name, weights, items = args
    f = {**CLASSES, **EXTRA}[name](weights)
    out = []
    for uid, srcs, ref, perm in items:
        if perm is not None:
            srcs = [srcs[i] for i in perm]
        n = len(ref.split())
        try:
            text, e = f(srcs, ref)
            if e is None:
                e = edit_counts(ref, text).errors
            out.append([uid, text, n, e, None])
        except Exception as exc:
            out.append([uid, None, n, None, f"{type(exc).__name__}: {exc}"])
    return out


def run(path: Path, name: str, weights, items, jobs: int) -> dict[str, list]:
    """Entries uid -> [text, n, errors, error message] of one class on the items.

    Cached as JSON lines. The file name holds a hash of the class, the weights and the items, so other data or
    another rank gives another file. A change of the code of pyrover does not: use an empty DIR after one."""
    digest = hashlib.sha256(json.dumps([name, weights, items]).encode()).hexdigest()[:12]
    path = path.with_name(f"{path.stem}.{digest}.jsonl")
    done = {r[0]: r[1:] for r in read_jsonl(path)}
    todo = [it for it in items if it[0] not in done]
    if todo:
        t0 = time.perf_counter()
        chunks = [(name, weights, todo[i : i + 20]) for i in range(0, len(todo), 20)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            for n, res in enumerate(in_order(_run_chunk, chunks, jobs), 1):
                for r in res:
                    f.write(json.dumps(r) + "\n")
                    done[r[0]] = r[1:]
                f.flush()
                if n % 100 == 0:
                    print(f"    {path.name}: {n}/{len(chunks)} chunks, {time.perf_counter() - t0:.0f} s", flush=True)
        dt = time.perf_counter() - t0
        print(f"    {path.name}: {len(todo)} utterances in {dt:.1f} s", flush=True)
    return {it[0]: done[it[0]] for it in items}


def fit(path: Path, name: str, value, items) -> dict:
    """The accuracies that a learned class finds on the items, with `value` for its setting (`labels`, or the
    one that GRID names), or the ranking of a class of RANKED, which has no setting. Cached like `run`."""
    digest = hashlib.sha256(json.dumps([name, value, items]).encode()).hexdigest()[:12]
    path = path.with_name(f"{path.stem}.{digest}.json")
    if not path.exists():
        if name in RANKED:
            engine = RANKED[name][0]().fit([it[1] for it in items], [it[2] for it in items])
            found = {"ranking": list(engine.ranking)}
        else:
            make, learn = LEARNED[name]
            engine = learn(make(**{GRID.get(name, ("labels",))[0]: value}), items)
            found = {"accuracies": engine.accuracies}
            if name in ("OneCoinROVER", "AgreementROVER"):
                found["converged"] = engine.converged
        write_whole(path, json.dumps(found))
    return json.loads(path.read_text())


def summarise(entries: dict[str, list]) -> tuple[int, int | None, dict[str, int]]:
    """Reference words, errors (None when any utterance raised), and the count of each error message."""
    errs = Counter(r[3] for r in entries.values() if r[3])
    n = sum(r[1] for r in entries.values())
    return n, (None if errs else sum(r[2] for r in entries.values())), dict(errs)


def difference(sums, base_sums) -> dict:
    """WER of `sums` minus WER of `base_sums` in points, with the paired interval over the groups."""
    pi = paired_bootstrap(sums, base_sums, B=B, alpha=ALPHA, seed=SEED)
    return {"delta": 100 * pi.delta, "delta_low": 100 * pi.low, "delta_high": 100 * pi.high, "poi": pi.poi}


# ---------------------------------------------------------------- diagnostics


def shared_errors(refs: dict[str, str], hyps: dict[str, dict[str, str]], uids: list[str], systems: list[str]):
    """For each pair of systems, over reference words both get wrong: the share with the same wrong output
    (a deleted word counts as the same), and P(both wrong) / (P(A wrong) P(B wrong))."""
    items = [[hyps[s][uid] for s in systems] for uid in uids]
    pairs = error_overlap([refs[uid] for uid in uids], items)
    shares = [p.same_share for p in pairs if p.same_share is not None]
    rates = [p.joint_ratio for p in pairs if p.joint_ratio is not None]
    total = sum(len(refs[uid].split()) for uid in uids)
    return {
        "words": total,
        "pairs": len(shares),
        "same_output_share": _spread(shares),
        "joint_error_rate_ratio": _spread(rates),
    }


def _spread(xs: list[float]) -> dict:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)} if xs else {}


# ---------------------------------------------------------------- one set


def run_set(refs_dir: Path, outputs_dir: Path, work: Path, name: str, jobs: int,
            systems=SYSTEMS, normalizer=_text2spoken, only=None, recorded=None) -> dict:
    """The record of one set. `only` names the classes to compute, None for all. With `recorded`, the stored
    record of the set, the classes of ADDED are computed and added to it."""
    wanted = ADDED if recorded else only
    print(f"== {name}", flush=True)
    t_set = time.perf_counter()
    raw_refs = read_refs(refs_dir, name)
    raw_hyps = {s: read_hyp(outputs_dir, name, s) for s in systems}
    for s in systems:
        assert raw_hyps[s].keys() == raw_refs.keys(), f"{name}/{s}: uids differ from the reference"
    normalizer_name = f"text2spoken-{version('text2spoken')}" if normalizer is _text2spoken else normalizer.__name__
    texts = list(raw_refs.values()) + [t for h in raw_hyps.values() for t in h.values()]
    cleaned, clean_stats = clean_texts(texts, work / f"clean-{name}-{normalizer_name}.json", jobs, normalizer)
    ref_all = {u: cleaned[t] for u, t in raw_refs.items()}
    hyps = {s: {u: cleaned[t] for u, t in h.items()} for s, h in raw_hyps.items()}
    uids = sorted(u for u, r in ref_all.items() if r)
    left_out = len(ref_all) - len(uids)
    print(f"  utterances: {len(ref_all)}, left out for an empty cleaned reference: {left_out}")
    refs = {u: ref_all[u] for u in uids}

    client_ids = read_client_ids(refs_dir) if name == "commonvoice" else None
    group = {u: group_of(name, u, client_ids) for u in uids}
    dev_groups, test_groups = split_groups(list(group.values()))
    part = {g: "dev" for g in dev_groups} | {g: "test" for g in test_groups}
    dev = [u for u in uids if part[group[u]] == "dev"]
    test = [u for u in uids if part[group[u]] == "test"]
    split = {}
    for label, us, gs in (("dev", dev, dev_groups), ("test", test, test_groups)):
        split[label] = {"groups": len(gs), "utterances": len(us), "words": sum(len(refs[u].split()) for u in us)}
        print(f"  {label}: {split[label]['groups']} groups, {split[label]['utterances']} utterances, "
              f"{split[label]['words']} reference words")

    # single systems: counts of every utterance, one alignment each
    single = {}
    for s in systems:
        single[s] = {u: (len(refs[u].split()), edit_counts(refs[u], hyps[s][u]).errors) for u in uids}
    dev_err = {s: sum(single[s][u][1] for u in dev) for s in systems}
    dev_words = split["dev"]["words"]
    test_words = split["test"]["words"]
    order = rank_systems(dev_err)
    test_single = {s: sum(single[s][u][1] for u in test) for s in systems}
    if recorded:
        now = {"split": split, "rank": order, "dev_wer": {s: 100 * (dev_err[s] / dev_words) for s in order},
               "test_wer_single": {s: 100 * test_single[s] / test_words for s in order}}
        for key, value in now.items():
            if recorded[key] != value:
                raise SystemExit(f"{name}: {key} is not the stored one: other data or another cleaning")
    best = order[0]
    oracle_single = min(systems, key=lambda s: (test_single[s], s))
    print("  rank by dev WER: " + ", ".join(f"{s} {100 * dev_err[s] / dev_words:.2f}" for s in order))
    print(f"  best single {best}: test {100 * test_single[best] / test_words:.2f}; "
          f"oracle single {oracle_single}: test {100 * test_single[oracle_single] / test_words:.2f}")

    ks = [k for k in KS if k <= len(systems)]
    devw = {s: dev_err[s] / dev_words for s in systems}

    def items(us, k, perms=None):
        return [(u, [hyps[s][u] for s in order[:k]], refs[u], perms[u] if perms else None) for u in us]

    best_sums = group_sums({u: single[best][u] for u in test}, group, test_groups)
    best_wer = bootstrap_wer(best_sums, B=B, alpha=ALPHA, seed=SEED)

    classes, rover_sums, class_sums = {}, None, {}

    def test_run(cname, k, w):
        """(reference words, errors) of each test group, None when an utterance raised, and the errors."""
        entries = run(work / "runs" / name / f"{cname}.k{k}.test.jsonl", cname, w, items(test, k), jobs)
        _, e, errs = summarise(entries)
        sums = None if e is None else group_sums({u: (r[1], r[2]) for u, r in entries.items()}, group, test_groups)
        return sums, errs

    def score_on_test(cname, rec, k, w, dev_errors):
        """Add the test results of one class at the setting that the development part chose."""
        nonlocal rover_sums
        sums, errs = test_run(cname, k, w)
        rec.update(k=k, dev_wer=100 * dev_errors / dev_words, errors_on_test=errs)
        classes[cname] = rec
        if sums is None:
            print(f"  {cname}: k={k} raised: {errs}")
            return
        class_sums[cname] = sums
        if cname == "ROVER":
            rover_sums = sums
        wi = bootstrap_wer(sums, B=B, alpha=ALPHA, seed=SEED)
        rec.update(test_wer=100 * wi.wer, test_low=100 * wi.low, test_high=100 * wi.high, **difference(sums, best_sums))
        if rover_sums is not None:
            rec["against_rover"] = difference(sums, rover_sums)
        print(f"  {cname}: k={k} dev {rec['dev_wer']:.2f} test {rec['test_wer']:.2f} "
              f"[{rec['test_low']:.2f}, {rec['test_high']:.2f}] delta {rec['delta']:+.2f} "
              f"[{rec['delta_low']:+.2f}, {rec['delta_high']:+.2f}] poi {rec['poi']:.4f}")

    if recorded:
        for cname in ("ROVER", "MajoritySelect"):
            rec = recorded["classes"][cname]
            class_sums[cname], errs = test_run(cname, rec["k"], [devw[s] for s in order[: rec["k"]]])
            wer = None if class_sums[cname] is None else 100 * bootstrap_wer(class_sums[cname], B=2).wer
            if wer is None or not math.isclose(wer, rec["test_wer"], rel_tol=1e-12):
                raise SystemExit(f"{name}: {cname} gives a test WER of {wer}, the stored one is {rec['test_wer']}")
            print(f"  {cname}: k={rec['k']} test {wer:.2f}, the stored number")
        rover_sums = class_sums["ROVER"]

    for cname in CLASSES:
        if wanted is not None and cname not in wanted:
            continue
        dev_table, errors = {}, {}
        for k in ks:
            w = [devw[s] for s in order[:k]]
            entries = run(work / "runs" / name / f"{cname}.k{k}.dev.jsonl", cname, w, items(dev, k), jobs)
            n, e, errs = summarise(entries)
            dev_table[k] = e
            if errs:
                errors[k] = errs
        k = choose_k(dev_table)
        rec = {"dev_wer_by_k": {str(kk): None if e is None else 100 * e / dev_words for kk, e in dev_table.items()},
               "errors_on_dev": {str(kk): v for kk, v in errors.items()}}
        if k is None:
            print(f"  {cname}: raised on every k: {errors}")
            classes[cname] = rec
            continue
        score_on_test(cname, rec, k, [devw[s] for s in order[:k]], dev_table[k])

    for cname in LEARNED:
        if wanted is not None and cname not in wanted:
            continue
        axis, values = GRID.get(cname, ("labels", LABELS))
        dev_table, fits, errors = {}, {}, {}
        for k in ks:
            for value in values:
                stem = f"{cname}.k{k}.{axis}{value}"
                try:
                    fits[k, value] = fit(work / "runs" / name / f"{stem}.fit.json", cname, value, items(dev, k))
                except Exception as exc:
                    dev_table[k, value] = None
                    errors[f"{k}/{value}"] = {f"{type(exc).__name__}: {exc}": 1}
                    continue
                w = {"accuracies": fits[k, value]["accuracies"], axis: value}
                entries = run(work / "runs" / name / f"{stem}.dev.jsonl", cname, w, items(dev, k), jobs)
                _, e, errs = summarise(entries)
                dev_table[k, value] = e
                if errs:
                    errors[f"{k}/{value}"] = errs
        rec = {"dev_wer_by_k": {str(kk): {str(n): None if dev_table[kk, n] is None else 100 * dev_table[kk, n] / dev_words
                                          for n in values} for kk in ks}}
        if errors:
            rec["errors_on_dev"] = errors
        best_cell = choose_k(dev_table)
        if best_cell is None:
            print(f"  {cname}: raised on every k and {axis}: {errors}")
            classes[cname] = rec
            continue
        k, value = best_cell
        rec.update({axis: value}, **fits[k, value])
        w = {"accuracies": rec["accuracies"], axis: value}
        score_on_test(cname, rec, k, w, dev_table[k, value])

    for cname, (_, least) in RANKED.items():
        if wanted is not None and cname not in wanted:
            continue
        dev_table, fits = {}, {}
        for k in (k for k in ks if k >= least):
            fits[k] = fit(work / "runs" / name / f"{cname}.k{k}.fit.json", cname, None, items(dev, k))
            entries = run(work / "runs" / name / f"{cname}.k{k}.dev.jsonl", cname, fits[k], items(dev, k), jobs)
            dev_table[k] = summarise(entries)[1]
        rec = {"dev_wer_by_k": {str(kk): None if e is None else 100 * e / dev_words for kk, e in dev_table.items()}}
        k = choose_k(dev_table)
        if k is None:
            print(f"  {cname}: no number of sources gives a score")
            classes[cname] = rec
            continue
        rec.update(fits[k])
        score_on_test(cname, rec, k, fits[k], dev_table[k])

    main_records = {
        cname: comparison(label, class_sums[cname], class_sums[base])
        for cname, (base, label) in MAIN.items()
        if name == MAIN_SET and cname in class_sums and base in class_sums
    }
    for cname, r in main_records.items():
        print(f"  main comparison {cname} against {r['against']}: {r['delta']:+.3f} "
              f"[{r['low']:+.3f}, {r['high']:+.3f}], p {r['p']:.6f}")

    if recorded:
        result = recorded | {"classes": recorded["classes"] | classes}
        if "bounds" in result:
            result["bounds"] = result["bounds"] | {"rover_oracle_class": "OracleROVER"}
        print(f"  {time.perf_counter() - t_set:.0f} s")
        return result | {"main_comparisons": main_records}

    result = {
        "split": split, "left_out_empty_reference": left_out, "cleaning": clean_stats,
        "rank": order, "dev_wer": {s: 100 * devw[s] for s in order},
        "test_wer_single": {s: 100 * test_single[s] / test_words for s in order},
        "best_single": {"system": best, "test_wer": 100 * best_wer.wer,
                        "test_low": 100 * best_wer.low, "test_high": 100 * best_wer.high},
        "oracle_single_saw_test_part": {"system": oracle_single, "test_wer": 100 * test_single[oracle_single] / test_words},
        "weak_intervals": len(test_groups) < WEAK_GROUPS,
        "classes": classes,
    }

    k = classes["ROVER"].get("k")
    if k is not None:
        result["bounds"] = bounds = {"k": k, "rover_oracle_class": "OracleROVER"}
        for label, cname in (("rover_oracle_wer", "OracleROVER"), ("oracle_select_wer", "OracleSelect")):
            entries = run(work / "runs" / name / f"{cname}.k{k}.test.jsonl", cname, None, items(test, k), jobs)
            bounds[label] = 100 * summarise(entries)[1] / test_words
        print(f"  bounds at k={k}: ROVER oracle {bounds['rover_oracle_wer']:.2f}, OracleSelect {bounds['oracle_select_wer']:.2f}")
        result["source_order"] = order_diagnostic(work, name, k, test, items, jobs, test_words)
    result["shared_errors"] = shared_errors(refs, hyps, test, list(systems))
    print(f"  shared errors: {result['shared_errors']}")
    print(f"  {time.perf_counter() - t_set:.0f} s")
    return result | ({"main_comparisons": main_records} if main_records else {})


def order_diagnostic(work, name, k, test, items, jobs, test_words):
    """ROVER at k with 10 random source orders, for order="given" and order="centroid"."""
    out = {}
    base_given = run(work / "runs" / name / f"ROVER.k{k}.test.jsonl", "ROVER", None, items(test, k), jobs)
    base_centroid = run(work / "runs" / name / f"ROVER-centroid.k{k}.test.jsonl", "ROVER-centroid", None,
                        items(test, k), jobs)
    for cname, base in (("ROVER", base_given), ("ROVER-centroid", base_centroid)):
        wers, changed = [], set()
        for seed in range(10):
            rng = random.Random(seed)
            perms = {}
            for u in test:
                p = list(range(k))
                rng.shuffle(p)
                perms[u] = p
            entries = run(work / "runs" / name / f"{cname}.k{k}.test.order{seed}.jsonl", cname, None,
                          items(test, k, perms), jobs)
            wers.append(100 * summarise(entries)[1] / test_words)
            changed |= {u for u, r in entries.items() if r[0] != base[u][0]}
        label = "given" if cname == "ROVER" else "centroid"
        out[label] = {"rank_order_wer": 100 * summarise(base)[1] / test_words, "lowest_wer": min(wers),
                      "highest_wer": max(wers), "changed_share": len(changed) / len(test)}
        print(f"  order {label}: rank order {out[label]['rank_order_wer']:.2f}, random orders "
              f"{min(wers):.2f} to {max(wers):.2f}, utterances changed {100 * len(changed) / len(test):.1f} %")
    return out


def execute(refs: Path, outputs: Path, work: Path, sets, jobs: int, out: Path, add: bool,
            normalizer=_text2spoken, normalizer_version: str | None = None) -> None:
    """Run the sets and write the file after each one. With `add`, every stored number stays."""
    results = {"text2spoken": normalizer_version, "B": B, "alpha": ALPHA, "seed": SEED, "sets": {}}
    if add:
        results = json.loads(out.read_text())
        if results["text2spoken"] != normalizer_version:
            raise SystemExit(f"--add needs text2spoken {results['text2spoken']}, installed: {normalizer_version}")
        missing = [name for name in sets if name not in results["sets"]]
        if missing:
            raise SystemExit(f"--add: {out} has no record of {', '.join(missing)}")
    elif out.exists():
        results |= {k: v for k, v in json.loads(out.read_text()).items() if k in ("sets", "main_comparisons")}
    for name in sets:
        record = run_set(refs, outputs, work, name, jobs, normalizer=normalizer,
                         recorded=results["sets"][name] if add else None)
        if main_records := record.pop("main_comparisons", None):
            results["main_comparisons"] = main_records
        results["sets"][name] = record
        # --add keeps the order of the stored keys, so the file changes only where it gets new entries
        write_whole(out, json.dumps(results, indent=1, sort_keys=not add))


def _identity(text: str) -> str:
    return text


def invent(root: Path, name: str, utterances: int = 48, speakers: int = 24) -> None:
    """Reference and system files of one set with invented words: each system gets some words wrong."""
    rng = random.Random(f"{SEED}{name}")
    words = "casa cane gatto mare sole luna pane vino rosso verde alto basso".split()
    refs = {f"{u % speakers}_{u}_0": [rng.choice(words) for _ in range(6)] for u in range(utterances)}
    (root / "refs").mkdir(exist_ok=True)
    (root / "refs" / f"{name}.tsv").write_text("".join(f"{u}\tpath\t-1\t-1\t{' '.join(r)}\n" for u, r in refs.items()))
    if name == "commonvoice":
        (root / "refs" / "commonvoice-client-ids.tsv").write_text(
            "client_id\tpath\n" + "".join(f"c{u.split('_')[0]}\t{u}.mp3\n" for u in refs))
    (root / "out" / name).mkdir(parents=True, exist_ok=True)
    for i, system in enumerate(SYSTEMS):
        lines = []
        for u, ref in refs.items():
            hyp = [rng.choice(words) if rng.random() < 0.05 + 0.02 * i else w for w in ref]
            lines.append(f"{u}\t-1.0\t-1.0\t{' '.join(hyp)}\n")
        (root / "out" / name / f"{system}.hyp").write_text("".join(lines))


def dry(jobs: int) -> None:
    """The path of --add on invented data: a base record of the two comparators, then the added classes."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sets = (MAIN_SET, "fleurs")
        base = {"text2spoken": "none", "sets": {}}
        for name in sets:
            invent(root, name)
            base["sets"][name] = run_set(root / "refs", root / "out", root / "work", name, jobs,
                                         normalizer=_identity, only=("ROVER", "MajoritySelect"))
            base["sets"][name].pop("main_comparisons", None)
        out = root / "data" / "public.json"
        write_whole(out, json.dumps(base, indent=1, sort_keys=True))
        execute(root / "refs", root / "out", root / "work", sets, jobs, out, True, _identity, "none")
        print(main_comparisons.report(main_comparisons.collect(out.parent)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path)
    ap.add_argument("--outputs", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--add", action="store_true", help="compute the classes of ADDED and keep the stored numbers")
    ap.add_argument("--dry", action="store_true", help="invented data in a temporary folder")
    a = ap.parse_args(argv)
    if a.dry:
        dry(a.jobs)
        return
    if not (a.refs and a.outputs and a.work):
        ap.error("--refs, --outputs and --work are needed")
    print(f"text2spoken {version('text2spoken')}")
    execute(a.refs, a.outputs, a.work, a.sets, a.jobs, a.out, a.add, _text2spoken, version("text2spoken"))


if __name__ == "__main__":
    main()
