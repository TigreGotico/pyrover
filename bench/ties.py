"""Ties and the merge order on the public sets.

Run: python bench/ties.py --refs P --outputs R --work DIR [--sets fleurs] [--jobs 1]
Writes docs/data/ties.json (numbers only). The cleaned texts come from the caches that bench/public.py
writes in DIR, under the version of text2spoken that docs/data/public.json records. The design is in docs/order.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from public import (  # noqa: E402
    ALPHA, B, KS, SEED, SETS, SYSTEMS, clean_texts, difference, edit_counts, group_of, group_sums, rank_systems,
    read_client_ids, read_hyp, read_refs, split_groups,
)

from pyrover import ROVER  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "docs" / "data" / "public.json"
OUT = ROOT / "docs" / "data" / "ties.json"
FIXED_K = (3, 5)
EPSILON = 1e-6
VARIANTS = ("best_first", "worst_first", "centroid", "centroid_weighted")
# variant -> (order of the sources, ROVER order, weights): the sources come in rank order, best first
COMPARISONS = {"worst_first": "best_first", "centroid": "best_first", "centroid_weighted": "best_first"}


def make_rover(variant: str, k: int) -> ROVER:
    if variant in ("best_first", "worst_first"):
        return ROVER()
    if variant == "centroid":
        return ROVER(order="centroid")
    return ROVER(order="centroid", weights=[1 - EPSILON * i for i in range(k)])


def arrange(variant: str, sources: list[str]) -> list[str]:
    """`sources` come in rank order, best first."""
    return sources[::-1] if variant == "worst_first" else sources


def vote(variant: str, sources: list[str], ref: str) -> tuple[int, int, int, int]:
    """Reference words, errors, slots with 2 or more candidates, and slots with the flag `tie`."""
    result = make_rover(variant, len(sources)).combine(arrange(variant, sources))
    slots = sum(len(d.candidates) > 1 for d in result.decisions)
    ties = sum("tie" in d.flags for d in result.decisions)
    return len(ref.split()), edit_counts(ref, result.text).errors, slots, ties


def _chunk(args):
    variant, items = args
    return [[uid, *vote(variant, srcs, ref)] for uid, srcs, ref in items]


def run_variant(variant: str, items, jobs: int) -> dict[str, list[int]]:
    chunks = [(variant, items[i : i + 20]) for i in range(0, len(items), 20)]
    if jobs > 1:
        with Pool(jobs) as pool:
            done = pool.map(_chunk, chunks)
    else:
        done = [_chunk(c) for c in chunks]
    return {r[0]: r[1:] for chunk in done for r in chunk}


def prepare(refs_dir: Path, outputs_dir: Path, work: Path, name: str, jobs: int, text2spoken: str) -> dict:
    """The cleaned data and the split of one set, as bench/public.py makes them."""
    raw_refs = read_refs(refs_dir, name)
    raw_hyps = {s: read_hyp(outputs_dir, name, s) for s in SYSTEMS}
    texts = list(raw_refs.values()) + [t for h in raw_hyps.values() for t in h.values()]
    cleaned, _ = clean_texts(texts, work / f"clean-{name}-text2spoken-{text2spoken}.json", jobs)
    ref_all = {u: cleaned[t] for u, t in raw_refs.items()}
    hyps = {s: {u: cleaned[t] for u, t in h.items()} for s, h in raw_hyps.items()}
    uids = sorted(u for u, r in ref_all.items() if r)
    client_ids = read_client_ids(refs_dir) if name == "commonvoice" else None
    group = {u: group_of(name, u, client_ids) for u in uids}
    dev_groups, test_groups = split_groups(list(group.values()))
    part = {g: "dev" for g in dev_groups} | {g: "test" for g in test_groups}
    dev = [u for u in uids if part[group[u]] == "dev"]
    test = [u for u in uids if part[group[u]] == "test"]
    refs = {u: ref_all[u] for u in uids}
    dev_errors = {s: sum(edit_counts(refs[u], hyps[s][u]).errors for u in dev) for s in SYSTEMS}
    return {"refs": refs, "hyps": hyps, "group": group, "test": test, "test_groups": test_groups,
            "rank": rank_systems(dev_errors)}


def ks_for(k_rover: int) -> list[int]:
    return sorted({*FIXED_K, k_rover} & set(KS))


def study(data: dict, ks: list[int], jobs: int) -> dict:
    """For each k and variant: WER on the test part, slot counts, and the paired differences to best first."""
    refs, hyps, group, test, test_groups, rank = (
        data[x] for x in ("refs", "hyps", "group", "test", "test_groups", "rank"))
    words = sum(len(refs[u].split()) for u in test)
    out = {"test_words": words, "test_utterances": len(test), "test_groups": len(test_groups), "by_k": {}}
    for k in ks:
        items = [(u, [hyps[s][u] for s in rank[:k]], refs[u]) for u in test]
        cell, sums = {}, {}
        for variant in VARIANTS:
            rows = run_variant(variant, items, jobs)
            errors = sum(r[1] for r in rows.values())
            cell[variant] = {"errors": errors, "wer": 100 * errors / words,
                             "slots": sum(r[2] for r in rows.values()), "ties": sum(r[3] for r in rows.values())}
            sums[variant] = group_sums({u: (r[0], r[1]) for u, r in rows.items()}, group, test_groups)
        for variant, base in COMPARISONS.items():
            cell[variant]["against_best_first"] = difference(sums[variant], sums[base])
        out["by_k"][str(k)] = cell
        print(f"    k={k}: " + ", ".join(f"{v} {cell[v]['wer']:.2f}" for v in VARIANTS))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--public", type=Path, default=PUBLIC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    public = json.loads(a.public.read_text())
    results = {"B": B, "alpha": ALPHA, "seed": SEED, "text2spoken": public["text2spoken"], "sets": {}}
    for name in a.sets:
        t0 = time.perf_counter()
        print(f"== {name}")
        data = prepare(a.refs, a.outputs, a.work, name, a.jobs, public["text2spoken"])
        k_rover = public["sets"][name]["classes"]["ROVER"]["k"]
        assert data["rank"] == public["sets"][name]["rank"], f"{name}: the ranking differs from public.json"
        ks = ks_for(k_rover)
        results["sets"][name] = {"k_rover": k_rover, **study(data, ks, a.jobs)}
        print(f"  {time.perf_counter() - t0:.0f} s")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
