"""Progressive, iterative, star and POA alignment on the test parts of the public benchmark.

Run: python bench/alignment_public.py --refs P --outputs R --work DIR [--sets fleurs]
The arguments are those of bench/public.py. docs/data/public.json gives the rank of the systems and the number of
sources that the development part chose for `ROVER()`, and every aligner gets the same sources.

The main comparison is `POAROVER` against `ROVER()` on Common Voice. All other comparisons are exploratory.
Common Voice gives a random sample of 2,000 utterances of its test part, the other sets give the full test part.
The order sensitivity comes from a random sample of 300 utterances of each set, one other order for each.
The script writes counts for each speaker, session, talk, call or utterance to docs/data/alignment-public.json.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import public
from alignment_compared import ENGINES, measure

OUT = public.OUT.with_name("alignment-public.json")
UTTERANCES = {"commonvoice": 2000}  # the other sets are scored in full
SAMPLE = 300
FIELDS = ("errors", "sum_of_pairs", "changed")


def test_part(refs_dir: Path, outputs_dir: Path, work: Path, name: str, systems: list[str]):
    """(group, reference, sources) of each scored utterance of the test part, in the order of the utterance names."""
    raw = public.read_refs(refs_dir, name)
    refs, stats = public.clean_texts(list(raw.values()), work / f"refs-{name}.json", 1)
    assert not stats["failures"], "text2spoken failed"
    client_ids = public.read_client_ids(refs_dir) if name == "commonvoice" else None
    group = {u: public.group_of(name, u, client_ids) for u in sorted(raw) if refs[raw[u]]}
    test = set(public.split_groups(list(group.values()))[1])
    uids = [u for u in group if group[u] in test]
    if name in UTTERANCES:
        uids = sorted(random.Random(f"alignment-public:{name}:utterances").sample(uids, UTTERANCES[name]))
    hyps = [public.read_hyp(outputs_dir, name, s) for s in systems]
    texts, stats = public.clean_texts([h[u] for h in hyps for u in uids], work / f"outputs-{name}.json", 1)
    assert not stats["failures"], "text2spoken failed"
    return [(group[u], refs[raw[u]].split(), [texts[h[u]].split() for h in hyps]) for u in uids]


def count(name: str, items) -> dict:
    """The sums of each group, and the paired difference of each aligner to `ROVER()`."""
    rng = random.Random(f"alignment-public:{name}")
    groups = {g: [0] * (1 + len(FIELDS) * len(ENGINES)) for g, _, _ in items}
    sample = set(rng.sample(range(len(items)), min(SAMPLE, len(items))))
    for i, (g, reference, sources) in enumerate(items):
        given = list(range(len(sources)))
        order = given[:] if i in sample else None
        while order == given:
            rng.shuffle(order)
        cells = [x for engine in ENGINES.values() for x in measure(engine, reference, sources, order)]
        groups[g] = [a + b for a, b in zip(groups[g], [len(reference), *cells])]
    words, *columns = map(list, zip(*groups.values()))
    row = {"utterances": len(items), "sampled": len(sample), "words": words}
    for i, engine in enumerate(ENGINES):
        row[engine] = dict(zip(FIELDS, columns[len(FIELDS) * i :]))
        if engine != "progressive":
            pair = public.difference(*(list(zip(words, row[e]["errors"])) for e in (engine, "progressive")))
            row[engine]["difference"] = [pair["delta"], pair["delta_low"], pair["delta_high"]]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("refs", "outputs", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", default=list(public.SETS))
    args = parser.parse_args()
    chosen = json.loads(public.OUT.read_text(encoding="utf-8"))["sets"]
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in args.sets:
        k = chosen[name]["classes"]["ROVER"]["k"]
        items = test_part(args.refs, args.outputs, args.work, name, chosen[name]["rank"][:k])
        data[name] = {"sources": k} | count(name, items)
        print(name, {e: sum(data[name][e]["errors"]) for e in ENGINES}, flush=True)
        OUT.write_text(json.dumps(dict(sorted(data.items()))) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
