"""The tie rule `prefer="most_equal"` of the alignment against the default, on real sources: recognisers and crowd workers.

Run: python bench/tie_rule_public.py --refs P --outputs R --work DIR --crowd DIR [--jobs 4]
The speech arguments are those of bench/public.py, and --crowd is the --data of bench/crowd.py. The script writes
docs/data/tie-rule-public.json and prints the tables of docs/order.md.

The design, fixed before the run:
- The two main comparisons are `ROVER()` with each rule on the test part of Common Voice and on the two test sets of
  CrowdSpeech. Holm corrects their p-values. Every other row is exploratory.
- A speech set has the ranking and the number of sources of docs/data/public.json, chosen on the development part
  with the default rule. The rows with 3 and 5 sources show the effect of the number.
- A group is a speaker, session, talk or call of the speech sets, and a block of recordings of CrowdSpeech.
- The run stops when the default rule does not give the word error rate that public.json or crowd-lm.json holds.
- `most_equal` becomes the default only when both main comparisons show a lower error after the correction and no
  row of `ROVER` has an interval above 0. In every other case the default stays.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import crowd_lm
import public
import tie_rule
from results import code_digest, difference, load, report, resume, save, table
from significance import comparison, holm, interval
from tie_rule import ROVERS, RULES

from pyrover import edit_counts

NAME = "tie-rule-public"
CROWD, CHUNK = "crowdspeech", 20
MAIN = (public.MAIN_SET, CROWD)
TITLES = {
    "commonvoice": "Common Voice", "fleurs": "FLEURS", "minds14": "MINDS-14", "mls": "MLS", "mtedx": "mTEDx",
    "voxpopuli": "VoxPopuli", CROWD: "CrowdSpeech",
}


def speech(refs_dir: Path, outputs_dir: Path, work: Path, name: str, systems):
    """(group, reference, sources) of each utterance of the test part of a speech set."""
    raw = public.read_refs(refs_dir, name)
    hyps = [public.read_hyp(outputs_dir, name, s) for s in systems]
    cache = work / f"clean-{name}-text2spoken-{load('public')['text2spoken']}.json"
    clean, stats = public.clean_texts([*raw.values(), *(t for h in hyps for t in h.values())], cache, 1)
    assert not stats["failures"], "text2spoken failed"
    client_ids = public.read_client_ids(refs_dir) if name == "commonvoice" else None
    group = {u: public.group_of(name, u, client_ids) for u in sorted(raw) if clean[raw[u]]}
    test = set(public.split_groups(list(group.values()))[1])
    return [(g, clean[raw[u]], [clean[h[u]] for h in hyps]) for u, g in group.items() if g in test]


def crowd(data: Path):
    """(group, reference, sources) of each recording of the two test sets of CrowdSpeech."""
    items, _ = crowd_lm.read_part(data, crowd_lm.TEST)
    group = crowd_lm.groups_of([key for key, _, _ in items])
    return [(group[key], " ".join(reference), [" ".join(words) for _, words in sources]) for key, sources, reference in items]


def score(task):
    """[group, reference words, errors of each rule, 1 when the outputs differ] of each item."""
    rover, count, items = task
    engines = [ROVERS[rover](rule) for rule in RULES.values()]
    out = []
    for group, reference, sources in items:
        texts = [engine(sources[:count]).split() for engine in engines]
        reference = reference.split()
        out.append([group, len(reference), *(edit_counts(reference, t).errors for t in texts), int(texts[0] != texts[1])])
    return out


def row(name: str, rover: str, count: int, scores) -> dict:
    """The sums of each group."""
    groups = {s[0]: [0, 0, 0] for s in scores}
    for group, *numbers, _ in scores:
        groups[group] = [a + b for a, b in zip(groups[group], numbers)]
    words, *errors = map(list, zip(*groups.values()))
    return {"data": name, "rover": rover, "sources": count, "items": len(scores), "changed": sum(s[-1] for s in scores),
            "words": words, "errors": dict(zip(RULES, errors))}


def counts(r: dict) -> dict:
    return {rule: list(zip(r["words"], errors)) for rule, errors in r["errors"].items()}


def rate(r: dict, rule: str) -> float:
    return 100 * sum(r["errors"][rule]) / sum(r["words"])


def measure(name, items, sizes, work, jobs):
    for rover in ROVERS:
        for count in sizes:
            tasks = [(rover, count, items[i : i + CHUNK]) for i in range(0, len(items), CHUNK)]
            key = [name, rover, count, items, code_digest(__file__, tie_rule.__file__)]
            done = resume(work / NAME / f"{name}.{rover}.{count}", key, score, tasks, jobs)
            yield row(name, rover, count, [s for chunk in done for s in chunk])


def is_main(r: dict) -> bool:
    return r["rover"] == "ROVER" and r["data"] in MAIN and r["chosen"]


def main_comparisons(rows) -> dict:
    """The records of the two main comparisons, with the p-value after the Holm correction and its decision."""
    found = {}
    for r in rows:
        if is_main(r):
            c = counts(r)
            found[r["data"]] = comparison("default", c["most_equal"], c["default"])
    for name, (p, rejected) in holm({n: r["p"] for n, r in found.items()}, len(MAIN)).items():
        found[name] |= {"holm_p": p, "rejected": rejected}
    return found


def tables(data) -> dict:
    lines = []
    for r in data["rows"]:
        if not r["chosen"]:
            continue  # the page gives the range of the rows with 3 and 5 sources
        c = counts(r)
        name = TITLES[r["data"]] + (", main comparison" if is_main(r) else "")
        lines.append([
            name, f"`{r['rover']}`", r["sources"], len(r["words"]), f"{r['changed']} of {r['items']}",
            *(f"{rate(r, rule):.2f}" for rule in RULES), difference(interval(c["most_equal"], c["default"]), 3),
        ])
    main = [[TITLES[n], r["groups"], f"{r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]", f"{r['p']:.5f}", f"{r['holm_p']:.5f}",
             ("lower error" if r["delta"] < 0 else "higher error") if r["rejected"] else "no difference shown"]
            for n, r in data["main"].items()]
    return {
        "Main": table(["Sources from", "Groups", "Difference in points, 95 % interval", "p", "Holm p", "Decision"], "lrrrrl", main),
        "All": table(["Sources from", "Class", "Sources", "Groups", "Outputs that change", "WER %, default",
                      'WER %, `"most_equal"`', "Difference in points, 95 % interval"], "llrrrrrr", lines),
    }


def check(r: dict, stored: float) -> None:
    if not math.isclose(rate(r, "default"), stored, rel_tol=1e-9):
        raise SystemExit(f"{r['data']}: the default rule gives {rate(r, 'default')}, the stored word error rate is {stored}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("refs", "outputs", "work", "crowd"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    rows = []
    for name in (*public.SETS, CROWD):
        if name == CROWD:
            items, chosen, stored = crowd(args.crowd), 7, load("crowd-lm")["classes"]["ROVER"]["test_wer"]
        else:
            record = load("public")["sets"][name]
            chosen, stored = (record["classes"]["ROVER"][k] for k in ("k", "test_wer"))
            items = speech(args.refs, args.outputs, args.work, name, record["rank"][: max(5, chosen)])
        for r in measure(name, items, sorted({3, 5, chosen}), args.work, args.jobs):
            r["chosen"] = r["sources"] == chosen
            if r["chosen"] and r["rover"] == "ROVER":
                check(r, stored)
            rows.append(r)
    save(NAME, {"rows": rows, "main": main_comparisons(rows)})
    report(tables(load(NAME)))


if __name__ == "__main__":
    main()
