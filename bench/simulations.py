"""The simulated comparisons of six classes, with 20 seeds. Every number of this script is simulated.

Run: python bench/simulations.py --work DIR [--jobs 2] [--out docs/data/simulations.json]
     python bench/simulations.py --dry      the same steps with 2 seeds and few items, in a temporary folder
Parts: "words" and "lines" (the OCR engines of bench/ocr.py, character error rate), "confidence" and "posterior" (the
sources of bench/shared.py --system-weights, word error rate), "intervals" (the speaker labellings of
bench/generators.py, interval error), and "speakers" and "tags" (the labellings and the taggers of
bench/generators.py, exploratory). Each seed is a group of the bootstrap and of the sign-flip test. A test seed has
its own development seed, and every choice sees the development seed only.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from itertools import product
from pathlib import Path

import generators
import main_comparisons
import ocr
import shared
from results import code_digest, load, resume, write_whole
from significance import ALPHA, B, SEED, comparison, rows

from pyrover import (
    ROVER, AvgConfidenceROVER, CharROVER, CharVote, ConfidenceSelect, ConfusionNetwork, ConfusionNetworkCombination,
    ISRIVote, MajoritySelect, MaxConfidenceROVER, MaxPosteriorCombination, PrecisionRecallROVER, SCTKROVER,
    TagPairROVER, WeightedCharVote, WeightedWordVote, WPDVROVER,
)
from pyrover.bootstrap import segment_counts
from pyrover.metrics import alignment
from pyrover.intervals import DOVER, GlobalMappingDOVER, IntervalVote, Labelling, MultiAnchorDOVER, interval_error
from pyrover.stacked import MemoryBasedROVER

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "simulations.json"
# not the seeds of the earlier scripts (0 to 4 and 100 to 119), and no seed is in two of these sets
TEST_SEEDS, DEV_SEEDS = range(3000, 3020), range(2000, 2020)
DRY_TEST_SEEDS, DRY_DEV_SEEDS = range(9000, 9002), range(9100, 9102)  # for --dry and the tests: no run uses them
SIZES = {"lines": 200, "refs": 200, "items": 20, "tags_fit": 2000, "tags_test": 5000}
DRY = {"lines": 8, "refs": 8, "items": 3, "tags_fit": 200, "tags_test": 200}
CORRELATION = 0.2
SHARES = (0.5, 0.0, 1.0)  # in a bin with a wrong word, the share of cases where the other word is the right one
GRID = tuple(product(shared.ALPHAS, shared.NULL_CONFS))
BEST = "best source"
CHARS = {"tokenizer": list, "detokenizer": "".join}
# main comparison -> (table, comparator)
MAIN = {
    "CharVote": ("words/independent", "CharROVER"),
    "WeightedCharVote": ("words/independent", "CharVote"),
    "IntervalVote": ("intervals", BEST),
    "SCTKROVER": ("confidence/equal", "AvgConfidenceROVER"),
    "ConfidenceSelect": ("confidence/equal", BEST),
    "MaxPosteriorCombination": ("posterior/equal/0.5", "ConfusionNetworkCombination"),
}
# part -> the system that the other rows of its tables are compared with
BASES = {"words": "ROVER", "lines": "ROVER", "confidence": "ROVER", "posterior": "ConfusionNetworkCombination",
         "intervals": "DOVER", "speakers": "DOVER", "tags": "WPDVROVER"}


def first_lowest(errors: list) -> int:
    return min(range(len(errors)), key=lambda i: (errors[i], i))


def total(counts) -> list[int]:
    """(units, errors) of a seed, from the (units, errors) of its items. The interval times are whole numbers."""
    units, errors = (sum(c) for c in zip(*counts))
    if units != round(units) or errors != round(errors):
        raise SystemExit(f"counts that are not whole: {units}, {errors}")
    return [round(units), round(errors)]


def word_items(seed: int, setting: str, lines: int) -> tuple[list[str], list[list[str]]]:
    """The words of `lines` lines of bench/ocr.py, and for each word the outputs of the 4 engines on it alone."""
    rng = random.Random(seed)
    references = [word for _ in range(lines) for word in ocr.line(rng).split()]
    draws = random.Random(f"shared {seed}")
    sources = []
    for word in references:
        common = [draws.random() for _ in word] if setting == "shared" else None
        sources.append([ocr.engine(word, spec, rng, common if i in ocr.SHARED_ENGINES else None)
                        for i, spec in enumerate(ocr.ENGINES)])
    return references, sources


def characters(part: str, setting: str, seed: int, dev_seed: int, sizes: dict) -> dict:
    def items(s):
        if part == "words":
            return word_items(s, setting, sizes["lines"])
        references, sources = ocr.simulate(s, setting)
        return references[:sizes["lines"]], sources[:sizes["lines"]]

    dev_refs, dev_sources = items(dev_seed)
    refs, sources = items(seed)
    systems = {
        "CharVote": CharVote(),
        "WeightedCharVote": WeightedCharVote().fit(dev_sources, dev_refs),
        "CharROVER": CharROVER(),
        "ISRIVote": ISRIVote(),
        "ROVER": ROVER(**CHARS),
    }
    if part == "words":
        systems |= {"WeightedWordVote": WeightedWordVote().fit(dev_sources, dev_refs), "MajoritySelect": MajoritySelect()}

    def errors(references, outputs):
        return total(segment_counts(references, outputs, tokenizer=list))

    best = first_lowest([errors(dev_refs, [s[k] for s in dev_sources])[1] for k in range(len(ocr.ENGINES))])
    counts = {name: errors(refs, [rover.combine(s).text for s in sources]) for name, rover in systems.items()}
    counts[BEST] = errors(refs, [s[best] for s in sources])
    return {"counts": counts, "chosen": {BEST: best}}


def confidence_items(scenario: str, seed: int, n: int) -> tuple[list, list]:
    """The first n references of a seed of bench/shared.py --system-weights, and their networks."""
    refs, nets = shared.weight_nets(scenario, CORRELATION, seed)
    return refs[:n], nets[:n]


def word_errors(refs: list, texts: list[str]) -> list[int]:
    return [len(refs) * shared.LENGTH, sum(shared.errors(r, t) for r, t in zip(refs, texts))]


def source_errors(refs: list, nets: list) -> list[list[int]]:
    return [word_errors(refs, [shared.text(n.sources[k]) for n in nets]) for k in range(shared.SOURCES)]


def confidence(scenario: str, seed: int, dev_seed: int, sizes: dict) -> dict:
    dev_refs, dev_nets = confidence_items(scenario, dev_seed, sizes["refs"])
    refs, nets = confidence_items(scenario, seed, sizes["refs"])

    def tuned(make):
        """`make(alpha, null_conf)` with the pair of the fewest development errors; the first pair on a tie."""
        scores = [word_errors(dev_refs, [make(*g).vote(n).text for n in dev_nets])[1] for g in GRID]
        best = GRID[first_lowest(scores)]
        return make(*best), list(best)

    makers = {"AvgConfidenceROVER": AvgConfidenceROVER, "MaxConfidenceROVER": MaxConfidenceROVER}
    for method in SCTKROVER.METHODS:
        name = "SCTKROVER" if method == "avgconf" else f"SCTKROVER {method}"
        makers[name] = lambda alpha, null_conf, method=method: SCTKROVER(method, alpha, null_conf)
    chosen, counts = {}, {"ROVER": word_errors(refs, [ROVER().vote(n).text for n in nets])}
    for name, make in makers.items():
        rover, chosen[name] = tuned(make)
        counts[name] = word_errors(refs, [rover.vote(n).text for n in nets])
    select = ConfidenceSelect()
    counts["ConfidenceSelect"] = word_errors(refs, [select.combine(n.sources).text for n in nets])
    chosen[BEST] = first_lowest([e for _, e in source_errors(dev_refs, dev_nets)])
    counts[BEST] = source_errors(refs, nets)[chosen[BEST]]
    return {"counts": counts, "chosen": chosen}


def bins(reference: list[str], tokens, share: float, rng: random.Random, source: str) -> ConfusionNetwork:
    """One bin for each token: the word with 0.5 + confidence / 2, one other word with the rest, so the best word of a
    bin is the word of the source. The right word of a token is the reference word that the minimum-edit alignment
    gives it. An inserted token has none."""
    words = [t.value for t in tokens]
    right = {j: reference[i] for i, j in alignment(reference, words) if i is not None and j is not None}
    out = []
    for j, (word, token) in enumerate(zip(words, tokens)):
        taken = {word, right.get(j)}
        other = next(w for w in (f"w{rng.randrange(shared.VOCABULARY)}" for _ in iter(int, 1)) if w not in taken)
        draw = rng.random()  # drawn for every token, so that the shares see the same other words
        if right.get(j, word) != word and draw < share:
            other = right[j]
        out.append({word: 0.5 + token.conf / 2, other: 0.5 - token.conf / 2})
    return ConfusionNetwork.of(out, source=source)


def posterior(variant: str, seed: int, dev_seed: int, sizes: dict) -> dict:
    scenario, share = variant.split("/")
    dev_refs, dev_nets = confidence_items(scenario, dev_seed, sizes["refs"])
    refs, nets = confidence_items(scenario, seed, sizes["refs"])
    rng = random.Random(f"{seed}:posterior")
    cnc, maximum = ConfusionNetworkCombination(), MaxPosteriorCombination()
    texts = {"ConfusionNetworkCombination": [], "MaxPosteriorCombination": []}
    for ref, net in zip(refs, nets):
        aligned = cnc.align([bins(ref, h.tokens, float(share), rng, f"source {k}") for k, h in enumerate(net.sources)])
        texts["ConfusionNetworkCombination"].append(cnc.vote(aligned).text)
        texts["MaxPosteriorCombination"].append(maximum.vote(aligned).text)
    best = first_lowest([e for _, e in source_errors(dev_refs, dev_nets)])
    counts = {name: word_errors(refs, t) for name, t in texts.items()}
    counts[BEST] = source_errors(refs, nets)[best]
    return {"counts": counts, "chosen": {BEST: best}}


class KeepNames(random.Random):
    """`noisy_source` renames the labels with a shuffle. Without it each source keeps the names of the reference."""

    def shuffle(self, x):
        pass


def labellings(seed: int, items: int, rename: bool) -> list[tuple]:
    """For each item the reference and 5 sources, as `generators.simulate_item` makes them."""
    out = []
    for item in range(items):
        rng = (random.Random if rename else KeepNames)(seed * 1000 + item)
        reference = generators.reference_labelling(rng)
        sources = [Labelling.of(generators.noisy_source(rng, reference, f"s{j}_" if rename else "")) for j in range(5)]
        out.append((Labelling.of(reference), sources))
    return out


def reference_and_errors(reference, hypothesis) -> tuple[float, float]:
    e = interval_error(reference, hypothesis)
    return e.reference_time, e.missed + e.false_alarm + e.confusion


def interval_counts(items: list, combine) -> list[int]:
    return total(reference_and_errors(ref, combine(sources)) for ref, sources in items)


def speakers_study(part: str, seed: int, dev_seed: int, sizes: dict) -> dict:
    """"intervals": IntervalVote on sources with the same label names. "speakers": the classes that map the names,
    on sources with other names, as in bench/dover.py."""
    rename = part == "speakers"
    dev, test = (labellings(s, sizes["items"], rename) for s in (dev_seed, seed))
    classes = [DOVER, MultiAnchorDOVER, GlobalMappingDOVER] if rename else [DOVER, IntervalVote]

    def source(items, k):
        return interval_counts(items, lambda sources: sources[k])

    best = first_lowest([source(dev, k)[1] for k in range(5)])
    counts = {cls.__name__: interval_counts(test, lambda s, cls=cls: Labelling.of(cls().combine(s).intervals))
              for cls in classes}
    counts[BEST] = source(test, best)
    return {"counts": counts, "chosen": {BEST: best}}


def tags(seed: int, dev_seed: int, sizes: dict) -> dict:
    """The stacked study of bench/labels.py, with MemoryBasedROVER and a development seed for the fit."""
    fit_truth, fit_hyps = generators.sample(random.Random(dev_seed), sizes["tags_fit"])
    truth, hyps = generators.sample(random.Random(seed), sizes["tags_test"])

    def errors(predicted):
        return total(generators.counts(truth, predicted))

    best = first_lowest([sum(a != b for a, b in zip(fit_truth, h)) for h in fit_hyps])
    classes = (PrecisionRecallROVER, TagPairROVER, WPDVROVER, MemoryBasedROVER)
    counts = {cls.__name__: errors(cls().fit([fit_hyps], [fit_truth]).combine(hyps).values) for cls in classes}
    counts[BEST] = errors(hyps[best])
    return {"counts": counts, "chosen": {BEST: best}}


def cells() -> list[tuple[str, str]]:
    """(part, variant) of each table."""
    return [
        *((part, setting) for part in ("words", "lines") for setting in ocr.SETTINGS),
        *(("confidence", s) for s in shared.WEIGHT_SCENARIOS),
        *(("posterior", f"{s}/{share}") for s in shared.WEIGHT_SCENARIOS for share in SHARES),
        ("intervals", ""), ("speakers", ""), ("tags", ""),
    ]


def run_task(task: tuple) -> dict:
    part, variant, seed, dev_seed, sizes = task
    if part in ("words", "lines"):
        return characters(part, variant, seed, dev_seed, sizes)
    if part == "tags":
        return tags(seed, dev_seed, sizes)
    if part in ("intervals", "speakers"):
        return speakers_study(part, seed, dev_seed, sizes)
    return {"confidence": confidence, "posterior": posterior}[part](variant, seed, dev_seed, sizes)


def check_stored() -> None:
    """The generators give the numbers that docs/data holds for them."""
    stored = load("ocr")["independent"][0]["methods"]["ROVER"]["errors"]
    references, sources, systems = ocr.fitted(0)
    same = {"ocr": ocr.errors(references, sources, systems["ROVER"]) == stored}

    # seed 0 of the DOVER study of bench/dover.py
    items = [generators.simulate_item(item) for item in range(SIZES["items"])]
    got = [reference_and_errors(ref, Labelling.of(DOVER().combine(s).intervals))[1] for ref, s in items]
    same["dover"] = got == load("dover")["DOVER"][0]["errors"]["DOVER"]

    # seed 0 of the stacked study of bench/labels.py: one stream for the fit part and the test part
    rng = random.Random(0)
    (fit_truth, fit_hyps), (truth, hyps) = (generators.sample(rng, SIZES[k]) for k in ("tags_fit", "tags_test"))
    predicted = {"tagger 0": hyps[0], "WPDVROVER": WPDVROVER().fit([fit_hyps], [fit_truth]).combine(hyps).values}
    rate = load("labels")["stacked"][0]["rate"]
    same["labels"] = all(total(generators.counts(truth, p))[1] / len(truth) == rate[name]
                         for name, p in predicted.items())

    refs, nets = shared.weight_nets("equal", CORRELATION, shared.WEIGHT_SEEDS[0])
    got = word_errors(refs[shared.DEV:], [ROVER().vote(n).text for n in nets[shared.DEV:]])[1]
    same["system-weights"] = got == load("system-weights")["scenarios"]["equal"][str(CORRELATION)]["seed_errors"]["ROVER"][0]
    wrong = [name for name, ok in same.items() if not ok]
    if wrong:
        raise SystemExit(f"the generators do not give the stored numbers of: {', '.join(wrong)}")
    print(f"stored numbers: {len(same)} of {len(same)} generators give them", flush=True)


def at_edge(chosen: list) -> dict[str, int]:
    """For each parameter, the number of seeds with a value at an end of its grid."""
    grids = {"alpha": shared.ALPHAS, "null_conf": shared.NULL_CONFS}
    return {name: sum(pair[i] in (grid[0], grid[-1]) for pair in chosen) for i, (name, grid) in enumerate(grids.items())}


def summarise(runs: dict[str, list]) -> tuple[dict, dict]:
    """The tables and the main comparisons, from the results of the seeds of each cell."""
    tables, counts_of = {}, {}
    for name, results in runs.items():
        counts = {system: [tuple(r["counts"][system]) for r in results] for system in results[0]["counts"]}
        counts_of[name] = counts
        base = BASES[name.split("/")[0]]
        classes, _ = rows(counts, base, BEST, ())
        chosen = {key: [r["chosen"][key] for r in results] for key in results[0]["chosen"]}
        tables[name] = {"base": base, "single": BEST, "classes": classes, "chosen": chosen,
                        "seeds_at_grid_edge": {key: at_edge(v) for key, v in chosen.items() if key != BEST}}
    main = {}
    for name, (table, against) in MAIN.items():
        if table in counts_of:
            label = against if against == BEST else f"{against}()"
            main[name] = comparison(label, counts_of[table][name], counts_of[table][against])
    return tables, main


def execute(work: Path, out: Path, jobs: int, test_seeds: range = TEST_SEEDS, dev_seeds: range = DEV_SEEDS,
            sizes: dict = SIZES, chosen_cells: list | None = None) -> dict:
    tasks = [(part, variant, seed, dev_seed, sizes) for part, variant in chosen_cells or cells()
             for seed, dev_seed in zip(test_seeds, dev_seeds, strict=True)]
    print(f"{len(tasks)} tasks in", flush=True)
    key = [code_digest(__file__, ocr.__file__, shared.__file__, generators.__file__), tasks]
    done = resume(work / "simulations", key, run_task, tasks, jobs)
    runs: dict[str, list] = {}
    for (part, variant, *_), result in zip(tasks, done, strict=True):
        runs.setdefault(f"{part}/{variant}".rstrip("/"), []).append(result)
    tables, main = summarise(runs)
    result = {"simulated": True, "B": B, "alpha": ALPHA, "seed": SEED, "group_unit": "seed",
              "test_seeds": list(test_seeds), "development_seeds": list(dev_seeds), "sizes": sizes,
              "correlation": CORRELATION, "grid": {"alpha": shared.ALPHAS, "null_conf": shared.NULL_CONFS},
              "tables": tables, "main_comparisons": main}
    write_whole(out, json.dumps(result, indent=1) + "\n")
    print(f"{len(done)} tasks out, {len(tables)} tables")
    for name, table in tables.items():
        print(f"simulated, {name}: error rate " + ", ".join(f"{s} {r['error']:.2f}" for s, r in table["classes"].items()))
        for system, edges in table["seeds_at_grid_edge"].items():
            print(f"  {system}: seeds at an edge of the grid, of {len(test_seeds)}: "
                  + ", ".join(f"{k} {n}" for k, n in edges.items()))
    for name, r in main.items():
        print(f"main comparison (simulated) {name} against {r['against']}: {r['delta']:+.3f} "
              f"[{r['low']:+.3f}, {r['high']:+.3f}], p {r['p']:.6f}")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="2 seeds of its own and few items, in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            execute(root / "work", root / "out" / "simulations.json", args.jobs, DRY_TEST_SEEDS, DRY_DEV_SEEDS, DRY)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not args.work:
        ap.error("--work is needed")
    check_stored()
    execute(args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
