"""The label classes on the part-of-speech tags of the CoNLL 2018 shared task systems, on UD English-EWT 2.2.

Run: python bench/tags.py --data DIR --work DIR [--jobs 2] [--out docs/data/tags.json]
     python bench/tags.py --dry      the same steps on invented data, in a temporary folder
The script gets the two files into the data folder: the archive of the system outputs (484 MB, LINDAT 11234/1-2885)
and the reference (1.7 MB, CC BY-SA 4.0). It reads only the English-EWT files and writes none of them to disk.

A token of a system matches a reference token at the same character position. The tokens of the baseline are those
that the most systems have. A reference sentence with other tokens is left out. The documents, in the order of the
SHA-256 of their names, go in two halves. The first half chooses the five systems and is the training data. The second
half gives the numbers: the tag error rate. The group of the bootstrap and of the sign-flip test is the document. The
main comparisons are MemoryBasedROVER, WPDVWordROVER and WPDVContextROVER against WPDVROVER.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
import tempfile
import unicodedata
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

from pyrover import (
    LabelROVER, MemoryBasedROVER, PrecisionRecallROVER, TagPairROVER, TagPrecisionROVER, TotPrecisionROVER,
    WPDVContextROVER, WPDVROVER, WPDVWordROVER,
)

import download
import main_comparisons
from results import code_digest, resume, write_whole
from significance import ALPHA, B, SEED, rows

ARCHIVE, REFERENCE = "conll2018-test-runs.tgz", "en_ewt-ud-test.conllu"
FILES = {
    ARCHIVE: (
        "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/9861a0ed-f84a-4ffd-8901-7d00d228d218/content",
        483680922, "md5:bb012c8221f0eb54229dd5e437092e8e"),
    REFERENCE: (
        "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/"
        "6e064999a75b9c941c515ce1be98352e6f9831e0/en_ewt-ud-test.conllu",
        1661693, "git:8848abb76d2eb2369c9411433b5832e017a1a618"),
}
MEMBER = re.compile(r"(?:\./)?official-submissions/([^/]+)/en_ewt\.conllu")
GOLD = "00-gold-standard"  # the folder of the reference, among those of the systems
# https://universaldependencies.org/conll18/results-tokens.html and results-upos.html, en_ewt: the token score of the
# baseline, and the tag score of each of the 20 rows that has it
PUBLISHED = ("99.03", (
    "95.94", "95.64", "95.01", "94.88", "94.87", "94.44", "94.30", "93.85", *["93.62"] * 11, "92.96"))
SYSTEMS = 5
LABEL = {
    "LabelROVER": LabelROVER, "TotPrecisionROVER": TotPrecisionROVER, "TagPrecisionROVER": TagPrecisionROVER,
    "PrecisionRecallROVER": PrecisionRecallROVER, "TagPairROVER": TagPairROVER, "WPDVROVER": WPDVROVER,
    "MemoryBasedROVER": MemoryBasedROVER, "WPDVWordROVER": WPDVWordROVER, "WPDVContextROVER": WPDVContextROVER,
}
MAIN = ("MemoryBasedROVER", "WPDVWordROVER", "WPDVContextROVER")
BEST = "best tagger"
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "tags.json"


def read_conllu(lines) -> tuple[str, list]:
    """The characters of all tokens without spaces, and the sentences as (sent_id, tokens). A token is
    (start, end, form, tags of its words), with positions in the characters."""
    chars, sentences, tokens, sent_id, position, last = [], [], [], None, 0, 0
    for line in lines:
        line = line.rstrip("\r\n")
        if not line:
            if tokens:
                sentences.append((sent_id, tokens))
            tokens, sent_id, last = [], None, 0
        elif line.startswith("#"):
            if line.startswith("# sent_id = "):
                sent_id = line.removeprefix("# sent_id = ")
        else:
            cells = line.split("\t")
            if len(cells) != 10:
                raise ValueError(f"not a CoNLL-U line: {line!r}")
            number = cells[0]
            if "." in number:  # an empty node has no token
                continue
            if "-" not in number and int(number) <= last:  # a word of the multiword token before it
                tokens[-1][3].append(cells[3])
                continue
            form = "".join(c for c in cells[1] if unicodedata.category(c) != "Zs")
            chars.append(form)
            if "-" in number:
                last = int(number.split("-")[1])
                tokens.append((position, position + len(form), form, []))
            else:
                tokens.append((position, position + len(form), form, [cells[3]]))
            position += len(form)
    if tokens:
        sentences.append((sent_id, tokens))
    return "".join(chars), sentences


def read_systems(archive: Path, chars: str) -> dict[str, dict]:
    """{system: {(start, end): tags}} of the outputs with the characters of the reference. Another output has no
    score in the evaluation of the shared task."""
    found = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = MEMBER.fullmatch(member.name)
            if not name or name[1] == GOLD or not member.isfile():
                continue
            try:
                text, sentences = read_conllu(io.TextIOWrapper(io.BytesIO(tar.extractfile(member).read()), "utf-8"))
            except ValueError as error:  # also a file that is not UTF-8
                print(f"  {name[1]}: not read, {error}", flush=True)
                continue
            if text != chars:
                print(f"  {name[1]}: other characters than the reference, not used", flush=True)
                continue
            found[name[1]] = {(start, end): tags for _, tokens in sentences for start, end, _, tags in tokens}
    if not found:
        raise SystemExit(f"{archive}: no system has the characters of the reference")
    return found


def scores(system: dict, gold: dict) -> tuple[str, str]:
    """The token score and the tag score of the evaluation of the shared task: F1 in percent, two decimals."""
    common = system.keys() & gold.keys()
    token = 200 * len(common) / (len(system) + len(gold))
    right = sum(system[span] == gold[span] for span in common)
    words = sum(map(len, system.values())) + sum(map(len, gold.values()))
    return f"{token:.2f}", f"{200 * right / words:.2f}"


def with_baseline_tokens(systems: dict, gold: dict, published) -> list[str]:
    """The systems whose tokens are those of most systems. Their scores must be the published ones."""
    spans = {name: tuple(tokens) for name, tokens in systems.items()}
    baseline = Counter(spans.values()).most_common(1)[0][0]
    names = sorted(name for name in systems if spans[name] == baseline)
    token_score, tag_scores = published
    got = {name: scores(systems[name], gold) for name in names}
    wrong = [name for name in names if got[name][0] != token_score]
    extra = Counter(tag for _, tag in got.values()) - Counter(tag_scores)
    if wrong or extra:
        raise SystemExit(f"the scores are not the published ones: token score {got[names[0]][0]} (published "
                         f"{token_score}), tag scores that the results page does not have: {sorted(extra.elements())}")
    print(f"{len(names)} of {len(systems)} systems have the tokens of the baseline, token score {token_score}", flush=True)
    return names


def development(documents) -> set:
    """The first half of the documents in the order of the SHA-256 of their names."""
    ordered = sorted(set(documents), key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    return set(ordered[: len(ordered) // 2])


def document(sent_id) -> str:
    found = re.fullmatch(r"(.+)-\d+", sent_id or "")
    if not found:
        raise SystemExit(f"the sentence name {sent_id!r} gives no document")
    return found[1]


def choose(tags: dict[str, list], reference: list, count: int = SYSTEMS) -> list[str]:
    """The `count` systems with the fewest tag errors, best first, the first name on a tie. Of systems with equal tags
    only the first takes part. All arguments hold the development half only."""
    def errors(name):
        return sum(a != b for of_item, truth in zip(tags[name], reference, strict=True)
                   for a, b in zip(of_item, truth, strict=True))

    chosen = []
    for name in sorted(tags, key=lambda n: (errors(n), n)):
        if len(chosen) < count and all(tags[name] != tags[other] for other in chosen):
            chosen.append(name)
    if len(chosen) < count:
        raise SystemExit(f"{len(chosen)} systems with different tags, {count} are needed")
    return chosen


_DATA: dict = {}  # the development half with its reference, and the test half without it; the forked processes share it


def predict(name: str) -> list[list[str]]:
    """The tags of the class for each test sentence, after `fit` on the development half."""
    d = _DATA
    rover = LABEL[name]()
    if name == "WPDVWordROVER":
        rover.fit(d["dev"], d["dev_reference"], d["dev_words"])
        return [rover.combine(hyps, words).text.split() for hyps, words in zip(d["test"], d["test_words"])]
    rover.fit(d["dev"], d["dev_reference"])
    return [rover.combine(hyps).text.split() for hyps in d["test"]]


def execute(archive: Path, reference: Path, work: Path, out: Path, jobs: int, published=PUBLISHED) -> dict:
    with open(reference, encoding="utf-8") as f:
        chars, sentences = read_conllu(f)
    gold = {(start, end): tags for _, tokens in sentences for start, end, _, tags in tokens}
    print(f"reference: {len(sentences)} sentences, {len(gold)} tokens. Reading {archive.name}", flush=True)
    systems = read_systems(archive, chars)
    names = with_baseline_tokens(systems, gold, published)

    spans = set(systems[names[0]])
    kept = [(document(i), tokens) for i, tokens in sentences if all((s, e) in spans for s, e, _, _ in tokens)]
    first = development(document(i) for i, _ in sentences)
    halves = {half: [(doc, tokens) for doc, tokens in kept if (doc in first) == (half == "dev")]
              for half in ("dev", "test")}
    print(f"sentences: {len(sentences)} in, {len(sentences) - len(kept)} left out, "
          f"{len(halves['dev'])} development, {len(halves['test'])} test", flush=True)

    def tags(name, half):
        return [[systems[name][s, e][0] for s, e, _, _ in tokens] for _, tokens in halves[half]]

    truth = {half: [[t[3][0] for t in tokens] for _, tokens in halves[half]] for half in halves}
    chosen = choose({name: tags(name, "dev") for name in names}, truth["dev"])
    print(f"the {SYSTEMS} systems of the development half, best first: {', '.join(chosen)}", flush=True)
    for half in halves:
        by_source = [tags(name, half) for name in chosen]
        _DATA[half] = [list(item) for item in zip(*by_source)]
        _DATA[f"{half}_words"] = [[t[2] for t in tokens] for _, tokens in halves[half]]
    _DATA["dev_reference"] = truth["dev"]

    key = [code_digest(__file__), download.md5(archive), download.md5(reference)]
    predicted = dict(zip(LABEL, resume(work / "tags", key, predict, list(LABEL), jobs, get_context("fork"))))
    predicted[BEST] = [item[0] for item in _DATA["test"]]

    documents = [doc for doc, _ in halves["test"]]
    groups = sorted(set(documents))
    counts = {}
    for name, output in predicted.items():
        sums = {doc: [0, 0] for doc in groups}
        for doc, got, want in zip(documents, output, truth["test"], strict=True):
            sums[doc][0] += len(want)
            sums[doc][1] += sum(a != b for a, b in zip(got, want, strict=True))
        counts[name] = [tuple(sums[doc]) for doc in groups]
    classes, main = rows(counts, "WPDVROVER", BEST, MAIN)
    result = {
        "B": B, "alpha": ALPHA, "seed": SEED, "systems": chosen, "systems_with_baseline_tokens": len(names),
        "sentences": {"in": len(sentences), "left_out": len(sentences) - len(kept),
                      "dev": len(halves["dev"]), "test": len(halves["test"])},
        "tokens": {half: sum(map(len, truth[half])) for half in truth},
        "group_unit": "document", "groups": len(groups), "base": "WPDVROVER", "single": BEST,
        "classes": classes, "main_comparisons": main,
    }
    write_whole(out, json.dumps(result, indent=1) + "\n")
    print(f"test groups: {len(groups)} documents")
    for name, r in classes.items():
        print(f"  {name}: tag error rate {r['error']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
    for name, r in main.items():
        print(f"main comparison {name} against {r['against']}: {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
              f"p {r['p']:.6f}")
    return result


def invent(folder: Path, documents: int = 12) -> tuple:
    """A reference and an archive of seven systems with invented words. System k has a wrong tag at each
    (k + 3)rd token, so its score is known. Returns the two paths and the published scores."""
    words = ["cat", "dog", "sun", "sea", "bread", "wine", "red", "green", "tall", "low"]
    rng = random.Random(SEED)
    sentences = [(f"invented-{d}-{n:04}", [(rng.choice(words), rng.choice(["NOUN", "VERB", "ADJ"])) for _ in range(6)])
                 for d in range(documents) for n in (1, 2)]

    def conllu(change) -> bytes:
        lines, at = [], 0
        for sent_id, tokens in sentences:
            lines.append(f"# sent_id = {sent_id}")
            for i, (form, tag) in enumerate(tokens, 1):
                lines.append("\t".join([str(i), form, "_", change(at, tag), *["_"] * 6]))
                at += 1
            lines.append("")
        return ("\n".join(lines) + "\n").encode()

    reference = folder / REFERENCE
    reference.write_bytes(conllu(lambda at, tag: tag))
    total, scored = 12 * documents, []
    with tarfile.open(folder / ARCHIVE, "w:gz") as tar:
        for k in range(7):
            data = conllu(lambda at, tag: "X" if at % (k + 3) == 0 else tag)
            info = tarfile.TarInfo(f"official-submissions/S{k}/en_ewt.conllu")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            scored.append(f"{100 * (total - len(range(0, total, k + 3))) / total:.2f}")
    return folder / ARCHIVE, reference, ("100.00", tuple(scored))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="the folder for the two files")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="invented data in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, reference, published = invent(root)
            execute(archive, reference, root / "work", root / "out" / "tags.json", args.jobs, published)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not (args.data and args.work):
        ap.error("--data and --work are needed")
    download.fetch(args.data, FILES)
    execute(args.data / ARCHIVE, args.data / REFERENCE, args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
