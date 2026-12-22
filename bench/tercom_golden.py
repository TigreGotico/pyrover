"""Make tests/data/tercom_golden.jsonl: seeded pairs scored by tercom with a beam of 20 and a beam of 1000.

    python bench/tercom_golden.py --tercom <directory with the compiled tercom classes> --out tests/data/tercom_golden.jsonl

tercom is run as `java -cp <classes> ter.TER -r ref.txt -h hyp.txt -s -b <beam> -d <distance> -o pra -n <name>`: case kept, one
segment of space-separated words on each line, no tokenization. Each row stores the pair and, for each beam and for a
short shift distance (`-d 1` and `-d 3`, with the beam of 1000), the index of the closest
reference (tercom prints its text; the first equal text counts), the edits, the number of shifts and the hypothesis
after the shifts. It stores no tercom code.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

SEED = 20261220
BEAMS = (20, 1000)
NEAR = (1, 3)  # small `-d` (the largest distance of a shift), run with the beam of 1000
EXTRA = [  # pairs from the test of the limits, where a block moves inside itself near the end
    (["b", "b", "a", "b", "b", "a"], ["b", "a", "a", "b", "b", "c", "b", "c", "b", "a", "b", "b"]),
    # with `-d 1` the block moves three positions: the distance test looks at the target word only
    ("b e e a f f f c e a a c f".split(), "f e f b".split()),
]


def _words(size: int) -> list[str]:
    return [f"w{i}" if size > 26 else "abcdefghijklmnopqrstuvwxyz"[i] for i in range(size)]


def _edit(rng: random.Random, ref: list[str], vocab: list[str], moves: int, points: int, longest: int) -> list[str]:
    hyp = list(ref)
    for _ in range(moves):
        if len(hyp) > 2:
            start = rng.randrange(len(hyp))
            length = rng.randint(1, min(longest, len(hyp) - start))
            block = hyp[start : start + length]
            del hyp[start : start + length]
            at = rng.randint(0, len(hyp))
            hyp[at:at] = block
    for _ in range(points):
        kind = rng.choice("sid")
        if kind == "s" and hyp:
            hyp[rng.randrange(len(hyp))] = rng.choice(vocab)
        elif kind == "i":
            hyp.insert(rng.randint(0, len(hyp)), rng.choice(vocab))
        elif kind == "d" and len(hyp) > 1:
            del hyp[rng.randrange(len(hyp))]
    return hyp


def make_pairs(count: int) -> list[tuple[list[str], list[list[str]]]]:
    """(hypothesis, references): short and long, small and large alphabets, one or two references."""
    rng = random.Random(SEED)
    kinds = [
        # (alphabet sizes, length range, moves, points, longest block, share)
        ((3,), (1, 8), (0, 3), (0, 2), 3, 0.30),
        ((3, 5, 10), (1, 25), (0, 3), (0, 3), 5, 0.30),
        ((5, 12), (20, 60), (1, 6), (0, 6), 10, 0.15),
        ((40, 80), (8, 40), (0, 5), (0, 5), 8, 0.15),
        ((3, 6), (6, 14), (0, 0), (0, 0), 0, 0.08),  # unrelated: the hypothesis is a fresh random sequence
        ((20, 60), (100, 160), (5, 15), (5, 15), 10, 0.02),  # long enough for the beam of 20 to cut
    ]
    pairs = []
    for sizes, lengths, moves, points, longest, share in kinds:
        for _ in range(round(count * share)):
            vocab = _words(rng.choice(sizes))
            ref = [rng.choice(vocab) for _ in range(rng.randint(*lengths))]
            if longest:
                hyp = _edit(rng, ref, vocab, rng.randint(*moves), rng.randint(*points), longest)
            else:
                hyp = [rng.choice(vocab) for _ in range(rng.randint(*lengths))]
            refs = [ref]
            if rng.random() < 0.25:
                refs.append(_edit(rng, ref, vocab, rng.randint(0, 3), rng.randint(0, 3), max(longest, 3)))
            pairs.append((hyp, refs))
    pairs += [(hyp, [ref]) for hyp, ref in EXTRA]
    pairs.append(([], [["a", "b"]]))
    pairs.append((["a", "b"], [[]]))
    rng.shuffle(pairs)
    return pairs


def run_tercom(classes: Path, pairs, beam: int, work: Path, distance: int = 50) -> list[dict]:
    ref_lines, hyp_lines = [], []
    for i, (hyp, refs) in enumerate(pairs):
        hyp_lines.append(f"{' '.join(hyp)} (s{i})")
        ref_lines += [f"{' '.join(ref)} (s{i})" for ref in refs]
    (work / "ref.txt").write_text("\n".join(ref_lines) + "\n")
    (work / "hyp.txt").write_text("\n".join(hyp_lines) + "\n")
    name = f"beam{beam}d{distance}"
    subprocess.run(
        ["java", "-cp", str(classes), "ter.TER", "-r", "ref.txt", "-h", "hyp.txt", "-s", "-b", str(beam), "-d", str(distance), "-o", "pra", "-n", name],
        cwd=work, check=True, capture_output=True,
    )
    results = {}
    for block in (work / f"{name}.pra").read_text(encoding="latin-1").split("Sentence ID: ")[1:]:
        fields = dict(re.findall(r"^([A-Za-z ]+): ?(.*)$", block, re.M))
        index = int(re.match(r"s(\d+)", block).group(1))
        edits = float(re.search(r"^Score: \S+ \(([\d.]+)/", block, re.M).group(1))
        best = fields["Original Ref"]
        results[index] = {
            "reference": [" ".join(r) for r in pairs[index][1]].index(best),
            "edits": int(edits),
            "shifts": int(fields["NumShifts"]),
            "shifted": fields["Hyp After Shift"],
        }
    if sorted(results) != list(range(len(pairs))):
        raise SystemExit(f"tercom scored {len(results)} of {len(pairs)} pairs")
    return [results[i] for i in range(len(pairs))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tercom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3000)
    args = parser.parse_args()
    pairs = make_pairs(args.pairs)
    with tempfile.TemporaryDirectory() as tmp:
        scored = {beam: run_tercom(args.tercom.resolve(), pairs, beam, Path(tmp)) for beam in BEAMS}
        near = {d: run_tercom(args.tercom.resolve(), pairs, 1000, Path(tmp), d) for d in NEAR}
    rows = [
        {"hyp": " ".join(hyp), "refs": [" ".join(r) for r in refs], **{f"beam{beam}": scored[beam][i] for beam in BEAMS}, **{f"beam1000_d{d}": near[d][i] for d in NEAR}}
        for i, (hyp, refs) in enumerate(pairs)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    differ = sum(r["beam20"] != r["beam1000"] for r in rows)
    print(f"{len(pairs)} pairs in, {len(rows)} rows out, {differ} where beam 20 and beam 1000 differ")


if __name__ == "__main__":
    main()
