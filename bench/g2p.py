"""Phone error rate of 5 simulated g2p systems under three alignment costs.

Run: python bench/g2p.py
The script writes docs/data/g2p.json and prints the table of docs/domains/g2p.md.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from pyrover import ROVER, CharCost, DistanceCost
from pyrover.bootstrap import paired_bootstrap, segment_counts

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import difference, load, report, save, table  # noqa: E402

B, ALPHA, SEEDS = 2000, 0.025, range(5)
WORDS, SYSTEMS = 200, 5
SUBSTITUTION, INSERTION, DELETION = 0.12, 0.03, 0.03
CLOSE = 0.3  # a substitute is a phone at this distance or less

# Invented inventory of 25 phones. Consonant: (voice, manner, place). Vowel: (height, backness).
CONSONANTS = {
    **{c: (v, 0, p) for c, v, p in zip("ptkq" "bdgG", (0,) * 4 + (1,) * 4, (0, 1, 2, 3) * 2)},
    **{c: (v, 1, p) for c, v, p in zip("fsxh" "vzyj", (0,) * 4 + (1,) * 4, (0, 1, 2, 3) * 2)},
}
VOWELS = {c: (h, b) for c, (h, b) in zip("aeiouAEIO", [(h, b) for h in range(3) for b in range(3)])}
PHONES = sorted(CONSONANTS) + sorted(VOWELS)


def feature_distance(a: str, b: str) -> float:
    """0 for equal phones, 1 for a vowel against a consonant, else a weighted feature difference."""
    if a == b:
        return 0.0
    if (a in VOWELS) != (b in VOWELS):
        return 1.0
    if a in VOWELS:
        (ha, ba), (hb, bb) = VOWELS[a], VOWELS[b]
        return 0.5 * abs(ha - hb) / 2 + 0.5 * abs(ba - bb) / 2
    (va, ma, pa), (vb, mb, pb) = CONSONANTS[a], CONSONANTS[b]
    return 0.2 * (va != vb) + 0.3 * (ma != mb) + 0.5 * abs(pa - pb) / 3


NEIGHBOURS = {a: [b for b in PHONES if b != a and feature_distance(a, b) <= CLOSE] for a in PHONES}


def system(word: list[str], rng: random.Random) -> list[str]:
    out = []
    for phone in word:
        if rng.random() >= DELETION:
            out.append(rng.choice(NEIGHBOURS[phone]) if rng.random() < SUBSTITUTION else phone)
        if rng.random() < INSERTION:
            out.append(rng.choice(PHONES))
    return out


def simulate(seed: int) -> tuple[list[str], list[list[str]]]:
    """200 reference words and, for each, the space-joined outputs of 5 systems."""
    rng = random.Random(seed)
    references = [[rng.choice(PHONES) for _ in range(rng.randint(3, 8))] for _ in range(WORDS)]
    sources = [[" ".join(system(w, rng)) for _ in range(SYSTEMS)] for w in references]
    return [" ".join(w) for w in references], sources


def rows(seed: int) -> dict:
    """Phone error rate of each cost, and the paired bootstrap of each against `ROVER()`."""
    references, sources = simulate(seed)
    rovers = {
        "ROVER()": ROVER(),
        "CharCost": ROVER(cost=CharCost()),
        "DistanceCost": ROVER(cost=DistanceCost(feature_distance)),
    }
    counts = {name: segment_counts(references, [r(s) for s in sources]) for name, r in rovers.items()}
    out = {}
    for name, c in counts.items():
        pair = paired_bootstrap(c, counts["ROVER()"], B=B, alpha=ALPHA, seed=seed)
        out[name] = {"per": sum(e for _, e in c) / sum(n for n, _ in c), "delta": pair.delta, "low": pair.low,
                     "high": pair.high, "poi": pair.poi}
    return out


def tables(data: list[dict]) -> dict[str, str]:
    return {"per seed": table(
        ["Seed", "`ROVER()`", "`CharCost`", "`DistanceCost`", "`delta` of `DistanceCost`", "Interval"], "llllll",
        [[seed, *(f"{x['per']:.4f}" for x in row.values()), *difference(row["DistanceCost"], 4, 1).split(" ", 1)] for seed, row in enumerate(data)])}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("g2p", [rows(seed) for seed in SEEDS])
    report(tables(load("g2p")))
