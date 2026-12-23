"""Character votes on independent and on shared character errors.

Run: python bench/chars.py
The script writes docs/data/chars.json and prints the tables of docs/algorithms/CharROVER.md and docs/algorithms/TwoLevelROVER.md.
"""
from __future__ import annotations

import argparse
import functools
import random

from pyrover import ROVER, CharROVER, ISRIVote, TwoLevelROVER
from pyrover.bootstrap import paired_bootstrap, segment_counts

from results import load, mean, report, save, table

REGIMES, SEEDS = ("independent", "shared"), range(5)
PAGES = {
    "CharROVER": {"best source": "The best source", "ROVER": "`ROVER`", "CharROVER": "`CharROVER`",
                  "ISRIVote": "`ISRIVote`"},
    "TwoLevelROVER": {"ROVER": "`ROVER`", "TwoLevelROVER tie": '`TwoLevelROVER`, `contested="tie"`',
                      "TwoLevelROVER no_majority": '`TwoLevelROVER`, `contested="no_majority"`'},
}
WORDS = (
    "the quick brown river morning village garden window yellow silver mountain water bridge letter number paper "
    "stone forest bottle candle pocket season travel winter summer market kitchen shadow thunder harvest blanket "
    "journey whisper lantern compass meadow"
).split()


ALPHABET = "abcdefghijklmnopqrstuvwxyz"
SOURCES, LINES, WORDS_PER_LINE = 5, 150, 5
B, ALPHA = 2000, 0.025


def corrupt(word, rng, sub, dele, ins):
    out = []
    for ch in word:
        r = rng.random()
        if r < sub:
            out.append(rng.choice(ALPHABET))
        elif r >= sub + dele:
            out.append(ch)
        if rng.random() < ins:
            out.append(rng.choice(ALPHABET))
    return "".join(out) or word[0]


def make_corpus(seed, shared):
    """References and, for each line, the 5 source texts. Spaces are never changed, so each source has the words of the line.

    "independent": every source corrupts each character alone (5 % substitution, 2 % deletion, 2 % insertion).
    "shared": a quarter of the words get one wrong character that sources 0, 1 and 2 all write; then every source
    adds its own light noise (3 %, 1 %, 1 %)."""
    rng = random.Random(seed)
    refs = [" ".join(rng.choice(WORDS) for _ in range(WORDS_PER_LINE)) for _ in range(LINES)]
    lines = []
    for ref in refs:
        columns = [[] for _ in range(SOURCES)]
        for word in ref.split():
            seen = word
            if shared and rng.random() < 0.25:
                k = rng.randrange(len(word))
                seen = word[:k] + rng.choice(ALPHABET) + word[k + 1 :]
            for i in range(SOURCES):
                if shared:
                    columns[i].append(corrupt(seen if i < 3 else word, rng, 0.03, 0.01, 0.01))
                else:
                    columns[i].append(corrupt(word, rng, 0.05, 0.02, 0.02))
        lines.append([" ".join(c) for c in columns])
    return refs, lines


def systems():
    return {
        "ROVER": ROVER(),
        "CharROVER": CharROVER(),
        "ISRIVote": ISRIVote(),
        "TwoLevelROVER tie": TwoLevelROVER(),
        "TwoLevelROVER no_majority": TwoLevelROVER(contested="no_majority"),
    }


@functools.lru_cache(maxsize=None)
def simulate(regime, seed):
    """Per system: the word counts and the character counts (reference length, errors) of each line, and the paired intervals against ROVER."""
    refs, lines = make_corpus(seed, regime == "shared")
    outputs = {f"source {i}": [row[i] for row in lines] for i in range(SOURCES)}
    for name, rover in systems().items():
        outputs[name] = [rover(row) for row in lines]
    words = {n: segment_counts(refs, o) for n, o in outputs.items()}
    chars = {n: segment_counts(refs, o, tokenizer=list) for n, o in outputs.items()}
    table, names = {}, list(systems())
    for n in outputs:
        row = {"word": sum(e for _, e in words[n]) / sum(m for m, _ in words[n]),
               "char": sum(e for _, e in chars[n]) / sum(m for m, _ in chars[n])}
        if n in names and n != "ROVER":
            row["word_vs_rover"] = paired_bootstrap(words[n], words["ROVER"], B=B, alpha=ALPHA, seed=seed)
            row["char_vs_rover"] = paired_bootstrap(chars[n], chars["ROVER"], B=B, alpha=ALPHA, seed=seed)
        table[n] = row
    return table


def run(regime: str, seed: int) -> dict:
    """The word and the character error rate of each system, with the paired intervals against `ROVER`."""
    out = {}
    for name, row in simulate(regime, seed).items():
        out[name] = {unit: row[unit] for unit in ("word", "char")}
        for unit in ("word", "char"):
            if f"{unit}_vs_rover" in row:
                x = row[f"{unit}_vs_rover"]
                out[name][f"{unit}_vs_rover"] = {"delta": x.delta, "low": x.low, "high": x.high}
    return out


def mean_rate(runs: list[dict], name: str, unit: str) -> float:
    """The mean rate over the seeds. The best source is the one with the lowest mean rate."""
    if name == "best source":
        return min(mean_rate(runs, f"source {i}", unit) for i in range(SOURCES))
    return mean(r[name][unit] for r in runs)


def tables(data: dict) -> dict[str, str]:
    header = ["System", "Independent: word", "Independent: char", "Shared: word", "Shared: char"]
    return {page: table(header, "lrrrr", [
        [label, *(f"{100 * mean_rate(data[regime], name, unit):.2f}" for regime in REGIMES for unit in ("word", "char"))]
        for name, label in rows.items()]) for page, rows in PAGES.items()}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("chars", {regime: [run(regime, seed) for seed in SEEDS] for regime in REGIMES})
    report(tables(load("chars")))
