"""Character error rate of 4 simulated OCR engines combined by several classes.

Run: python bench/ocr.py
The script writes docs/data/ocr.json and prints the tables of docs/domains/ocr.md.

Two settings: "independent" (the engines draw their confusions on their own) and "shared" (engines 0 and 2 make the
confusion l -> 1 on the same characters, from one random number for each character).
Every rate below is a choice of this script. No OCR data is read."""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

from pyrover import ROVER, BayesROVER, CharROVER, ISRIVote, NaiveBayesROVER, TwoLevelROVER
from pyrover.bootstrap import paired_bootstrap, segment_counts

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import difference, load, mean, report, save, table  # noqa: E402

B, ALPHA, SEEDS = 2000, 0.025, range(5)
LINES, TRAIN = 400, 200  # lines for each seed, and the first lines that are the training part
LETTERS, DIGITS, DIGIT_SHARE = "abcdefghijklmnopqrstuvwxyz", "01", 0.05
ALPHABET = LETTERS + DIGITS

# (confusions of the engine, chance that a confusion fires on its character, substitution, deletion, insertion).
# Two engines share each of the confusions l -> 1, e -> c, u -> v and o -> 0, so that two engines can agree on a wrong character.
ENGINES = [
    ({"l": "1", "1": "l", "e": "c"}, 0.30, 0.010, 0.005, 0.005),
    ({"o": "0", "0": "o", "u": "v"}, 0.30, 0.020, 0.005, 0.005),
    ({"e": "c", "n": "h", "l": "1"}, 0.30, 0.020, 0.010, 0.010),
    ({"u": "v", "m": "n", "o": "0"}, 0.30, 0.030, 0.010, 0.010),
]


SETTINGS = ("independent", "shared")
SHARED_ENGINES, SHARED_CHAR = (0, 2), "l"  # both have the confusion l -> 1 at the chance 0.30


def line(rng: random.Random) -> str:
    """5 to 8 words of 3 to 7 characters, mostly letters."""
    words = ("".join(rng.choice(DIGITS if rng.random() < DIGIT_SHARE else LETTERS) for _ in range(rng.randint(3, 7)))
             for _ in range(rng.randint(5, 8)))
    return " ".join(words)


def engine(text: str, spec: tuple, rng: random.Random, shared: list[float] | None = None) -> str:
    """The output of one engine. With `shared`, one number for each character of the text decides the shared confusion."""
    confusions, chance, substitution, deletion, insertion = spec
    out = []
    for k, ch in enumerate(text):
        if rng.random() >= deletion:
            if shared is not None and ch == SHARED_CHAR:
                fires = shared[k] < chance
            else:
                fires = ch in confusions and rng.random() < chance
            if fires:
                out.append(confusions[ch])
            elif ch != " " and rng.random() < substitution:
                out.append(rng.choice(ALPHABET))
            else:
                out.append(ch)
        if rng.random() < insertion:
            out.append(rng.choice(ALPHABET))
    return "".join(out)


def simulate(seed: int, setting: str = "independent") -> tuple[list[str], list[list[str]]]:
    """The reference lines, and for each line the outputs of the 4 engines."""
    rng = random.Random(seed)
    references = [line(rng) for _ in range(LINES)]
    draws = random.Random(f"shared {seed}")  # a separate stream: the independent setting does not change
    sources = []
    for text in references:
        shared = [draws.random() for _ in text] if setting == "shared" else None
        sources.append([engine(text, spec, rng, shared if i in SHARED_ENGINES else None) for i, spec in enumerate(ENGINES)])
    return references, sources


def methods(train_sources, train_references) -> dict:
    chars = {"tokenizer": list, "detokenizer": "".join}
    return {
        "ROVER": ROVER(**chars),
        "CharROVER": CharROVER(),
        "ISRIVote": ISRIVote(),
        "TwoLevelROVER": TwoLevelROVER(),
        "BayesROVER": BayesROVER(**chars).fit(train_sources, train_references),
        "NaiveBayesROVER 0": NaiveBayesROVER(smoothing=0, **chars).fit(train_sources, train_references),
        "NaiveBayesROVER 1": NaiveBayesROVER(smoothing=1, **chars).fit(train_sources, train_references),
    }


def fitted(seed: int, setting: str = "independent") -> tuple[list[str], list[list[str]], dict]:
    """The test references, the test sources, and each method as a function of the sources of one line."""
    references, sources = simulate(seed, setting)
    train_references, test_references = references[:TRAIN], references[TRAIN:]
    train_sources, test_sources = sources[:TRAIN], sources[TRAIN:]
    train_rates = [sum(e for _, e in c) / sum(n for n, _ in c)
                   for c in (segment_counts(train_references, [s[i] for s in train_sources], tokenizer=list) for i in range(len(ENGINES)))]
    best = min(range(len(ENGINES)), key=lambda i: (train_rates[i], i))
    return test_references, test_sources, {
        f"best engine (E{best})": lambda sources: sources[best], **methods(train_sources, train_references)}


def errors(references: list[str], sources: list[list[str]], method) -> list[int]:
    """The character errors of a method on each line."""
    return [e for _, e in segment_counts(references, [method(s) for s in sources], tokenizer=list)]


def rates(characters: list[int], errs: list[int], base: list[int], seed: int) -> dict:
    """The character error rate, and its paired bootstrap against the errors `base`."""
    pair = paired_bootstrap(list(zip(characters, errs)), list(zip(characters, base)), B=B, alpha=ALPHA, seed=seed)
    return {"cer": sum(errs) / sum(characters), "delta": pair.delta, "low": pair.low, "high": pair.high, "poi": pair.poi}


def run(seed: int, setting: str) -> dict:
    """The characters of each test line, and for each method the errors of each line and the rates."""
    references, sources, systems = fitted(seed, setting)
    characters = [len(r) for r in references]
    counts = {name: errors(references, sources, method) for name, method in systems.items()}
    return {"characters": characters,
            "methods": {name: {**rates(characters, c, counts["ROVER"], seed), "errors": c} for name, c in counts.items()}}


def summary(name: str, runs: list[dict]) -> str:
    """Mean rate, mean difference, and the seeds with the interval below 0 and above 0."""
    xs = [r["methods"][name] for r in runs]
    return (f"{mean(x['cer'] for x in xs):.4f} ({mean(x['delta'] for x in xs):+.4f}); "
            f"{sum(x['high'] < 0 for x in xs)} / {sum(x['low'] > 0 for x in xs)}")


def tables(data: dict) -> dict[str, str]:
    names = data["independent"][0]["methods"]
    return {
        "mean over the seeds": table(
            ["Method", "CER independent (delta vs ROVER; seeds below / above 0)", "CER shared (same)"], "lll",
            [[re.sub(r" \(E\d\)", "", name), *(summary(name, data[s]) for s in SETTINGS)] for name in names]),
        "per seed": table(["Setting", "Seed", "Method", "CER", "Delta vs ROVER", "95 % interval", "poi"], "lrlrrlr", [
            [setting, seed, name, f"{x['cer']:.4f}", *difference(x, 4, 1).split(" ", 1), f"{x['poi']:.3f}"]
            for setting in SETTINGS for seed, r in enumerate(data[setting]) for name, x in r["methods"].items()]),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("ocr", {setting: [run(seed, setting) for seed in SEEDS] for setting in SETTINGS})
    report(tables(load("ocr")))
