"""Character error rate of 4 simulated OCR engines combined by several classes. Run: python bench/ocr.py

Two settings: "independent" (the engines draw their confusions on their own) and "shared" (engines 0 and 2 make the
confusion l -> 1 on the same characters, from one random number for each character).
Every rate below is a choice of this script. No OCR data is read."""
from __future__ import annotations

import random

from pyrover import ROVER, BayesROVER, CharROVER, NaiveBayesROVER, TwoLevelROVER
from pyrover.bootstrap import paired_bootstrap, segment_counts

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
        "CharROVER aligned": CharROVER(region="aligned"),
        "CharROVER left": CharROVER(region="left"),
        "TwoLevelROVER": TwoLevelROVER(),
        "BayesROVER": BayesROVER(**chars).fit(train_sources, train_references),
        "NaiveBayesROVER 0": NaiveBayesROVER(smoothing=0, **chars).fit(train_sources, train_references),
        "NaiveBayesROVER 1": NaiveBayesROVER(smoothing=1, **chars).fit(train_sources, train_references),
    }


def rows(seed: int, setting: str = "independent") -> dict:
    """The character error rate of each method on the test lines, and the paired bootstrap of each against ROVER."""
    references, sources = simulate(seed, setting)
    train_references, test_references = references[:TRAIN], references[TRAIN:]
    train_sources, test_sources = sources[:TRAIN], sources[TRAIN:]
    train_rates = [sum(e for _, e in c) / sum(n for n, _ in c)
                   for c in (segment_counts(train_references, [s[i] for s in train_sources], tokenizer=list) for i in range(len(ENGINES)))]
    best = min(range(len(ENGINES)), key=lambda i: (train_rates[i], i))
    counts = {f"best engine (E{best})": segment_counts(test_references, [s[best] for s in test_sources], tokenizer=list)}
    for name, rover in methods(train_sources, train_references).items():
        counts[name] = segment_counts(test_references, [rover(s) for s in test_sources], tokenizer=list)
    out = {}
    for name, c in counts.items():
        pair = paired_bootstrap(c, counts["ROVER"], B=B, alpha=ALPHA, seed=seed)
        out[name] = {"cer": sum(e for _, e in c) / sum(n for n, _ in c), "delta": pair.delta, "low": pair.low,
                     "high": pair.high, "poi": pair.poi}
    return out


if __name__ == "__main__":
    for setting in SETTINGS:
        print(f"setting {setting}")
        print("seed  method               CER      delta vs ROVER    95% interval        poi")
        table: dict[str, list[dict]] = {}
        for seed in SEEDS:
            for name, r in rows(seed, setting).items():
                key = "best engine" if name.startswith("best engine") else name
                table.setdefault(key, []).append(r)
                print(f"{seed:<5} {name:<20} {r['cer']:.4f}   {r['delta']:+.4f}           "
                      f"[{r['low']:+.4f}, {r['high']:+.4f}]  {r['poi']:.3f}")
        print(f"\nmean over the seeds, {setting}    CER      delta vs ROVER    seeds with the interval below 0 / above 0")
        for name, rs in table.items():
            n = len(rs)
            print(f"{name:<22} {sum(r['cer'] for r in rs) / n:.4f}   {sum(r['delta'] for r in rs) / n:+.4f}           "
                  f"{sum(r['high'] < 0 for r in rs)} / {sum(r['low'] > 0 for r in rs)}")
        print()
