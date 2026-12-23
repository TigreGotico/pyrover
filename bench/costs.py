"""Effect of CharCost and TimeCost against ZeroOne. Run: python bench/costs.py"""
from __future__ import annotations

import argparse
import json
import random
import string
import time
from pathlib import Path

from speed import sources

from pyrover import CharCost, CrowdKitROVER, Hypothesis, TimeCost, Token, ZeroOne, edit_counts, paired_bootstrap
from pyrover.sim import Channel, simulate

GOLDEN = Path(__file__).parent / "golden_weighted_crowdkit.jsonl"
OUT = Path(__file__).parent.parent / "docs" / "data" / "costs.json"
CASES, SOURCES, LENGTH, VOCABULARY = 300, 5, 30, 500


def rover(cost, **kwargs):
    return CrowdKitROVER(mbr=0.5, null_penalty=0.8, cost=cost, **kwargs)


def golden_changes():
    rows = [json.loads(line) for line in GOLDEN.read_text().splitlines()]
    changed = []
    for row in rows:
        members = row["members"]
        kwargs = dict(
            weights=[m["weight"] for m in members], keep_empty=True,
            null_penalty=row["params"]["null_penalty"], mbr=row["params"]["mbr"],
        )
        texts = [m["text"] for m in members]
        if CrowdKitROVER(cost=CharCost(), **kwargs).combine(texts).text != row["output"]:
            changed.append(row["id"])
    return len(rows), changed


def words(rng):
    """500 distinct random words of 3 to 8 letters: unlike each other."""
    seen = set()
    while len(seen) < VOCABULARY:
        seen.add("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8))))
    return sorted(seen)


def close_variant(word, rng):
    """One letter of `word` changed."""
    i = rng.randrange(len(word))
    return word[:i] + rng.choice([c for c in string.ascii_lowercase if c != word[i]]) + word[i + 1:]


def close_sources(reference, rate, rng):
    """Own generator: substitution makes a one-letter change, deletion and insertion are 5 % each."""
    out = []
    for _ in range(SOURCES):
        items = []
        for word in reference:
            if rng.random() >= 0.05:
                items.append(close_variant(word, rng) if rng.random() < rate else word)
            if rng.random() < 0.05:
                items.append(rng.choice(reference))
        out.append(items)
    return out


def wer_cases(cases=CASES):
    """The edit errors of each case for each cost, one row for each variant and substitution rate."""
    costs = {"ZeroOne": ZeroOne(), "CharCost": CharCost()}
    rows = []
    for variant in ("simulator", "close spellings"):
        for rate in (0.10, 0.25):
            scores = {name: [] for name in costs}
            for seed in range(cases):
                rng = random.Random(f"{variant}:{rate}:{seed}")
                vocabulary = words(rng)
                reference = rng.choices(vocabulary, k=LENGTH)
                if variant == "simulator":
                    channels = [Channel(rate, 0.05, 0.05, "none")] * SOURCES
                    texts = [items for items, _ in simulate(reference, channels, vocabulary, seed=seed)]
                else:
                    texts = close_sources(reference, rate, rng)
                for name, cost in costs.items():
                    out = rover(cost).combine([" ".join(t) for t in texts]).text.split()
                    scores[name].append(edit_counts(reference, out).errors)
            rows.append({"variant": variant, "rate": rate, "errors": scores})
    return rows


def wer_table(rows):
    """Mean WER of each cost, the cases where each is better, and the 95 % interval of the difference."""
    table = []
    for row in rows:
        zero, char = row["errors"]["ZeroOne"], row["errors"]["CharCost"]
        counts = [[(LENGTH, errors) for errors in side] for side in (char, zero)]
        table.append((
            row["variant"], row["rate"], sum(zero) / LENGTH / len(zero), sum(char) / LENGTH / len(char),
            sum(c < z for z, c in zip(zero, char)), sum(z < c for z, c in zip(zero, char)),
            paired_bootstrap(*counts, B=1000, alpha=0.025, seed=0),
        ))
    return table


def combines_per_second(cost):
    texts = [" ".join(s) for s in sources(5, 30, 20, 0.1, 1)]
    done, start = 0, time.perf_counter()
    while time.perf_counter() - start < 2.0:
        rover(cost).combine(texts)
        done += 1
    return done / (time.perf_counter() - start)


def seconds_long(cost):
    texts = [" ".join(s) for s in sources(5, 2000, 300, 0.1, 2)]
    start = time.perf_counter()
    rover(cost).combine(texts)
    return time.perf_counter() - start


def timed_sources(count, length, vocabulary, seed):
    """`count` noisy copies of a timed reference: word i lasts 0.4 s from 0.5 * i. A copy drops 5 %, replaces
    5 % and adds 5 % of the words, and moves each time by up to 0.05 s."""
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(vocabulary)]
    reference = rng.choices(words, k=length)
    out = []
    for _ in range(count):
        items = []
        for i, word in enumerate(reference):
            start = 0.5 * i + rng.uniform(-0.05, 0.05)
            if rng.random() >= 0.05:
                items.append(Token(rng.choice(words) if rng.random() < 0.05 else word, start, start + 0.4))
            if rng.random() < 0.05:
                items.append(Token(rng.choice(words), start + 0.2, start + 0.45))
        out.append(Hypothesis(tuple(items)))
    return out


def timed_combines_per_second(cost):
    hyps = timed_sources(5, 30, 20, 1)
    done, start = 0, time.perf_counter()
    while time.perf_counter() - start < 2.0:
        rover(cost).combine(hyps)
        done += 1
    return done / (time.perf_counter() - start)


def timed_seconds_long(cost):
    hyps = timed_sources(5, 2000, 300, 2)
    start = time.perf_counter()
    rover(cost).combine(hyps)
    return time.perf_counter() - start


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    total, changed = golden_changes()
    print(f"golden rows that change with CharCost: {len(changed)} of {total}: {changed}")
    print("variant, error rate, mean WER ZeroOne, mean WER CharCost, CharCost better, ZeroOne better")
    cases = wer_cases()
    OUT.write_text(json.dumps(cases) + "\n")
    for row in wer_table(cases):
        print(f"{row[0]}, {row[1]:.2f}, {row[2]:.4f}, {row[3]:.4f}, {row[4]}, {row[5]} (of {CASES}), CharCost minus ZeroOne {row[6].delta:+.4f} [{row[6].low:+.4f}, {row[6].high:+.4f}]", flush=True)
    for name, cost in (("ZeroOne", ZeroOne()), ("CharCost", CharCost())):
        print(f"{name}: {combines_per_second(cost):.0f} combines per second (5 x 30); "
              f"{seconds_long(cost):.2f} s (5 x 2,000)", flush=True)
    print("timed sources (word times, 5 % each of drops, replacements and additions):")
    for name, cost in (("ZeroOne", ZeroOne()), ("TimeCost", TimeCost())):
        print(f"{name}: {timed_combines_per_second(cost):.0f} combines per second (5 x 30); "
              f"{timed_seconds_long(cost):.2f} s (5 x 2,000)", flush=True)
