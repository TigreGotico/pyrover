"""FrameROVER against ROVER and TimeROVER on simulated word times, and the choice of its default frame.

Run: python bench/frames.py
The script writes docs/data/frames.json and prints the tables of docs/algorithms/FrameROVER.md.
The default frame is the one with the lowest mean WER over all cells of the development draw. The other tables
come from the evaluation draw.
"""
from __future__ import annotations

import argparse
import math
import random

from results import against, difference, load, mean, report, save, table

from pyrover import ROVER, FrameROVER, Hypothesis, TimeROVER, Token, edit_counts

CASES, LENGTH = 200, 30
VOCABULARY = [f"w{i}" for i in range(300)]
SOURCES = {3: "own errors", 2: "same text"}
MEDIANS = (0.28, 0.17, 0.11)  # the median length of a word, in seconds
NOISE = (0.0, 0.01, 0.02, 0.05)  # the standard deviation of the error of each boundary, in seconds
FRAMES = {f"{f}": FrameROVER(frame=f) for f in (0.01, 0.02, 0.05, 0.1)}
OTHERS = {"ROVER": ROVER(), "TimeROVER": TimeROVER()}


def reference(median, rng):
    """Words with a lognormal length, and a pause before 15 % of them. The pauses and the shortest word scale with the median."""
    scale, words, t = median / 0.28, [], 0.0
    for _ in range(LENGTH):
        if rng.random() < 0.15:
            t += scale * rng.uniform(0.1, 0.6)
        end = t + scale * max(0.08, rng.lognormvariate(math.log(0.28), 0.45))
        words.append((rng.choice(VOCABULARY), t, end))
        t = end
    return words


def recognised(words, rng):
    """The words with 5 % deletions, 10 % substitutions and 5 % insertions.

    The time of a deleted word goes to the word before it in half of the cases, when they touch, and is a gap in the others.
    An inserted word takes the second half of the time of a word."""
    out = []
    for word, start, end in words:
        if rng.random() < 0.05:
            if out and out[-1][2] == start and rng.random() < 0.5:
                out[-1] = (*out[-1][:2], end)
            continue
        word = rng.choice(VOCABULARY) if rng.random() < 0.1 else word
        if rng.random() < 0.05:
            middle = (start + end) / 2
            out += [(word, start, middle), (rng.choice(VOCABULARY), middle, end)]
        else:
            out.append((word, start, end))
    return out


def timed(words, noise, rng):
    """A source with noise on each boundary. Words that touch still touch, and a word has 0.01 s or more."""
    moved = {b: b + rng.gauss(0, noise) for b in sorted({b for _, start, end in words for b in (start, end)})}
    tokens, free = [], -math.inf
    for word, start, end in words:
        start = max(moved[start], free)
        free = max(moved[end], start + 0.01)
        tokens.append(Token(word, start, free))
    return Hypothesis(tuple(tokens))


def case(draw, sources, median, noise, seed):
    """The words of the reference and the sources. Three sources have their own errors.

    Two sources have the text of the reference: each error comes from the engine, for example a word that it drops or writes two times."""
    rng = random.Random(f"{draw}:{sources}:{median}:{noise}:{seed}")
    words = reference(median, rng)
    return [w for w, _, _ in words], [timed(words if sources == 2 else recognised(words, rng), noise, rng) for _ in range(sources)]


def overlap(tokens) -> float:
    """The largest time that two neighbours share, in seconds."""
    return max((a.end - b.start for a, b in zip(tokens, tokens[1:])), default=0.0)


def cell(draw, sources, median, noise, cases=CASES) -> dict:
    """The errors of each case, and for each frame the largest overlap and the number of outputs whose starts decrease."""
    engines = FRAMES if draw == "development" else {**OTHERS, **FRAMES}
    errors, shared, back = {n: [] for n in engines}, dict.fromkeys(FRAMES, 0.0), dict.fromkeys(FRAMES, 0)
    for seed in range(cases):
        words, hyps = case(draw, sources, median, noise, seed)
        for name, engine in engines.items():
            result = engine.combine(hyps)
            errors[name].append(edit_counts(words, result.values).errors)
            if name in FRAMES:
                tokens = result.tokens
                shared[name] = max(shared[name], overlap(tokens))
                back[name] += any(b.start < a.start for a, b in zip(tokens, tokens[1:]))
    return {"sources": sources, "median": median, "noise": noise, "errors": errors,
            "overlap": {n: round(x, 3) for n, x in shared.items()}, "decreasing": back}


def intervals(x: dict, names=tuple(FRAMES)) -> dict[str, dict]:
    """The WER of each of `names` minus the WER of ROVER."""
    counts = {n: [(LENGTH, e) for e in errors] for n, errors in x["errors"].items()}
    return {n: against(counts[n], counts["ROVER"], seed=0) for n in names}


def cells(draw: str) -> list[dict]:
    rows = [cell(draw, s, m, n) for s in SOURCES for m in MEDIANS for n in NOISE]
    return rows if draw == "development" else [{**x, "against": intervals(x)} for x in rows]


def wer(x: dict, name: str) -> float:
    return 100 * mean(x["errors"][name]) / LENGTH


def mean_wer(rows: list[dict], sources=tuple(SOURCES)) -> dict[str, float]:
    return {n: mean(wer(x, n) for x in rows if x["sources"] in sources) for n in FRAMES}


def best_frame(rows: list[dict]) -> float:
    means = mean_wer(rows)
    return float(min(means, key=means.get))


def _place(x: dict) -> list[str]:
    return [f"{1000 * x['median']:.0f} ms", f"{1000 * x['noise']:.0f} ms"]


def tables(data: dict) -> dict[str, str]:
    default = f"{FrameROVER().frame}"
    three, two = ([x for x in data["evaluation"] if x["sources"] == s] for s in SOURCES)
    parts = [mean_wer(data["development"], s) for s in ((3, 2), (3,), (2,))]
    return {
        "choice": table(["Frame", "All cells", "3 sources, own errors", "2 sources, same text"], "rrrr", [
            [f"{f} s", *(f"{p[f]:.2f}" for p in parts)] for f in FRAMES]),
        "own errors": table(["Median word", "Noise", "`ROVER`", "`TimeROVER`", *(f"frame {f}" for f in FRAMES), f"frame {default} minus `ROVER`", "`TimeROVER` minus `ROVER`"],
                            "r" * (6 + len(FRAMES)), [
            [*_place(x), *(f"{wer(x, n):.2f}" for n in x["errors"]), difference(x["against"][default]),
             difference(intervals(x, ["TimeROVER"])["TimeROVER"])] for x in three]),
        "same text": table(["Median word", "Noise", "`ROVER`", "`TimeROVER`", *(f"frame {f}" for f in FRAMES)], "r" * (4 + len(FRAMES)), [
            [*_place(x), *(f"{wer(x, n):.2f}" for n in x["errors"])] for x in two]),
        "times": table(["Median word", "Noise", "Largest overlap", "Outputs with a start that decreases"], "rrrr", [
            [*_place(x), f"{x['overlap'][default]:.2f} s", f"{x['decreasing'][default]} of {CASES}"] for x in three]),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    save("frames", {draw: cells(draw) for draw in ("development", "evaluation")})
    data = load("frames")
    print("frame with the lowest mean WER on the development draw:", best_frame(data["development"]))
    report(tables(data))
