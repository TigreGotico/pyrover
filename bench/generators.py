"""The simulated data that the tests and the bench scripts share: word sources, speaker labellings and tags."""
from __future__ import annotations

import random

from pyrover.intervals import Labelling
from pyrover.sim import Channel, simulate

TAGS = "ABCDEF"
SEGMENT = 50


def reference_labelling(rng, length=600, labels=4):
    rows, t, last = [], 0, None
    while t < length:
        t += rng.choice([0, 0, 0, 2, 5])
        d = min(rng.randint(8, 40), length - t)
        if d < 1:
            break
        lab = rng.choice([x for x in range(labels) if x != last])
        rows.append((t, t + d, lab))
        t, last = t + d, lab
    return rows


def noisy_source(rng, reference, name, labels=4, jitter=3, confuse=0.12, miss=0.06, alarm=0.25):
    """Rename the labels at random, jitter every boundary, confuse some stretches, drop some, add some."""
    names = [f"{name}{k}" for k in range(labels)]
    rng.shuffle(names)
    rows, end = [], 0
    for a, b, lab in reference:
        a2 = max(end, a + rng.randint(-jitter, jitter))
        b2 = b + rng.randint(-jitter, jitter)
        if b2 <= a2 or rng.random() < miss:
            end = max(end, a2)
            continue
        if rng.random() < confuse:
            lab = rng.choice([x for x in range(labels) if x != lab])
        rows.append((a2, b2, names[lab]))
        end = b2
    out = []
    for i, (a, b, lab) in enumerate(rows):
        out.append((a, b, lab))
        nxt = rows[i + 1][0] if i + 1 < len(rows) else b + 20
        if nxt - b >= 6 and rng.random() < alarm:
            s = b + rng.randint(0, nxt - b - 4)
            out.append((s, s + rng.randint(2, min(8, nxt - s)), names[rng.randrange(labels)]))
    out.sort()
    return out


def simulate_item(seed, n_sources=5):
    rng = random.Random(seed)
    ref = reference_labelling(rng)
    return Labelling.of(ref), [Labelling.of(noisy_source(rng, ref, f"s{j}_")) for j in range(n_sources)]


def noisy(rng, t, right):
    return t if rng.random() < right else rng.choice([x for x in TAGS if x != t])


def sample(rng, n):
    """Three taggers, 6 tags. Tagger 0 and tagger 1 confuse the tag C in a systematic way: on a true C,
    tagger 0 says A in 0.55 of the cases and tagger 1 says B in 0.55. Elsewhere a tagger is right in 0.8 and
    draws a wrong tag at random. Tagger 2 is right in 0.7 on every tag."""
    truth = [rng.choice(TAGS) for _ in range(n)]
    t0, t1, t2 = [], [], []
    for t in truth:
        t0.append(("A" if rng.random() < 0.55 else "C") if t == "C" else noisy(rng, t, 0.8))
        t1.append(("B" if rng.random() < 0.55 else "C") if t == "C" else noisy(rng, t, 0.8))
        t2.append(noisy(rng, t, 0.7))
    return truth, [t0, t1, t2]


def counts(truth, pred):
    return [(SEGMENT, sum(a != b for a, b in zip(truth[k:k + SEGMENT], pred[k:k + SEGMENT]))) for k in range(0, len(truth), SEGMENT)]


def make_items(accuracies, seed, items=60, length=20, correlation=0.0):
    """Sources from `pyrover.sim`; each item has its own references and its own seed."""
    vocabulary = [f"w{i}" for i in range(500)]
    rng = random.Random(seed)
    out = []
    for j in range(items):
        reference = [rng.choice(vocabulary) for _ in range(length)]
        channels = [Channel(1 - p, 0.02, 0.02, "none") for p in accuracies]
        made = simulate(reference, channels, vocabulary, seed=seed * 1000 + j, correlation=correlation)
        out.append((reference, [" ".join(m[0]) for m in made]))
    return out


def class_items(accuracies, seed, items=100, length=20):
    """Items of two kinds of word, digits ("0" to "99") and letters ("w0" to "w99"), one per position.

    `accuracies[s]` is the pair (on digits, on letters) of source s. A wrong source gives another word of the
    same kind. The sources have the length of the reference, so each position is one slot.
    Returns (reference words, source texts) for each item."""
    kinds = ([str(i) for i in range(100)], [f"w{i}" for i in range(100)])
    rng = random.Random(seed)
    out = []
    for _ in range(items):
        reference = [rng.choice(kinds[rng.randrange(2)]) for _ in range(length)]
        texts = []
        for p in accuracies:
            words = []
            for word in reference:
                kind = 0 if word.isdigit() else 1
                words.append(word if rng.random() < p[kind] else rng.choice([w for w in kinds[kind] if w != word]))
            texts.append(" ".join(words))
        out.append((reference, texts))
    return out


def hard_case(seed, alphabet="abcdefghijklmnopqrstuvwxyz"):
    """400 tokens over 26 letters with a repeated 6-token phrase, 20 % substitutions, 10 % deletions
    and 10 % insertions."""
    rng = random.Random(seed)
    letters = alphabet[:10]
    phrase = [rng.choice(letters) for _ in range(6)]
    ref = []
    while len(ref) < 400:
        ref += phrase if rng.random() < 0.3 else [rng.choice(alphabet) for _ in range(4)]
    hyp = []
    for w in ref:
        x = rng.random()
        if x < 0.1:
            continue
        hyp.append(w if x > 0.3 else rng.choice(alphabet))
        if rng.random() < 0.1:
            hyp.append(rng.choice(letters))
    return ref, hyp


def reference_with_overlap(rng, length=600, labels=4, interject=0.75):
    """Turns of one speaker at a time, and inside some turns a short stretch of another speaker."""
    rows, t, last = [], 0, None
    while t < length:
        t += rng.choice([0, 0, 0, 2, 5])
        d = min(rng.randint(8, 40), length - t)
        if d < 1:
            break
        lab = rng.choice([x for x in range(labels) if x != last])
        rows.append((t, t + d, lab, "turn"))
        if d >= 12 and rng.random() < interject:
            start = t + rng.randint(2, d // 2)
            rows.append((start, min(start + rng.randint(3, 8), t + d - 1), rng.choice([x for x in range(labels) if x != lab]), "talk"))
        t, last = t + d, lab
    return rows


def union_rows(rows):
    """Merge the overlapping or touching stretches of each label."""
    by = {}
    for a, b, lab in rows:
        by.setdefault(lab, []).append([a, b])
    out = []
    for lab, items in by.items():
        items.sort()
        merged = [items[0]]
        for a, b in items[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out += [(a, b, lab) for a, b in merged]
    return sorted(out)


def noisy_overlap_source(rng, reference, name, keep_overlap, labels=4, jitter=3, confuse=0.12, miss=0.06, alarm=0.25):
    names = [f"{name}{k}" for k in range(labels)]
    rng.shuffle(names)
    rows = []
    for a, b, lab, kind in reference:
        if kind == "talk" and (keep_overlap == 0 or rng.random() > keep_overlap):
            continue
        a2, b2 = a + rng.randint(-jitter, jitter), b + rng.randint(-jitter, jitter)
        if b2 <= a2 or rng.random() < miss:
            continue
        if rng.random() < confuse:
            lab = rng.choice([x for x in range(labels) if x != lab])
        rows.append((a2, b2, names[lab]))
        if rng.random() < alarm:
            s = rng.randint(0, 560)
            rows.append((s, s + rng.randint(2, 8), names[rng.randrange(labels)]))
    return union_rows([(max(a, 0), b, lab) for a, b, lab in rows])


# sources 0 to 2 keep about 60 % of the overlapping stretches, sources 3 and 4 never have overlap
KEEP = [0.6, 0.6, 0.6, 0, 0]


def overlap_item(seed):
    rng = random.Random(seed)
    ref = reference_with_overlap(rng)
    reference = Labelling.of([(a, b, lab) for a, b, lab, _ in ref], overlap=True)
    return ref, reference, [Labelling.of(noisy_overlap_source(rng, ref, f"s{j}_", KEEP[j]), overlap=True) for j in range(5)]
