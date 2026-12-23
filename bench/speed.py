"""Speed and memory of the alignment and the edit counts. Run: python bench/speed.py"""
from __future__ import annotations

import argparse
import random
import time
import tracemalloc

from pyrover import ROVER, Hypothesis, ProgressiveAligner, ZeroOne, edit_counts
from pyrover.align import align, _anchors, _auto_size
from pyrover.network import Network
from pyrover.sim import Channel, simulate


def measure(fn):
    """(seconds, peak bytes by tracemalloc) of one call; the time comes from a separate untraced call."""
    start = time.perf_counter()
    fn()
    seconds = time.perf_counter() - start
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


def sources(count, length, vocabulary, disagreement, seed, zipf=None):
    """`count` noisy copies of a random reference: uniform words, or Zipf with exponent `zipf`."""
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(vocabulary)]
    weights = None if zipf is None else [1 / r**zipf for r in range(1, vocabulary + 1)]
    reference = rng.choices(words, weights, k=length)
    share = disagreement / 3
    channels = [Channel(share, share, share, "none")] * count
    return [items for items, _ in simulate(reference, channels, words, seed=seed)]


def combines_per_second():
    texts = [" ".join(s) for s in sources(5, 30, 20, 0.1, 1)]
    rover = ROVER()
    done, start = 0, time.perf_counter()
    while time.perf_counter() - start < 2.0:
        rover.combine(texts)
        done += 1
    return done / (time.perf_counter() - start)


def align_two_2000():
    first, second = sources(2, 2000, 300, 0.1, 2)
    net = Network((Hypothesis.of(first), Hypothesis.of(second)))
    net.seed(0)
    align(net.sources[1].tokens, net.slots, ZeroOne(), net)


def rover_five_10000(vocabulary, zipf):
    ROVER(aligner=ProgressiveAligner(anchor="auto")).combine(sources(5, 10_000, vocabulary, 0.1, 3, zipf))


def anchor_coverage(vocabulary, zipf):
    """Anchor size and share of the tokens of source 2 in a kept anchor pair, on the first merge."""
    first, second = sources(2, 10_000, vocabulary, 0.1, 3, zipf)[:2]
    net = Network((Hypothesis.of(first), Hypothesis.of(second)))
    net.seed(0)
    size = _auto_size(net.sources[1].tokens, net.slots, net)
    return size, len(_anchors(net.sources[1].tokens, net.slots, net, size)) / len(second)


def counts_20000():
    rng = random.Random(4)
    a = [rng.randrange(500) for _ in range(20_000)]
    b = [x if rng.random() > 0.1 else rng.randrange(500) for x in a]
    edit_counts(a, b)


def counts_memory():
    """Same row length as the 20,000 case, fewer rows: the peak depends on the row, not on the rows."""
    rng = random.Random(4)
    a = [rng.randrange(500) for _ in range(200)]
    b = [rng.randrange(500) for _ in range(20_000)]
    edit_counts(a, b)


def mb(peak):
    return f"{peak / 1e6:.1f} MB"


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print(f"ROVER, 5 sources of 30 tokens: {combines_per_second():.0f} combines per second")
    seconds, peak = measure(align_two_2000)
    print(f"align, 2 sources of 2,000 tokens, ZeroOne: {seconds:.2f} s, peak {mb(peak)}")
    for label, vocabulary, zipf in (("uniform, 500 words", 500, None), ("Zipf 1.1, 5,000 words", 5000, 1.1)):
        seconds, peak = measure(lambda: rover_five_10000(vocabulary, zipf))
        size, share = anchor_coverage(vocabulary, zipf)
        print(f"ROVER, 5 sources of 10,000 tokens, anchor=auto (n={size} on the first merge), {label}: "
              f"{seconds:.2f} s, peak {mb(peak)}, {share:.0%} of tokens in anchors", flush=True)
    start = time.perf_counter()
    counts_20000()
    seconds = time.perf_counter() - start
    tracemalloc.start()
    counts_memory()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"edit_counts, 2 sequences of 20,000 tokens: {seconds:.1f} s, peak {mb(peak)} (row of 20,000 cells)")
