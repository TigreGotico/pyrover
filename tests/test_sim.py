from __future__ import annotations

import random

from pyrover.metrics import EditCounts, edit_counts
from pyrover.sim import Channel, corrupt, simulate

N = 20000
REFERENCE = list(range(N))  # unique items
VOCAB = list(range(N, N + 50))  # disjoint from the reference: every wrong item is visible
CHANNELS = [Channel(), Channel(substitution=0.08, deletion=0.02, insertion=0.1)]


def test_same_seed_same_output():
    ref = list("abcdefghij") * 5
    vocab = list("abcdefghij")
    assert simulate(ref, CHANNELS, vocab, seed=3) == simulate(ref, CHANNELS, vocab, seed=3)
    assert simulate(ref, CHANNELS, vocab, seed=3) != simulate(ref, CHANNELS, vocab, seed=4)
    assert simulate(ref, CHANNELS, vocab, seed=3, correlation=0.5) == simulate(
        ref, CHANNELS, vocab, seed=3, correlation=0.5
    )


def test_error_rates():
    # Measured with metrics.edit_counts on 100 blocks of 200 items (the full DP is
    # quadratic). Reference items are unique and the vocabulary is disjoint, so hits
    # are exactly the kept items. Substitution is drawn after the deletion test, so
    # its expected rate is (1 - deletion) * substitution.
    blocks = [REFERENCE[k : k + 200] for k in range(0, N, 200)]
    for idx, channel in enumerate(CHANNELS):
        total = EditCounts(0, 0, 0, 0)
        for k, block in enumerate(blocks):
            out = simulate(block, CHANNELS, VOCAB, seed=k)[idx]
            total = total + edit_counts(block, out[0])
        assert abs(total.substitutions / N - (1 - channel.deletion) * channel.substitution) < 0.01
        assert abs(total.deletions / N - channel.deletion) < 0.01
        assert abs(total.insertions / N - channel.insertion) < 0.01


def test_full_correlation_equal_channels():
    out = simulate(REFERENCE[:2000], [Channel(), Channel()], VOCAB, seed=5, correlation=1.0)
    assert out[0] == out[1]
    assert out[0][0] != REFERENCE[:2000]


def test_zero_correlation_equal_channels_differ():
    out = simulate(REFERENCE[:2000], [Channel(), Channel()], VOCAB, seed=5)
    assert out[0] != out[1]


def test_informative_confidence():
    items, confs = simulate(REFERENCE, [Channel()], VOCAB, seed=2)[0]
    assert len(items) == len(confs)
    kept = [c for i, c in zip(items, confs) if i < N]
    wrong = [c for i, c in zip(items, confs) if i >= N]
    assert sum(kept) / len(kept) > 0.75
    assert sum(wrong) / len(wrong) < 0.35
    assert all(0.6 <= c <= 1.0 for c in kept)
    assert all(0.0 <= c <= 0.6 for c in wrong)


def test_noise_and_none():
    rng = random.Random(0)
    _, confs = corrupt(REFERENCE[:5000], Channel(confidence="noise"), VOCAB, rng)
    assert all(0.0 <= c <= 1.0 for c in confs)
    assert abs(sum(confs) / len(confs) - 0.5) < 0.02
    items, confs = corrupt(REFERENCE[:50], Channel(confidence="none"), VOCAB, rng)
    assert confs == [None] * len(items)


def test_substitution_never_same_item():
    ch = Channel(substitution=1.0, deletion=0.0, insertion=0.0)
    items, _ = corrupt(list("ab") * 500, ch, ["a", "b"], random.Random(0))
    assert items == ["b", "a"] * 500


def test_draw_order_is_fixed():
    # Independent replay of the documented draw order on the stream of channel 0 of seed 3.
    vocabulary = ["p", "q", "r"]
    channel = Channel(substitution=0.5, deletion=0.2, insertion=0.3)
    rng = random.Random("3:channel:0")
    expected_items, expected_confs = [], []
    for item in ["p", "q", "r", "p"]:
        if rng.random() >= 0.2:
            if rng.random() < 0.5:
                wrong = [v for v in vocabulary if v != item]
                expected_items.append(wrong[rng.randrange(len(wrong))])
                expected_confs.append(rng.uniform(0.0, 0.6))
            else:
                expected_items.append(item)
                expected_confs.append(rng.uniform(0.6, 1.0))
        if rng.random() < 0.3:
            expected_items.append(vocabulary[rng.randrange(len(vocabulary))])
            expected_confs.append(rng.uniform(0.0, 0.6))
    [(items, confs)] = simulate(["p", "q", "r", "p"], [channel], vocabulary, seed=3)
    assert items == expected_items
    assert confs == expected_confs
