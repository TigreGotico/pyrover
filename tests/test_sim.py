from __future__ import annotations

import hashlib
import math
import random

import pytest

from pyrover.metrics import EditCounts, edit_counts
from pyrover.sim import Channel, _position, corrupt, simulate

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


# Hashes of the output of the code before per-channel correlation existed (sha256 of repr, first 16 digits).
FROZEN = {
    (1, 0.0): "3b6533ff32dee4df", (1, 0.3): "ffd34a7fc7b8b82e", (1, 1.0): "44cc2715935712e5",
    (2, 0.0): "ff1eaf46da1e4fd9", (2, 0.3): "436cdc0cee89b85a", (2, 1.0): "20a0d8f8df74bc47",
    (3, 0.0): "83992461464cd8c8", (3, 0.3): "62ca0b029505889d", (3, 1.0): "4ac1dbc349be4b5a",
}


@pytest.mark.parametrize("seed, c", sorted(FROZEN))
def test_a_float_correlation_keeps_the_frozen_output(seed, c):
    ref = [f"w{i % 37}" for i in range(300)]
    vocab = [f"w{i}" for i in range(60)]
    channels = [Channel(), Channel(0.08, 0.02, 0.1, "noise"), Channel(0.2, 0.0, 0.0, "none")]
    out = simulate(ref, channels, vocab, seed=seed, correlation=c)
    assert hashlib.sha256(repr(out).encode()).hexdigest()[:16] == FROZEN[(seed, c)]
    assert simulate(ref, channels, vocab, seed=seed, correlation=[c] * 3) == out


def test_a_sequence_gives_each_channel_its_own_share():
    # Replay: one master number per position; channel k takes the shared stream when it is below correlation[k].
    ref = [f"w{i % 37}" for i in range(400)]
    vocab = [f"w{i}" for i in range(60)]
    channels = [Channel(), Channel(), Channel()]
    out = simulate(ref, channels, vocab, seed=7, correlation=[0.0, 0.4, 1.0])
    master = random.Random("7:master")
    own = [random.Random(f"7:channel:{k}") for k in range(3)]
    expected = [([], []) for _ in channels]
    shared_used = 0
    for pos, item in enumerate(ref):
        u = master.random()
        shared_used += u < 0.4
        for k, limit in enumerate([0.0, 0.4, 1.0]):
            rng = random.Random(f"7:shared:{pos}") if u < limit else own[k]
            for value, conf in _position(item, channels[k], vocab, rng):
                expected[k][0].append(value)
                expected[k][1].append(conf)
    assert out == expected
    assert 100 < shared_used < 220  # the 0.4 channel really mixes both streams
    # channel 2 has correlation 1: always the shared stream. Channel 0 never shares.
    only_shared = simulate(ref, channels, vocab, seed=7, correlation=[1.0, 1.0, 1.0])
    assert out[2] == only_shared[2]
    assert out[0] == simulate(ref, channels, vocab, seed=7, correlation=0.0)[0]


@pytest.mark.parametrize(
    "bad",
    [[0.1, 0.2], [0.1, 0.2, 0.3, 0.4], [0.1, -0.1, 0.2], [0.1, 1.1, 0.2], [0.1, math.nan, 0.2],
     [0.1, math.inf, 0.2], 1.5, -0.5, math.nan],
)
def test_a_bad_correlation_is_refused(bad):
    with pytest.raises(ValueError):
        simulate(list("abc"), [Channel(), Channel(), Channel()], list("abcd"), seed=0, correlation=bad)


def test_overlap_confidence_ranges():
    items, confs = simulate(REFERENCE, [Channel(confidence="overlap")], VOCAB, seed=2)[0]
    kept = [c for i, c in zip(items, confs) if i < N]
    wrong = [c for i, c in zip(items, confs) if i >= N]
    assert all(0.3 <= c <= 1.0 for c in kept) and all(0.0 <= c <= 0.7 for c in wrong)
    assert abs(sum(kept) / len(kept) - 0.65) < 0.01  # mean of uniform(0.3, 1.0)
    assert abs(sum(wrong) / len(wrong) - 0.35) < 0.02  # mean of uniform(0.0, 0.7)
    assert min(kept) < 0.31 and max(wrong) > 0.69  # the ranges are used in full


def test_an_unknown_confidence_kind_is_refused():
    with pytest.raises(ValueError):
        Channel(confidence="informativ")


@pytest.mark.parametrize("name", ["substitution", "deletion", "insertion"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, 1.1, 2, True, "0.1", None])
def test_a_rate_that_is_no_probability_is_refused(name, bad):
    with pytest.raises(ValueError, match=f"{name} must be a number in 0 to 1"):
        Channel(**{name: bad})


def test_the_rates_are_separate_draws_and_can_all_be_1():
    # every item is dropped, and every position gets an inserted item: "z" is the whole vocabulary
    [(items, _)] = simulate(list("abc"), [Channel(1, 1, 1)], ["z"], seed=0)
    assert items == ["z"] * 3
    # no item is dropped: each is replaced, then followed by an inserted one
    [(items, _)] = simulate(list("abc"), [Channel(1, 0, 1)], ["z"], seed=0)
    assert items == ["z"] * 6


def test_a_substitution_without_another_item_names_the_cause():
    with pytest.raises(ValueError, match="needs a vocabulary with another item"):
        simulate(["a"], [Channel(1.0, 0.0, 0.0)], ["a"], seed=0)
