from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import check_invariant, hyps, lev
from pyrover import ROVER, Hypothesis, Network, ProgressiveAligner, Span, Token, ZeroOne, align
from pyrover.align import _anchors, _auto_size, _drop_detours, _longest_chain
from pyrover.sim import Channel, simulate

ROOT = Path(__file__).resolve().parent.parent
align_module = sys.modules["pyrover.align"]  # `pyrover.align` is the function


def myers(a, b):
    """Levenshtein distance by the bit-parallel algorithm of Myers (1999), as in Hyyro (2003)."""
    m = len(a)
    if not m or not b:
        return max(m, len(b))
    peq = {}
    for i, x in enumerate(a):
        peq[x] = peq.get(x, 0) | (1 << i)
    full, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = full, 0, m
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & full
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = (mh | ~(xv | ph)) & full
        mv = ph & xv
    return score


def step_cost(steps, tokens, slots):
    """Total ZeroOne cost of a step list, and a check that it tiles tokens and slots in order."""
    i = j = 0
    total = 0.0
    for s in steps:
        assert (s.items[0], s.slots[0]) == (i, j)
        n, k = s.items[1] - s.items[0], s.slots[1] - s.slots[0]
        assert (n, k) in {(1, 1), (1, 0), (0, 1)}
        if n and k:
            total += 0.0 if tokens[i].value in slots[j].weights else 1.0
        else:
            total += 1.0
        i, j = s.items[1], s.slots[1]
    assert (i, j) == (len(tokens), len(slots))
    return total


def seeded(first, second):
    net = Network(tuple(hyps([first, second])))
    net.seed(0)
    return net


def test_myers_matches_the_plain_distance():
    rng = random.Random(3)
    for _ in range(500):
        a = [rng.choice("abc") for _ in range(rng.randint(0, 12))]
        b = [rng.choice("abc") for _ in range(rng.randint(0, 12))]
        assert myers(a, b) == lev(a, b)


def test_anchor_zero_is_the_exact_alignment():
    net = seeded("a b c d e f", "a b x d e f g")
    args = (net.sources[1].tokens, net.slots, ZeroOne(), net)
    assert align(*args, anchor=0, exact_cells=1) == align(*args)
    assert not net.approximate


def test_small_problem_stays_exact():
    net = seeded("a b c d", "a b x d")
    args = (net.sources[1].tokens, net.slots, ZeroOne(), net)
    assert align(*args, anchor=1, exact_cells=16) == align(*args)
    assert not net.approximate


def test_anchors_split_the_problem_and_drop_run_ends():
    # Unique shared words: a b c d e f g. With anchor=1 the run a..g loses its first and last
    # anchor, so a and g are aligned by the exact DP in the gaps. The result stays optimal here.
    net = seeded("a b c d e f g", "a b c X d e f g")
    steps = align(net.sources[1].tokens, net.slots, ZeroOne(), net, anchor=1, exact_cells=1)
    assert net.approximate
    assert step_cost(steps, net.sources[1].tokens, net.slots) == 1.0
    kinds = [(s.items, s.slots) for s in steps]
    assert ((3, 4), (3, 3)) in kinds


def test_repeated_word_is_never_an_anchor():
    # "a" occurs twice in the new source, so only b and c can anchor; run b c loses both ends.
    net = seeded("a b c a", "a b c a")
    align(net.sources[1].tokens, net.slots, ZeroOne(), net, anchor=1, exact_cells=1)
    assert not net.approximate


def zipf_words(rng, vocab, count, exponent=1.1):
    weights = [1 / r**exponent for r in range(1, len(vocab) + 1)]
    return rng.choices(vocab, weights, k=count)


def optimal_rate(vocab, draw, pairs=1000, anchor=3, seen=None):
    rng = random.Random(11)
    optimal, worst = 0, []
    for case in range(pairs):
        reference = draw(rng)
        rate = rng.uniform(0.05, 0.30)
        channel = Channel(rate / 3, rate / 3, rate / 3, "none")
        (first, _), (second, _) = simulate(reference, [Channel(0.0, 0.0, 0.0, "none"), channel], vocab, seed=case)
        net = Network((Hypothesis.of(first), Hypothesis.of(second)))
        net.seed(0)
        tokens = net.sources[1].tokens
        steps = align(tokens, net.slots, ZeroOne(), net, anchor=anchor, exact_cells=1)
        if seen:
            seen(len(tokens))
        want = myers(first, second)
        got = step_cost(steps, tokens, net.slots)
        if got == want:
            optimal += 1
        else:
            worst.append((case, got, want))
    return optimal, worst


def test_anchored_cost_is_optimal_on_most_random_pairs():
    vocab = [f"w{i}" for i in range(300)]
    optimal, worst = optimal_rate(vocab, lambda rng: [rng.choice(vocab) for _ in range(500)])
    assert optimal / 1000 >= 0.995, (optimal, worst[:10])


def test_anchored_cost_is_optimal_on_most_zipf_pairs():
    vocab = [f"w{i}" for i in range(2000)]
    optimal, worst = optimal_rate(vocab, lambda rng: zipf_words(rng, vocab, 500))
    assert optimal / 1000 >= 0.995, (optimal, worst[:10])


@pytest.mark.parametrize(
    "draw",
    [lambda rng, vocab: [rng.choice(vocab) for _ in range(2000)], lambda rng, vocab: zipf_words(rng, vocab, 2000)],
    ids=["uniform", "zipf"],
)
def test_long_pairs_are_cut_at_anchors_and_stay_optimal(draw, monkeypatch):
    """1,000 uniform pairs are in bench/anchors.py."""
    to_dp = []  # tokens that the anchored cut sends to a DP; every other token is on an anchor
    depth = [0]  # the banded DP can call the exact one
    for name in ("_align_exact", "_align_banded"):
        real = getattr(align_module, name)

        def spy(tokens, *args, real=real):
            if not depth[0]:
                to_dp.append(len(tokens))
            depth[0] += 1
            try:
                return real(tokens, *args)
            finally:
                depth[0] -= 1

        monkeypatch.setattr(align_module, name, spy)
    vocab = [f"w{i}" for i in range(2000)]
    shares = []

    def seen(tokens):
        shares.append(1 - sum(to_dp) / tokens)
        to_dp.clear()

    optimal, worst = optimal_rate(vocab, lambda rng: draw(rng, vocab), pairs=100, seen=seen)
    assert optimal == 100, worst
    print(f"anchor share {min(shares):.3f} to {max(shares):.3f}")
    assert min(shares) >= 0.3, sorted(shares)[:10]


def test_anchor_is_a_unique_ngram_when_no_word_is_unique():
    # Every word occurs twice, but the 3-grams "a b c" and "d a e" occur once.
    text = "a b c d a e b c d e"
    net = seeded(text, text)
    pairs = _anchors(net.sources[1].tokens, net.slots, net, 3)
    assert pairs
    assert all(i == j for i, j in pairs)


@pytest.mark.parametrize(
    "slots, tokens",
    [("a b c", "a b c a"), ("b a b c d", "b c d"), ("b c d a d", "b c d")],
    ids=["repeated in the tokens", "repeated early in the slots", "repeated late in the slots"],
)
def test_a_repeated_word_leaves_no_run_to_anchor(slots, tokens):
    # Only two words are unique on both sides, and they form a run that loses both ends.
    net = seeded(slots, tokens)
    assert _anchors(net.sources[1].tokens, net.slots, net, 1) == []


def test_exact_dp_equals_myers_on_a_sample():
    rng = random.Random(5)
    vocab = [f"w{i}" for i in range(300)]
    for case in range(20):
        reference = [rng.choice(vocab) for _ in range(300)]
        (_, _), (second, _) = simulate(reference, [Channel(0, 0, 0, "none"), Channel(0.05, 0.03, 0.03, "none")], vocab, seed=case)
        net = seeded(" ".join(reference), " ".join(second))
        tokens = net.sources[1].tokens
        exact = step_cost(align(tokens, net.slots, ZeroOne(), net), tokens, net.slots)
        assert exact == myers(reference, second)


def test_network_invariant_after_anchored_merges():
    rng = random.Random(8)
    vocab = [f"w{i}" for i in range(40)]
    for case in range(300):
        reference = [rng.choice(vocab) for _ in range(rng.randint(20, 60))]
        channels = [Channel(0.1, 0.05, 0.05, "none")] * rng.randint(3, 5)
        sources = [Hypothesis.of(items) for items, _ in simulate(reference, channels, vocab, seed=case)]
        net = ProgressiveAligner(anchor=rng.choice([1, 2, 3]), exact_cells=1).build(sources)
        check_invariant(net)


def test_anchored_result_is_the_same_for_any_hash_seed():
    script = """
import random
from pyrover import Hypothesis, ProgressiveAligner
from pyrover.align import _anchors, _auto_size, _drop_detours, _longest_chain
from pyrover.sim import Channel, simulate
rng = random.Random(4)
vocab = [f"w{i}" for i in range(50)]
for case in range(30):
    reference = [rng.choice(vocab) for _ in range(80)]
    channels = [Channel(0.1, 0.05, 0.05, "none")] * 4
    sources = [Hypothesis.of(x) for x, _ in simulate(reference, channels, vocab, seed=case)]
    print(ProgressiveAligner(anchor=2, exact_cells=1).build(sources).pretty())
"""
    outputs = []
    for seed in (0, 1, 2):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
        outputs.append(done.stdout)
    assert outputs[0] and outputs[0] == outputs[1] == outputs[2]


def test_wide_gap_uses_a_band_and_flags_the_network():
    first = " ".join(f"a{i}" for i in range(1200))
    second = " ".join(f"b{i}" for i in range(1200))
    net = seeded(first, second)
    steps = align(net.sources[1].tokens, net.slots, ZeroOne(), net, anchor=3, exact_cells=100_000)
    assert net.approximate
    assert step_cost(steps, net.sources[1].tokens, net.slots) == 1200.0


def test_bad_arguments():
    with pytest.raises(ValueError):
        ProgressiveAligner(anchor=-1)
    with pytest.raises(ValueError):
        ProgressiveAligner(exact_cells=0)


def test_banded_span_cost_gives_a_valid_network():
    from helpers import SpanCost

    first = " ".join(f"a{i}" for i in range(600))
    second = " ".join(f"a{i}" if i % 7 else f"b{i}" for i in range(600))
    sources = [Hypothesis.of(first), Hypothesis.of(second)]
    net = ProgressiveAligner(cost=SpanCost(), anchor=0, exact_cells=1).build(sources)
    assert not net.approximate
    net = ProgressiveAligner(cost=SpanCost(), anchor=50, exact_cells=1).build(sources)
    check_invariant(net)
    assert len(net.slots) == 600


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


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_anchored_cost_is_optimal_on_repetitive_noisy_text(size):
    optimal = 0
    worst = []
    for seed in range(100):
        ref, hyp = hard_case(seed)
        net = seeded(" ".join(ref), " ".join(hyp))
        tokens = net.sources[1].tokens
        got = step_cost(align(tokens, net.slots, ZeroOne(), net, anchor=size, exact_cells=1), tokens, net.slots)
        want = myers(ref, hyp)
        optimal += got == want
        if got != want:
            worst.append((seed, got - want))
    assert optimal >= 99, (optimal, worst)


def test_a_far_run_is_dropped_and_a_near_run_stays():
    near_a = [(10, 10), (11, 11), (12, 12)]
    far = [(20, 50), (21, 51)]  # diagonal -30: a detour of 60 indels for 2 pairs
    near_b = [(30, 30), (31, 31), (32, 32), (33, 33)]
    slight = [(40, 42), (41, 43), (42, 44), (43, 45), (44, 46)]  # diagonal -2: a detour of 4 for 5 pairs
    kept = _drop_detours([near_a, far, near_b, slight], 0)
    assert kept == [near_a, near_b, slight]


@pytest.mark.parametrize(
    "alphabet",
    [
        "acgt",
        "abcdefghijklmnopqrstuvwxyz",
    ],
)
def test_auto_anchor_is_optimal_on_repetitive_noisy_text(alphabet):
    optimal = 0
    worst = []
    for seed in range(100):
        ref, hyp = hard_case(seed, alphabet)
        net = seeded(" ".join(ref), " ".join(hyp))
        tokens = net.sources[1].tokens
        got = step_cost(align(tokens, net.slots, ZeroOne(), net, anchor="auto", exact_cells=1), tokens, net.slots)
        want = myers(ref, hyp)
        optimal += got == want
        if got != want:
            worst.append((seed, got - want))
    assert optimal >= 99, (optimal, worst)


def test_auto_anchor_is_optimal_on_uniform_and_zipf_pairs():
    vocab = [f"w{i}" for i in range(300)]
    optimal, worst = optimal_rate(vocab, lambda rng: [rng.choice(vocab) for _ in range(500)], anchor="auto")
    assert optimal / 1000 >= 0.995, (optimal, worst[:10])
    vocab = [f"w{i}" for i in range(2000)]
    optimal, worst = optimal_rate(vocab, lambda rng: zipf_words(rng, vocab, 500), anchor="auto")
    assert optimal / 1000 >= 0.995, (optimal, worst[:10])


@pytest.mark.parametrize(
    "alphabet, length, want",
    [(4, 400, 11), (26, 400, 5), (500, 10_000, 4), (2, 3, 8)],
)
def test_auto_size(alphabet, length, want):
    # 4**10 = 1,048,576 < 16 * 400 * 400 = 2,560,000 <= 4**11; 26**4 = 456,976 < 2,560,000 <= 26**5;
    # 500**3 = 1.25e8 < 1.6e9 <= 500**4; 2**7 = 128 < 16 * 9 = 144 <= 2**8.
    words = [f"w{i}" for i in range(alphabet)]
    text = (words * (length // alphabet + 1))[:length]
    net = Network((Hypothesis.of(text), Hypothesis.of(text)))
    net.seed(0)
    tokens = net.sources[1].tokens
    slots = net.slots
    assert _auto_size(tokens, slots, net) == want


def test_auto_size_without_two_keys_is_zero():
    net = seeded("a a a a", "a a a a")
    assert _auto_size(net.sources[1].tokens, net.slots, net) == 0
    steps = align(net.sources[1].tokens, net.slots, ZeroOne(), net, anchor="auto", exact_cells=1)
    assert step_cost(steps, net.sources[1].tokens, net.slots) == 0.0


def test_unit_boundary_applies_to_the_table_origin_only():
    # Without anchors the combined text is "a j f"; a unit boundary after an anchor made it "a j f f".
    texts = ["d a j f a f i", "j f", "a j f"]
    want = ROVER(aligner=ProgressiveAligner(boundary="unit")).combine(texts).text
    assert want == "a j f"
    anchored = ProgressiveAligner(boundary="unit", anchor=2, exact_cells=1)
    assert ROVER(aligner=anchored).combine(texts).text == "a j f"


class TimedCost(ZeroOne):
    """A pair is forbidden when the token starts more than 1 s from every token of the slot."""

    def match(self, tokens, slot, net):
        starts = [net.sources[s].tokens[i].start for s, cell in slot.cells.items() for i in cell]
        if all(abs(tokens[0].start - t) > 1.0 for t in starts):
            return None
        return super().match(tokens, slot, net)


def test_anchors_ask_the_cost_before_keeping_a_pair():
    words = [f"w{i}" for i in range(8)]
    first = Hypothesis.of([Token(w, start=float(i)) for i, w in enumerate(words)])
    second = Hypothesis.of([Token(w, start=10.0 + i) for i, w in enumerate(words)])
    net = Network((first, second))
    net.seed(0)
    exact = align(second.tokens, net.slots, TimedCost(), net)
    assert sum(s.items[1] - s.items[0] == 1 and s.slots[1] - s.slots[0] == 1 for s in exact) == 0
    steps = align(second.tokens, net.slots, TimedCost(), net, anchor=1, exact_cells=1)
    assert sum(s.items[1] - s.items[0] == 1 and s.slots[1] - s.slots[0] == 1 for s in steps) == 0


def longest_by_brute_force(pairs):
    best = [1] * len(pairs)
    for x in range(len(pairs)):
        for y in range(x):
            if pairs[y][1] < pairs[x][1]:
                best[x] = max(best[x], best[y] + 1)
    return max(best, default=0)


def test_longest_chain_with_repeated_slots_is_the_longest():
    rng = random.Random(6)
    for case in range(2000):
        count = rng.randint(0, 10)
        pairs = [(i, rng.randint(0, 6)) for i in sorted(rng.sample(range(40), count))]
        chain = _longest_chain(pairs)
        assert len(chain) == longest_by_brute_force(pairs), (pairs, chain)
        assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(chain, chain[1:]))
        assert all(c in pairs for c in chain)


def edge_case(kind):
    """A block of 200 words that only one side has, before or after 250 equal words, and 50 more
    words on the other side. The best path then touches the first or the last cell of the band."""
    common = [f"c{i}" for i in range(250)]
    junk = [f"b{i}" for i in range(200)]
    tail = [f"a{i}" for i in range(50)]
    return {
        "slots_lead": (junk + common, common + tail),
        "tokens_lead": (common + tail, junk + common),
        "slots_trail": (common + junk, tail + common),
        "tokens_trail": (tail + common, common + junk),
    }[kind]


@pytest.mark.parametrize("kind", ["slots_lead", "tokens_lead", "slots_trail", "tokens_trail"])
def test_band_reaches_the_cell_on_its_edge(kind):
    slot_words, token_words = edge_case(kind)
    net = seeded(" ".join(slot_words), " ".join(token_words))
    tokens = net.sources[1].tokens
    exact = step_cost(align(tokens, net.slots, ZeroOne(), net), tokens, net.slots)
    band = step_cost(align(tokens, net.slots, ZeroOne(), net, anchor=10_000, exact_cells=1), tokens, net.slots)
    assert net.approximate
    assert band == exact == 250.0


def test_auto_size_ignores_span_keys():
    net = Network((Hypothesis.of(["a", "b"]), Hypothesis.of(["a", "b"])))
    net.seed(0)
    plain = _auto_size(net.sources[1].tokens, net.slots, net)
    net.slots[0].weights[Span(("x", "y"))] = 1.0
    net.slots[1].weights[Span(("y", "z"))] = 1.0
    assert _auto_size(net.sources[1].tokens, net.slots, net) == plain
