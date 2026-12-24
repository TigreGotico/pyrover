"""StarAligner, StarROVER and sum_of_pairs. Expected values come from hand arithmetic or from code written in this file."""
from __future__ import annotations

import itertools
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import assert_prints_its_comments, docs_section, fenced
from pyrover import Hypothesis, ProgressiveAligner, StarAligner, StarROVER, TimeCost, Token, ZeroOne, edit_counts
from pyrover.align import Step
from pyrover.metrics import sum_of_pairs
from pyrover.network import Network

ROOT = Path(__file__).resolve().parent.parent


def texts(*rows):
    return [Hypothesis.of(r) for r in rows]


def lev(a, b):
    """Edit distance, written here as the independent copy."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (x != y))
    return row[-1]


def random_sources(rng):
    vocab = "abc" if rng.random() < 0.5 else "abcdef"
    return [Hypothesis.of([rng.choice(vocab) for _ in range(rng.randint(0, 8))]) for _ in range(rng.randint(1, 6))]


def columns(net):
    """Per source, the key of each slot."""
    return {s: [net.key(net.values(j, s)) for j in range(len(net.slots))] for s in net.order}


def induced(net, a, b):
    cols = columns(net)
    return sum(x != y for x, y in zip(cols[a], cols[b]))


# ---- hand case ---------------------------------------------------------------------------------------

HAND = ["a b c", "a b c d", "x a b c", "a x c"]
# Distances (hand): S0-S1 1 (insert d), S0-S2 1 (insert x), S0-S3 1 (b to x), S1-S2 2, S1-S3 2, S2-S3 2.
# Sums: S0 = 3, S1 = 5, S2 = 5, S3 = 5. The centre is S0.
# S1 inserts d after c: a new slot at the end. S2 inserts x before a: a new slot at the start.
# S3 pairs x with b (one substitution is cheaper than a deletion and an insertion).
#   slot  0 1 2 3 4
#   S0    * a b c *
#   S1    * a b c d
#   S2    x a b c *
#   S3    * a x c *
# Columns that differ: 0 (x against three nulls: 3 pairs), 2 (x against three b: 3 pairs), 4 (d against three nulls: 3 pairs).


def test_hand_case_network():
    net = StarAligner().build(texts(*HAND))
    assert net.order[0] == 0
    assert net.pretty() == "\n".join([
        "* a b c *",
        "* a b c d",
        "x a b c *",
        "* a x c *",
    ])


def test_hand_case_sum_of_pairs_is_nine():
    net = StarAligner().build(texts(*HAND))
    assert sum_of_pairs(net) == 9
    # pairwise, from the table above
    assert [induced(net, a, b) for a, b in itertools.combinations(range(4), 2)] == [1, 1, 1, 2, 2, 2]


def test_sum_of_pairs_counts_a_null_as_a_key_and_skips_two_nulls():
    net = Network(texts("a b", "a", "a"))
    net.seed(0)
    net.merge(1, [Step((0, 1), (0, 1)), Step((1, 1), (1, 2))])
    net.merge(2, [Step((0, 1), (0, 1)), Step((1, 1), (1, 2))])
    # slot 0: a, a, a -> 0 pairs. Slot 1: b, null, null -> 2 pairs; the null pair counts 0.
    assert sum_of_pairs(net) == 2


def test_sum_of_pairs_of_one_source_and_of_none_is_zero():
    assert sum_of_pairs(StarAligner().build(texts("a b"))) == 0
    assert sum_of_pairs(StarAligner().build([])) == 0


def test_two_sources_that_insert_the_same_word_at_the_same_place_share_a_slot():
    # Centre S0 "a b" (sums 2, 2, 2, 3, 3 would tie; S0 has the sum 2 and is first). S3 and S4 insert x between a and b.
    net = StarAligner().build(texts("a b", "a b", "a b", "a x b", "a x b"))
    assert net.order[0] == 0
    assert net.pretty() == "\n".join(["a * b", "a * b", "a * b", "a x b", "a x b"])


# ---- the defining property and the bound -------------------------------------------------------------

def test_the_centre_has_the_lowest_summed_distance():
    rng = random.Random(11)
    for _ in range(300):
        hyps = random_sources(rng)
        values = [[t.value for t in h.tokens] for h in hyps]
        sums = [sum(lev(a, b) for j, b in enumerate(values) if j != i) for i, a in enumerate(values)]
        net = StarAligner().build(hyps)
        assert sums[net.order[0]] == min(sums)


def test_definition_5_3_the_induced_distance_to_the_centre_is_the_edit_distance():
    rng = random.Random(12)
    for _ in range(1000):
        hyps = random_sources(rng)
        net = StarAligner(ZeroOne()).build(hyps)
        c = net.order[0]
        centre = [t.value for t in hyps[c].tokens]
        for s in net.order[1:]:
            other = [t.value for t in hyps[s].tokens]
            assert induced(net, c, s) == edit_counts(centre, other).errors == lev(centre, other)


def best_sum_of_pairs(seqs):
    """Lowest sum-of-pairs score of a multiple alignment of three sequences, by dynamic programming over the three
    prefix lengths. A column takes one token from each source in a non-empty subset; a null differs from a token."""
    a, b, c = seqs
    inf = float("inf")
    best = {(0, 0, 0): 0}
    moves = [m for m in itertools.product((0, 1), repeat=3) if any(m)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            for k in range(len(c) + 1):
                if (i, j, k) == (0, 0, 0):
                    continue
                low = inf
                for m in moves:
                    p = (i - m[0], j - m[1], k - m[2])
                    if min(p) < 0:
                        continue
                    col = [s[q - 1] if used else None for s, q, used in zip((a, b, c), (i, j, k), m)]
                    cost = sum(x != y for x, y in itertools.combinations(col, 2))
                    low = min(low, best[p] + cost)
                best[(i, j, k)] = low
    return best[(len(a), len(b), len(c))]


def test_theorem_5_3_the_star_is_within_two_k_minus_one_over_k_of_the_optimum():
    rng = random.Random(13)
    worst = 0.0
    for _ in range(400):
        seqs = [[rng.choice("abc") for _ in range(rng.randint(0, 4))] for _ in range(3)]
        star = sum_of_pairs(StarAligner().build([Hypothesis.of(s) for s in seqs]))
        optimum = best_sum_of_pairs(seqs)
        assert optimum <= star <= 2 * (3 - 1) / 3 * optimum
        if optimum:
            worst = max(worst, star / optimum)
    assert worst < 4 / 3 + 1e-9


def test_the_brute_force_optimum_on_a_hand_case():
    # a b / a / b: the best columns are (a, a, -) and (b, -, b): pairs (a,a) 0, (a,-) 1, (a,-) 1 ... = 2 + 2 = 4? No:
    # column 1 holds a, a, null: 2 differing pairs. Column 2 holds b, null, b: 2 differing pairs. Total 4.
    assert best_sum_of_pairs([["a", "b"], ["a"], ["b"]]) == 4
    assert best_sum_of_pairs([["a"], ["a"], ["a"]]) == 0
    assert best_sum_of_pairs([[], [], ["a"]]) == 2


# ---- the contract ------------------------------------------------------------------------------------

def test_every_source_token_is_in_one_cell_and_reads_back():
    rng = random.Random(14)
    for _ in range(500):
        hyps = random_sources(rng)
        net = StarAligner().build(hyps)
        assert sorted(net.order) == list(range(len(hyps)))
        for s, h in enumerate(hyps):
            read = [i for slot in net.slots for i in slot.cells[s]]
            assert read == list(range(len(h.tokens)))
        assert all(set(slot.cells) == set(range(len(hyps))) for slot in net.slots)
        assert all(any(slot.cells[s] for s in slot.cells) for slot in net.slots)  # no slot is null for all sources


def test_the_vote_of_a_star_rover_is_a_word_of_some_source():
    result = StarROVER().combine(["the cat sat", "the cat sad", "a cat sat", "the hat sat"])
    assert result.text == "the cat sat"


def test_no_sources_and_one_source_and_an_empty_centre():
    assert StarAligner().build([]).slots == []
    assert StarAligner().build(texts("a b")).pretty() == "a b"
    net = StarAligner().build(texts("", "a b", ""))
    assert net.order[0] == 0 and net.pretty() == "* *\na b\n* *"


def test_a_cost_is_used_for_the_alignment_with_the_centre():
    # S1 is "b" at the time of "a". With ZeroOne, b pairs with b (cost 1 for the deleted a). With TimeCost, b pairs with
    # a at 0.001 and the deleted b costs 1 (1.001 in all), against 2 for the other path.
    def source(*items):
        return Hypothesis.of([Token(w, s, e) for w, s, e in items])

    hyps = [source(("a", 0, 1), ("b", 1, 2)), source(("b", 0, 1)), source(("a", 0, 1), ("b", 1, 2))]
    assert StarAligner(TimeCost()).build(hyps).pretty() == "a b\nb *\na b"
    assert StarAligner().build(hyps).pretty() == "a b\n* b\na b"


def test_an_untimed_token_with_timecost_raises_a_clear_error():
    hyps = [Hypothesis.of([Token("a", 0, 1)]), Hypothesis.of([Token("a")]), Hypothesis.of([Token("a", 0, 1)])]
    with pytest.raises(ValueError, match="has no times"):
        StarAligner(TimeCost()).build(hyps)


def test_a_token_with_only_a_start_raises_the_same_error():
    hyps = [Hypothesis.of([Token("a", 0, 1)]), Hypothesis.of([Token("a", 0, None)]), Hypothesis.of([Token("a", 0, 1)])]
    with pytest.raises(ValueError, match=r"source 1, token 0 \('a'\) has no times"):
        StarAligner(TimeCost()).build(hyps)


def test_star_rover_passes_anchor_and_exact_cells_to_the_aligner():
    words = [str(random.Random(15).randrange(10**6) + i) for i in range(60)]
    hyps = [Hypothesis.of(s) for s in (words, words[:30] + words[40:], words[:10] + ["zz"] + words[10:])]
    assert StarROVER(anchor=3, exact_cells=100).align(hyps).approximate
    assert not StarROVER(anchor=3).align(hyps).approximate


def test_approximate_flag_follows_an_anchored_alignment():
    rng = random.Random(15)
    words = [str(rng.randrange(10**6)) for _ in range(60)]
    sources = [words, words[:30] + words[40:], words[:10] + ["zz"] + words[10:]]
    net = StarAligner(anchor=3, exact_cells=100).build([Hypothesis.of(s) for s in sources])
    assert net.approximate
    assert not StarAligner().build([Hypothesis.of(s) for s in sources]).approximate


# ---- refusals ----------------------------------------------------------------------------------------

class Merging(ZeroOne):
    span = 2

    def match(self, tokens, slot, net):
        return super().match(tokens, slot, net) if len(tokens) == 1 else None


def test_a_cost_with_span_over_one_is_refused():
    with pytest.raises(ValueError, match="span 1"):
        StarAligner(Merging())
    with pytest.raises(ValueError, match="span 1"):
        StarROVER(cost=Merging())


def test_bad_anchor_and_exact_cells_are_refused():
    with pytest.raises(ValueError, match="anchor must be"):
        StarAligner(anchor=-1)
    with pytest.raises(ValueError, match="exact_cells 1 or more"):
        StarAligner(exact_cells=0)


def test_star_rover_takes_no_order_and_no_aligner():
    with pytest.raises(TypeError, match="takes no order"):
        StarROVER(order="canonical")
    with pytest.raises(TypeError, match="takes no aligner"):
        StarROVER(aligner=ProgressiveAligner())


def test_star_rover_passes_the_other_arguments_to_rover():
    result = StarROVER(weights=[1.0, 1.0, 5.0]).combine(["a b", "a c", "a d"])
    assert result.text == "a d"
    assert isinstance(StarROVER().aligner, StarAligner)


# ---- determinism and order ---------------------------------------------------------------------------

SCRIPT = """
import random
from pyrover import Hypothesis, StarAligner, StarROVER

rng = random.Random(5)
for _ in range(60):
    hyps = [Hypothesis.of([rng.choice("abcd") for _ in range(rng.randint(0, 10))], weight=rng.choice([1, 2]))
            for _ in range(rng.randint(1, 6))]
    print(StarAligner().build(hyps).pretty())
    print(StarROVER().combine(hyps).text)
    print("--")
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT).stdout


def test_the_network_is_the_same_for_three_hash_seeds():
    outputs = [run(seed) for seed in (0, 1, 2)]
    assert outputs[0].count("--") == 60
    assert outputs[0] == outputs[1] == outputs[2]


def permuted(hyps, rng):
    order = list(range(len(hyps)))
    rng.shuffle(order)
    return [hyps[i] for i in order]


def test_a_permutation_keeps_the_centre_and_the_distance_of_every_source_to_it():
    rng = random.Random(16)
    for _ in range(300):
        hyps = random_sources(rng)
        again = permuted(hyps, rng)
        net, net2 = StarAligner().build(hyps), StarAligner().build(again)
        c, c2 = net.order[0], net2.order[0]
        assert [t.value for t in hyps[c].tokens] == [t.value for t in again[c2].tokens]
        assert sorted(induced(net, c, s) for s in net.order[1:]) == sorted(induced(net2, c2, s) for s in net2.order[1:])


def test_the_text_changes_under_a_permutation_in_some_cases_and_in_a_minority():
    # A permutation changes how the runs that the centre lacks share slots, and the first-supporter tie rule of the
    # vote follows caller order. The share is measured, and the bound is the measured value with a margin.
    rng = random.Random(17)
    changed = total = 0
    for _ in range(600):
        hyps = random_sources(rng)
        if len(hyps) < 3:
            continue
        total += 1
        changed += StarROVER().combine(hyps).text != StarROVER().combine(permuted(hyps, rng)).text
    assert 0 < changed < total // 10, (changed, total)  # measured: 8 of 398


def test_the_example_of_the_docs_page_prints_what_the_page_shows():
    assert_prints_its_comments(fenced(docs_section("algorithms/StarROVER.md", "Example"))[0])
    page = docs_section("algorithms/StarROVER.md", "A longer example")
    code = page.split("```python\n")[1].split("```")[0]
    shown = page.split("```text\n")[1].split("```")[0]
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(code, {})
    assert buffer.getvalue() == shown


def test_sum_of_pairs_reads_the_keys_of_the_network_and_not_the_values():
    # The key folds case. Slot 0 holds a, A, b: 2 differing pairs by key, 3 by value.
    net = Network(texts("a x", "A x", "b x"), key=lambda values: values[0].lower() if values else None)
    net.seed(0)
    for s in (1, 2):
        net.merge(s, [Step((0, 1), (0, 1)), Step((1, 2), (1, 2))])
    assert sum_of_pairs(net) == 2


def test_a_permutation_with_the_same_network_changes_the_text_through_the_tie_rule():
    sources = ["a", "f e d a e a c f", "f c b f e c b d", "f e f d", "a", "a a f e b e c d"]
    order = [3, 5, 4, 1, 2, 0]
    again = [sources[i] for i in order]

    def network(texts_):
        net = StarAligner().build(texts(*texts_))
        return sorted(tuple(tuple(net.values(j, s)) for j in range(len(net.slots))) for s in net.order)

    assert network(sources) == network(again)
    assert StarROVER().combine(sources).text == "f e d"
    assert StarROVER().combine(again).text == "f e c d"
