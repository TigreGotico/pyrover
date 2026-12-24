"""MBRDecoding against the example of the paper, hand arithmetic and the lattice code of Xu et al. 2011, Fig. 4 to 6."""
from __future__ import annotations

import math
import random
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

from pyrover import ROVER, Hypothesis, MBRAligner, MBRDecoding, MBRSelect, NBestList, NBestROVER, Token
from pyrover.voting import FrequencyVoter

FIG1 = ["a b c", "a d x", "a d y"]  # Fig. 1, p. 4, with the probabilities 0.4, 0.3 and 0.3


def distance(a, b):
    """The edit distance of Eq. 7 and 8."""
    table = {}
    for q in range(len(a) + 1):
        for r in range(len(b) + 1):
            options = [0] if q == r == 0 else []
            if q:
                options.append(table[q - 1, r] + 1)
            if r:
                options.append(table[q, r - 1] + 1)
            if q and r:
                options.append(table[q - 1, r - 1] + (a[q - 1] != b[r - 1]))
            table[q, r] = min(options)
    return table[len(a), len(b)]


def risk(words, sources, weights):
    """Eq. 14 for systems with one word sequence each."""
    return Fraction(sum(w * distance(words, s) for w, s in zip(weights, sources)), sum(weights))


def test_the_example_of_the_paper():
    result = MBRDecoding().combine(FIG1, weights=[4, 3, 3])
    assert result.text == "a d c"
    assert [d.score for d in result.decisions] == pytest.approx([1.0, 0.6, 0.4])
    assert MBRSelect()(FIG1, weights=[4, 3, 3]) == "a d x"
    # the expected word errors of Fig. 1 (b)
    risks = [float(risk(text.split(), [t.split() for t in FIG1], [4, 3, 3])) for text in (*FIG1, "a d c")]
    assert risks == [1.2, 1.1, 1.1, 1.0]


# --- a second implementation: the lattice code of the paper, line by line ------------------------

EPS = "<eps>"
DELTA = Fraction(1, 10000)  # section 8.1, p. 17


def lattice(paths):
    """The number of nodes and the arcs (start node, end node, word, likelihood) of a list of (words, probability). The
    paths share the start node 1 and the last node."""
    size = 2 + sum(max(len(words), 1) - 1 for words, _ in paths)
    arcs, node = [], 1
    for words, p in paths:
        words, start = words or [EPS], 1
        for i, word in enumerate(words):
            if i == len(words) - 1:
                end = size
            else:
                node += 1
                end = node
            arcs.append((start, end, word, p if i == 0 else Fraction(1)))
            start = end
    return size, arcs


def edit(a, b):
    return int(a != b)


def acc_stats(size, arcs, R):
    """Fig. 4 and 5: the approximate edit distance, and gamma(q, s)."""
    Q, r = len(R), [None, *R]
    pre = defaultdict(list)
    for arc in arcs:
        pre[arc[1]].append(arc)
    alpha, dist = {1: Fraction(1)}, defaultdict(Fraction)

    def of_arc(arc):
        s, _, w, _ = arc
        costs, back = [dist[s, 0] + edit(w, EPS) + DELTA], [None]
        for q in range(1, Q + 1):
            lines = [dist[s, q - 1] + edit(w, r[q]), dist[s, q] + edit(w, EPS) + DELTA, costs[q - 1] + edit(EPS, r[q])]
            costs.append(min(lines))
            back.append(1 + lines.index(min(lines)))
        return costs, back

    for q in range(1, Q + 1):
        dist[1, q] = dist[1, q - 1] + edit(EPS, r[q])
    for n in range(2, size + 1):
        alpha[n] = sum(alpha[s] * p for s, _, _, p in pre[n])
        for arc in pre[n]:
            costs, _ = of_arc(arc)
            for q in range(Q + 1):
                dist[n, q] += alpha[arc[0]] * arc[3] / alpha[n] * costs[q]
    gamma, beta = defaultdict(Fraction), defaultdict(Fraction)
    beta[size, Q] = Fraction(1)
    for n in range(size, 1, -1):
        for arc in pre[n]:
            s, _, w, p = arc
            _, back = of_arc(arc)
            beta_arc = defaultdict(Fraction)
            for q in range(Q, 0, -1):
                beta_arc[q] += alpha[s] * p / alpha[n] * beta[n, q]
                if back[q] == 1:
                    beta[s, q - 1] += beta_arc[q]
                    gamma[q, w] += beta_arc[q]
                elif back[q] == 2:
                    beta[s, q] += beta_arc[q]
                else:
                    beta_arc[q - 1] += beta_arc[q]
                    gamma[q, EPS] += beta_arc[q]
            beta[s, 0] += beta_arc[0] + alpha[s] * p / alpha[n] * beta[n, 0]
    beta_arc = defaultdict(Fraction)
    for q in range(Q, 0, -1):
        beta_arc[q] += beta[1, q]
        beta_arc[q - 1] += beta_arc[q]
        gamma[q, EPS] += beta_arc[q]
    for q in range(1, Q + 1):
        assert sum(x for (at, _), x in gamma.items() if at == q) == 1  # line 35
    return dist[size, Q], gamma


def mbr_decode(systems, lambdas, start):
    """Fig. 6 with Eq. 15: the words of each round, and the statistics of the last one, one dict for each position."""
    lattices = [lattice(paths) for paths in systems]
    rounds = [list(start)]
    while True:
        R = [EPS]
        for w in rounds[-1]:
            R += [w, EPS]
        gamma = [defaultdict(Fraction) for _ in R]
        for weight, (size, arcs) in zip(lambdas, lattices):
            for (q, s), x in acc_stats(size, arcs, R)[1].items():
                gamma[q - 1][s] += Fraction(weight, sum(lambdas)) * x
        best = [max(row, key=row.get) for row in gamma]
        if sum(row[now] - row[new] for row, now, new in zip(gamma, R, best)) == 0:
            return rounds, gamma
        rounds.append([w for w in best if w != EPS])


def invented(rng, sources, vocabulary="abcd", length=7):
    truth = [rng.choice(vocabulary) for _ in range(rng.randint(0, length))]
    out = []
    for _ in range(sources):
        words = []
        for w in truth:
            draw = rng.random()
            if draw > 0.15:
                words.append(w if draw > 0.35 else rng.choice(vocabulary))
            while rng.random() < 0.15:
                words.append(rng.choice(vocabulary))
        out.append(words)
    return out


def weights_without_ties(rng, n):
    """No two groups of sources have the same sum."""
    while True:
        weights = [rng.randint(1000, 9000) for _ in range(n)]
        if len({sum(group) for size in range(n + 1) for group in combinations(weights, size)}) == 2**n:
            return weights


def rounds_of_both(sources, weights):
    """The words of each round of the lattice code, after a comparison of its last round with the class."""
    rounds, gamma = mbr_decode([[(s, Fraction(1))] for s in sources], weights, sources[weights.index(max(weights))])
    result = MBRDecoding().combine(sources, weights)
    assert result.values == rounds[-1]
    # the slots of the class are the positions of R in order, and the slots of the tokens that take no position
    shares = [{c.key: c.score for c in d.candidates} for d in result.decisions]
    at = 0
    for row in gamma:
        row = {None if s == EPS else s: float(x) for s, x in row.items() if x}
        if row != {None: 1.0}:
            while shares[at] != pytest.approx(row):
                assert result.decisions[at].key is None
                at += 1
            at += 1
    risks = [risk(r, sources, weights) for r in rounds]
    assert all(b < a for a, b in zip(risks, risks[1:]))
    return rounds


@pytest.mark.parametrize("cases", [60, pytest.param(300, marks=pytest.mark.slow)])
def test_random_sources_against_the_lattice_code(cases):
    rng = random.Random(0)
    changed = 0
    for _ in range(cases):
        sources = invented(rng, rng.randint(1, 5))
        changed += len(rounds_of_both(sources, weights_without_ties(rng, len(sources)))) > 1
    assert changed > cases / 6


def test_one_gap_takes_one_word_in_each_round():
    sources = [["a"], ["a", "p", "q"], ["a", "p", "q"]]
    rounds = rounds_of_both(sources, [30, 21, 20])
    assert (len(rounds), rounds[-1]) == (3, ["a", "p", "q"])


def test_nbest_lists_against_the_lattice_code():
    rng = random.Random(1)
    for _ in range(100):
        systems, lists = [], []
        for _ in range(rng.randint(1, 3)):
            words = invented(rng, rng.randint(1, 4))
            counts = rng.sample(range(100, 999), len(words))
            systems.append([(w, Fraction(n, sum(counts))) for w, n in zip(words, counts)])
            lists.append(NBestList(words, [[math.log(n)] for n in counts]))
        weights = rng.sample(range(100, 999), len(systems))
        paths = [(weight * p, words) for weight, system in zip(weights, systems) for words, p in system]
        rounds, _ = mbr_decode(systems, weights, max(paths, key=lambda path: path[0])[1])
        assert MBRDecoding().combine(lists, weights).values == rounds[-1]


def test_the_order_of_the_sources_does_not_matter_without_a_tie():
    rng = random.Random(2)
    for _ in range(100):
        sources, weights = invented(rng, 4), weights_without_ties(rng, 4)
        order = rng.sample(range(4), 4)
        assert MBRDecoding()(sources, weights) == MBRDecoding()([sources[i] for i in order], [weights[i] for i in order])


def test_the_rounds_of_the_example_on_the_page():
    sources = [text.split() for text in ("so we met at noon", "we met noon today", "we met at noon today")]
    rounds, _ = mbr_decode([[(s, Fraction(1))] for s in sources], [1, 1, 1], sources[0])
    assert [" ".join(r) for r in rounds] == ["so we met at noon", "we met at noon today"]
    assert MBRDecoding().combine(sources).values == rounds[-1]
    assert (3 * risk(rounds[-1], sources, [1, 1, 1]), 3 * risk(ROVER().combine(sources).values, sources, [1, 1, 1])) == (3, 4)


def test_the_loop_can_stop_above_the_risk_of_the_best_source():
    texts = ["a b", "b", "a", "b"]
    decoded, selected = MBRDecoding()(texts), MBRSelect()(texts)
    assert (decoded, selected) == ("a b", "b")
    # by hand: "a b" has 0 + 1 + 1 + 1 edits, and "b" has 1 + 0 + 1 + 0
    risks = [risk(out.split(), [t.split() for t in texts], [1] * 4) for out in (decoded, selected)]
    assert risks == [Fraction(3, 4), Fraction(1, 2)]


def test_the_network_has_the_caller_order():
    # x and y have the weight 2 each: x is the first in the order of the caller, and y has the heaviest source
    result = MBRDecoding().combine(["x", "y", "x"], [1, 2, 1])
    assert result.network.order == (0, 1, 2)
    assert result.text == "x"


# --- by hand -------------------------------------------------------------------------------------


def test_a_word_enters_and_a_word_leaves():
    assert MBRDecoding()(["a b", "a c", "a c"], [3, 2, 2]) == "a c"  # c has 4 of 7
    assert MBRDecoding()(["a p", "a", "a"], [3, 2, 2]) == "a"


def test_a_token_that_takes_no_position_has_its_own_slot():
    result = MBRDecoding().combine(["a d", "a p q r d", "a d"])
    assert result.text == "a d"
    assert result.network.pretty().splitlines() == ["a * * * d", "a p q r d", "a * * * d"]


def test_every_token_is_in_the_network_once_and_the_risk_is_not_above_that_of_the_start():
    rng = random.Random(3)
    for _ in range(500):
        sources = invented(rng, rng.randint(1, 6), length=10)
        weights = [rng.randint(1, 3) for _ in sources]  # many ties
        result = MBRDecoding().combine(sources, weights)
        for s, words in enumerate(sources):
            assert [i for slot in result.network.slots for i in slot.cells[s]] == list(range(len(words)))
        start = sources[weights.index(max(weights))]
        assert risk(result.values, sources, weights) <= risk(start, sources, weights)


def test_a_tie_goes_to_the_first_source():
    assert MBRDecoding()(["a x", "a y"]) == "a x"
    assert MBRDecoding()(["a", "a y"]) == "a"
    assert MBRDecoding()(["a y", "a"]) == "a y"


def test_empty_sources():
    assert MBRDecoding()([]) == ""
    assert MBRDecoding()(["", ""]) == ""
    assert MBRDecoding()(["", "a", "a"]) == "a"


def test_the_output_has_the_times_of_its_sources():
    sources = [Hypothesis((Token("a", 0, 1), Token(w, 1, 2))) for w in "bcc"]
    assert [(t.value, t.start, t.end) for t in MBRDecoding().combine(sources).tokens] == [("a", 0, 1), ("c", 1, 2)]


def test_a_list_of_one_hypothesis_is_a_plain_source():
    lists = [NBestList([text], [[0.0]]) for text in FIG1]
    assert MBRDecoding(weights=[4, 3, 3])(lists) == MBRDecoding(weights=[4, 3, 3])(FIG1) == "a d c"


def test_the_aligner_in_other_classes():
    assert ROVER(aligner=MBRAligner())(FIG1, [4, 3, 3]) == "a d c"
    assert NBestROVER(aligner=MBRAligner())([NBestList(FIG1, [[math.log(w)] for w in (4, 3, 3)])]) == "a d c"


def test_what_the_class_refuses():
    for name in ("aligner", "order", "cost", "gaps"):
        with pytest.raises(TypeError, match=f"MBRDecoding takes no {name}"):
            MBRDecoding(**{name: None})
    with pytest.raises(TypeError, match="sets its own voter"):
        MBRDecoding(voter=FrequencyVoter())
    with pytest.raises(TypeError, match="1 of 2 sources are NBestList objects"):
        MBRDecoding()(["a", NBestList(["a"], [[0.0]])])


def test_the_loop_ends_on_a_nan_value():
    # A NaN object matches itself, as a key of a `dict` does. Sources (empty), n n, m n: the sum of the edit distances
    # is 3 for the sequence n, 3 for n n, 3 for m n and 4 for the empty one, so no sequence is below 3.
    # A process of its own: a loop that does not end must not stop the test run.
    code = """
from pyrover import MBRDecoding, Token
m, n = float("nan"), float("nan")
out = [t.value for t in MBRDecoding().combine([[], [Token(n), Token(n)], [Token(m), Token(n)]]).tokens]
assert out in ([n], [n, n], [m, n]), out  # `in` compares by identity or `==`
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30, cwd=Path(__file__).resolve().parent.parent)


def test_a_shared_nan_object_is_voted_as_any_value_is():
    # Position 1: a, a, a. Position 2: the NaN object twice, b once.
    nan = float("nan")
    result = MBRDecoding().combine([[Token("a"), Token(nan)], [Token("a"), Token(nan)], [Token("a"), Token("b")]])
    assert [t.value for t in result.tokens] == ["a", nan]
