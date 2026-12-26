"""HRRASA of li2020, section 2.3, Eq. 2 to 7, against hand arithmetic and a second calculation."""
from __future__ import annotations

import copy
import math
import pickle
import random

import pytest

from pyrover import HRRASA, RASA, Hypothesis, HybridSelect, describe
from pyrover.metrics import gleu

CHI = {1: 5.02388618731489, 2: 7.3777589082278725, 3: 9.348403604496147, 4: 11.143286781877796, 5: 12.83250199403003, 6: 14.44937533544792}  # scipy.stats.chi2.isf(0.025, n)
VEC = {"p": (1.0, 0.0), "q": (0.8, 0.6), "r": (0.0, 1.0), "s": (0.6, 0.8), "z": (0.0, 0.0)}


def embed(h):
    return VEC[h.tokens[0].value]


def item(*pairs):
    return [Hypothesis.of(v, source=w) for w, v in (p.split(":") for p in pairs)]


# question 1: w1 (1, 0), w2 (.8, .6), w3 (0, 1); question 2: w1 (0, 1), w2 (.6, .8)
ITEMS = [item("w1:p", "w2:q", "w3:r"), item("w1:r", "w2:s")]


def test_the_first_iteration_by_hand():
    # Squared distances of the vectors, all of length 1: pq .4, pr 2, qr .8, rs .4.
    # gamma of question 1: p (e^-.4 + e^-2) / 2 = .402828, q (e^-.4 + e^-.8) / 2 = .559825, r (e^-2 + e^-.8) / 2 = .292332
    # gamma of question 2: e^-.4 = .670320 for both. The means are (.6, .53333) and (.3, .9).
    #   w1: .444444 / .402828 + .1 / .670320 = 1.252493, w2: .044444 / .559825 + .149182 = .228572, w3: .577778 / .292332 = 1.976444
    h = HRRASA(embed, by="source", max_iter=1, embedding_share=1).fit(ITEMS)
    assert (h.iterations, h.converged) == (1, False)
    assert h.reliabilities == pytest.approx({"w1": 7.3777589 / 1.252493, "w2": 7.3777589 / 0.228572, "w3": 5.0238862 / 1.976444}, rel=1e-5)


def test_the_scores_by_hand():
    # Equal vectors of (1, 0) and one (0, 1), reliabilities 1. No word is shared between "p" and "r", and "p" equals "p".
    # gamma: p (1 + e^-2) / 2 in the embedding, 1 / 2 in the words; r e^-2 and 0.
    e2 = math.exp(-2)
    p, r = 0.5 * (1 + e2) / 2 + 0.25, 0.5 * e2
    x, y = 2 * p / (2 * p + r), r / (2 * p + r)
    size = x * x + y * y
    want_p = math.exp(-((1 - x) ** 2 + y * y) / size) + p
    want_r = math.exp(-(x * x + (1 - y) ** 2) / size) + r
    scores = HRRASA(embed, [1, 1, 1]).combine(["p", "p", "r"]).scores
    assert scores == pytest.approx((want_p, want_p, want_r), rel=1e-12)


def second_calculation(items, share, rounds):
    """Eq. 2 to 6 as plain loops on `(worker, answer)` pairs, with the arithmetic mean first."""
    def kernel(a, b):
        return math.exp(-sum((x - y) ** 2 for x, y in zip(a, b)) / (sum(x * x for x in a) * sum(y * y for y in b)))

    def grams(words):
        return [tuple(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(i + 4, len(words)) + 1)]

    def words_alike(a, b):
        a, b = grams(a), grams(b)
        left, hits = list(b), 0
        for g in a:
            if g in left:
                left.remove(g)
                hits += 1
        return min(hits / len(a), hits / len(b))

    vectors = [[bag(text) for _, text in it] for it in items]
    gammas = []
    for it, vs in zip(items, vectors):
        row = []
        for i in range(len(it)):
            others = [j for j in range(len(it)) if j != i]
            near = sum(kernel(vs[i], vs[j]) for j in others) / len(others)
            alike = sum(words_alike(it[i][1].split(), it[j][1].split()) for j in others) / len(others)
            row.append(share * near + (1 - share) * alike)
        gammas.append(row)
    mean = [[sum(c) / len(vs) for c in zip(*vs)] for vs in vectors]
    for _ in range(rounds):
        beta = {}
        for w in {w for it in items for w, _ in it}:
            mine = [(j, i) for j, it in enumerate(items) for i, (v, _) in enumerate(it) if v == w]
            total = sum(sum((x - y) ** 2 for x, y in zip(vectors[j][i], mean[j])) / gammas[j][i] for j, i in mine)
            beta[w] = CHI[len(mine)] / max(total, 1e-5)
        mean = []
        for it, vs, gs in zip(items, vectors, gammas):
            ws = [g * beta[w] for g, (w, _) in zip(gs, it)]
            mean.append([sum(a * x for a, x in zip(ws, c)) / sum(ws) for c in zip(*vs)])
    scores = [[beta[w] * kernel(v, m) + g for (w, _), v, g in zip(it, vs, gs)] for it, vs, gs, m in zip(items, vectors, gammas, mean)]
    return beta, scores


def bag(text):
    words = text.split() if isinstance(text, str) else [t.value for t in text.tokens]
    return [1.0 + words.count(c) for c in "abcd"]  # never the zero vector


def test_random_fits_and_scores_equal_the_second_calculation():
    rng, checked = random.Random(3), 0
    for _ in range(60):
        items = [
            [(w, " ".join(rng.choices("abcd", k=rng.randint(1, 6)))) for w in rng.sample("uvwxyz", rng.randint(2, 5))]
            for _ in range(rng.randint(1, 6))
        ]
        share, rounds = rng.choice([0.3, 0.5, 1]), rng.randint(1, 4)
        beta, scores = second_calculation(items, share, rounds)
        sources = [[Hypothesis.of(text, source=w) for w, text in it] for it in items]
        h = HRRASA(bag, by="source", embedding_share=share, max_iter=rounds, tol=0).fit(sources)
        if h.iterations < rounds:  # the estimates did not move any more
            continue
        checked += 1
        assert h.reliabilities == pytest.approx(beta, rel=1e-6)
        for it, want in zip(sources, scores):
            assert h.combine(it).scores == pytest.approx(want, rel=1e-6)
    assert checked > 50


def test_equal_local_reliabilities_give_the_reliabilities_of_rasa():
    # With the word similarity alone and a constant similarity of 1, each gamma is 1.
    kwargs = {"by": "source", "max_iter": 3}
    ours = HRRASA(embed, embedding_share=0, similarity=lambda a, b: 1, **kwargs).fit(ITEMS)
    assert ours.reliabilities == RASA(embed, **kwargs).fit(ITEMS).reliabilities


def test_the_agreement_inside_an_item_decides_between_equal_workers():
    assert HRRASA(embed, [1, 1, 1])(["r", "p", "p"]) == "p"


def test_the_similarity_gets_the_token_values_of_each_ordered_pair():
    calls = []
    HRRASA(lambda h: [1.0], [1, 1], similarity=lambda a, b: calls.append((a, b)) or 0.5)(["a b", "c"])
    assert calls == [(["a", "b"], ["c"]), (["c"], ["a", "b"])]


def test_an_item_with_one_answer_has_the_local_reliability_one():
    assert HRRASA(embed, [3]).combine(["p"]).scores == (4.0,)


def test_a_zero_vector():
    # Against another vector the kernel is 0, against a zero vector 1. The words share nothing.
    h = HRRASA(embed, [1, 1], floor=1e-3)
    assert h._local([Hypothesis.of("z"), Hypothesis.of("p")], [[0.0, 0.0], [1.0, 0.0]]) == [1e-3, 1e-3]
    assert HRRASA(embed, [1, 1]).combine(["z", "z"]).scores == (2.0, 2.0)


def test_the_length_of_the_vectors_changes_the_scores():
    # The mean of (1, 0) and (0, 1) times k is k (.5, .5): the exponent is .5 k^2 / (k^2 .5 k^2) = 1 / k^2, and between
    # the answers 2 k^2 / k^4 = 2 / k^2.
    for k in (1, 10):
        h = HRRASA(lambda h: [k * x for x in embed(h)], [1, 1], embedding_share=1)
        assert h.combine(["p", "r"]).scores == pytest.approx([math.exp(-1 / k**2) + math.exp(-2 / k**2)] * 2)


def test_the_order_of_the_items_and_of_the_sources_does_not_change_the_fit():
    first = HRRASA(embed, by="source").fit(ITEMS)
    second = HRRASA(embed, by="source").fit([row[::-1] for row in ITEMS[::-1]])
    assert first.reliabilities == pytest.approx(second.reliabilities, rel=1e-12)


def test_a_copy_a_pickle_and_the_settings():
    h = HRRASA(bag).fit([["a b", "a c", "d"]] * 3)
    want = h.combine(["a b", "a c", "d"]).scores
    assert copy.deepcopy(h).combine(["a b", "a c", "d"]).scores == pickle.loads(pickle.dumps(h)).combine(["a b", "a c", "d"]).scores == want
    settings = describe(h)["settings"]
    assert (settings["embedding_share"], settings["similarity"]) == (0.5, "pyrover.metrics.gleu")


def test_hybrid_select_takes_a_fitted_hrrasa():
    h = HRRASA(bag).fit([["a b", "a c", "d"]] * 3)
    assert HybridSelect(select=h, min_agreement=1)(["a b", "a c", "d"]) == h(["a b", "a c", "d"])


@pytest.mark.parametrize("make, error, text", [
    (lambda: HRRASA(embed)(["p", "q"]), ValueError, r"call fit\(\) first or give reliabilities"),
    (lambda: HRRASA(embed, weights=[1, 2]), TypeError, "HRRASA takes no weights: the reliabilities are the weights"),
    (lambda: HRRASA(embed, [1, 1]).combine(["p", "q"], [1, 2]), TypeError, "HRRASA takes no weights"),
    (lambda: HRRASA(embed, embedding_share=1.1), ValueError, "embedding_share must be a number from 0 to 1, got 1.1"),
    (lambda: HRRASA(embed, embedding_share=math.nan), ValueError, "embedding_share must be"),
    (lambda: HRRASA(embed, [1, 1], similarity=lambda a, b: 2)(["p", "q"]), ValueError, "similarity must give a number from 0 to 1, got 2"),
    (lambda: HRRASA(embed, [1, 1], similarity=lambda a, b: None)(["p", "q"]), ValueError, "similarity must give"),
])
def test_wrong_use(make, error, text):
    with pytest.raises(error, match=text):
        make()


@pytest.mark.parametrize("a, b, want", [
    ("a b c", "a b d", 0.5),  # a, b, "a b" of the 6 runs of each
    ("a a a", "a", 1 / 6),  # one "a" of the 6 runs a a a, "a a" "a a", "a a a"
    ("a b c d e", "a b c d e", 1.0),
    ("a b c d e", "a b c d", 10 / 14),  # 4 + 3 + 2 + 1 of 5 + 4 + 3 + 2 runs: no run has 5 tokens
    ("a", "b", 0.0),
    ("", "", 1.0),
    ("", "a", 0.0),
])
def test_gleu_by_hand(a, b, want):
    assert gleu(a.split(), b.split()) == gleu(b.split(), a.split()) == pytest.approx(want, rel=1e-15)


def test_gleu_takes_token_values_of_any_hashable_type():
    assert gleu([1, (2, 3)], (1, (2, 3))) == 1.0
