"""RASA of li2019, section 3.3, against hand arithmetic and a second calculation."""
from __future__ import annotations

import copy
import math
import pickle
import random

import pytest

from pyrover import RASA, Hypothesis, HybridSelect, SequenceMajorityVoting, Token, describe
from pyrover.selection import _chi2_isf

# scipy 1.17.1, scipy.stats.chi2.isf(q, n), computed outside this repository
ISF_025 = {
    1: 5.02388618731489, 2: 7.3777589082278725, 3: 9.348403604496147, 4: 11.143286781877796, 5: 12.83250199403003,
    10: 20.48317735080739, 31: 48.23188959445198, 100: 129.5611971858366, 200: 241.05789550631093,
    999: 1088.4870677259353, 20000: 20393.883649999767,
}
ISF_005 = {1: 7.879438576622419, 2: 10.596634733096074, 5: 16.749602343639044, 100: 140.16948944231368}
ISF_45 = {1: 0.5706518620511883, 2: 1.597015392435543, 5: 4.727756586483848, 100: 101.11486743018091}

VEC = {"p": (1.0, 0.0), "q": (0.8, 0.6), "r": (0.0, 1.0), "s": (0.6, 0.8), "z": (0.0, 0.0)}


def embed(h):
    return VEC[h.tokens[0].value]


def item(*pairs):
    """`item("w1:p")` is one source `w1` whose answer has the vector of "p"."""
    return [Hypothesis.of(v, source=w) for w, v in (p.split(":") for p in pairs)]


# question 1: w1 (1, 0), w2 (.8, .6), w3 (0, 1); question 2: w1 (0, 1), w2 (.6, .8)
ITEMS = [item("w1:p", "w2:q", "w3:r"), item("w1:r", "w2:s")]


@pytest.mark.parametrize("q, table", [(0.025, ISF_025), (0.005, ISF_005), (0.45, ISF_45)])
def test_the_chi_square_quantile_is_the_scipy_value(q, table):
    for n, expected in table.items():
        assert _chi2_isf(q, n) == pytest.approx(expected, rel=1e-11), n


def test_the_chi_square_quantile_of_two_degrees_is_the_closed_form():
    # P(X > x) = exp(-x / 2) for n = 2
    for q in (0.025, 0.3, 0.5):
        assert _chi2_isf(q, 2) == pytest.approx(-2 * math.log(q), rel=1e-14)


def test_the_first_iteration_by_hand():
    # The means are (1.8, 1.6) / 3 = (.6, .53333) and (.6, 1.8) / 2 = (.3, .9). Squared distances:
    #   w1: .4^2 + .53333^2 = .44444 and .3^2 + .1^2 = .1 -> .54444
    #   w2: .2^2 + .06667^2 = .04444 and .3^2 + .1^2 = .1 -> .14444
    #   w3: .6^2 + .46667^2 = .57778
    # w1 and w2 have 2 answers (7.37776), w3 has 1 (5.02389): beta = 13.5510, 51.0768, 8.6952.
    rasa = RASA(embed, by="source", max_iter=1).fit(ITEMS)
    assert (rasa.iterations, rasa.converged) == (1, False)
    assert list(rasa.reliabilities) == ["w1", "w2", "w3"]
    assert rasa.reliabilities == pytest.approx({"w1": 7.3777589 / 0.5444444, "w2": 7.3777589 / 0.1444444, "w3": 5.0238862 / 0.5777778}, rel=1e-6)
    # `default`: one source with all 5 answers has the quantile 12.83250 and the distance 1.26667
    assert rasa.default == pytest.approx(12.8325020 / 1.2666667, rel=1e-6)
    # the estimate of question 1: (13.5510 + .8 * 51.0768, .6 * 51.0768 + 8.6952) / 73.3230 = (.74209, .53655), length .91574
    choice = rasa.combine(ITEMS[0])
    assert choice.scores == pytest.approx((0.74209 / 0.91574, (0.8 * 0.74209 + 0.6 * 0.53655) / 0.91574, 0.53655 / 0.91574), abs=1e-4)
    assert (choice.index, choice.text) == (1, "q")


def test_the_iteration_collapses_onto_one_source_and_the_floor_stops_it():
    # Each estimate moves to the answer of w2, so its distance goes to 0 and its reliability to quantile / floor.
    rasa = RASA(embed, by="source").fit(ITEMS)
    assert rasa.converged and rasa.iterations < 10
    assert rasa.reliabilities["w2"] == pytest.approx(ISF_025[2] / 1e-5)
    # Then the estimates are (.8, .6) and (.6, .8): w1 has .2^2 + .6^2 + .6^2 + .2^2 = .8, w3 has .8^2 + .4^2 = .8
    assert rasa.reliabilities["w1"] == pytest.approx(ISF_025[2] / 0.8, rel=1e-3)
    assert rasa.reliabilities["w3"] == pytest.approx(ISF_025[1] / 0.8, rel=1e-3)
    assert [rasa.combine(hyps).hypothesis.source for hyps in ITEMS] == ["w2", "w2"]
    lower = RASA(embed, by="source", floor=1e-9).fit(ITEMS)
    assert lower.reliabilities["w2"] == pytest.approx(ISF_025[2] / 1e-9)


def reference_fit(answers, alpha_quantiles, max_iter, tol, floor):
    """A second calculation of section 3.3 on (question, worker, vector) rows, one coordinate at a time."""
    questions = sorted({q for q, _, _ in answers})
    workers = sorted({w for _, w, _ in answers})
    dim = len(answers[0][2])
    beta = {w: 1.0 for w in workers}

    def truths():
        out = {}
        for q in questions:
            for d in range(dim):
                top = sum(beta[w] * v[d] for a, w, v in answers if a == q)
                out[q, d] = top / sum(beta[w] for a, w, _ in answers if a == q)
        return out

    truth = truths()
    for done in range(1, max_iter + 1):
        for w in workers:
            mine = [(q, v) for q, a, v in answers if a == w]
            square = sum((v[d] - truth[q, d]) ** 2 for q, v in mine for d in range(dim))
            beta[w] = alpha_quantiles[len(mine)] / (square if square > floor else floor)
        old, truth = truth, truths()
        if sum((truth[k] - old[k]) ** 2 for k in truth) <= tol:
            return beta, truth, done, True
    return beta, truth, max_iter, False


def test_a_slow_fit_runs_with_the_default_settings_until_it_converges():
    answers = [("w2:q", "w1:r", "w3:p"), ("w0:p", "w2:q", "w3:p"), ("w2:r", "w3:q", "w1:r")]
    rows = [(q, *pair.split(":")) for q, pairs in enumerate(answers) for pair in pairs]
    beta, _, iterations, converged = reference_fit([(q, w, VEC[v]) for q, w, v in rows], ISF_025, 1000, 1e-7, 1e-5)
    assert converged and iterations > 100
    rasa = RASA(embed, by="source").fit([item(*pairs) for pairs in answers])
    assert (rasa.iterations, rasa.converged) == (iterations, True)
    assert rasa.reliabilities == pytest.approx(beta, rel=1e-6)


def test_random_fits_equal_the_second_calculation():
    rng = random.Random(3)
    quantiles = {**ISF_025, 6: 14.449375335447922}  # scipy 1.17.1
    seen = {"converged": 0, "not": 0}
    for case in range(150):
        dim, workers = rng.randint(1, 4), [f"w{i}" for i in range(rng.randint(2, 5))]
        items, table, rows = [], {}, []
        for q in range(rng.randint(1, 6)):
            hyps = []
            for w in rng.sample(workers, rng.randint(1, len(workers))):
                name = f"{q}-{w}"
                table[name] = [rng.choice([0.0, 1.0, rng.gauss(0, 1)]) for _ in range(dim)]
                hyps.append(Hypothesis.of(name, source=w))
                rows.append((q, w, table[name]))
            items.append(hyps)
        max_iter = rng.choice([1, 2, 5, 1000])
        rasa = RASA(lambda h: table[h.tokens[0].value], by="source", max_iter=max_iter).fit(items)
        beta, truth, iterations, converged = reference_fit(rows, quantiles, max_iter, 1e-7, 1e-5)
        assert rasa.reliabilities == pytest.approx(beta, rel=1e-6), case
        assert (rasa.iterations, rasa.converged) == (iterations, converged), case
        seen["converged" if converged else "not"] += 1
        for q, hyps in enumerate(items):
            estimate = [truth[q, d] for d in range(dim)]
            for h, score in zip(hyps, rasa.combine(hyps).scores):
                v = table[h.tokens[0].value]
                size = math.sqrt(sum(x * x for x in v)) * math.sqrt(sum(x * x for x in estimate))
                cosine = sum(x * y for x, y in zip(v, estimate)) / size if size else 0.0
                assert score == pytest.approx(cosine, abs=1e-6), (case, q)
    assert min(seen.values()) > 20


def test_the_reliabilities_do_not_depend_on_the_order_of_the_items_or_of_the_sources():
    rng = random.Random(5)
    items = [item(*(f"w{w}:{rng.choice('pqrs')}" for w in rng.sample(range(6), 4))) for _ in range(30)]
    fitted = RASA(embed, by="source").fit(items)
    for _ in range(5):
        moved = [rng.sample(hyps, len(hyps)) for hyps in rng.sample(items, len(items))]
        again = RASA(embed, by="source").fit(moved)
        assert (again.reliabilities, again.default, again.iterations) == (fitted.reliabilities, fitted.default, fitted.iterations)


def test_by_index_is_by_source_with_the_same_source_at_each_index():
    items = [["p", "q", "r"], ["r", "s", "q"], ["q", "q", "p"]]
    by_index = RASA(embed, max_iter=3).fit(items)
    named = RASA(embed, by="source", max_iter=3).fit([item(*(f"{i}:{v}" for i, v in enumerate(row))) for row in items])
    assert by_index.reliabilities == tuple(named.reliabilities.values())
    assert by_index.default is None
    with pytest.raises(ValueError, match="item 1 has 2 sources, item 0 has 3"):
        RASA(embed).fit([["p", "q", "r"], ["p", "q"]])
    with pytest.raises(ValueError, match="3 reliabilities for 2 sources"):
        by_index.combine(["p", "q"])


def test_equal_reliabilities_are_sequence_majority_voting():
    texts = ["p", "q", "r", "s"]
    assert RASA(embed, [2, 2, 2, 2]).combine(texts).scores == pytest.approx(SequenceMajorityVoting(embed).combine(texts).scores)


def test_given_reliabilities_weigh_the_mean():
    # (3 * (1, 0) + (0, 1)) / 4 = (.75, .25), length .79057: cosines .94868 and .31623
    assert RASA(embed, [3, 1]).combine(["p", "r"]).scores == pytest.approx((0.948683, 0.316228), abs=1e-6)
    named = RASA(embed, {"a": 3}, by="source", default=1)
    assert named.combine(item("b:r", "a:p")).scores == pytest.approx((0.316228, 0.948683), abs=1e-6)


def test_a_source_with_no_learned_reliability():
    rasa = RASA(embed, by="source").fit(ITEMS)
    unknown = rasa.combine(item("new:p", "w3:r"))
    beta = {"new": rasa.default, "w3": rasa.reliabilities["w3"]}
    assert unknown.scores[0] == pytest.approx(beta["new"] / math.hypot(*beta.values()))
    with pytest.raises(ValueError, match="no reliability for the source 'b'"):
        RASA(embed, {"a": 1.0}, by="source").combine(item("a:p", "b:q"))


def test_an_item_with_one_answer_adds_an_answer_and_no_distance():
    # w1 has the distance .1 in item 1 (mean (.3, .9), as in the hand example) and 0 in item 2
    rasa = RASA(embed, by="source", max_iter=1).fit([item("w1:r", "w2:s"), item("w1:p")])
    assert rasa.reliabilities == pytest.approx({"w1": ISF_025[2] / 0.1, "w2": ISF_025[1] / 0.1})
    assert rasa.combine(item("w1:p")).scores == pytest.approx((1.0,))


def test_a_source_with_one_answer_can_win_against_two_sources_that_agree():
    # Item 1: x and y give (1, 0), n gives (0, 1). Items 2 to 4: x gives (2, 0) and y gives (0, 2).
    # The mean of item 1 is (2, 1) / 3: the squared distance is 2/9 for x and y, and 8/9 for n. The other items add 2 each.
    # beta: n 5.02389 / (8/9) = 5.652, x and y 11.14329 / (6 + 2/9) = 1.791, and 5.652 > 2 * 1.791.
    vectors = {"yes": (1, 0), "no": (0, 1), "left": (2, 0), "right": (0, 2)}
    items = [item("x:yes", "y:yes", "n:no")] + [item("x:left", "y:right")] * 3
    first = RASA(lambda h: vectors[h.tokens[0].value], by="source", max_iter=1).fit(items)
    assert first.reliabilities == pytest.approx({"n": ISF_025[1] * 9 / 8, "x": ISF_025[4] * 9 / 56, "y": ISF_025[4] * 9 / 56})
    assert first(items[0]) == "no"
    assert RASA(lambda h: vectors[h.tokens[0].value], by="source").fit(items)(items[0]) == "no"
    assert SequenceMajorityVoting(lambda h: vectors[h.tokens[0].value])(items[0]) == "yes"


def test_ties_go_to_the_first_source():
    rasa = RASA(embed, [1.0, 1.0, 1.0])
    assert rasa.combine(["p", "r", "p"]).index == 0  # both "p" have the same score
    assert RASA(embed, [1, 1]).combine(["p", "r"]).index == 0


def test_the_weight_of_a_hypothesis_breaks_a_tie_and_does_not_change_the_estimate():
    # the estimate is (.5, .5), which has the cosine sqrt(1/2) to (1, 0) and to (0, 1)
    tie = RASA(embed, [1, 1]).combine([Hypothesis.of("p"), Hypothesis.of("r", weight=2)])
    assert tie.index == 1 and tie.scores == pytest.approx((math.sqrt(0.5),) * 2)


def test_a_zero_vector():
    rasa = RASA(embed, by="source").fit([item("a:z", "b:p", "c:p"), item("a:z", "b:z")])
    chosen = rasa.combine(item("a:z", "b:p"))
    assert chosen.scores == pytest.approx((0.0, 1.0)) and chosen.text == "p"
    assert rasa.combine(item("a:z", "b:z")).scores == (0.0, 0.0)


def test_equal_answers_stay_at_the_floor():
    rasa = RASA(embed).fit([["p", "p"], ["q", "q"]])
    assert rasa.reliabilities == pytest.approx((ISF_025[2] / 1e-5,) * 2)
    assert (rasa.iterations, rasa.converged) == (1, True)


def test_the_tokenizer_and_the_normalizer_apply_in_the_fit_and_in_the_choice():
    seen = []

    def spy(h):
        seen.append([t.value for t in h.tokens])
        return (float(len(h.tokens)), 1.0)

    rasa = RASA(spy, tokenizer=list, normalizer=lambda t: Token(t.value.lower())).fit([["AB", "a"]])
    rasa.combine(["A", "BC"])
    assert seen == [["a", "b"], ["a"], ["a"], ["b", "c"]]


def test_no_weights():
    for make in (lambda: RASA(embed, weights=[1, 2]), lambda: RASA(embed, [1, 1]).combine(["p", "q"], weights=[1, 2])):
        with pytest.raises(TypeError, match="RASA takes no weights: the reliabilities are the weights"):
            make()


def test_a_choice_needs_a_fit():
    with pytest.raises(ValueError, match=r"call fit\(\) first or give reliabilities"):
        RASA(embed).combine(["p", "q"])


def test_the_items_of_a_fit_are_checked():
    for items, message in (
        ([], "hyps_list is empty"),
        ([[]], "item 0 has no source"),
        ([item("a:p"), []], "item 1 has no source"),
        ([item("a:p", "a:q")], "item 0 has 2 sources with the name 'a'"),
    ):
        with pytest.raises(ValueError, match=message):
            RASA(embed, by="source").fit(items)
    with pytest.raises(ValueError, match="the choice has 2 sources with the name 'a'"):
        RASA(embed, {"a": 1}, by="source").combine(item("a:p", "a:q"))
    with pytest.raises(TypeError):
        RASA(embed).fit(["pq"])


@pytest.mark.parametrize("error, kwargs", [
    (ValueError, {"by": "name"}),
    (TypeError, {"default": 1.0}),
    (TypeError, {"reliabilities": {"a": 1.0}}),
    (TypeError, {"reliabilities": [1.0], "by": "source"}),
    (ValueError, {"reliabilities": [1.0, 0.0]}),
    (ValueError, {"reliabilities": {"a": math.inf}, "by": "source"}),
    (ValueError, {"default": -1.0, "by": "source"}),
    (ValueError, {"alpha": 0}),
    (ValueError, {"alpha": 5e-324}),
    (ValueError, {"alpha": 1}),
    (ValueError, {"max_iter": 0}),
    (ValueError, {"max_iter": True}),
    (ValueError, {"tol": -1e-9}),
    (ValueError, {"floor": 0}),
])
def test_bad_arguments(error, kwargs):
    with pytest.raises(error):
        RASA(embed, **kwargs)


def test_alpha_sets_the_quantile():
    # the mean of (1, 0) and (0, 1) is .5 away from each, in squared distance; both workers have 1 answer
    assert RASA(embed, alpha=0.01, max_iter=1).fit([["p", "r"]]).reliabilities == pytest.approx((ISF_005[1] / 0.5,) * 2)


def test_a_copy_and_a_pickle_choose_as_the_original():
    rasa = RASA(embed, by="source").fit(ITEMS)
    for twin in (copy.copy(rasa), copy.deepcopy(rasa), pickle.loads(pickle.dumps(rasa))):
        assert (twin.reliabilities, twin.default) == (rasa.reliabilities, rasa.default)
        assert twin.combine(ITEMS[0]) == rasa.combine(ITEMS[0])
    twin = copy.deepcopy(rasa).fit(ITEMS[:1])
    assert set(twin.reliabilities) == {"w1", "w2", "w3"} and twin.reliabilities != rasa.reliabilities


def test_a_second_fit_replaces_the_first():
    assert RASA(embed, by="source").fit(ITEMS[:1]).fit(ITEMS).reliabilities == RASA(embed, by="source").fit(ITEMS).reliabilities


def test_hybrid_select_takes_a_fitted_rasa():
    rasa = RASA(embed, by="source").fit(ITEMS)
    assert HybridSelect(select=rasa, min_agreement=1).combine(ITEMS[0]).text == "q"


def test_describe_lists_the_settings():
    settings = describe(RASA(embed, by="source").fit(ITEMS))["settings"]
    assert settings["alpha"] == 0.05 and settings["floor"] == 1e-5 and settings["max_iter"] == 1000 and set(settings["reliabilities"]) == {"w1", "w2", "w3"}
