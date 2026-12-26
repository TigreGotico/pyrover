"""PriorityROVER of kheang2015, section 2.3, Algorithm 1 and Eq. 3 and 4, against hand arithmetic and a second calculation."""
from __future__ import annotations

import copy
import pickle
import random

import pytest

from pyrover import ROVER, Abstain, Hypothesis, MemberGaps, PriorityROVER, Token, describe


def scores(result):
    return [{c.key: c.score for c in d.candidates} for d in result.decisions]


def test_the_two_best_sources_win_against_three_that_agree():
    sources = ["k a t", "k a t", "k a d", "k a d", "k a d"]
    result = PriorityROVER(best=2).combine(sources)
    assert (ROVER()(sources), result.text) == ("k a d", "k a t")
    last = result.decisions[2]
    # the candidates keep the rank of the vote, and the score is that of the winner
    assert ([c.key for c in last.candidates], last.score, last.margin) == (["d", "t"], 0.4, pytest.approx(-0.2))
    assert [d.flags for d in result.decisions] == [set(), set(), {"priority_choice"}]


def test_best_sources_that_do_not_agree_leave_the_slot_to_the_vote():
    assert PriorityROVER(best=2)(["k a t", "k a d", "k a d"]) == "k a d"
    assert PriorityROVER(best=3)(["k a t", "k a t", "k a d", "k a d", "k a d"]) == "k a d"


def test_the_null_of_the_best_sources_wins_too():
    sources = ["k a", "k a", "k a s", "k a s", "k a s"]
    assert (ROVER()(sources), PriorityROVER(best=2)(sources)) == ("k a s", "k a")


def test_one_best_source_has_no_priority():
    sources = ["t", "d", "d"]
    assert PriorityROVER(best=1)(sources) == ROVER()(sources) == "d"


def test_more_best_sources_than_sources_mean_all_sources():
    assert PriorityROVER(best=5)(["d", "t", "t"]) == "t"
    assert PriorityROVER(best=5)(["t"]) == "t"
    assert PriorityROVER()([]) == ""


@pytest.mark.parametrize("mode, first, last", [
    # slot 1: b (.5 / 3 + .5 * .9) and p (.5 * 2 / 3 + .5 * C), C the mean .25 or the maximum .3 of .3 and .2
    # slot 3: t (.5 * 2 / 3 + .5 * C), C the mean .6 or the maximum .9 of .9 and .3, and d (.5 / 3 + .5 * .2)
    ("avg", {"b": 0.6166666667, "p": 0.4583333333}, {"t": 0.6333333333, "d": 0.2666666667}),
    ("max", {"b": 0.6166666667, "p": 0.4833333333}, {"t": 0.7833333333, "d": 0.2666666667}),
])
def test_equations_3_and_4_by_hand(mode, first, last):
    result = PriorityROVER(best=2, alpha=0.5, confidences=[0.9, 0.3, 0.2], mode=mode).combine(["b a t", "p a t", "p a d"])
    found = scores(result)
    assert (found[0], found[2]) == (pytest.approx(first), pytest.approx(last))
    assert result.text == "b a t"


def test_a_null_has_the_confidence_of_its_source():
    # slot 2: null of source 0 (.5 / 3 + .5 * .9 = .6167), "s" of the others (.5 * 2 / 3 + .5 * .25 = .4583)
    result = PriorityROVER(best=2, alpha=0.5, confidences=[0.9, 0.3, 0.2]).combine(["a", "a s", "a s"])
    assert scores(result)[1] == pytest.approx({None: 0.6166666667, "s": 0.4583333333})
    assert result.text == "a"


def test_the_confidences_of_the_tokens_have_no_effect():
    said = [Hypothesis((Token("a", conf=0.0),)), Hypothesis((Token("b", conf=1.0),))]
    assert scores(PriorityROVER(best=2, alpha=0, confidences=[0.6, 0.5]).combine(said)) == [{"a": 0.6, "b": 0.5}]


def test_a_source_weight_counts_in_the_share_and_in_the_mean():
    # a: .5 * 3 / 4 + .5 * (1 * .2 + 2 * .5) / 3; b: .5 / 4 + .5 * .8
    result = PriorityROVER(alpha=0.5, confidences=[0.2, 0.8, 0.5], weights=[1, 1, 2]).combine(["a", "b", "a"])
    assert scores(result) == [pytest.approx({"a": 0.575, "b": 0.525})]


def algorithm_1(slot, best, alpha, conf, mode):
    """The phoneme of one bin: `slot` has one phoneme or None for each model."""
    if best > 1 and len(set(slot[:best])) == 1:
        return {slot[0]}
    points = {}
    for ph in set(slot):
        models = [m for m, said in enumerate(slot) if said == ph]
        given = [conf[m] for m in models]
        c = max(given) if mode == "max" else sum(given) / len(given)
        points[ph] = alpha * len(models) / len(slot) + (1 - alpha) * c
    return {ph for ph, x in points.items() if x > max(points.values()) - 1e-9}


def test_random_votes_equal_algorithm_1():
    rng, priority = random.Random(5), 0
    for _ in range(400):
        n = rng.randint(2, 6)
        sources = [" ".join(rng.choices("abc", k=rng.randint(1, 5))) for _ in range(n)]
        best, alpha, mode = rng.randint(1, n), rng.choice([0, 0.5, 1]), rng.choice(["avg", "max"])
        conf = [rng.randint(0, 10) / 10 for _ in range(n)]
        result = PriorityROVER(best, alpha, conf, mode).combine(sources)
        words = [s.split() for s in sources]
        for slot, d in zip(result.network.slots, result.decisions):
            bin_ = [words[s][slot.cells[s][0]] if slot.cells[s] else None for s in range(n)]
            assert d.key in algorithm_1(bin_, best, alpha, conf, mode)
            priority += "priority_choice" in d.flags
    assert priority > 20


def test_a_source_in_a_member_gap_does_not_agree():
    # Source 0 has no word after "a": its nulls are a gap, so the two best sources do not agree in those slots.
    sources = ["a", "a", "a b c d e f g", "a b c d e f g", "a b c d e f g"]
    assert PriorityROVER(best=2)(sources) == "a"
    assert PriorityROVER(best=2, gaps=MemberGaps())(sources) == "a b c d e f g"


def test_a_policy_that_changes_the_words_removes_the_flag():
    sources = ["t", "t", "d", "d", "d"]
    assert PriorityROVER().combine(sources).decisions[0].flags == {"priority_choice"}
    result = PriorityROVER(policies=[Abstain(min_agreement=0.7)]).combine(sources)
    assert (result.text, result.decisions[0].flags) == ("<?>", {"abstained"})


def test_a_copy_a_pickle_and_the_settings():
    rover = PriorityROVER(3, 0.5, [0.6, 0.5, 0.4], "max")
    sources = ["a", "b", "b"]
    assert copy.deepcopy(rover)(sources) == pickle.loads(pickle.dumps(rover))(sources) == rover(sources)
    settings = describe(rover)["settings"]
    voter = settings["voter"]["settings"]
    assert (settings["best"], voter["alpha"], voter["confidences"], voter["mode"]) == (3, 0.5, [0.6, 0.5, 0.4], "max")


@pytest.mark.parametrize("make, error, text", [
    (lambda: PriorityROVER(voter=None), TypeError, "sets its own voter"),
    (lambda: PriorityROVER(0), ValueError, "best must be an integer of at least 1, got 0"),
    (lambda: PriorityROVER(True), ValueError, "best must be"),
    (lambda: PriorityROVER(2.0), ValueError, "best must be"),
    (lambda: PriorityROVER(alpha=0.5), ValueError, "alpha below 1 needs confidences: give one number for each source"),
    (lambda: PriorityROVER(alpha=2, confidences=[1]), ValueError, r"alpha must be in \[0, 1\]"),
    (lambda: PriorityROVER(alpha=2), ValueError, r"alpha must be in \[0, 1\]"),
    (lambda: PriorityROVER(confidences=[1, float("nan")]), ValueError, "confidences must be finite numbers"),
    (lambda: PriorityROVER(mode="share"), ValueError, "mode must be 'avg' or 'max', got 'share'"),
    (lambda: PriorityROVER(confidences=[1, 1])(["a"]), ValueError, "2 confidences for 1 sources"),
])
def test_wrong_use(make, error, text):
    with pytest.raises(error, match=text):
        make()
