"""DawidSkeneROVER against the example of the paper, hand arithmetic and a second EM, written from Eq. 2.3 to 2.7."""
from __future__ import annotations

import json
import math
import random
from collections import Counter

import pytest

from pyrover import (
    ROVER, Abstain, DawidSkeneROVER, DawidSkeneVoter, Hypothesis, MemberGaps, PositionalAligner, describe,
)
from pyrover.dawid_skene import _em, _posterior

# Dawid and Skene 1979, Table 1 (p. 25): for each patient, the three answers of observer 1, then those of observers 2 to 5
TABLE_1 = """
111 1 1 1 1|333 4 3 3 4|112 2 1 2 2|222 3 1 2 1|222 3 2 2 2|222 3 3 2 2|122 2 1 1 1|333 3 4 3 3|222 2 2 2 3|232 2 2 2 3
444 4 4 4 4|222 3 3 4 3|111 1 1 1 1|222 3 2 1 2|121 1 1 1 1|111 2 1 1 1|111 1 1 1 1|111 1 1 1 1|222 2 2 2 1|222 1 3 2 2
222 2 2 2 2|222 2 2 2 1|222 3 2 2 2|221 2 2 2 2|111 1 1 1 1|111 1 1 1 1|232 2 2 2 2|111 1 1 1 1|111 1 1 1 1|112 1 1 2 1
111 1 1 1 1|333 3 2 3 3|111 1 1 1 1|222 2 2 2 2|222 3 2 3 2|433 4 3 4 3|221 2 2 3 2|232 3 2 3 3|333 3 4 3 2|111 1 1 1 1
111 1 1 1 1|121 2 1 1 1|232 2 2 2 2|121 1 1 1 1|222 2 2 2 2
""".strip().replace("\n", "|").split("|")

# Table 2 (p. 26): one row for each true response
TABLE_2 = {
    1: [(.89, .11, 0, 0), (.07, .88, .05, 0), (0, .34, .66, 0), (0, 0, .56, .44)],
    2: [(.78, .22, 0, 0), (.06, .84, .10, 0), (0, 0, 1, 0), (0, 0, 0, 1)],
    3: [(1, 0, 0, 0), (.12, .79, .09, 0), (0, .40, .20, .4), (0, 0, .67, .33)],
    4: [(.94, .06, 0, 0), (.05, .84, .11, 0), (0, 0, .80, .20), (0, 0, .33, .67)],
    5: [(1, 0, 0, 0), (.16, .74, .10, 0), (0, .21, .79, 0), (0, 0, .33, .67)],
}
# Table 4 (p. 27): the four patients with no probability of 1.0, and the class of each patient ("?" for those four)
UNSURE = {7: (.986, .014, 0, 0), 30: (.999, .001, 0, 0), 35: (0, .948, .052, 0), 38: (0, .021, .979, 0)}
CERTAIN = "142222?322" "4312111122" "222211211?" "1312?42?31" "11212"


def example(table):
    patterns = [tuple((k, answer) for k, answers in enumerate(row.split(), 1) for answer in answers) for row in table]
    assert len(patterns) == len(CERTAIN) == 45
    marginals, columns, _, _, converged, _ = _em(Counter(patterns), 1000, 1e-9)
    assert converged
    assert [marginals[j] for j in "1234"] == pytest.approx([.40, .42, .11, .07], abs=0.0051)
    return columns, [[_posterior(pattern, marginals, columns)[0].get(j, 0) for j in "1234"] for pattern in patterns]


TABLE_4 = [UNSURE.get(i) or [float(j == c) for j in "1234"] for i, c in enumerate(CERTAIN, 1)]


def test_the_printed_data_of_the_paper():
    """Table 1 as printed gives Table 4 to 0.005, and not to its three decimals: see the next test."""
    columns, posteriors = example(TABLE_1)
    for patient, (got, printed) in enumerate(zip(posteriors, TABLE_4), 1):
        assert got == pytest.approx(printed, abs=0.0051), patient
    # by hand: Table 4 has 18 patients in class 1, and observer 2 gives the answer 2 to three of them (7, 16 and 42)
    assert columns[2, "2"]["1"] == pytest.approx(3 / 18, abs=0.001)


def test_the_results_of_the_paper():
    """Table 2 has 0.22 where Table 1 gives 3/18, and 0.22 is 4/18. With one more answer 2 of observer 2 in class 1,
    all of Table 4 comes out. That Table 1 has a misprint is a conclusion of this test, not a statement of the paper.
    Patient 1 stands for any patient with the answer 1 everywhere: the result is the same."""
    columns, posteriors = example(["111 2 1 1 1", *TABLE_1[1:]])
    for patient, (got, printed) in enumerate(zip(posteriors, TABLE_4), 1):
        assert got == pytest.approx(printed, abs=0.00051), patient
    for k, table in TABLE_2.items():
        for j, printed in zip("1234", table):
            if (k, j) == (2, "2"):  # Table 2 contradicts Table 3 here, which has p_j times the error rate
                printed = [x / 0.42 for x in (.02, .27, .13, 0)]
            assert [columns[k, response].get(j, 0) for response in "1234"] == pytest.approx(printed, abs=0.016), (k, j)


# --- a second EM: dense tables, plain products ---------------------------------------------------


def second_em(answers, rounds):
    """`answers[i][k]` is the response of observer k to slot i, or "-" for no answer. `asked[k, j]` is the expected number
    of slots with the true label j that observer k answered."""
    labels = sorted({x for row in answers for x in row} - {"-"})
    observers, J = range(len(answers[0])), range(len(labels))
    n = [[[float(row[k] == x) for x in labels] for k in observers] for row in answers]
    T = [[sum(n_i[k][j] for k in observers) / sum(map(sum, n_i)) for j in J] for n_i in n]  # Eq. 3.1
    for _ in range(rounds):
        p = [sum(t[j] for t in T) / len(T) for j in J]  # Eq. 2.4
        pi, asked = {}, {}
        for k in observers:
            for j in J:
                asked[k, j] = sum(T[i][j] * n[i][k][x] for i in range(len(n)) for x in J)
                for x in J:  # Eq. 2.3
                    pi[k, j, x] = sum(T[i][j] * n[i][k][x] for i in range(len(n))) / asked[k, j] if asked[k, j] else 0.0
        joint = [[p[j] * math.prod(pi[k, j, x] ** n_i[k][x] for k in observers for x in J) for j in J] for n_i in n]
        T = [[x / sum(row) for x in row] for row in joint]  # Eq. 2.5
        log_likelihood = sum(math.log(sum(row)) for row in joint)  # Eq. 2.7
    return labels, p, pi, asked, log_likelihood


def second_vote(model, row, min_items):
    """The scores of a slot, and whether they are the vote shares.

    A pair (observer, label) has no data when the observer answered no slot with this true label, or fewer than
    `min_items` in expectation. The scores are the vote shares when an observer of the slot has no data for a label that
    the slot holds, or when no label is possible. A label that nobody gave is impossible when an observer of the slot
    has no data for it."""
    labels, p, pi, asked, _ = model
    answers = [(k, x) for k, x in enumerate(row) if x != "-"]
    given = [x for _, x in answers]

    def no_data(j):
        return any(asked[k, j] == 0 or asked[k, j] < min_items for k, _ in answers)

    joint = [
        0.0 if no_data(j) else p[j] * math.prod(pi[k, j, labels.index(x)] for k, x in answers) for j in range(len(labels))
    ]
    if any(no_data(labels.index(x)) for x in given) or not sum(joint):
        return [given.count(x) / len(given) for x in labels], True
    return [x / sum(joint) for x in joint], False


def invented_answers(rng, slots=60, observers=4, labels="abc", missing=0.0):
    out = []
    for _ in range(slots):
        truth = rng.choice(labels)
        row = [truth if rng.random() < 0.7 else rng.choice(labels) for _ in range(observers)]
        out.append(["-" if k and rng.random() < missing else x for k, x in enumerate(row)])
    return out


def items_of(answers):
    return [[[x] for x in row] for row in answers]


def assert_same_model(rover, answers, rounds):
    """The tables, and the vote on each slot. Returns the number of slots with the flag."""
    model = labels, p, pi, asked, log_likelihood = second_em(answers, rounds)
    by_index = rover.by == "index"
    names = range(len(answers[0])) if by_index else [f"w{k}" for k in range(len(answers[0]))]
    assert rover.iterations == rounds or rover.converged
    assert [rover.marginals.get(x, 0) for x in labels] == pytest.approx(p, abs=1e-9)
    assert rover.log_likelihood == pytest.approx(log_likelihood, rel=1e-9)
    for k, name in enumerate(names):
        for j, true in enumerate(labels):
            assert rover.row_items[name].get(true, 0) == pytest.approx(asked[k, j], abs=1e-9)
            has_data = asked[k, j] >= rover.min_items
            got = [rover.error_rates[name].get(true, {}).get(x, 0) for x in labels]
            assert got == pytest.approx([pi[k, j, x] * has_data for x in range(len(labels))], abs=1e-9)
    flagged = 0
    for row in answers:
        expected, shares = second_vote(model, row, rover.min_items)
        (decision,) = rover.combine([Hypothesis.of([x], source=f"w{k}") for k, x in enumerate(row) if x != "-"]).decisions
        scores = {c.key: c.score for c in decision.candidates}
        assert [scores.get(x, 0) for x in labels] == pytest.approx(expected, abs=1e-9)
        assert ("vote_shares" in decision.flags) == shares
        flagged += shares
    return flagged


@pytest.mark.parametrize("rounds", [1, 2, 7, 40])
def test_the_fit_and_the_vote_are_those_of_a_second_em(rounds):
    rng = random.Random(rounds)
    for _ in range(5):
        answers = invented_answers(rng, labels=rng.choice(["ab", "abc", "abcde"]))
        rover = DawidSkeneROVER(max_iter=rounds, tol=0.0).fit(items_of(answers))
        assert_same_model(rover, answers, rounds)


def named(row):
    return [Hypothesis.of([x], source=f"w{k}") for k, x in enumerate(row) if x != "-"]


@pytest.mark.parametrize("min_items", [0, 0.5, 3])
def test_observers_with_names_who_do_not_see_every_slot(min_items):
    flagged = 0
    for seed in range(30):
        answers = invented_answers(random.Random(seed), slots=10, missing=0.6)
        items = [named(row) for row in answers]
        for item in items[::2]:
            item.reverse()
        rover = DawidSkeneROVER(by="source", max_iter=12, tol=0.0, min_items=min_items).fit(items)
        assert list(rover.error_rates) == sorted({h.source for item in items for h in item})
        flagged += assert_same_model(rover, answers, 12)
    assert flagged < 300 and (flagged > 0 or min_items == 0)
    with pytest.raises(ValueError, match="no error rates for the source 'new'"):
        rover.combine([Hypothesis.of(["a"], source="new")])


# --- a source with no data for a key -------------------------------------------------------------

THREE = ["yyy"] * 9 + ["nnn"] * 9 + ["yny", "nyn", "yyn", "nny"]
SIX = ["y" * 6] * 9 + ["n" * 6] * 9 + ["y" * k + "n" + "y" * (5 - k) for k in range(6)] + ["n" * k + "y" + "n" * (5 - k) for k in range(6)]


@pytest.mark.parametrize("crowd, last, min_items, vote, expected", [
    # the last worker never answered an item with the true key y: the expected share is by hand
    (THREE, ["nnnn"], 0.5, "yyyn", ("y", 3 / 4)),
    (THREE, ["nnnn"], 0, "yyyn", ("y", 3 / 4)),
    (SIX, ["n" * 7], 0.5, "y" * 6 + "n", ("y", 6 / 7)),
    # one slip: EM leaves the true key y a weight near 0 in the item nnny, so the row of the last worker is {y: 1}
    (THREE, ["nnnn", "nnny"], 0.5, "yyyn", ("y", 3 / 4)),
    (THREE, ["nnnn"] * 20 + ["nnny"], 0.5, "yyyn", ("y", 3 / 4)),
    (SIX, ["n" * 7, "n" * 6 + "y"], 0.5, "y" * 6 + "n", ("y", 6 / 7)),
])
def test_a_worker_with_no_data_for_a_key_does_not_overrule_the_others(crowd, last, min_items, vote, expected):
    rover = DawidSkeneROVER(by="source", min_items=min_items).fit([named(row) for row in crowd + last])
    (decision,) = rover.combine(named(vote)).decisions
    assert (decision.key, decision.score) == expected
    assert decision.flags == {"vote_shares"}
    name = f"w{len(vote) - 1}"
    assert rover.row_items[name]["y"] < 1e-6 and rover.error_rates[name]["y"] == {}


def test_one_item_of_a_worker_can_overrule_a_unanimous_answer():
    """The example of the page: 30 items, and the last worker has 22 of them."""
    slips = ["n" * k + "y" + "n" * (5 - k) + "n" for k in range(6)]
    items = ["n" * 7] * 14 + slips + ["n" * 6 + "y", "y" * 6 + "n"] + ["y" * 6 + "-"] * 8
    assert len(items) == 30 and sum(row[6] != "-" for row in items) == 22
    items = [named(row) for row in items]
    rover = DawidSkeneROVER(by="source").fit(items)
    assert rover.row_items["w6"] == pytest.approx({"n": 21, "y": 1})
    assert rover.error_rates["w6"]["y"]["n"] == pytest.approx(1)
    assert 0 < rover.error_rates["w6"]["y"]["y"] < 1e-100  # EM leaves a rate near 0, and not 0
    (decision,) = rover.combine(named("y" * 7)).decisions
    assert (decision.key, decision.score, decision.flags) == ("n", 1.0, {"unproposed"})
    (decision,) = DawidSkeneROVER(by="source", min_items=2).fit(items).combine(named("y" * 7)).decisions
    assert (decision.key, decision.score, decision.flags) == ("y", 1.0, {"vote_shares"})
    without_slips = [named("n" * 7) if i in range(14, 20) else item for i, item in enumerate(items)]
    (decision,) = DawidSkeneROVER(by="source").fit(without_slips).combine(named("y" * 7)).decisions
    assert (decision.key, decision.score, decision.flags) == ("y", 1.0, set())


def test_the_vote_shares_are_shares_of_the_sources_that_are_not_silent():
    def sources(*texts):
        return [Hypothesis.of(text, source=name) for text, name in zip(texts, "xyz")]

    rover = DawidSkeneROVER(by="source", gaps=MemberGaps(min_len=2)).fit([sources(*["a b c d"] * 3)] * 2)
    # y is silent in each slot, and the training holds none of these words
    result = rover.combine(sources("p q r s", "", "p q r t"))
    assert [d.flags >= {"vote_shares"} for d in result.decisions] == [True] * 4
    assert [[(c.key, c.score) for c in d.candidates] for d in result.decisions] == [
        [("p", 1.0)], [("q", 1.0)], [("r", 1.0)], [("s", 0.5), ("t", 0.5)],
    ]


def test_the_flag_stays_when_a_policy_changes_the_decision():
    items = [named(row) for row in [*THREE, "nnnn"]]
    rover = DawidSkeneROVER(by="source", policies=[Abstain(min_agreement=0.9)]).fit(items)
    (decision,) = rover.combine(named("yyyn")).decisions
    assert (decision.key, decision.flags) == ("<?>", {"abstained", "vote_shares"})


def test_min_items_0_keeps_each_row_that_the_paper_gives():
    items = [named(row) for row in [*THREE, "nnnn", "nnny"]]
    rover = DawidSkeneROVER(by="source", min_items=0).fit(items)
    assert 0 < rover.row_items["w3"]["y"] < 1e-6
    assert rover.error_rates["w3"]["y"] == pytest.approx({"y": 1})
    (decision,) = rover.combine(named("yyyn")).decisions
    assert (decision.key, decision.score, decision.flags) == ("n", 1.0, set())


@pytest.mark.parametrize("groups", [["aa--"] + ["--cc"] * 2, ["aa--"] * 10 + ["--cc"] * 90])
@pytest.mark.parametrize("link", [[], ["a-a-", "--ac", "--ac"]])
def test_two_groups_of_workers_keep_their_unanimous_answer(groups, link):
    rover = DawidSkeneROVER(by="source").fit([named(row) for row in groups + link])
    (decision,) = rover.combine(named("aa--")).decisions
    assert (decision.key, decision.score, decision.flags) == ("a", 1.0, set())


@pytest.mark.parametrize("groups", [["aa--"] + ["--cc"] * 2, ["aa--"] * 10 + ["--cc"] * 90])
def test_workers_of_two_groups_that_share_no_item_get_the_vote_shares(groups):
    rover = DawidSkeneROVER(by="source").fit([named(row) for row in groups])
    (decision,) = rover.combine(named("aac-")).decisions
    assert (decision.key, decision.score, decision.flags) == ("a", 2 / 3, {"vote_shares"})


def test_a_table_of_the_caller_with_a_missing_or_an_empty_row():
    full = {"a": {"a": 0.9, "b": 0.1}, "b": {"a": 0.1, "b": 0.9}}
    for row in ({}, {"b": {}}, {"b": {"b": 0.0}}):
        voter = DawidSkeneVoter({"a": 0.5, "b": 0.5}, [full, full, {"a": {"a": 1.0}, **row}])
        (decision,) = ROVER(voter=voter).combine(["b", "b", "a"]).decisions
        assert [(c.key, c.score) for c in decision.candidates] == [("b", 2 / 3), ("a", 1 / 3)]
        # nobody gives b, so b is impossible and the model stays on
        (decision,) = ROVER(voter=voter).combine(["a", "a", "a"]).decisions
        assert [(c.key, c.score) for c in decision.candidates] == [("a", 1.0)]


def test_one_round_by_hand():
    # shares: T(a) = 1 in the first two items, then T(a) = 2/3 and T(b) = 1/3. So p(a) = 8/9 and p(b) = 1/9.
    # Source 2 gives b in the last item only: P(b | a) = (2/3) / (8/3) = 1/4 and P(b | b) = 1.
    # Sources 0 and 1 always give a: P(a | a) = P(a | b) = 1. Last item: a = 8/9 * 1/4 = 2/9, b = 1/9.
    rover = DawidSkeneROVER(max_iter=1, min_items=0).fit([["a", "a", "a"], ["a", "a", "a"], ["a", "a", "b"]])
    assert rover.marginals == pytest.approx({"a": 8 / 9, "b": 1 / 9})
    assert rover.error_rates[2]["a"] == pytest.approx({"a": 3 / 4, "b": 1 / 4})
    assert rover.error_rates[2]["b"] == pytest.approx({"b": 1}) and rover.error_rates[0]["b"] == pytest.approx({"a": 1})
    (decision,) = rover.combine(["a", "a", "b"]).decisions
    assert [(c.key, c.score) for c in decision.candidates] == [("a", pytest.approx(2 / 3)), ("b", pytest.approx(1 / 3))]
    # the first two items: 8/9 * 3/4 = 2/3; the last: 2/9 + 1/9 = 1/3
    assert rover.log_likelihood == pytest.approx(2 * math.log(2 / 3) + math.log(1 / 3))
    assert (rover.iterations, rover.converged) == (1, False)
    assert rover.row_items == ({"a": pytest.approx(8 / 3), "b": pytest.approx(1 / 3)},) * 3


def test_the_likelihood_never_falls_and_the_loop_stops_at_the_tolerance():
    items = items_of(invented_answers(random.Random(3)))
    values = [DawidSkeneROVER(max_iter=n, tol=0.0).fit(items).log_likelihood for n in range(1, 25)]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:])) and values[-1] > values[0]
    done = DawidSkeneROVER(max_iter=5000, tol=1e-5).fit(items)
    assert done.converged and 1 < done.iterations < 5000
    before, last = (DawidSkeneROVER(max_iter=done.iterations - n, tol=1e-5).fit(items) for n in (1, 0))
    assert not before.converged and last.marginals == done.marginals


def test_a_slot_whose_keys_occur_nowhere_else_keeps_its_vote_shares():
    odd = [["x"], ["y"], ["x"]]
    rover = DawidSkeneROVER(max_iter=200).fit(items_of(invented_answers(random.Random(8), observers=3)) + [odd])
    (decision,) = rover.combine(odd).decisions
    assert [(c.key, c.score) for c in decision.candidates] == [("x", pytest.approx(2 / 3)), ("y", pytest.approx(1 / 3))]


# --- the voter with given tables -----------------------------------------------------------------

MARGINALS = {"a": 0.8, "b": 0.1, "c": 0.1}
TABLES = [
    {"a": {"a": 0.5, "b": 0.5}, "b": {"b": 1.0}, "c": {"c": 1.0}},
    {"a": {"a": 0.5, "c": 0.5}, "b": {"b": 1.0}, "c": {"c": 1.0}},
]


def test_a_key_that_no_source_gave_can_win():
    # b and c: only a explains both answers
    (decision,) = ROVER(voter=DawidSkeneVoter(MARGINALS, TABLES)).combine(["b", "c"]).decisions
    assert (decision.key, decision.score, decision.agreement, decision.tokens[0].value) == ("a", 1.0, 0.0, "a")
    assert [(c.key, c.score, c.sources) for c in decision.candidates] == [("a", 1.0, ()), ("b", 0.0, (0,)), ("c", 0.0, (1,))]


def test_the_example_of_the_paper_has_data_in_each_row():
    """The class takes one answer of each source, so observer 1 is three sources here."""
    items = [[[answer] for answer in row.replace(" ", "")] for row in TABLE_1]
    results = {}
    for min_items in (0, 0.5):
        rover = DawidSkeneROVER(min_items=min_items).fit(items)
        assert min(min(row.values()) for row in rover.row_items) > 2.9
        results[min_items] = [rover.combine(item).decisions[0] for item in items]
        assert all("vote_shares" not in d.flags for d in results[min_items])
    assert results[0] == results[0.5]


def test_the_rover_flags_a_winner_that_no_source_gave():
    rover = DawidSkeneROVER()
    rover.voter = DawidSkeneVoter(MARGINALS, TABLES)
    assert rover.combine(["b", "c"]).decisions[0].flags == {"unproposed"}
    assert rover.combine(["a", "c"]).decisions[0].flags == set()  # b and c are impossible


def test_answers_that_no_key_explains_take_the_vote_shares():
    rover = ROVER(voter=DawidSkeneVoter(MARGINALS, [TABLES[0], TABLES[1], TABLES[0]]))
    (decision,) = rover.combine(["z", "b", "z"]).decisions
    assert [(c.key, c.score) for c in decision.candidates] == [("z", 2 / 3), ("b", 1 / 3)]


def test_the_vote_follows_the_marginals():
    # answers b and b: a = 0.8 * 0.5 * 0.5 = 0.2 against b = 0.1
    tables = [TABLES[0], TABLES[0]]
    assert ROVER(voter=DawidSkeneVoter(MARGINALS, tables))(["b", "b"]) == "a"
    assert ROVER(voter=DawidSkeneVoter({"a": 0.2, "b": 0.7, "c": 0.1}, tables))(["b", "b"]) == "b"


def test_a_key_with_the_marginal_0_cannot_win():
    tables = [{"a": {"a": 1.0}, "b": {"a": 0.5, "b": 0.5}}] * 2
    (decision,) = ROVER(voter=DawidSkeneVoter({"a": 0, "b": 1.0}, tables)).combine(["a", "a"]).decisions
    assert [(c.key, c.score) for c in decision.candidates] == [("b", 1.0), ("a", 0.0)]


def test_a_name_or_a_count_that_the_tables_lack():
    with pytest.raises(ValueError, match="error rates of 2 sources, 3 sources given"):
        ROVER(voter=DawidSkeneVoter(MARGINALS, TABLES))(["a", "a", "a"])
    named = ROVER(voter=DawidSkeneVoter(MARGINALS, dict(zip("xy", TABLES))))
    assert named([Hypothesis.of("c", source="y"), Hypothesis.of("b", source="x")]) == "a"
    with pytest.raises(ValueError, match="2 sources with the name 'x'"):
        named([Hypothesis.of("c", source="x")] * 2)


@pytest.mark.parametrize("bad", [-0.1, 1.5, math.nan, "0.5", True])
def test_a_probability_out_of_range(bad):
    with pytest.raises(ValueError, match="from 0 to 1"):
        DawidSkeneVoter({"a": bad}, TABLES)
    with pytest.raises(ValueError, match="from 0 to 1"):
        DawidSkeneVoter(MARGINALS, [{"a": {"a": bad}}])


# --- the class -----------------------------------------------------------------------------------


def test_the_null_is_a_key_of_the_tables():
    rover = DawidSkeneROVER(max_iter=1, min_items=0).fit([["the cat sat", "the cat sat", "the cat"]])
    # three slots; T(sat) = 2/3 and T(null) = 1/3 in the last one, where source 2 has no token
    assert rover.marginals == pytest.approx({"the": 1 / 3, "cat": 1 / 3, "sat": 2 / 9, None: 1 / 9})
    assert rover.error_rates[2]["sat"] == pytest.approx({None: 1})
    assert rover(["the cat sat", "the cat sat", "the cat"]) == "the cat sat"


def test_the_order_of_the_sources_and_of_the_items_does_not_change_the_tables():
    answers = invented_answers(random.Random(11))
    first = DawidSkeneROVER(max_iter=9, tol=0.0).fit(items_of(answers))
    second = DawidSkeneROVER(max_iter=9, tol=0.0).fit(items_of([row[::-1] for row in answers[::-1]]))
    assert first.log_likelihood == pytest.approx(second.log_likelihood, rel=1e-12)
    for a, b in zip(first.error_rates, second.error_rates[::-1]):
        for j in "abc":
            assert a[j] == pytest.approx(b[j], abs=1e-12)


def test_silent_sources_do_not_count():
    items = [["a b c d", "", "a b c d"]] * 2
    with pytest.raises(ValueError, match="source 1 has no cell in any slot"):
        DawidSkeneROVER(gaps=MemberGaps(min_len=2)).fit(items)
    named = [[Hypothesis.of(text, source=name) for text, name in zip(item, "xyz")] for item in items]
    rover = DawidSkeneROVER(gaps=MemberGaps(min_len=2), by="source").fit(named)
    assert set(rover.error_rates) == {"x", "z"}


def test_what_the_class_refuses():
    fitted = DawidSkeneROVER().fit([["a", "a"]])
    for action, error, message in (
        (lambda: DawidSkeneROVER()(["a", "a"]), ValueError, r"call fit\(\) first"),
        (lambda: DawidSkeneROVER(weights=[1, 2]), TypeError, "takes no weights"),
        (lambda: fitted.combine(["a", "a"], weights=[1, 2]), TypeError, "takes no weights"),
        (lambda: DawidSkeneROVER(voter=None), TypeError, "sets its own voter"),
        (lambda: DawidSkeneROVER(by="name"), ValueError, "by must be"),
        (lambda: DawidSkeneROVER(max_iter=0), ValueError, "max_iter must be"),
        (lambda: DawidSkeneROVER(tol=-1), ValueError, "tol must be"),
        *((lambda x=x: DawidSkeneROVER(min_items=x), ValueError, "min_items must be") for x in (-1, math.nan, math.inf, "1", True)),
        (lambda: DawidSkeneROVER().fit([]), ValueError, "hyps_list is empty"),
        (lambda: DawidSkeneROVER().fit([["", ""]]), ValueError, "no source has a cell"),
        (lambda: DawidSkeneROVER().fit([["a", "a"], ["a"]]), ValueError, "item 1 has 1 sources"),
        (lambda: fitted(["a"]), ValueError, "error rates of 2 sources, 1 sources given"),
    ):
        with pytest.raises(error, match=message):
            action()


def test_the_records_are_json():
    rover = DawidSkeneROVER(aligner=PositionalAligner(), policies=[Abstain()]).fit([["a b", "a c"], ["a b", "a b"]])
    assert describe(rover)["settings"]["min_items"] == 0.5
    json.dumps(describe(rover))
    json.dumps(rover.combine(["a b", "a c"]).to_dict())
