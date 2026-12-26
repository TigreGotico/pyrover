from __future__ import annotations

import ast
import sys
from collections import Counter
from pathlib import Path

import pytest

import pyrover
from pyrover import DOVER, DOVERLap, GlobalMappingDOVER, Hypothesis, MinRiskROVER, Token
from pyrover.intervals import _greedy_matching, _ranked, _resolve
from pyrover.voting import _add


def test_add_goes_in_sequence():
    assert _add([0.1] * 10) == 0.9999999999999999
    if sys.version_info >= (3, 12):
        assert sum([0.1] * 10) == 1.0


def test_min_risk_tie_is_broken_by_sequential_sums():
    # One slot, four sources with weights 0.3, 3.3, 3.3, 0.3 and mbr 0.5. Each term is
    # weight * (0.5 + 0.5 * edit distance). Risks added in sequence:
    #   a:    0.6 + 6.6 + 0.6 = 7.199999999999999 + 0.6 = 7.799999999999999
    #   cart: 0.75 + 6.6 + 0.44999999999999996 = 7.35 + 0.44999999999999996 = 7.8
    # Compensated `sum` gives 7.8 for both, and the tie goes to "cart".
    words = ["the", "a", "cart", "cut"]
    weights = [0.3, 3.3, 3.3, 0.3]
    hyps = [Hypothesis.of([Token(w)], weight=x) for w, x in zip(words, weights)]
    assert MinRiskROVER(mbr=0.5, null_penalty=1.0)(hyps) == "a"


def test_a_unanimous_slot_has_the_score_of_dev():
    # One candidate: the risk adds no terms. Built-in sum() gives the int 0, so the score is 0, not -0.0.
    from pyrover import Hypothesis, MinRiskROVER, Token

    result = MinRiskROVER(mbr=0.5).combine([Hypothesis.of([Token("a")])] * 2)
    assert repr(result.decisions[0].score) == "0"


def test_doverlap_keeps_the_caller_order_of_two_equal_totals():
    # Times are units of 0.1. Speaking times: a 6; b s0 12, s1 5; c s1 9, s0 4.
    # M of a with b: 3 common with s0 of b, 3/(6+12) = 1/6. M of a with c: 1/(6+9) + 1/(6+4) = 1/6.
    # So the totals of b and c are both 1/6 + M of b with c = 1/6 + 5/21 + 4/16 + 2/14 + 3/9 = 95/84, and a has 1/3.
    # A tie in the total overlap keeps the order of the caller: a, b, c. In 1.4 to 1.7 the label of b then wins.
    a = [(2, 7, "s0"), (7, 8, "s0")]
    b = [(1, 3, "s0"), (6, 11, "s0"), (8, 13, "s1"), (12, 17, "s0")]
    c = [(4, 5, "s1"), (7, 11, "s0"), (9, 11, "s1"), (14, 20, "s1")]
    result = DOVERLap().combine([[(start * 0.1, end * 0.1, label) for start, end, label in x] for x in (a, b, c)])
    assert result.order == (0, 1, 2)
    assert [(round(10 * i.start, 6), round(10 * i.end, 6), i.label) for i in result.intervals] == [
        (2, 3, "0:s0"), (4, 5, "0:s0"), (6, 11, "0:s0"), (12, 12.5, "0:s0"), (12.5, 13, "1:s1"), (14, 17, "0:s0")]


def test_speaking_times_of_fractions_stay_exact():
    # Common time 1/3, speaking times 1/3 and 1/3 + 2**-80: a float of each span would lose the 2**-80.
    from fractions import Fraction

    third, tiny = Fraction(1, 3), Fraction(1, 2**80)
    result = GlobalMappingDOVER().combine([[(0, third, "a")], [(0, third, "b"), (1, 1 + tiny, "b")]])
    assert result.intervals[0].end == third


# file -> call of the built-in `sum` (or of `Counter.total`, which calls it) -> (how often, why no result depends on
# the Python version). A sum of floats goes through `_add` (fixed order) or `math.fsum` (any order).
COUNT = "integers: counts, lengths or bools"
ALLOWED = {
    "align.py": {
        'sum((column[a][1] != column[b][1] for column in columns for a in left for b in right))': (1, COUNT),
        'sum((d * b if d > 0 else -d * a for d in (k, n - m - k)))': (1, COUNT),
        'sum((len({x, y}) - 1 for x, y in pairs))': (1, COUNT),
    },
    "bootstrap.py": {
        'sum(n)': (2, COUNT),
        'sum((1 for d in deltas if d < 0))': (1, COUNT),
        'sum(choices(packed, k=s))': (1, COUNT),
        'sum(e)': (1, COUNT),
        'sum(diff)': (1, COUNT),
    },
    "calibrate.py": {
        'sum(labels)': (2, COUNT),
        'sum((labels[i] for i in members))': (1, COUNT),
    },
    "chars.py": {
        'sum((abs(c[pair] - n) for pair, n in middle.items()))': (1, "integers and halves: exact in floats"),
    },
    "cli.py": {
        'sum((c for _, c in rows), EditCounts(0, 0, 0, 0))': (1, "EditCounts of integers"),
        'sum(map(len, alone))': (1, COUNT),
        'sum((len(f) == longest for f in files))': (1, COUNT),
    },
    "dawid_skene.py": {
        'sum((len(c.sources) for c in candidates))': (1, COUNT),
        'patterns.total()': (1, COUNT),
    },
    "diagnostics.py": {
        'sum(map(len, refs))': (1, COUNT),
        'sum((edit_counts(x, y).hits for x, y in zip(columns[a], columns[b])))': (1, COUNT),
        'sum(map(len, columns[a]))': (1, COUNT),
        'sum(map(len, columns[b]))': (1, COUNT),
        'sum((x is not None for x in wrong[a]))': (1, COUNT),
        'sum((x is not None for x in wrong[b]))': (1, COUNT),
    },
    "intervals.py": {
        'sum((partner.get(r) in hyp_active for r in ref_active))': (1, COUNT),
    },
    "irover.py": {
        'sum(labels)': (2, COUNT),
    },
    "labels.py": {
        'sum(c.values())': (1, COUNT),
    },
    "lvrover.py": {
        'sum((1 for _, verified in ranked if verified))': (1, COUNT),
    },
    "mbr.py": {
        'sum((isinstance(h, NBestList) for h in hyps))': (1, COUNT),
    },
    "metrics.py": {
        'sum((n * (n - 1) // 2 for n in counts.values()))': (1, COUNT),
        '(runs_a & runs_b).total()': (1, COUNT),
        'runs_a.total()': (1, COUNT),
        'runs_b.total()': (1, COUNT),
    },
    "mt.py": {
        'sum(map(len, refs))': (1, COUNT),
        'sum((len(e) for e in lists[:i]))': (1, COUNT),
        'sum((self._ter(sources, j, i, cache).edits for j in firsts if j != i))': (1, COUNT),
        'sum((self._edits(originals[j], out) for j in firsts))': (1, COUNT),
        'sum((self._edits(out, originals[j]) for j in firsts))': (1, COUNT),
    },
    "naive_bayes.py": {
        'sum((n for (c, x), n in p.items() if c == x))': (1, COUNT),
    },
    "policies.py": {
        'sum((h.source == anchor for h in result.dropped))': (1, COUNT),
    },
    "reliability.py": {
        'sum(hits.values())': (1, COUNT),
        'sum(slots.values())': (1, COUNT),
        'sum(h.values())': (1, COUNT),
        'sum(n.values())': (1, COUNT),
        'sum(slots)': (1, COUNT),
    },
    "selection.py": {
        'sum((h.weight for h in sources))': (1, "the points of CharVote are small whole numbers: every partial sum is exact"),
        'sum((right for _, right in row))': (2, COUNT),
        'counts.total()': (1, COUNT),
    },
    "stacked.py": {
        'sum((case[i] == ref for case, ref in tokens))': (1, COUNT),
        'sum(single[0].values())': (1, COUNT),
        'sum(counts.values())': (3, COUNT),
        'sum(single[k].values())': (1, COUNT),
        'sum(map(eq, stored, case))': (1, COUNT),
    },
    "tokens.py": {
        'sum((float(w) for w in weights))': (1, "only refuses weights whose sum is not finite: no value leaves"),
    },
    "tune.py": {
        'sum((run.single[j][i] for j in everything))': (1, COUNT),
        'sum((f.held_out_words for f in fold_results))': (1, COUNT),
        'sum((f.train_words for f in fold_results))': (1, COUNT),
        'sum((self.words[j] for j in indices))': (1, COUNT),
        'sum((run.single[j][best] for j in held))': (1, COUNT),
        'sum((self._errors(engine, order, j) for j in indices))': (1, COUNT),
        'sum((self.single[j][i] for j in train))': (1, COUNT),
        'sum((f.held_out_errors for f in fold_results))': (1, COUNT),
        'sum((f.train_errors for f in fold_results))': (1, COUNT),
        'sum((run.single[j][i] for j in train))': (1, COUNT),
    },
    "voting.py": {
        'sum(weights)': (1, "fractions: exact"),
        'sum((exact[i] for i in words))': (1, "fractions: exact"),
        'sum((Fraction(net.weight(s)) for s in c.sources))': (1, "fractions: exact"),
    },
}


def sum_calls(path: Path) -> Counter:
    """The source text of each use of `sum` and of `.total` in a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    callers = {id(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return Counter(
        ast.unparse(callers.get(id(node), node))
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id == "sum") or (isinstance(node, ast.Attribute) and node.attr == "total" and id(node) in callers)
    )


def test_no_new_sum_of_floats():
    """A new `sum` call fails here. Over floats, use `_add` or `math.fsum`; over ints or fractions, add it to ALLOWED.

    It does not see `builtins.sum`, `functools.reduce`, `statistics.fmean`, `math.sumprod` or an alias of `Counter.total`."""
    found = {path.name: sum_calls(path) for path in sorted(Path(pyrover.__file__).parent.glob("*.py"))}
    found = {name: dict(calls) for name, calls in found.items() if calls}
    assert found == {name: {code: n for code, (n, _) in calls.items()} for name, calls in ALLOWED.items()}


def intervals_of(*sources):
    """Sources in units of 0.1."""
    return [[(start * 0.1, end * 0.1, label) for start, end, label in x] for x in sources]


def test_doverlap_keeps_the_caller_order_when_rounding_hides_a_tie():
    # Speaking times a 8, b 3, c 3. M of a with b and of a with c are both 3/11, M of b with c is 1/6.
    # So b and c have the total 3/11 + 1/6 and a has 6/11: the order is b, c, a.
    hyps = intervals_of([(0, 8, "s1")], [(0, 3, "s0")], [(2, 5, "s0")])
    assert DOVERLap().combine(hyps).order == (1, 2, 0)
    assert DOVERLap(rank="centroid").combine(hyps).order == (0, 1, 2)


def test_dover_keeps_the_caller_order_when_rounding_hides_a_tie():
    # One label each: a 1 to 6, b 2 to 7, c 1 to 9. The error time of a and b is 2, of a and c 3, of b and c 3.
    # The mean rate of a as hypothesis is (2/5 + 3/8) / 2, of b the same, of c (3/5 + 3/5) / 2: the order is a, b, c.
    hyps = intervals_of([(1, 6, "s0")], [(2, 7, "s0")], [(1, 9, "s0")])
    assert DOVER().combine(hyps).order == (0, 1, 2)


def test_a_common_duration_that_differs_by_rounding_is_a_tie():
    assert 0.3 - 0.2 < 0.1
    assert _resolve([("l", "r0", 0.3 - 0.2, 0), ("l", "r1", 0.1, 1)]) == {"l": "r0"}  # the earlier source


def test_tuple_costs_that_differ_by_rounding_keep_the_order_of_the_tuples():
    costs = [(-(0.3 - 0.2), (0, 0)), (-0.1, (0, 1))]
    assert _greedy_matching(costs, (1, 2)) == [(0, 0), (0, 1)]


def test_a_chain_of_near_neighbours_is_one_tie():
    low, middle, high = 1.0, 1.0 + 0.8e-12, 1.0 + 1.6e-12  # high is 1.6e-12 above low
    assert _ranked([high, middle, low]) == [0, 1, 2]
    assert _ranked([low, middle, high], reverse=True) == [0, 1, 2]
    assert _ranked([high, low]) == [1, 0]


@pytest.mark.parametrize("offset", [36000, 864000])
def test_the_tie_rule_holds_for_times_far_from_0(offset):
    # The cases of the tie tests above, one hour and one day later: the rounding of a time difference grows with the times.
    def later(*sources):
        return intervals_of(*[[(offset + start, offset + end, label) for start, end, label in x] for x in sources])

    assert DOVERLap().combine(later([(0, 8, "s1")], [(0, 3, "s0")], [(2, 5, "s0")])).order == (1, 2, 0)
    assert DOVER().combine(later([(1, 6, "s0")], [(2, 7, "s0")], [(1, 9, "s0")])).order == (0, 1, 2)
    # The error time of a and b is 3, of a and c 3, of b and c 2: the mean rate of a is 3/7, of b and of c 29/56.
    assert DOVER().combine(later([(1, 5, "s1")], [(0, 7, "s1")], [(1, 8, "s0")])).order == (0, 1, 2)


def test_a_short_turn_does_not_tie_the_costs_of_other_tuples():
    # Seconds since 1970 and two labels of 5 ms. M(A, P) = 4 / 14 is less than M(A, Q) = 5.5 / 15.5.
    def later(*turns):
        return [(1.7e9 + start, 1.7e9 + end, label) for start, end, label in turns]

    a = later((0, 10, "A"), (30, 30.005, "x"))
    b = later((0, 4, "P"), (4.5, 10, "Q"), (30, 30.005, "y"))
    first, second = GlobalMappingDOVER(order="given").combine([a, b]).mapping
    assert second["Q"] == first["A"]
