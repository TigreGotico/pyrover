from __future__ import annotations

import functools
import os
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

from helpers import bench, class_items, close, make_items
from pyrover import ROVER, BayesROVER, ClassAwareROVER, edit_counts
from pyrover.network import Span
from pyrover.reliability import ClassReliabilityVoter, ReliabilityVoter, CLIP
from pyrover.bootstrap import paired_bootstrap

ROOT = Path(__file__).resolve().parent.parent
DIGIT = {"digit": lambda v: str(v).isdigit()}


# --- the class of a slot --------------------------------------------------------------------------


def test_a_value_in_no_class_is_other_and_the_null_has_its_own_class():
    rover = ClassAwareROVER(DIGIT)
    assert rover.class_of("7") == "digit"
    assert rover.class_of("word") == "other"
    assert rover.class_of(None) == "null"


def test_a_value_in_two_classes_takes_the_first_class_in_mapping_order():
    both = {"first": {"a", "b"}, "second": {"b", "c"}}
    assert ClassAwareROVER(both).class_of("b") == "first"
    assert ClassAwareROVER(dict(reversed(both.items()))).class_of("b") == "second"
    assert ClassAwareROVER(both).class_of("c") == "second"


def test_a_class_is_a_collection_or_a_predicate():
    rover = ClassAwareROVER({"set": {"a"}, "tuple": ("b",), "predicate": lambda v: v.startswith("c")})
    assert [rover.class_of(v) for v in "a b cx d".split()] == ["set", "tuple", "predicate", "other"]


def test_a_key_of_two_values_has_the_class_of_its_first_value():
    rover = ClassAwareROVER(DIGIT)
    assert rover.class_of(Span(("5", "x"))) == "digit"
    assert rover.class_of(Span(("x", "5"))) == "other"


def test_the_names_other_and_null_belong_to_the_library():
    for name in ("other", "null"):
        with pytest.raises(ValueError, match=name):
            ClassAwareROVER({name: {"a"}})


# --- the fit: shrinkage by hand ---------------------------------------------------------------------

# Item = (reference, source 1, source 2), one word each; "" is no word.
#   digit slots 1 2 3:   source 1 right on 3 of 3, source 2 right on 1 of 3
#   other slots a b c d: source 1 right on 2 of 4, source 2 right on 4 of 4
#   null slot:           the reference has no word; source 1 says z, source 2 says nothing
FIT = [
    ("1", "1", "1"), ("2", "2", "7"), ("3", "3", "8"),
    ("a", "a", "a"), ("b", "b", "b"), ("c", "x", "c"), ("d", "y", "d"),
    ("", "z", ""),
]
HYPS = [[s1, s2] for _, s1, s2 in FIT]
REFS = [r for r, _, _ in FIT]


def shrunk(hits, slots, pooled, k):
    return (hits + k * pooled) / (slots + k)


def test_the_class_accuracy_shrinks_toward_the_pooled_accuracy_by_hand():
    # source 1: 5 hits in 8 slots, pooled 6/10. Source 2: 6 hits in 8 slots, pooled 7/10.
    k = 2
    rover = ClassAwareROVER(DIGIT, k=k).fit(HYPS, REFS)
    first, second = rover.accuracies
    p1, p2 = F(6, 10), F(7, 10)
    assert first["digit"] == pytest.approx(float(shrunk(3, 3, p1, k)), abs=1e-12)  # 4.2 / 5
    assert first["other"] == pytest.approx(float(shrunk(2, 4, p1, k)), abs=1e-12)  # 3.2 / 6
    assert first["null"] == pytest.approx(float(shrunk(0, 1, p1, k)), abs=1e-12)  # 1.2 / 3
    assert second["digit"] == pytest.approx(float(shrunk(1, 3, p2, k)), abs=1e-12)  # 2.4 / 5
    assert second["other"] == pytest.approx(float(shrunk(4, 4, p2, k)), abs=1e-12)  # 5.4 / 6
    assert second["null"] == pytest.approx(float(shrunk(1, 1, p2, k)), abs=1e-12)  # 2.4 / 3
    assert list(first) == ["digit", "other", "null"]


def test_k_0_is_the_raw_rate_clipped_and_an_unseen_class_has_the_pooled_accuracy():
    rover = ClassAwareROVER({**DIGIT, "never": {"q"}}, k=0).fit(HYPS, REFS)
    first, second = rover.accuracies
    assert first["digit"] == 1 - CLIP and first["other"] == 0.5 and first["null"] == CLIP
    assert second["digit"] == pytest.approx(1 / 3, abs=1e-15) and second["other"] == 1 - CLIP
    assert first["never"] == pytest.approx(0.6, abs=1e-15) and second["never"] == pytest.approx(0.7, abs=1e-15)


def test_a_large_k_gives_the_pooled_accuracy_to_every_class():
    rover = ClassAwareROVER(DIGIT, k=1e12).fit(HYPS, REFS)
    for source, pooled in zip(rover.accuracies, (0.6, 0.7)):
        assert list(source.values()) == pytest.approx([pooled] * 3, abs=1e-9)


def test_the_class_of_a_slot_is_the_class_of_the_reference_not_of_the_source():
    # the source says a letter where the reference has a digit: a miss for the class digit
    rover = ClassAwareROVER(DIGIT, k=0).fit([["x"], ["x"], ["a"]], ["1", "1", "a"])
    assert rover.accuracies[0]["digit"] == CLIP and rover.accuracies[0]["other"] == 1 - CLIP


def test_parameters_are_checked():
    for bad in (-1, float("nan"), float("inf"), True, "3", None):
        with pytest.raises(ValueError, match="k"):
            ClassAwareROVER(DIGIT, k=bad)
    with pytest.raises(ValueError, match="labels"):
        ClassAwareROVER(DIGIT, labels=1)
    with pytest.raises(TypeError):
        ClassAwareROVER(DIGIT, voter=None)
    with pytest.raises(TypeError):
        ClassAwareROVER(DIGIT, weights=[1, 2])
    with pytest.raises(ValueError, match="fit"):
        ClassAwareROVER(DIGIT).combine(["a", "b"])
    with pytest.raises(ValueError, match="1 references for 2 items"):
        ClassAwareROVER(DIGIT).fit([["a", "b"], ["a", "b"]], ["a"])


def test_fit_returns_the_engine_and_builds_the_class_voter():
    rover = ClassAwareROVER(DIGIT, labels=7)
    assert rover.fit(HYPS, REFS) is rover
    assert isinstance(rover.voter, ClassReliabilityVoter) and rover.voter.labels == 7


# --- the voter ------------------------------------------------------------------------------------


def eq14(slot, accuracies, klass, labels):
    """Exact posterior of Eq. 14 with an accuracy for each source and class. The label that nobody gave has class other."""
    values = sorted(set(slot))
    score = {}
    for v in values:
        s = F(1)
        for given, p in zip(slot, accuracies):
            q = p[klass[v]]
            s *= q if given == v else (1 - q) / (labels - 1)
        score[v] = s
    nobody = F(1)
    for p in accuracies:
        nobody *= (1 - p["other"]) / (labels - 1)
    total = sum(score.values()) + (labels - len(values)) * nobody
    return {v: s / total for v, s in score.items()}


TABLE = (
    {"a": F(9, 10), "b": F(1, 2), "other": F(1, 2), "null": F(3, 10)},
    {"a": F(3, 5), "b": F(4, 5), "other": F(1, 2), "null": F(3, 10)},
    {"a": F(7, 10), "b": F(2, 5), "other": F(1, 2), "null": F(3, 10)},
)
CLASS_OF = {"x": "a", "y": "b"}


def classify(key):
    return "null" if key is None else CLASS_OF.get(key, "other")


def test_the_score_of_a_slot_of_three_sources_by_hand():
    # labels 3. x (class a): .9 * .6 * (.3 / 2) = .081.  y (class b): .4 * (.5 / 2) * (.2 / 2) = .01.
    # the one label that nobody gave (class other): .25 ^ 3 = .015625.  Total .106625.
    voter = ClassReliabilityVoter([{k: float(v) for k, v in row.items()} for row in TABLE], classify, labels=3)
    scores = {c.key: c.score for c in ROVER(voter=voter).combine(["x", "x", "y"]).decisions[0].candidates}
    assert scores["x"] == pytest.approx(0.081 / 0.106625, abs=1e-12)
    assert scores["y"] == pytest.approx(0.01 / 0.106625, abs=1e-12)
    assert scores["x"] == pytest.approx(float(eq14(["x", "x", "y"], TABLE, CLASS_OF | {"x": "a"}, 3)["x"]), abs=1e-12)


def test_the_accuracy_that_a_candidate_uses_is_that_of_its_own_class():
    # x / y / y with 3 labels. Class a is where source 0 is strong, class b where sources 1 and 2 are.
    # x: .9 * (.2 / 2) * (.6 / 2) = .027 against y: (.5 / 2)... swap the classes and the winner changes
    rows = [{k: float(v) for k, v in row.items()} for row in TABLE]
    voter = ClassReliabilityVoter(rows, classify, labels=3)
    swapped = ClassReliabilityVoter(rows, lambda key: {"a": "b", "b": "a"}.get(classify(key), classify(key)), labels=3)
    first = ROVER(voter=voter).combine(["x", "y", "y"]).decisions[0]
    second = ROVER(voter=swapped).combine(["x", "y", "y"]).decisions[0]
    expected = eq14(["x", "y", "y"], TABLE, CLASS_OF, 3)
    assert {c.key: c.score for c in first.candidates} == pytest.approx({k: float(v) for k, v in expected.items()}, abs=1e-12)
    swapped_expected = eq14(["x", "y", "y"], TABLE, {"x": "b", "y": "a"}, 3)
    assert {c.key: c.score for c in second.candidates} == pytest.approx(
        {k: float(v) for k, v in swapped_expected.items()}, abs=1e-12
    )
    assert expected["x"] != swapped_expected["x"]


def test_the_voter_with_one_accuracy_for_every_class_scores_like_the_reliability_voter():
    p = [0.9, 0.6, 0.55, 0.8]
    single = ClassReliabilityVoter([{"a": x, "other": x, "null": x} for x in p], lambda key: "a", labels=4)
    plain = ReliabilityVoter(p, labels=4)
    for slot in (["x", "y", "y", "z"], ["x", "x", "y", "y"], ["x", "x", "x", "x"], ["x", "y", "z", "w"]):
        a = {c.key: c.score for c in ROVER(voter=single).combine(slot).decisions[0].candidates}
        b = {c.key: c.score for c in ROVER(voter=plain).combine(slot).decisions[0].candidates}
        assert a == b  # the same bits


def test_the_voter_checks_its_input():
    row = {"a": 0.5, "other": 0.5, "null": 0.5}
    with pytest.raises(ValueError, match="accuracies"):
        ClassReliabilityVoter([], classify)
    with pytest.raises(ValueError, match="accuracies"):
        ClassReliabilityVoter([{**row, "a": 1.0}], classify)
    with pytest.raises(ValueError, match="same classes"):
        ClassReliabilityVoter([row, {"a": 0.5, "other": 0.5}], classify)
    with pytest.raises(ValueError, match="labels"):
        ClassReliabilityVoter([row], classify, labels=1)
    with pytest.raises(ValueError, match="2 accuracies for 3 sources"):
        ROVER(voter=ClassReliabilityVoter([row, row], classify)).combine(["x", "y", "z"])


# --- simulations -----------------------------------------------------------------------------------

SPECIALISTS = ((0.95, 0.55), (0.55, 0.95), (0.75, 0.75))  # source on digits, on letters
FLAT = ((0.9, 0.9), (0.8, 0.8), (0.7, 0.7))


@functools.lru_cache(maxsize=None)
def pooled(accuracies, k=10.0, seeds=range(5)):
    counts = {"ROVER": [], "BayesROVER": [], "ClassAwareROVER": []}
    for seed in seeds:
        data = class_items(accuracies, seed, items=200)
        dev, test = data[:100], data[100:]
        hyps = [t for _, t in dev]
        refs = [" ".join(r) for r, _ in dev]
        engines = {
            "ROVER": ROVER(),
            "BayesROVER": BayesROVER().fit(hyps, refs),
            "ClassAwareROVER": ClassAwareROVER(DIGIT, k=k).fit(hyps, refs),
        }
        for name, engine in engines.items():
            counts[name] += [(len(r), edit_counts(r, engine.combine(t).text.split()).errors) for r, t in test]
    return counts


def difference(counts, name, base):
    return paired_bootstrap(counts[name], counts[base], B=2000, alpha=0.025, seed=0)


def test_with_a_class_for_every_word_that_the_sources_know_the_class_vote_beats_the_pooled_votes():
    counts = pooled(SPECIALISTS)
    for base in ("BayesROVER", "ROVER"):
        d = difference(counts, "ClassAwareROVER", base)
        assert d.high < 0, (base, d)


def test_without_a_class_effect_the_class_vote_matches_BayesROVER_within_the_interval():
    counts = pooled(FLAT)
    d = difference(counts, "ClassAwareROVER", "BayesROVER")
    assert d.low <= 0 <= d.high, d


@pytest.mark.parametrize("name", ["specialists", "flat"])
def test_the_simulation_gives_the_result_file(name):
    script = bench("class_aware")
    assert close(script.study(script.SETTINGS[name]), bench("results").load("class-aware")[name])


def test_one_class_or_a_large_k_gives_the_output_of_BayesROVER_on_every_item():
    for seed in range(3):
        data = make_items((0.9, 0.7, 0.6), seed, items=60)
        dev, test = data[:30], data[30:]
        hyps, refs = [s for _, s in dev], [" ".join(r) for r, _ in dev]
        bayes = BayesROVER().fit(hyps, refs)
        for classes in ({}, DIGIT, {"short": lambda v: len(v) < 3, "long": lambda v: len(v) >= 3}):
            engine = ClassAwareROVER(classes, k=1e12).fit(hyps, refs)
            for source, p in zip(engine.accuracies, bayes.accuracies):
                assert list(source.values()) == pytest.approx([p] * len(source), abs=1e-9)
            for _, s in test:
                assert engine.combine(s).text == bayes.combine(s).text


def test_with_no_word_in_a_class_the_scores_are_those_of_BayesROVER():
    # no deletion, no insertion: every slot is of class other, and k = 0 gives its own rate, the raw rate of the source
    data = class_items([(0.9, 0.9), (0.8, 0.8), (0.7, 0.7)], 1, items=40)
    hyps, refs = [t for _, t in data], [" ".join(r) for r, _ in data]
    engine = ClassAwareROVER({"never": {"?"}}, k=1e12).fit(hyps, refs)
    bayes = BayesROVER().fit(hyps, refs)
    assert [s["other"] for s in engine.accuracies] == pytest.approx(bayes.accuracies, abs=1e-9)


# --- determinism ----------------------------------------------------------------------------------

SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT / 'tests')!r})
from helpers import class_items
from pyrover import ClassAwareROVER
data = class_items([(0.95, 0.55), (0.55, 0.95), (0.75, 0.75)], 3, items=30)
rover = ClassAwareROVER({{"digit": lambda v: v.isdigit(), "set": {{"w1", "w2"}}}}).fit(
    [t for _, t in data], [" ".join(r) for r, _ in data])
print(rover.accuracies)
for _, t in data[:3]:
    print(rover.combine(t).text)
"""


def run_script(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_the_output_is_the_same_for_hash_seeds_0_and_1():
    first, second = run_script(0), run_script(1)
    assert first.count("\n") == 4
    assert first == second


def test_set_accuracies_need_every_class():
    rover = ClassAwareROVER({"digit": lambda v: v.isdigit()})
    with pytest.raises(ValueError, match="null"):
        rover.accuracies = [{"digit": 0.9, "other": 0.8}] * 3


def test_voter_refuses_a_class_without_accuracy():
    voter = ClassReliabilityVoter([{"other": 0.8, "x": 0.6}] * 3, lambda key: "zzz")
    with pytest.raises(ValueError, match="zzz"):
        ROVER(voter=voter)(["a", "b", "a"])
