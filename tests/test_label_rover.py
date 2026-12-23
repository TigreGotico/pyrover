from __future__ import annotations

import copy
import functools
import json
import os
import pickle
import random
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

from helpers import bench, close
from pyrover import (
    LabelROVER, PrecisionRecallROVER, ROVER, TagPrecisionROVER, TotPrecisionROVER, describe, PositionalAligner,
    paired_bootstrap,
)
from pyrover.labels import LabelQualities, LabelVoter, PrecisionRecallVoter, TagPrecisionVoter, TotPrecisionVoter

ROOT = Path(__file__).resolve().parent.parent


def scores(result, j):
    return {c.key: c.score for c in result.decisions[j].candidates}


def winners(rover, hyps):
    return [d.key for d in rover.combine(hyps).decisions]


# ---------------------------------------------------------------- the worked example of van Halteren et al. 2001, p. 203

EXAMPLE = LabelQualities(
    accuracy=(0.97, 0.96),
    precision=({"DT": 0.9658}, {"CS": 0.9044}),  # MXPOST, TnT
    recall=({"CS": 0.8927}, {"DT": 0.9767}),
)


def test_worked_example_votes():
    rover = PrecisionRecallROVER(EXAMPLE)
    got = scores(rover.combine([["DT"], ["CS"]]), 0)
    # The paper prints "0.9658 + 0.0233 = 0.9991", but the sum is 0.9891; the sum of CS is right and is 1.0117.
    assert got["DT"] == pytest.approx(0.9891, abs=1e-12)
    assert got["CS"] == pytest.approx(1.0117, abs=1e-12)


def test_worked_example_winners():
    assert winners(PrecisionRecallROVER(EXAMPLE), [["DT"], ["CS"]]) == ["CS"]
    assert winners(TagPrecisionROVER(EXAMPLE), [["DT"], ["CS"]]) == ["DT"]  # 0.9658 > 0.9044


# ---------------------------------------------------------------- the fit, counted by hand
# Reference item 1: A A B B, item 2: A B B C. Tokens: 8. Reference counts: A 3, B 4, C 1.
#   S0 item 1: A A B A, item 2: A B B B. proposed A 4, B 4; correct A 3, B 3. accuracy 6/8.
#   S1 item 1: A B B B, item 2: A A B C. proposed A 3, B 4, C 1; correct A 2, B 3, C 1. accuracy 6/8.
#   S2 item 1: B A B D, item 2: A B C C. proposed A 2, B 3, C 2, D 1; correct A 2, B 2, C 1. accuracy 5/8.
REFERENCES = [list("AABB"), list("ABBC")]
ITEMS = [
    [list("AABA"), list("ABBB"), list("BABD")],
    [list("ABBB"), list("AABC"), list("ABCC")],
]
EXPECTED = LabelQualities(
    accuracy=(F(6, 8), F(6, 8), F(5, 8)),
    precision=(
        {"A": F(3, 4), "B": F(3, 4)},
        {"A": F(2, 3), "B": F(3, 4), "C": F(1)},
        {"A": F(2, 2), "B": F(2, 3), "C": F(1, 2), "D": F(0)},
    ),
    recall=(
        {"A": F(3, 3), "B": F(3, 4), "C": F(0)},
        {"A": F(2, 3), "B": F(3, 4), "C": F(1)},
        {"A": F(2, 3), "B": F(2, 4), "C": F(1)},
    ),
)


CLASSES = (LabelROVER, TotPrecisionROVER, TagPrecisionROVER, PrecisionRecallROVER)


def fitted(cls):
    return cls().fit(ITEMS, REFERENCES)


def test_fit_counts():
    assert fitted(LabelROVER).qualities == EXPECTED


def test_fit_returns_the_rover_and_the_fallback_tags_have_no_entry():
    rover = TagPrecisionROVER()
    assert rover.fit(ITEMS, REFERENCES) is rover
    assert "C" not in rover.qualities.precision[0]  # never proposed by source 0
    assert "D" not in rover.qualities.recall[0]  # never in a reference


# Slots: X (A, B, B), Y (A, C, D), Z (C, A, D) for sources S0, S1, S2.
HYPS = [list("AAC"), list("BCA"), list("BDD")]


def test_majority():
    rover = fitted(LabelROVER)
    r = rover.combine(HYPS)
    assert scores(r, 0) == {"A": 1, "B": 2}
    # Y and Z are 1-1-1: the most accurate source wins, and S0 and S1 are equal in accuracy: caller order.
    assert [d.key for d in r.decisions] == ["B", "A", "C"]
    assert all("tie" in r.decisions[j].flags for j in (1, 2)) and "tie" not in r.decisions[0].flags


def test_tot_precision():
    r = fitted(TotPrecisionROVER).combine(HYPS)
    assert scores(r, 0) == pytest.approx({"A": 0.75, "B": 0.75 + 0.625}, abs=1e-12)
    assert scores(r, 1) == pytest.approx({"A": 0.75, "C": 0.75, "D": 0.625}, abs=1e-12)
    assert [d.key for d in r.decisions] == ["B", "A", "C"]


def test_tag_precision_with_the_fallback_for_a_tag_that_a_source_never_proposed():
    r = fitted(TagPrecisionROVER).combine(HYPS)
    assert scores(r, 0) == pytest.approx({"A": 0.75, "B": 0.75 + 2 / 3}, abs=1e-12)
    assert scores(r, 1) == pytest.approx({"A": 0.75, "C": 1.0, "D": 0.0}, abs=1e-12)
    # S0 never proposed C: Prec(0, C) = accuracy of S0 = 0.75, above Prec(1, A) = 2/3 and Prec(2, D) = 0.
    assert scores(r, 2) == pytest.approx({"C": 0.75, "A": 2 / 3, "D": 0.0}, abs=1e-12)
    assert [d.key for d in r.decisions] == ["B", "C", "C"]


def test_precision_recall_with_the_fallback_for_a_tag_that_no_reference_has():
    r = fitted(PrecisionRecallROVER).combine(HYPS)
    assert scores(r, 0) == pytest.approx({"A": 3 / 4 + 1 / 3 + 1 / 3, "B": 3 / 4 + 2 / 3 + 1 / 4}, abs=1e-12)
    # D is in no reference: Rec(0, D) = Rec(1, D) = 0.75, so each adds 0.25 to D.
    assert scores(r, 1) == pytest.approx({"A": 3 / 4 + 1 / 3 + 1 / 3, "C": 1 + 1 + 0, "D": 0 + 1 / 4 + 1 / 4}, abs=1e-12)
    assert scores(r, 2) == pytest.approx({"C": 3 / 4 + 0 + 0, "A": 2 / 3 + 0 + 1 / 3, "D": 0 + 1 / 4 + 1 / 4}, abs=1e-12)
    assert [d.key for d in r.decisions] == ["B", "C", "A"]


def test_no_null_candidate_and_every_source_votes_in_every_slot():
    r = fitted(PrecisionRecallROVER).combine(HYPS)
    for d in r.decisions:
        assert all(c.key is not None for c in d.candidates)
        assert sorted(s for c in d.candidates for s in c.sources) == [0, 1, 2]


def test_the_fit_does_not_depend_on_the_order_of_the_items():
    a = LabelROVER().fit(ITEMS, REFERENCES).qualities
    b = LabelROVER().fit(ITEMS[::-1], REFERENCES[::-1]).qualities
    assert a == b


def test_fit_uses_the_normalizer_of_the_rover():
    from pyrover import Token
    lower = lambda t: Token(t.value.lower())
    items = [[[v.lower() for v in h] for h in item] for item in ITEMS]
    rover = LabelROVER(normalizer=lower).fit(ITEMS, REFERENCES)
    plain = LabelROVER().fit(items, [[v.lower() for v in r] for r in REFERENCES])
    assert rover.qualities == plain.qualities


# ---------------------------------------------------------------- ties

def hand(accuracy):
    return LabelQualities(accuracy, ({},) * len(accuracy), ({},) * len(accuracy))


def test_majority_tie_goes_to_the_most_accurate_source():
    rover = LabelROVER(hand((0.5, 0.9, 0.7)))
    r = rover.combine([["x"], ["y"], ["z"]])
    assert r.decisions[0].key == "y" and "tie" in r.decisions[0].flags


def test_equal_accuracy_goes_to_caller_order():
    assert winners(LabelROVER(hand((0.8, 0.8, 0.7))), [["x"], ["y"], ["z"]]) == ["x"]
    assert winners(LabelROVER(hand((0.7, 0.8, 0.8))), [["x"], ["y"], ["z"]]) == ["y"]


def test_rounding_does_not_decide_an_exact_tie():
    # Every source has 2 of 5 right, so the caller order decides a tie.
    # B: Prec(0, B) = 1/3, and the sources 1 and 2 never find the B: 1/3 + 1 + 1. A: the same with source 2: 1 + 1 + 1/3.
    # C: Prec(1, C) = 2/3, and the sources 0 and 2 find one C of three: 2/3 + 2/3 + 2/3.
    reference = list("BACCC")
    sources = [list("BBCBA"), list("ACCAC"), list("AAABC")]
    r = PrecisionRecallROVER().fit([sources], [reference]).combine([["B"], ["C"], ["A"]])
    assert r.values == ["B"] and r.decisions[0].flags == {"tie"}
    assert scores(r, 0) == {"B": 7 / 3, "A": 7 / 3, "C": 2.0}


def test_the_text_of_a_quality_keeps_an_exact_tie():
    reference, sources = list("BACCC"), [list("BBCBA"), list("ACCAC"), list("AAABC")]
    q = PrecisionRecallROVER().fit([sources], [reference]).qualities
    stored = json.dumps([[str(a) for a in q.accuracy], *[[{t: str(v) for t, v in d.items()} for d in part] for part in (q.precision, q.recall)]])
    accuracy, precision, recall = json.loads(stored)
    again = LabelQualities([F(a) for a in accuracy], *[[{t: F(v) for t, v in d.items()} for d in part] for part in (precision, recall)])
    assert again == q
    assert PrecisionRecallROVER(again).combine([["B"], ["C"], ["A"]]).decisions[0].flags == {"tie"}


def test_ties_order_goes_to_caller_order():
    rover = LabelROVER(hand((0.5, 0.9, 0.7)), ties="order")
    assert winners(rover, [["x"], ["y"], ["z"]]) == ["x"]


def test_majority_without_qualities_votes_and_ties_go_to_caller_order():
    rover = LabelROVER()
    assert winners(rover, [["x", "p"], ["y", "q"], ["x", "q"]]) == ["x", "q"]
    assert winners(rover, [["x"], ["y"], ["z"]]) == ["x"]


def test_tie_in_score_between_candidates_of_different_support_goes_to_the_accurate_source():
    # Scores tie at 0.6: two sources with 0.3 each against one source with 0.6. The lone source is the most accurate.
    q = LabelQualities((0.9, 0.5, 0.5), ({"x": 0.6}, {"y": 0.3}, {"y": 0.3}), ({}, {}, {}))
    r = TagPrecisionROVER(q).combine([["x"], ["y"], ["y"]])
    assert scores(r, 0) == {"x": 0.6, "y": 0.3 + 0.3}
    assert r.decisions[0].key == "x" and "tie" in r.decisions[0].flags
    assert TagPrecisionROVER(q, ties="order").combine([["y"], ["x"], ["y"]]).decisions[0].key == "y"


def test_higher_score_beats_accuracy():
    q = hand((0.9, 0.5, 0.5))
    assert winners(LabelROVER(q), [["x"], ["y"], ["y"]]) == ["y"]


def test_equal_precision_across_sources_and_tags_does_not_give_the_output_of_majority():
    # Precision 0.3 on A and 0.99 on B for every source: majority gives A (2 votes against 1),
    # TagPrecisionROVER gives B (0.99 against 0.3 + 0.3 = 0.6).
    q = LabelQualities((0.8,) * 3, ({"A": 0.3, "B": 0.99},) * 3, ({},) * 3)
    hyps = [["A"], ["A"], ["B"]]
    assert winners(LabelROVER(q), hyps) == ["A"]
    assert winners(TagPrecisionROVER(q), hyps) == ["B"]


def test_precision_recall_with_equal_qualities_follows_majority_when_precision_plus_recall_exceeds_one():
    # Score of a tag with k of 3 votes: k * p + (3 - k) * (1 - r). Slope p + r - 1 in k.
    hyps = [["A"], ["A"], ["B"]]
    up = LabelQualities((0.8,) * 3, ({"A": 0.7, "B": 0.7},) * 3, ({"A": 0.6, "B": 0.6},) * 3)  # slope 0.3
    assert scores(PrecisionRecallROVER(up).combine(hyps), 0) == pytest.approx({"A": 2 * 0.7 + 0.4, "B": 0.7 + 2 * 0.4}, abs=1e-12)
    assert winners(PrecisionRecallROVER(up), hyps) == ["A"]
    down = LabelQualities((0.8,) * 3, ({"A": 0.3, "B": 0.3},) * 3, ({"A": 0.4, "B": 0.4},) * 3)  # slope -0.3
    assert winners(PrecisionRecallROVER(down), hyps) == ["B"]


def accurate_supporter(ties):
    from pyrover import Token
    hyps = [[Token("X", start=0.0, end=1.0, conf=0.1)], [Token("X", start=2.0, end=3.0, conf=0.9)]]
    q = hand((0.6, 0.9))
    return TotPrecisionROVER(q, ties=ties).combine(hyps)


def test_ties_accuracy_takes_the_output_token_and_the_order_from_the_most_accurate_supporter():
    r = accurate_supporter("accuracy")
    t = r.tokens[0]
    assert (t.conf, t.start, t.end, r.decisions[0].time_source) == (0.9, 2.0, 3.0, 1)
    assert r.network.order == (1, 0) and r.decisions[0].candidates[0].sources == (1, 0)
    r = accurate_supporter("order")
    t = r.tokens[0]
    assert (t.conf, t.start, t.end, r.decisions[0].time_source) == (0.1, 0.0, 1.0, 0)
    assert r.network.order == (0, 1)


def test_vote_does_not_change_the_order_of_the_network_it_is_given():
    rover = TotPrecisionROVER(hand((0.5, 0.9, 0.7)))
    net = rover.align([["a"], ["a"], ["a"]])
    rover.vote(net)
    assert net.order == (0, 1, 2)


@pytest.mark.parametrize("cls, voter", [
    (LabelROVER, LabelVoter), (TotPrecisionROVER, TotPrecisionVoter),
    (TagPrecisionROVER, TagPrecisionVoter), (PrecisionRecallROVER, PrecisionRecallVoter),
])
def test_each_class_votes_with_its_own_voter(cls, voter):
    assert type(cls().voter) is voter
    r = ROVER(voter=voter(EXPECTED), aligner=PositionalAligner()).combine(HYPS)
    assert [scores(r, j) for j in range(3)] == [scores(fitted(cls).combine(HYPS), j) for j in range(3)]


@pytest.mark.parametrize("cls", CLASSES)
def test_copies_and_pickles_keep_the_class_the_qualities_and_the_output(cls):
    rover = fitted(cls)
    want = rover.combine(HYPS)
    for other in (copy.copy(rover), copy.deepcopy(rover), pickle.loads(pickle.dumps(rover))):
        assert type(other) is cls and other.qualities == rover.qualities
        assert other.combine(HYPS).to_dict() == want.to_dict()


@pytest.mark.parametrize("cls", CLASSES)
def test_settings_name_the_voter_and_no_scheme(cls):
    got = describe(cls(ties="order"))
    assert got["class"] == f"pyrover.labels.{cls.__name__}"
    assert got["settings"]["ties"] == "order"
    assert got["settings"]["voter"]["class"] == f"pyrover.labels.{type(cls().voter).__name__}"
    assert "scheme" not in got["settings"]["voter"]["settings"]


@pytest.mark.parametrize("cls", CLASSES)
def test_no_class_takes_a_scheme(cls):
    with pytest.raises(TypeError):
        cls(scheme="majority")
    with pytest.raises(TypeError):
        type(cls().voter)(scheme="majority")


def test_the_voter_refuses_cells_that_are_not_single_tokens():
    with pytest.raises(ValueError, match="single-token cell"):
        ROVER(voter=LabelVoter()).combine(["a b", "a"])  # a null cell
    with pytest.raises(ValueError, match="single-token cell"):
        ROVER(voter=LabelVoter()).combine(["a b", "b"])


# ---------------------------------------------------------------- errors

def test_unequal_lengths_raise():
    with pytest.raises(ValueError, match="differ in token count"):
        LabelROVER().combine([["a", "b"], ["a"]])


def test_unknown_ties():
    with pytest.raises(ValueError, match="unknown ties"):
        LabelROVER(ties="random")


def test_qualities_of_the_wrong_size():
    with pytest.raises(ValueError, match="2 sources"):
        TotPrecisionROVER(hand((0.5, 0.5))).combine([["a"], ["a"], ["a"]])
    with pytest.raises(ValueError, match="2 sources"):
        TotPrecisionROVER(hand((0.5, 0.5)), ties="order").combine([["a"], ["a"], ["a"]])
    with pytest.raises(ValueError, match="differ in length"):
        LabelQualities((0.5, 0.5), ({},), ({}, {}))
    with pytest.raises(ValueError, match="at least one source"):
        LabelQualities((), (), ())


@pytest.mark.parametrize("bad", [1.01, -0.01, float("nan"), True, "0.5"])
def test_qualities_out_of_range(bad):
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        LabelQualities((bad,), ({},), ({},))
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        LabelQualities((0.5,), ({"a": bad},), ({},))
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        LabelQualities((0.5,), ({},), ({"a": bad},))


def test_qualities_must_be_label_qualities():
    with pytest.raises(TypeError):
        LabelROVER((0.5, 0.5))


@pytest.mark.parametrize("cls", CLASSES[1:])
def test_a_weighted_class_needs_qualities(cls):
    with pytest.raises(ValueError, match="fit"):
        cls().combine([["a"], ["a"]])


def test_fit_with_mismatched_references():
    with pytest.raises(ValueError, match="1 references for 2 items"):
        LabelROVER().fit(ITEMS, REFERENCES[:1])
    with pytest.raises(ValueError, match="source 1 has 3 tokens, the reference has 4"):
        LabelROVER().fit([[list("AABB"), list("AAB")]], [list("AABB")])
    with pytest.raises(ValueError, match="item 1 has 2 sources, item 0 has 3"):
        LabelROVER().fit([ITEMS[0], ITEMS[1][:2]], REFERENCES)
    with pytest.raises(ValueError, match="empty"):
        LabelROVER().fit([], [])
    with pytest.raises(ValueError, match="no token"):
        LabelROVER().fit([[[], []]], [[]])


def test_the_class_sets_its_own_voter_aligner_and_weights():
    with pytest.raises(TypeError):
        LabelROVER(voter=LabelVoter())
    with pytest.raises(ValueError):
        LabelROVER(aligner=None, order="weight")
    with pytest.raises(TypeError):
        LabelROVER(weights=[1, 2])
    with pytest.raises(TypeError):
        LabelROVER().combine([["a"], ["a"]], weights=[1, 2])


def test_the_classes_are_rovers():
    assert issubclass(LabelROVER, ROVER)
    for cls in CLASSES:
        assert issubclass(cls, LabelROVER)


# ---------------------------------------------------------------- determinism

SCRIPT = """
from pyrover import PrecisionRecallROVER
items = [[list("AABA"), list("ABBB"), list("BABD")], [list("ABBB"), list("AABC"), list("ABCC")]]
r = PrecisionRecallROVER().fit(items, [list("AABB"), list("ABBC")])
q = r.qualities
print(q.accuracy, [sorted(d.items()) for d in q.precision], [sorted(d.items()) for d in q.recall])
print(r.combine([list("AAC"), list("BCA"), list("BDD")]).text)
"""


def run(seed):
    env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-I", "-c", SCRIPT], capture_output=True, text=True, env=env, check=True, cwd="/").stdout


def test_output_is_identical_for_two_hash_seeds():
    a, b = run(0), run(1)
    assert a == b and a.count("\n") == 2


# ---------------------------------------------------------------- simulation

TAGS = "ABCDE"
STRONG = ({"A", "B"}, {"C", "D"}, {"E"})  # tags where tagger i is right in 0.95; elsewhere 0.6


def tag_sequence(rng, n):
    return [rng.choice(TAGS) for _ in range(n)]


def tagger(rng, truth, strong, good=0.95, bad=0.6):
    out = []
    for t in truth:
        if rng.random() < (good if t in strong else bad):
            out.append(t)
        else:
            out.append(rng.choice([x for x in TAGS if x != t]))
    return out


def sample(rng, n, strong=STRONG, good=0.95, bad=0.6):
    truth = tag_sequence(rng, n)
    return truth, [tagger(rng, truth, s, good, bad) for s in strong]


SEGMENT = 50


def counts(truth, pred):
    return [(SEGMENT, sum(a != b for a, b in zip(truth[k:k + SEGMENT], pred[k:k + SEGMENT]))) for k in range(0, len(truth), SEGMENT)]


@functools.lru_cache(maxsize=None)
def simulate(seed, strong=STRONG, good=0.95, bad=0.6, fit_size=2000, test_size=5000):
    rng = random.Random(seed)
    fit_truth, fit_hyps = sample(rng, fit_size, strong, good, bad)
    test_truth, test_hyps = sample(rng, test_size, strong, good, bad)
    out = {f"tagger {i}": counts(test_truth, h) for i, h in enumerate(test_hyps)}
    for cls in CLASSES:
        rover = cls().fit([fit_hyps], [fit_truth])
        out[cls.__name__] = counts(test_truth, rover.combine(test_hyps).values)
    return out


def rate(c):
    return sum(e for _, e in c) / sum(n for n, _ in c)


def test_simulation_precision_recall_beats_majority_and_every_tagger_on_every_seed():
    # The taggers differ in recall by tag, not in precision: the errors go to the other tags without a bias.
    for seed in range(5):
        r = simulate(seed)
        p = paired_bootstrap(r["PrecisionRecallROVER"], r["LabelROVER"], B=2000, alpha=0.025, seed=seed)
        assert p.high < 0, (seed, p)
        assert rate(r["PrecisionRecallROVER"]) < min(rate(r[f"tagger {i}"]) for i in range(3))


@pytest.mark.parametrize("seed", range(5))
def test_the_simulation_gives_the_result_file(seed):
    assert close(bench("labels").run("weights", seed), bench("results").load("labels")["weights"][seed])


def test_simulation_tot_precision_gives_the_output_of_majority_with_three_sources():
    # With every accuracy above 0.5 and ties="accuracy", two sources that agree outweigh the third, and a 1-1-1 tie goes to the most
    # accurate source in both.
    rng = random.Random(3)
    truth, hyps = sample(rng, 2000)
    q = hand((0.75, 0.74, 0.66))
    base = LabelROVER(q).combine(hyps).values
    assert TotPrecisionROVER(q).combine(hyps).values == base


def test_simulation_equal_quality_gives_the_output_of_majority():
    rng = random.Random(7)
    truth, hyps = sample(rng, 2000, strong=(set(TAGS),) * 3)
    q = LabelQualities((0.8,) * 3, ({t: 0.8 for t in TAGS},) * 3, ({t: 0.8 for t in TAGS},) * 3)
    base = LabelROVER().combine(hyps).values
    for cls in CLASSES[:3]:
        assert cls(q).combine(hyps).values == base


# ---------------------------------------------------------------- the docs

@pytest.mark.parametrize("cls", CLASSES)
def test_each_class_has_a_page_in_the_index_with_its_formula(cls):
    assert f"algorithms/{cls.__name__}.md" in (ROOT / "docs" / "index.md").read_text()
    page = (ROOT / "docs" / "algorithms" / f"{cls.__name__}.md").read_text()
    assert "V(tag, tok)" in page and "```python\n" in page


def test_the_sources_have_the_quotes():
    sources = (ROOT / "docs" / "sources.md").read_text()
    assert "0.9658 + 0.0233 = 0.9991" in sources and "Maximum Entropy tagger output is chosen" in sources
