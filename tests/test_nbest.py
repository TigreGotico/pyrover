from __future__ import annotations

import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import Abstain, Hypothesis, MemberGaps, ProgressiveAligner, Token, WeightedROVER
from pyrover.nbest import NBestList, NBestROVER

ROOT = Path(__file__).resolve().parent.parent


def logs(*ps):
    return [[math.log(p)] for p in ps]


def paper_case():
    """The override example of Stolcke et al. 2000, section 5.2."""
    a = NBestList(["the x sat", "the y sat"], logs(0.55, 0.45), source="A")
    b = NBestList(["the z sat", "the y sat"], logs(0.55, 0.45), source="B")
    return [a, b]


# --- NBestList.posteriors, eq. (1) ---


def test_posteriors_of_one_score():
    # exp(log .55) / (exp(log .55) + exp(log .45)) = .55 / 1.0
    p = NBestList(["a", "b"], logs(0.55, 0.45)).posteriors()
    assert p == pytest.approx([0.55, 0.45], abs=1e-12)


def test_posteriors_of_two_scores_with_lambdas():
    # a1 = 1*log 2 + 0.5*log 4 = log 4; a2 = 0; P = 4/5 and 1/5
    nb = NBestList(["a", "b"], [[math.log(2), math.log(4)], [0.0, 0.0]], lambdas=[1, 0.5])
    assert nb.posteriors() == pytest.approx([0.8, 0.2], abs=1e-12)


def test_default_lambdas_are_one():
    # a1 = log 2 + log 4 = log 8; a2 = 0; P = 8/9 and 1/9
    nb = NBestList(["a", "b"], [[math.log(2), math.log(4)], [0.0, 0.0]])
    assert nb.posteriors() == pytest.approx([8 / 9, 1 / 9], abs=1e-12)


def test_posteriors_do_not_change_when_all_scores_shift():
    # exp(1000) overflows a float; the posteriors of a shift of 1000 are still .55 and .45
    p = NBestList(["a", "b"], [[math.log(0.55) + 1000], [math.log(0.45) + 1000]]).posteriors()
    assert p == pytest.approx([0.55, 0.45], abs=1e-12)


def test_underflow_stays_zero():
    assert NBestList(["a", "b"], [[0.0], [-1e6]]).posteriors() == [1.0, 0.0]


def test_posteriors_sum_to_one():
    rng = random.Random(1)
    scores = [[rng.uniform(-30, 0)] for _ in range(20)]
    assert math.fsum(NBestList(["a"] * 20, scores).posteriors()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (([], []), {}),
        ((["a", "b"], [[0.0]]), {}),
        ((["a", "b"], [[0.0], [0.0, 1.0]]), {}),
        ((["a"], [[]]), {}),
        ((["a"], [[float("nan")]]), {}),
        ((["a"], [[float("inf")]]), {}),
        ((["a"], [[True]]), {}),
        ((["a"], [["1"]]), {}),
        ((["a"], [[0.0]]), {"lambdas": [1.0, 1.0]}),
        ((["a"], [[0.0]]), {"lambdas": [float("inf")]}),
        ((["a"], [[0.0]]), {"lambdas": [float("nan")]}),
    ],
)
def test_nbest_list_checks(args, kwargs):
    with pytest.raises(ValueError):
        NBestList(*args, **kwargs)


# --- NBestROVER ---


def test_two_second_ranked_hypotheses_override_the_first_ranked():
    # slot 1: y = (.45 + .45) / 2 = .45; x = .55 / 2 = .275; z = .275
    result = NBestROVER().combine(paper_case())
    assert result.text == "the y sat"
    assert [d.score for d in result.decisions] == pytest.approx([1.0, 0.45, 1.0], abs=1e-12)
    cands = {c.key: c.score for c in result.decisions[1].candidates}
    assert cands == pytest.approx({"y": 0.45, "x": 0.275, "z": 0.275}, abs=1e-12)
    assert result.decisions[1].margin == pytest.approx(0.175, abs=1e-12)


def test_plain_rover_of_the_first_ranked_texts_ties():
    from pyrover import ROVER

    result = ROVER().combine(["the x sat", "the z sat"])
    assert "tie" in result.decisions[1].flags


def test_one_hypothesis_per_system_is_the_weighted_rover():
    rng = random.Random(5)
    for _ in range(500):
        n = rng.randint(1, 5)
        texts = [" ".join(rng.choice("abcd") for _ in range(rng.randint(0, 8))) for _ in range(n)]
        mu = [rng.choice([0.5, 1.0, 2.0, 3.5]) for _ in range(n)]
        lists = [NBestList([t], [[rng.uniform(-9, 0)]], source=f"S{i}") for i, t in enumerate(texts)]
        got = NBestROVER(mu).combine(lists)
        want = WeightedROVER(mu, order="weight").combine(texts)
        assert got.text == want.text, (texts, mu)
        assert [d.score for d in got.decisions] == [d.score for d in want.decisions], (texts, mu)


def test_a_zero_posterior_is_dropped_and_changes_nothing():
    a = NBestList(["the cat sat", "a dog ran"], [[0.0], [-1e6]], source="A")
    b = NBestList(["the cat sat"], [[0.0]], source="B")
    result = NBestROVER().combine([a, b])
    plain = NBestROVER().combine([NBestList(["the cat sat"], [[0.0]], source="A"), b])
    assert [h.source for h in result.dropped] == ["A#2"]
    assert [h.source for h in result.network.sources] == [h.source for h in plain.network.sources]
    assert result.text == plain.text == "the cat sat"
    assert [d.score for d in result.decisions] == [d.score for d in plain.decisions]


def test_source_names_and_weights():
    a = NBestList(["a b", "a c"], logs(0.75, 0.25), source="A")
    b = NBestList(["a b"], logs(1.0))
    result = NBestROVER([2.0, 1.0]).combine([a, b])
    got = {h.source: h.weight for h in result.network.sources}
    assert got == pytest.approx({"A#1": 1.5, "A#2": 0.5, "#1": 1.0}, abs=1e-12)


def test_a_policy_works_on_the_result():
    result = NBestROVER(policies=[Abstain(min_margin=0.2)]).combine(paper_case())
    assert result.text == "the <?> sat"


def test_to_dict():
    a = NBestList(["a b", "a c"], [[0.0], [-1e6]], source="A")
    record = NBestROVER().combine([a]).to_dict()
    assert record["text"] == "a b"
    assert record["dropped"] == ["A#2"]
    assert [s["name"] for s in record["sources"]] == ["A#1"]


def test_hypothesis_objects_and_call():
    a = NBestList([Hypothesis.of("a b"), "a c"], logs(0.5, 0.5), source="A")
    assert NBestROVER()([a, NBestList(["a b"], logs(1.0), source="B")]) == "a b"


def test_system_weight_count_is_checked():
    with pytest.raises(ValueError):
        NBestROVER([1.0]).combine(paper_case())


SCRIPT = """
import math
from pyrover.nbest import NBestList, NBestROVER
a = NBestList(["the x sat", "the y sat", "a y ran"], [[math.log(.5)], [math.log(.3)], [math.log(.2)]], source="A")
b = NBestList(["the z sat", "the y sat"], [[math.log(.55)], [math.log(.45)]], source="B")
r = NBestROVER([1.0, 2.0]).combine([a, b])
print(r.text, [(d.key, d.score, d.margin, sorted(d.flags)) for d in r.decisions])
print(r.to_dict())
"""


def run(seed):
    env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True).stdout


def test_output_does_not_depend_on_the_hash_seed():
    assert run(0) == run(1)
    assert run(0).strip()


def test_a_dropped_hypothesis_keeps_its_system_weight():
    a = NBestList(["the cat sat", "a dog ran"], [[0.0], [-1e6]], source="A")
    result = NBestROVER([3.0, 1.0]).combine([a, NBestList(["the cat sat"], [[0.0]], source="B")])
    assert [(h.source, h.weight) for h in result.dropped] == [("A#2", 3.0)]


@pytest.mark.parametrize("mu", [[0.0, 1.0], [-1.0, 1.0], [float("nan"), 1.0], [True, 1.0]])
def test_system_weights_must_be_greater_than_0(mu):
    lists = [NBestList(["a"], [[0.0]]), NBestList(["a"], [[0.0]])]
    with pytest.raises(ValueError, match="system weight"):
        NBestROVER(mu).combine(lists)


def test_an_aligner_takes_its_own_order():
    lists = [NBestList(["a b"], [[0.0]], source="A"), NBestList(["a c", "a b"], logs(0.6, 0.4), source="B")]
    result = NBestROVER(aligner=ProgressiveAligner(order="weight")).combine(lists)
    assert result.text == NBestROVER().combine(lists).text == "a b"  # b: 1 + 0.4 against c: 0.6


def dropped_case():
    a = NBestList(["the cat sat", "a dog ran"], [[0.0], [-1e6]], source="A")
    return [a, NBestList(["the cat sat"], [[0.0]], source="B")]


def test_a_policy_can_name_a_dropped_hypothesis_as_anchor():
    # cat and dog tie, cat is first. A dropped anchor is silent, so the vote stays; a live anchor replaces it
    a, _ = dropped_case()
    lists = [a, NBestList(["the dog sat"], [[0.0]], source="B")]
    texts = {
        anchor: NBestROVER(policies=[Abstain(outcome="keep_anchor", anchor=anchor)])(lists) for anchor in ("A#2", "B#1")
    }
    assert texts == {"A#2": "the cat sat", "B#1": "the dog sat"}


def test_vote_of_an_aligned_network_keeps_the_dropped_hypotheses():
    rover = NBestROVER()
    assert [h.source for h in rover.vote(rover.align(dropped_case())).dropped] == ["A#2"]


def test_combine_weights_win_over_the_constructor_weights():
    lists = [NBestList(["a"], [[0.0]], source="A"), NBestList(["a"], [[0.0]], source="B")]
    got = {h.source: h.weight for h in NBestROVER([1.0, 1.0]).combine(lists, weights=[2.0, 3.0]).network.sources}
    assert got == {"A#1": 2.0, "B#1": 3.0}


def test_without_weights_a_source_weight_is_its_posterior():
    lists = [NBestList(["a b", "a c"], logs(0.75, 0.25), source="A")]
    got = {h.source: h.weight for h in NBestROVER().combine(lists).network.sources}
    assert got == pytest.approx({"A#1": 0.75, "A#2": 0.25}, abs=1e-12)


def test_posteriors_add_exactly():
    # a_h = 1e16 + 1 - 1e16 = 1 exactly with fsum (0 with sum), so P = e / (e + 1)
    nbest = NBestList(["a", "b"], [[1e16, 1.0, -1e16], [0.0, 0.0, 0.0]])
    assert nbest.posteriors() == pytest.approx([math.e / (math.e + 1), 1 / (math.e + 1)], abs=1e-12)


def test_a_score_sum_that_is_not_finite_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        NBestList(["a", "b"], [[1e300], [0.0]], lambdas=[1e10]).posteriors()


def test_the_tokenizer_splits_the_hypotheses():
    lists = [NBestList(["ab"], [[0.0]], source="A")]
    assert NBestROVER(tokenizer=list).combine(lists).values == ["a", "b"]


def test_the_normalizer_changes_the_tokens():
    lists = [NBestList(["The cat"], [[0.0]], source="A"), NBestList(["the cat"], [[0.0]], source="B")]
    lower = lambda t: Token(t.value.lower(), t.start, t.end, t.conf, t.meta)
    result = NBestROVER(normalizer=lower).combine(lists)
    assert result.text == "the cat" and result.decisions[0].agreement == 1.0


def test_member_gaps_work_on_the_hypotheses():
    words = "a b c d e f g".split()
    lists = [
        NBestList([" ".join(words)], [[0.0]], source="A"),
        NBestList([" ".join(words)], [[0.0]], source="B"),
        NBestList(["a g"], [[0.0]], source="C"),
    ]
    result = NBestROVER(gaps=MemberGaps(min_len=3)).combine(lists)
    assert result.gaps == [(2, 1, 5)]  # C#1 is silent in slots 1 to 5
    assert result.text == "a b c d e f g"
    assert all("member_gap" in result.decisions[j].flags for j in range(1, 6))


def test_segment_bounds_use_the_meta_of_a_hypothesis():
    timed = Hypothesis((Token("x"), Token("c", 2.0, 3.0)), meta={"start": 0.0, "end": 3.0})
    lists = [NBestList([timed], [[0.0]], source="A")]
    first = NBestROVER(segment_bounds=True).combine(lists).tokens[0]
    assert (first.start, first.end) == (0.0, 2.0)  # the untimed x fills the span edge to c


def test_a_tiny_posterior_stays_in_the_network():
    lists = [NBestList(["a", "b"], [[0.0], [-700.0]], source="A")]  # e^-700 is about 1e-304
    result = NBestROVER().combine(lists)
    assert [h.source for h in result.network.sources] == ["A#1", "A#2"] and result.dropped == ()


def test_the_prepare_hook_sees_the_hypotheses():
    class Reverse(NBestROVER):
        def prepare(self, sources):
            return [Hypothesis(h.tokens[::-1], h.source, h.weight) for h in sources]

    assert Reverse()([NBestList(["a b"], [[0.0]])]) == "b a"


def test_a_score_sum_that_overflows_is_refused_as_not_finite():
    with pytest.raises(ValueError, match="not finite"):
        NBestList(["a", "b"], [[1e308, 1e308], [0, 0]]).posteriors()
