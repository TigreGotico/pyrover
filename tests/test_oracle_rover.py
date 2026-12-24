from __future__ import annotations

import itertools
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import (
    ROVER, Abstain, CharCost, Hypothesis, OracleROVER, OracleSelect, ProgressiveAligner, SplitMergeROVER, Token,
    edit_counts,
)
from pyrover.metrics import oracle_wer
from pyrover.splitmerge import JoinSplits, SplitMergeCost
from pyrover.voting import FrequencyVoter
from pyrover.sim import Channel, simulate

ROOT = Path(__file__).resolve().parent.parent

FOLD = lambda v: None if not v else tuple(x.lower() for x in v)  # noqa: E731


def timed(text, start=0.0, step=1.0):
    return Hypothesis.of([Token(w, start + step * i, start + step * (i + 1)) for i, w in enumerate(text.split())])


# --- hand cases ---


def test_docs_example_takes_the_best_word_of_each_slot():
    # slots: red|tan, car|cat, runs|jumps; the path "red cat jumps" has 0 errors against the reference
    result = OracleROVER().combine(["red car runs", "red cat runs", "tan car jumps"], "red cat jumps")
    assert result.text == "red cat jumps"
    assert edit_counts("red cat jumps", result.text).errors == 0
    assert [d.flags >= {"oracle"} for d in result.decisions] == [True, True, True]
    assert [d.key for d in result.decisions] == ["red", "cat", "jumps"]
    # the vote keeps its data: red has two supporters, tan one
    first = result.decisions[0]
    assert [c.key for c in first.candidates] == ["red", "tan"]
    assert first.cells == {0: (0,), 1: (0,), 2: (0,)}
    assert first.score == 2 / 3
    assert first.agreement == 2 / 3


def test_call_returns_the_text():
    assert OracleROVER()(["a b", "a c"], "a c") == "a c"
    assert OracleROVER()(["a b", "a c"], "a b") == "a b"


def test_a_minority_null_form_is_chosen():
    # two sources write "b", one writes nothing; the reference has no "b"
    result = OracleROVER().combine(["a b c", "a c", "a b c"], "a c")
    assert result.text == "a c"
    gap = result.decisions[1]
    assert gap.key is None and gap.tokens == ()
    assert "oracle" in gap.flags
    assert [c.key for c in gap.candidates] == ["b", None]  # the vote picked "b"


def test_an_insertion_that_the_oracle_drops():
    result = OracleROVER().combine(["a x b", "a b"], "a b")
    assert result.text == "a b"
    assert [d.tokens for d in result.decisions][1] == ()
    assert result.decisions[1].key is None


def test_an_insertion_that_the_reference_has_is_kept():
    result = OracleROVER().combine(["a x b", "a b"], "a x b")
    assert result.text == "a x b"
    assert result.decisions[1].key == "x"


def test_the_oracle_can_choose_a_word_that_one_source_wrote_against_the_vote():
    result = OracleROVER().combine(["a b", "a b", "a z"], "a z")
    assert result.text == "a z"
    assert result.decisions[1].key == "z"
    assert [c.key for c in result.decisions[1].candidates] == ["b", "z"]


# --- the reference passes the normaliser and the tokenizer ---


def test_the_reference_passes_the_normaliser():
    lower = lambda t: Token(t.value.lower(), t.start, t.end)  # noqa: E731
    result = OracleROVER(normalizer=lower).combine(["a b", "a c"], "A C")
    assert result.text == "a c"
    assert edit_counts(["a", "c"], result.text.split()).errors == 0
    # without the normaliser on the reference, "A C" would match no word: both slots would keep the first form
    assert OracleROVER().combine(["a b", "a c"], "A C").text == "a b"


def test_the_reference_passes_the_tokenizer():
    result = OracleROVER(tokenizer=list, detokenizer="".join).combine(["ab", "ac"], "ac")
    assert result.text == "ac"


def test_the_reference_can_be_a_list_of_values():
    assert OracleROVER().combine(["a b", "a c"], ["a", "c"]).text == "a c"


# --- properties against oracle_wer and brute force ---

VOCAB = [f"w{i}" for i in range(12)]
RATES = [(0.1, 0.05, 0.05), (0.3, 0.1, 0.1), (0.5, 0.2, 0.2)]


def simulated_cases(count, seed):
    rng = random.Random(seed)
    for case in range(count):
        reference = [rng.choice(VOCAB) for _ in range(rng.randint(3, 14))]
        n = rng.randint(3, 7)
        sub, dele, ins = rng.choice(RATES)
        channels = [Channel(sub, dele, ins, "none") for _ in range(n)]
        sources = [items for items, _ in simulate(reference, channels, VOCAB, seed=seed * 1000 + case)]
        yield reference, sources


def check_property(make, count, seed):
    done = 0
    for reference, sources in simulated_cases(count, seed):
        plain = ROVER(*make[0], **make[1])
        net = plain.align(sources)
        expected = oracle_wer(net, reference).errors
        got = OracleROVER(*make[0], **make[1]).combine(sources, reference)
        errors = edit_counts(reference, got.values).errors
        assert errors == expected, (reference, sources)
        assert errors <= edit_counts(reference, plain.combine(sources).values).errors
        for s in sources:
            assert errors <= edit_counts(reference, s).errors
        done += 1
    assert done == count


@pytest.mark.parametrize("count", [60, pytest.param(300, marks=pytest.mark.slow)])
@pytest.mark.parametrize("seed, options", [(1, {}), (2, {"order": "centroid"}), (3, {"cost": CharCost()})],
                         ids=["default", "centroid", "char cost"])
def test_property_of_the_oracle(seed, options, count):
    check_property(((), options), count, seed)


def test_property_weighted_sources_and_weight_order():
    count = 0
    for reference, sources in simulated_cases(60, 4):
        weights = [1.0 + (i % 3) for i in range(len(sources))]
        plain = ROVER(order="weight")
        expected = oracle_wer(plain.align(sources, weights), reference).errors
        got = OracleROVER(order="weight").combine(sources, reference, weights)
        assert edit_counts(reference, got.values).errors == expected
        count += 1
    assert count == 60


def test_property_split_merge_alignment():
    aligner = lambda: ProgressiveAligner(cost=SplitMergeCost(), boundary="unit")  # noqa: E731
    count = 0
    for reference, sources in simulated_cases(80, 5):
        net = ROVER(aligner=aligner()).align(sources)
        expected = oracle_wer(net, reference).errors
        got = OracleROVER(aligner=aligner()).combine(sources, reference)
        assert edit_counts(reference, got.values).errors == expected
        count += 1
    assert count == 80


def test_brute_force_over_all_paths():
    rng = random.Random(9)
    done = 0
    while done < 60:
        reference = [rng.choice("abc") for _ in range(rng.randint(0, 5))]
        sources = [[rng.choice("abc") for _ in range(rng.randint(0, 5))] for _ in range(rng.randint(2, 4))]
        net = ROVER().align(sources)
        forms = [
            sorted({tuple(t.value for t in net.tokens(j, s)) for s in net.order})
            for j in range(len(net.slots))
        ]
        if len(net.slots) > 7 or len(list(itertools.product(*forms))) > 20000:
            continue
        best = min(
            (edit_counts(reference, [v for f in path for v in f]).errors for path in itertools.product(*forms)),
            default=len(reference),
        )
        got = OracleROVER().combine(sources, reference)
        assert edit_counts(reference, got.values).errors == best, (reference, sources)
        done += 1


def test_joined_words_count_as_the_words_of_their_source():
    class JoinOracle(OracleROVER):
        def prepare(self, sources):
            return JoinSplits().join(sources)

    sources = [timed("ice cream is good"), timed("icecream is good"), timed("ice cream is good")]
    split = JoinOracle().combine(sources, "ice cream is good")
    assert split.text == "ice cream is good"
    assert [t.value for t in split.tokens] == ["ice", "cream", "is", "good"]
    assert [(t.start, t.end) for t in split.tokens][:2] == [(0.0, 1.0), (1.0, 2.0)]
    assert split.decisions[0].time_source == 0
    one = JoinOracle().combine(sources, "icecream is good")
    assert one.text == "icecream is good"
    assert one.decisions[0].time_source == 1
    assert edit_counts("icecream is good", one.text).errors == 0


# --- a custom key ---


def test_custom_key_the_output_is_the_surface_of_one_source_and_the_key_is_the_cell_key():
    sources = ["Red car", "red Car", "RED car"]
    oracle = OracleROVER(aligner=ProgressiveAligner(key=FOLD))
    result = oracle.combine(sources, "Red car")
    assert result.text == "Red car"
    assert [d.key for d in result.decisions] == [("red",), ("car",)]
    assert [d.time_source for d in result.decisions] == [None, None]
    result = oracle.combine(sources, "red Car")
    assert result.text == "red Car"
    # "Red CAR" matches only "Red" in slot 1; "car" and "Car" are each one error in slot 2
    result = oracle.combine(sources, "Red CAR")
    assert result.text == "Red car"
    assert edit_counts("Red CAR", result.values).errors == 1


def test_custom_key_error_count_equals_oracle_wer_on_surface_forms():
    rng = random.Random(12)
    count = 0
    for reference, sources in simulated_cases(100, 6):
        cased = [[w.upper() if rng.random() < 0.4 else w for w in s] for s in sources]
        reference = [w.upper() if rng.random() < 0.4 else w for w in reference]
        aligner = ProgressiveAligner(key=FOLD)
        net = ROVER(aligner=aligner).align(cased)
        expected = oracle_wer(net, reference, lower=False).errors
        got = OracleROVER(aligner=ProgressiveAligner(key=FOLD)).combine(cased, reference)
        assert edit_counts(reference, got.values).errors == expected
        # every output token is the surface token of a cell of its slot
        for d in got.decisions:
            surfaces = {net.values(d.index, s) for s in net.order}
            assert tuple(t.value for t in d.tokens) in surfaces
        count += 1
    assert count == 100


def test_the_key_of_the_decision_is_the_key_of_the_chosen_cell_not_the_supporter_form():
    # the vote form of the key (lower case) differs from the surface chosen by the oracle
    sources = ["Hi there", "hi there", "hi there"]
    result = OracleROVER(aligner=ProgressiveAligner(key=FOLD)).combine(sources, "Hi there")
    assert result.decisions[0].key == ("hi",)
    assert result.text == "Hi there"


# --- times ---


def test_times_of_the_chosen_cell():
    a = Hypothesis.of([Token("a", 0, 1), Token("b", 1, 2)])
    b = Hypothesis.of([Token("a", 0.1, 1.1), Token("c", 1.2, 2.5)])
    result = OracleROVER().combine([a, b], "a c")
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0, 1), ("c", 1.2, 2.5)]
    assert [d.time_source for d in result.decisions] == [0, 1]
    result = OracleROVER().combine([a, b], "a b")
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0, 1), ("b", 1, 2)]
    assert result.decisions[1].time_source == 0


def test_the_first_source_in_merge_order_with_that_form_gives_the_times():
    a = Hypothesis.of([Token("a", 0, 1)], weight=1.0)
    b = Hypothesis.of([Token("a", 5, 6)], weight=2.0)
    result = OracleROVER(order="weight").combine([a, b], "a")
    assert result.network.order == (1, 0)
    assert [(t.start, t.end) for t in result.tokens] == [(5, 6)]
    assert result.decisions[0].time_source == 1
    given = OracleROVER().combine([a, b], "a")
    assert [(t.start, t.end) for t in given.tokens] == [(0, 1)]
    assert given.decisions[0].time_source == 0


def test_a_chosen_cell_without_times_borrows_the_span_of_another_cell():
    a = Hypothesis.of([Token("a", 0, 1), Token("b", 1, 2)])
    b = Hypothesis.of([Token("a"), Token("c")])
    result = OracleROVER().combine([a, b], "a c")
    assert [t.value for t in result.tokens] == ["a", "c"]
    assert (result.tokens[1].start, result.tokens[1].end) == (1, 2)
    assert "time_borrowed" in result.decisions[1].flags
    assert result.decisions[1].time_source == 0
    assert "oracle" in result.decisions[1].flags


def test_a_run_without_times_is_interpolated_between_its_neighbours():
    a = Hypothesis.of([Token("a", 0, 1), Token("x"), Token("b", 3, 4)])
    b = Hypothesis.of([Token("a", 0, 1), Token("y"), Token("b", 3, 4)])
    result = OracleROVER().combine([a, b], "a y b")
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0, 1), ("y", 1, 3), ("b", 3, 4)]
    assert result.decisions[1].flags >= {"oracle", "time_interpolated"}


def test_a_null_decision_has_no_times_and_no_source():
    a = Hypothesis.of([Token("a", 0, 1), Token("x", 1, 2), Token("b", 2, 3)])
    b = Hypothesis.of([Token("a", 0, 1), Token("b", 2, 3)])
    result = OracleROVER().combine([a, b], "a b")
    assert result.decisions[1].time_source is None and result.decisions[1].tokens == ()


# --- arguments and empty input ---


def test_policies_and_voter_raise_type_error():
    with pytest.raises(TypeError, match="^OracleROVER does not vote: it takes no policies$"):
        OracleROVER(policies=[Abstain()])
    with pytest.raises(TypeError, match="OracleROVER sets its own voter"):
        OracleROVER(voter=FrequencyVoter())
    with pytest.raises(TypeError):
        OracleROVER(policies=())


def test_weights_count_is_checked():
    with pytest.raises(ValueError):
        OracleROVER().combine(["a", "b"], "a", weights=[1.0])


def test_a_reference_with_no_tokens():
    # no slot has a null cell: every path has 2 errors, and the first form of each slot wins
    result = OracleROVER().combine(["a b", "a c"], "")
    assert result.text == "a b"
    assert edit_counts([], result.values).errors == 2
    # the null cell of the second slot is the only deletion that the source offers
    result = OracleROVER().combine(["a b", "a"], "")
    assert result.text == "a"
    assert result.decisions[1].key is None


def test_sources_with_no_tokens():
    result = OracleROVER().combine(["", ""], "a b")
    assert result.decisions == [] and result.text == ""
    result = OracleROVER().combine(["", "a"], "a")
    assert result.text == "a"
    assert OracleROVER().combine(["", ""], "").text == ""


def test_the_vote_data_is_that_of_the_rover_vote():
    sources = ["a b c", "a x c", "a b d"]
    vote = ROVER().combine(sources)
    got = OracleROVER().combine(sources, "a x d")
    for v, o in zip(vote.decisions, got.decisions):
        assert o.candidates == v.candidates
        assert (o.score, o.margin, o.agreement, o.cells) == (v.score, v.margin, v.agreement, v.cells)
    assert got.text == "a x d"


def test_the_flag_oracle_is_on_every_decision_and_no_other_decision_flag_is_lost():
    result = OracleROVER().combine(["a b", "a c", "a d"], "a c")
    assert "tie" in result.decisions[1].flags
    assert all("oracle" in d.flags for d in result.decisions)


def test_oracle_rover_matches_oracle_select_when_the_sources_agree_in_length_and_differ_in_one_place():
    sel = OracleSelect().combine(["a b c", "a x c"], "a x c")
    assert OracleROVER().combine(["a b c", "a x c"], "a x c").text == sel.text


# --- determinism ---

SCRIPT = """
import random
from pyrover import OracleROVER, Hypothesis, Token

rng = random.Random(3)
for _ in range(60):
    ref = [rng.choice("abcd") for _ in range(rng.randint(0, 10))]
    srcs = [[Token(rng.choice("abcd"), float(i), float(i + 1)) for i in range(rng.randint(0, 10))] for _ in range(rng.randint(2, 5))]
    for kw in ({}, {"order": "centroid"}):
        r = OracleROVER(**kw).combine(srcs, ref)
        print(r.text, [(d.key, d.time_source, sorted(d.flags)) for d in r.decisions])
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT).stdout


def test_same_output_for_two_hash_seeds():
    first, second = run(0), run(1)
    assert len(first.splitlines()) == 120
    assert first == second


def test_segment_bounds_give_times_to_a_run_with_one_timed_neighbour():
    meta = {"start": 0.0, "end": 2.0}
    a = Hypothesis((Token("a", 0, 1), Token("x")), meta=meta)
    b = Hypothesis((Token("a", 0, 1), Token("y")), meta=meta)
    bounded = OracleROVER(segment_bounds=True).combine([a, b], "a y")
    assert [(t.value, t.start, t.end) for t in bounded.tokens] == [("a", 0, 1), ("y", 1.0, 2.0)]
    assert "time_interpolated" in bounded.decisions[1].flags
    free = OracleROVER().combine([a, b], "a y")
    assert [(t.start, t.end) for t in free.tokens] == [(0, 1), (None, None)]


def test_flags_of_the_vote_tokens_do_not_stay_on_the_chosen_cell():
    # the vote takes "x" (two sources, no times) with borrowed times; the oracle takes "y" with its own times
    sources = [Hypothesis.of([Token("x")]), Hypothesis.of([Token("x")]), Hypothesis.of([Token("y", 4, 5)])]
    assert "time_borrowed" in ROVER().combine(sources).decisions[0].flags
    got = OracleROVER().combine(sources, "y")
    assert got.decisions[0].flags == {"oracle"}
    assert got.decisions[0].time_source == 2


def test_the_weights_of_the_constructor_do_not_apply_to_the_reference():
    result = OracleROVER(weights=[1, 2]).combine(["a b", "a c"], "a b")
    assert result.text == "a b"



def test_a_tuple_token_and_a_form_of_two_tokens_in_one_slot_are_not_confused():
    # one slot: source 0 holds the token ("a", "b"), source 1 holds the two tokens a and b (an n:1 cell).
    # Both forms have the path entry ("a", "b"). Against the reference a b, only the two tokens are right.
    from pyrover import Hypothesis, Token
    from pyrover.network import Network
    from pyrover.align import Step

    class HandAligner:
        def build(self, hyps):
            net = Network(hyps)
            net.seed(0)
            net.merge(1, [Step(items=(0, 2), slots=(0, 1))])
            return net

    one = Hypothesis((Token(("a", "b")),))
    two = Hypothesis((Token("a"), Token("b")))
    out = OracleROVER(aligner=HandAligner()).combine([one, two], ["a", "b"])
    assert len(out.decisions) == 1
    assert [t.value for t in out.tokens] == ["a", "b"]  # the tuple token would give 2 errors
