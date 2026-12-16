from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import ROVER, Abstain, Hypothesis, LVROVER, PositionalAligner, Protect, Token

ROOT = Path(__file__).resolve().parent.parent

SEVEN = ["a b c", "a b c", "a g c", "a h c", "e f c", "e f c", "e f c"]


def kept(texts, weights=None):
    sources = [Hypothesis.of(t, weight=None if weights is None else weights[i]) for i, t in enumerate(texts)]
    return [" ".join(str(t.value) for t in h.tokens) for h in LVROVER().prepare(sources)]


# --- token-count vote (Algorithm 1) ---


def test_count_vote_keeps_the_majority_count_in_caller_order():
    # counts 3, 2, 3, 4 -> sums {3: 2, 2: 1, 4: 1}; 3 wins
    assert kept(["a b c", "a b", "a x c", "a b c d"]) == ["a b c", "a x c"]


def test_count_vote_uses_the_weights():
    # counts 3, 2, 3, 4 with weights 1, 3, 1, 1 -> sums {3: 2, 2: 3, 4: 1}; 2 wins
    assert kept(["a b c", "a b", "a x c", "a b c d"], [1, 3, 1, 1]) == ["a b"]


def test_count_tie_goes_to_the_smaller_count():
    # counts 3 and 2, sums 1 and 1: the smaller count, 2, wins
    assert kept(["a b c", "a b"]) == ["a b"]
    assert kept(["a b", "a b c"]) == ["a b"]


def test_network_holds_only_the_kept_sources():
    result = LVROVER().combine(["a b c", "a b", "a x c", "a b c d"])
    assert len(result.network.sources) == 2
    assert [d.cells for d in result.decisions] == [{0: (0,), 1: (0,)}, {0: (1,), 1: (1,)}, {0: (2,), 1: (2,)}]
    # slot 1: b and x tie at 1, b is from the earlier source
    assert result.text == "a b c"


# --- PositionalAligner ---


def test_positional_aligner_fills_the_network():
    net = PositionalAligner().build([Hypothesis.of("a b"), Hypothesis.of("c d")])
    assert net.pretty() == "a b\nc d"
    assert net.order == (0, 1)
    assert [s.weights for s in net.slots] == [{"a": 1.0, "c": 1.0}, {"b": 1.0, "d": 1.0}]
    assert [s.cells for s in net.slots] == [{0: (0,), 1: (0,)}, {0: (1,), 1: (1,)}]


def test_positional_aligner_rejects_different_lengths():
    with pytest.raises(ValueError):
        PositionalAligner().build([Hypothesis.of("a b"), Hypothesis.of("a")])


def test_positional_aligner_empty_inputs():
    assert PositionalAligner().build([]).slots == []
    assert PositionalAligner().build([Hypothesis.of(""), Hypothesis.of("")]).slots == []


# --- Algorithm 2: the path constraint ---


def test_no_lexicon_gives_the_forward_pass():
    # forward: slot 0 a 4 > e 3, next {b, g, h}; slot 1 b 2 (f is not in next); slot 2 c 7 -> "a b c".
    # backward: c 7, prev {b, g, h, f}; f 3; prev {e}; e -> "e f c". Both 0 in lexicon: forward wins.
    assert LVROVER().combine(SEVEN).text == "a b c"
    assert LVROVER(None)(SEVEN) == "a b c"


def test_plain_rover_has_no_path_constraint():
    # slot 1 votes b 2, g 1, h 1, f 3 -> f
    assert ROVER()(SEVEN) == "a f c"


def test_lexicon_of_the_minority_path():
    # forward: slot 0 in-lexicon {e: 3} beats a 4 (not in lexicon); f 3; c 7 -> "e f c", 3 in lexicon.
    # backward: c 7, prev {b, g, h, f}; in-lexicon {f: 3}; prev {e}; e 3 -> "e f c", 3 in lexicon.
    assert LVROVER({"e", "f", "c"})(SEVEN) == "e f c"


def test_lexicon_of_the_majority_path():
    # forward: a 4, next {b, g, h}; in-lexicon b 2, g 1 (h is out of lexicon) -> b; c 7 -> "a b c".
    # backward: c 7, prev {b, g, h, f}; in-lexicon b 2, g 1 beat f 3 -> b; prev {a}; a 4 -> "a b c".
    assert LVROVER({"a", "b", "c", "g"})(SEVEN) == "a b c"


def test_backward_pass_wins_with_more_lexicon_words():
    # lexicon {q}. Sources "a p", "a p", "b q".
    # forward: slot 0 a 2 > b 1 (none in lexicon), next {p}; slot 1 p 2 (q is not in next) -> "a p", 0 in lexicon.
    # backward: slot 1 in-lexicon {q: 1} beats p 2, prev {b}; slot 0 b -> "b q", 1 in lexicon.
    # 1 > 0: the backward pass wins.
    result = LVROVER({"q"}).combine(["a p", "a p", "b q"])
    assert result.text == "b q"
    assert [d.key for d in result.decisions] == ["b", "q"]
    assert ROVER()(["a p", "a p", "b q"]) == "a p"


def test_forward_pass_wins_a_tie_in_lexicon_words():
    # lexicon {a, q}. Sources "a p", "a p", "b q".
    # forward: in-lexicon {a: 2} -> a, next {p}; slot 1 p 2 -> "a p", 1 in lexicon.
    # backward: slot 1 in-lexicon {q: 1} beats p 2, prev {b}; b -> "b q", 1 in lexicon.
    # 1 = 1 with different outputs: the forward pass wins.
    assert LVROVER({"a", "q"})(["a p", "a p", "b q"]) == "a p"


# --- votes, weights, ties ---


def test_weights_change_the_winner_of_a_slot():
    # y 2 against x 1 without weights; weights 3, 1, 1: x 3 against y 2
    assert LVROVER()(["x", "y", "y"]) == "y"
    assert LVROVER(weights=[3, 1, 1])(["x", "y", "y"]) == "x"
    assert LVROVER()(["x", "y", "y"], weights=[3, 1, 1]) == "x"


def test_weight_tie_goes_to_the_earliest_source():
    assert LVROVER()(["b", "a"]) == "b"
    assert LVROVER()(["a", "b"]) == "a"
    # a weight sum tie: b 1 + 1 = 2 against a 2
    assert LVROVER()(["a", "b", "b"], weights=[2, 1, 1]) == "a"


def test_decision_fields():
    result = LVROVER().combine(["a b", "a b", "a c"])
    first, second = result.decisions
    assert first.key == "a" and first.score == 1.0 and first.margin is None and first.agreement == 1.0
    assert [(c.key, c.weight, c.sources) for c in first.candidates] == [("a", 3, (0, 1, 2))]
    assert second.key == "b" and second.agreement == 2 / 3
    assert second.score == 2 / 3
    assert second.margin == 2 / 3 - 1 / 3
    assert [(c.key, c.weight, c.sources) for c in second.candidates] == [("b", 2, (0, 1)), ("c", 1, (2,))]
    assert second.cells == {0: (1,), 1: (1,), 2: (1,)}
    assert second.flags == set()


def test_tie_flag_and_candidates_ranked_in_lexicon_first():
    result = LVROVER({"y"}).combine(["x", "y"])
    d = result.decisions[0]
    # in-lexicon y wins although x is first
    assert d.key == "y"
    assert [c.key for c in d.candidates] == ["y", "x"]
    assert d.margin == 0 and d.flags == set()


# --- edge cases ---


def test_no_sources():
    result = LVROVER().combine([])
    assert result.text == "" and result.decisions == []


def test_all_sources_empty():
    assert LVROVER({"a"}).combine(["", ""]).text == ""


def test_one_source():
    assert LVROVER()(["a b c"]) == "a b c"
    assert LVROVER({"a"})(["a b c"]) == "a b c"


def test_callable_lexicon():
    # "Hello" and "hello" are both in the lexicon: hello 2 beats Hello 1; next {w, z}; w 2 (S1 w counts: w in next)
    lexicon = lambda token: token.lower() == "hello"
    assert LVROVER(lexicon)(["Hello w", "hello w", "hello z"]) == "hello w"


def test_tokens_that_are_not_strings():
    sources = [[1, 2], [1, 3], [1, 2]]
    # lexicon {1, 2}: slot 0 is 1 (3); next {2, 3}; slot 1 in-lexicon {2: 2} -> [1, 2].
    # lexicon {1, 3}: slot 1 in-lexicon {3: 1} beats 2 (2) -> [1, 3], in both passes.
    assert LVROVER({1, 2}).combine(sources).values == [1, 2]
    assert LVROVER({1, 3}).combine(sources).values == [1, 3]


def test_engine_never_changes_a_token():
    assert LVROVER({"hello"})(["Hello", "Hello"]) == "Hello"


def test_output_times_come_from_the_supporters():
    # weights 1, 1, 2: the heaviest timed supporter of each winner gives the times.
    s1 = [Token("a", 0.0, 1.0), Token("b", 1.0, 2.0)]
    s2 = [Token("a", 0.2, 1.2), Token("c", 1.2, 2.2)]
    s3 = [Token("a", 0.1, 1.1), Token("b", 1.1, 2.4)]
    result = LVROVER(weights=[1, 1, 2]).combine([s1, s2, s3])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0.1, 1.1), ("b", 1.1, 2.4)]


def test_untimed_winner_is_interpolated():
    s = [Token("a", 0.0, 1.0), Token("b"), Token("c", 2.0, 3.0)]
    result = LVROVER().combine([s, s])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("a", 0.0, 1.0), ("b", 1.0, 2.0), ("c", 2.0, 3.0)]
    assert result.decisions[1].flags == {"time_interpolated"}


def test_normalizer_runs_before_the_count_vote():
    rover = LVROVER(normalizer=lambda t: Token(t.value.lower()))
    assert rover(["A B", "a b", "a x"]) == "a b"


# --- determinism ---

SCRIPT = """
import random
from pyrover import LVROVER

rng = random.Random(11)
lexicon = set("abc")
for _ in range(80):
    sources = [
        " ".join(rng.choice("abcdefg") for _ in range(rng.choice([3, 3, 3, 4])))
        for _ in range(rng.randint(1, 7))
    ]
    weights = [rng.choice([1, 1, 2]) for _ in sources]
    for lex in (None, lexicon):
        result = LVROVER(lex).combine(sources, weights)
        print(result.text)
        print([(d.key, d.score, d.margin, [(c.key, c.weight) for c in d.candidates]) for d in result.decisions])
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT
    )
    return done.stdout


def test_output_is_identical_for_three_hash_seeds():
    outputs = [run(seed) for seed in (0, 1, 2)]
    assert len(outputs[0].splitlines()) == 320
    assert outputs[0] == outputs[1] == outputs[2]


# --- policies on the kept sources ---

OFF_PATH = ["q", "a b", "a b", "a c", "e f"]
OFF_PATH_WEIGHTS = [1, 1, 1, 1, 1.5]


@pytest.mark.parametrize(
    "action, text, flags",
    [
        ("flag", "a b", {"critical_disagreement"}),
        ("keep_anchor", "a b", {"critical_disagreement"}),
        ("abstain", "a <?>", {"critical_disagreement", "abstained"}),
    ],
)
def test_protect_with_a_reference_token_off_the_path(action, text, flags):
    # The heaviest source (weight 1.5) writes "e f". The path "a b" excludes "f" from the candidates
    # of slot 1 (b 2, c 1), so the reference cell is not a candidate: it makes no override and no switch.
    policy = Protect({"x": {"b"}}, action=action)
    result = LVROVER(weights=OFF_PATH_WEIGHTS, policies=[policy]).combine(OFF_PATH)
    assert [c.key for c in result.decisions[1].candidates] == ["b", "c"]
    assert result.text == text
    assert result.decisions[0].flags == set()
    assert result.decisions[1].flags == flags


def test_abstain_keep_anchor_with_an_anchor_token_off_the_path():
    # Source 3 of the network writes "e f". Both slots are contested (margins 1.5/4.5 and 1/4.5, min 0.5).
    # The anchor keeps its own word, whether or not it is a candidate.
    policy = Abstain(min_margin=0.5, outcome="keep_anchor", anchor=3)
    result = LVROVER(weights=OFF_PATH_WEIGHTS, policies=[policy]).combine(OFF_PATH)
    assert result.text == "e f"
    assert [d.flags for d in result.decisions] == [{"kept_anchor"}, {"kept_anchor"}]


# --- dropped sources ---


def named_sources():
    return [
        Hypothesis.of("q", source="ref"),
        Hypothesis.of("a b", source="m1"),
        Hypothesis.of("a c", source="m2"),
        Hypothesis.of("a b", source="m3"),
    ]


def test_result_holds_the_dropped_sources_in_caller_order():
    result = LVROVER().combine(["a b c", "a b", "a x c", "a b c d"])
    assert [[t.value for t in h.tokens] for h in result.dropped] == [["a", "b"], ["a", "b", "c", "d"]]
    assert result.dropped == tuple(result.dropped)
    assert [len(result.network.sources), len(result.dropped)] == [2, 2]


def test_dropped_sources_are_the_prepared_ones():
    result = LVROVER(normalizer=lambda t: Token(t.value.upper())).combine(["a b c", "a", "a b c"])
    assert [t.value for t in result.dropped[0].tokens] == ["A"]


def test_other_engines_drop_nothing():
    assert ROVER().combine(["a b", "a"]).dropped == ()
    assert LVROVER().combine(["a b", "a c"]).dropped == ()


def test_abstain_keep_anchor_names_a_dropped_source():
    policy = Abstain(min_margin=0.5, outcome="keep_anchor", anchor="ref")
    result = LVROVER(policies=[policy]).combine(named_sources())
    assert result.text == "a b"
    assert [d.flags for d in result.decisions] == [set(), set()]


@pytest.mark.parametrize("action", ["flag", "keep_anchor"])
def test_protect_names_a_dropped_source_as_silent(action):
    policy = Protect({"x": {"b"}}, action=action, anchor="ref")
    result = LVROVER(policies=[policy]).combine(named_sources())
    assert result.text == "a b"
    assert [d.flags for d in result.decisions] == [set(), {"critical_disagreement"}]


def test_a_name_that_matches_no_source_still_raises():
    policy = Abstain(min_margin=0.5, outcome="keep_anchor", anchor="rfe")
    with pytest.raises(ValueError):
        LVROVER(policies=[policy]).combine(named_sources())
    with pytest.raises(ValueError):
        LVROVER(policies=[Protect({"x": {"b"}}, anchor="rfe")]).combine(named_sources())


# --- arguments that LVROVER sets itself ---


@pytest.mark.parametrize("name, value", [("voter", object()), ("order", "weight"), ("cost", object()), ("gaps", object())])
def test_arguments_that_lvrover_sets_are_refused(name, value):
    with pytest.raises(ValueError, match=f"LVROVER sets its own {name}$"):
        LVROVER(**{name: value})


# --- the tie flag ---


def test_tie_needs_the_same_lexicon_group():
    assert "tie" not in LVROVER({"a"}).combine(["a", "b"]).decisions[0].flags
    assert LVROVER({"a"}).combine(["a", "b"]).decisions[0].margin == 0
    assert "tie" in LVROVER().combine(["a", "b"]).decisions[0].flags
    assert "tie" in LVROVER({"a", "b"}).combine(["a", "b"]).decisions[0].flags
