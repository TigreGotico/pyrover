"""`Arbitrate`: a judge settles each run of contested slots. Expected values are hand arithmetic."""
import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass

import pytest

from pyrover import (
    ROVER, Abstain, Arbitrate, Blend, Hypothesis, MemberGaps, ProgressiveAligner, Protect, SplitMergeROVER,
    TimeROVER, Token, describe,
)
from pyrover.align import Step
from pyrover.diagnostics import contested
from pyrover.network import Network, Span
from pyrover.policies import ContestedSpan, SpanForm

# Slots 1 and 2 are three-way ties. Slot 4 has 2 votes against 1, a margin of 1/3, so it is not contested.
THREE = ["a b c d e", "a x y d e", "a p q d f"]


class Judge:
    """Records each span; answers from a list, or with a function of the span."""

    def __init__(self, answer=None):
        self.answer = answer
        self.spans = []

    def __call__(self, span):
        self.spans.append(span)
        if isinstance(self.answer, list):
            return self.answer[len(self.spans) - 1]
        return self.answer(span) if callable(self.answer) else self.answer


def combine(sources, judge, weights=None, **kwargs):
    return ROVER(policies=[Arbitrate(judge, **kwargs)]).combine(sources, weights)


def timed(*words):
    return [Token(w, float(i), float(i + 1)) for i, w in enumerate(words)]


def times(decision):
    return [(t.value, t.start, t.end) for t in decision.tokens]


def test_adjacent_contested_slots_are_one_span():
    judge = Judge(("p", "q"))
    result = combine(THREE, judge)
    assert judge.spans == [
        ContestedSpan(
            ("a",),
            ("d", "e"),
            (SpanForm(("b", "c"), (0,), 1.0), SpanForm(("x", "y"), (1,), 1.0), SpanForm(("p", "q"), (2,), 1.0)),
        )
    ]
    assert result.text == "a p q d e"
    assert ["arbitrated" in d.flags for d in result.decisions] == [False, True, True, False, False]
    with pytest.raises(FrozenInstanceError):
        judge.spans[0].left = ()


def test_an_agreed_slot_splits_the_runs_and_the_context_is_the_current_output():
    judge = Judge([("x",), ("y",)])
    result = combine(["a b c d", "a x c y"], judge, context=2)
    first, second = judge.spans
    assert (first.left, first.right) == (("a",), ("c", "d"))
    assert (second.left, second.right) == (("x", "c"), ())
    assert result.text == "a x c y"


def test_spans_at_the_start_and_at_the_end():
    judge = Judge()
    combine(["a m n b", "x m n y"], judge, context=1)
    assert [(s.left, s.right) for s in judge.spans] == [((), ("m",)), (("n",), ())]


def test_the_whole_input_is_one_span_and_context_0_is_empty():
    judge = Judge(("c", "d"))
    result = combine(["a b", "c d"], judge)
    assert [(s.left, s.right) for s in judge.spans] == [((), ())]
    assert result.text == "c d"
    judge = Judge()
    combine(THREE, judge, context=0)
    assert [(s.left, s.right) for s in judge.spans] == [((), ())]


def test_min_margin_and_min_agreement_select_the_slots_of_abstain():
    for kwargs in ({"min_margin": 0.34}, {"min_agreement": 0.7}):
        judge = Judge()
        combine(THREE, judge, **kwargs)  # slot 4: margin 1/3, agreement 2/3
        assert [s.right for s in judge.spans] == [("d", "e"), ()], kwargs
        masked = ROVER(policies=[Abstain(**kwargs)]).combine(THREE)
        assert masked.text == "a <?> <?> d <?>"


def test_an_input_without_contest_calls_no_judge():
    judge = Judge()
    assert combine(["a b", "a b"], judge).text == "a b"
    assert combine([], judge).text == ""
    assert judge.spans == []


def test_a_source_that_is_silent_in_the_span_gives_no_form():
    # "a z" pairs z with slot 2 and is null in slot 1: a member gap there
    judge = Judge()
    rover = ROVER(gaps=MemberGaps(1), policies=[Arbitrate(judge)])
    rover.combine(["a b c", "a x y", "a z"])
    assert judge.spans[0].forms == (SpanForm(("b", "c"), (0,), 1.0), SpanForm(("x", "y"), (1,), 1.0))
    judge = Judge()
    combine(["a b c", "a x y", "a z"], judge)
    assert judge.spans[0].forms[2] == SpanForm(("z",), (2,), 1.0)


def test_the_judge_can_choose_the_empty_form():
    judge = Judge(())
    result = combine(["a b c", "a c"], judge)
    assert [f.values for f in judge.spans[0].forms] == [("b",), ()]
    assert result.text == "a c"
    d = result.decisions[1]
    assert (d.key, d.tokens, d.time_source) == (None, (), None)
    assert "arbitrated" in d.flags and "unproposed" not in d.flags


def split_network():
    """Slot 1 holds the two tokens "b c" of source 0 against the one token "x" of source 1."""
    net = Network([Hypothesis.of("a b c"), Hypothesis.of("a x")])
    net.seed(0)
    net.merge(1, [Step((0, 1), (0, 1)), Step((1, 2), (1, 3))])
    return net


def test_a_cell_with_several_tokens_gets_its_span_key():
    judge = Judge(("x",))
    result = ROVER(policies=[Arbitrate(judge)]).vote(split_network())
    assert [f.values for f in judge.spans[0].forms] == [("b", "c"), ("x",)]
    assert (result.text, result.decisions[1].key) == ("a x", "x")

    result = ROVER().vote(split_network())
    Abstain(outcome="keep_anchor", anchor=1)(result)
    result.decisions[1].flags.clear()
    Arbitrate(Judge(("b", "c")))(result)
    assert result.text == "a b c"
    assert result.decisions[1].key == Span(("b", "c"))


@pytest.mark.parametrize("answer, text", [(("icecream",), "x icecream"), (("gelato",), "x gelato"), (("ice", "cream"), "x ice cream")])
def test_a_joined_token_offers_and_writes_the_words_of_its_source(answer, text):
    judge = Judge(answer)
    sources = [["x", "icecream"], [Token("x"), Token("ice", 1.0, 1.5), Token("cream", 1.5, 2.0)], ["x", "gelato"]]
    result = SplitMergeROVER(policies=[Arbitrate(judge, min_margin=0.5)]).combine(sources)
    assert judge.spans[0].forms == (
        SpanForm(("icecream",), (0,), 1.0),
        SpanForm(("ice", "cream"), (1,), 1.0),
        SpanForm(("gelato",), (2,), 1.0),
    )
    assert result.text == text
    d = result.decisions[1]
    assert all(type(t) is Token for t in d.tokens)
    assert ("split_merge" in d.flags) == (answer == ("ice", "cream"))  # the words of the vote stay as they are
    assert d.key == ("gelato" if answer == ("gelato",) else "icecream")


def test_the_chosen_source_keeps_its_own_times():
    result = combine([timed("a", "b"), [Token("a"), Token("c", 1.1, 1.9)]], Judge(("c",)))
    d = result.decisions[1]
    assert times(d) == [("c", 1.1, 1.9)]
    assert d.time_source == 1 and "time_borrowed" not in d.flags


def test_a_chosen_source_without_times_borrows_them():
    result = combine([timed("a", "b"), ["a", "c"]], Judge(("c",)))
    d = result.decisions[1]
    assert times(d) == [("c", 1.0, 2.0)]
    assert d.time_source == 0 and "time_borrowed" in d.flags


def test_the_heaviest_source_of_a_form_gives_its_cells():
    sources = [[Token("x", 0.0, 1.0)], [Token("y", 5.0, 6.0)], [Token("y", 7.0, 8.0)]]
    judge = Judge(("y",))
    result = combine(sources, judge, weights=[4.0, 1.0, 2.0], min_margin=0.2)  # margin (4 - 3) / 7
    assert judge.spans[0].forms == (SpanForm(("x",), (0,), 4.0), SpanForm(("y",), (1, 2), 3.0))
    assert times(result.decisions[0]) == [("y", 7.0, 8.0)]
    result = combine(sources, Judge(("y",)), weights=[2.0, 1.0, 1.0])
    assert times(result.decisions[0]) == [("y", 5.0, 6.0)]  # equal weights: merge order


def test_forms_are_heaviest_first_then_merge_order():
    judge = Judge()
    combine(["x", "y", "z", "w"], judge, weights=[1.0, 2.0, 1.0, 2.0], min_margin=1.0)
    assert [f.values for f in judge.spans[0].forms] == [("y",), ("w",), ("x",), ("z",)]


def test_none_keeps_the_vote_and_sets_no_flag():
    plain = ROVER().combine(THREE)
    result = combine(THREE, Judge(None))
    assert result.to_dict() == plain.to_dict()


def test_an_answer_equal_to_the_vote_settles_the_span():
    plain = ROVER().combine(THREE)
    result = combine(THREE, Judge(("b", "c")))
    assert result.text == plain.text
    assert [d.flags - p.flags for d, p in zip(result.decisions, plain.decisions)] == [set(), {"arbitrated"}, {"arbitrated"}, set(), set()]


@pytest.mark.parametrize("answer", [("b", "y"), ("zz",)])
def test_an_answer_that_is_no_offered_form_raises(answer):
    with pytest.raises(ValueError, match="not an offered form or None"):
        combine(THREE, Judge(answer))


@pytest.mark.parametrize("free_form", [False, True])
@pytest.mark.parametrize("answer", [["p", "q"], "p q"])
def test_an_answer_that_is_no_tuple_raises(answer, free_form):
    with pytest.raises(ValueError, match="must return a tuple of values or None"):
        combine(THREE, Judge(answer), free_form=free_form)


def test_a_free_form_with_none_changes_no_slot():
    result = ROVER().combine(["a b", "c d"])
    before = result.to_dict()
    with pytest.raises(ValueError, match="None"):
        Arbitrate(Judge(("z", None)), free_form=True)(result)
    assert result.to_dict() == before


def test_a_span_with_no_form_is_judged_only_for_a_free_form():
    # each source has a member gap in one of the two slots of the span
    sources = [
        [Token("p", 0.0, 1.0)], [Token("r", 0.0, 1.0)], [Token("m", 5.0, 6.0)], [Token("n", 5.0, 6.0)],
    ]
    plain = TimeROVER(gaps=MemberGaps(1)).combine(sources)
    judge = Judge()
    result = TimeROVER(gaps=MemberGaps(1), policies=[Arbitrate(judge)]).combine(sources)
    assert judge.spans == []
    assert result.to_dict() == plain.to_dict()
    judge = Judge(("s",))
    result = TimeROVER(gaps=MemberGaps(1), policies=[Arbitrate(judge, free_form=True)]).combine(sources)
    assert [span.forms for span in judge.spans] == [()]
    assert result.values == ["s"]


def test_a_free_form_drops_the_time_flags_and_time_source_of_the_vote():
    plain = ROVER().combine([["b"], [Token("c", 1.0, 2.0)]]).decisions[0]
    assert "time_borrowed" in plain.flags and plain.time_source == 1
    d = combine([["b"], [Token("c", 1.0, 2.0)]], Judge(()), free_form=True).decisions[0]
    assert d.flags == {"tie", "arbitrated", "unproposed"}
    assert d.time_source is None


def test_a_slot_that_already_holds_the_word_keeps_its_times():
    # the key of "A" is "a": the skip rule compares the key of the network, not the plain word
    sources = [
        [Token("A", 0.0, 1.0), Token("b", 1.0, 2.0)],
        ["x", "y"],
        [Token("A", 5.0, 6.0), Token("q", 6.0, 7.0)],
    ]
    rover = ROVER(aligner=ProgressiveAligner(key=lower_key), policies=[Arbitrate(Judge(("A", "q")), min_margin=0.5)])
    first, second = rover.combine(sources).decisions
    assert (times(first), first.time_source) == ([("A", 0.0, 1.0)], 0)
    assert (times(second), second.time_source) == ([("q", 6.0, 7.0)], 2)


def test_an_answer_equal_to_the_output_moves_no_word():
    # the output "x" is in the second slot, and no source wrote "x" alone
    sources = ["z", "w", "q x", "r x"]
    result = combine(sources, Judge(("x",)), min_margin=0.5, free_form=True)
    assert [[t.value for t in d.tokens] for d in result.decisions] == [[], ["x"]]


@pytest.mark.parametrize("answer, free_form", [(("p", "q"), False), (("u",), True)])
def test_the_training_weight_stays(answer, free_form):
    result = combine(THREE, Judge(answer), free_form=free_form)
    assert [d.weight for d in result.decisions] == [1.0] * 5


def lower_key(values):
    return None if not values else values[0].lower() if len(values) == 1 else Span(v.lower() for v in values)


@pytest.mark.parametrize("answer, free_form", [(("Y",), False), (("Z",), True)])
def test_the_key_of_the_answer_is_the_key_of_the_network(answer, free_form):
    rover = ROVER(aligner=ProgressiveAligner(key=lower_key), policies=[Arbitrate(Judge(answer), free_form=free_form)])
    d = rover.combine(["X", "Y"]).decisions[0]
    assert (d.key, [t.value for t in d.tokens]) == (answer[0].lower(), list(answer))


@pytest.mark.parametrize(
    "answer, slots, keys",
    [
        (("q",), [("q",), (), ()], ["q", None, None]),
        (("p", "q"), [("p",), ("q",), ()], ["p", "q", None]),
        (("p", "q", "r", "s", "t"), [("p", "q"), ("r", "s"), ("t",)], [Span(("p", "q")), Span(("r", "s")), "t"]),
        ((), [(), (), ()], [None, None, None]),
    ],
)
def test_a_free_form_of_any_length_fills_the_slots_from_the_start(answer, slots, keys):
    result = combine(["a b c", "x y z"], Judge(answer), free_form=True)
    assert [tuple(t.value for t in d.tokens) for d in result.decisions] == slots
    assert [d.key for d in result.decisions] == keys
    assert result.values == list(answer)
    assert all({"arbitrated", "unproposed"} <= d.flags for d in result.decisions)


def test_a_free_form_takes_the_times_of_the_heaviest_timed_cell():
    hyps = [timed("a", "b", "c"), [Token(w, 10.0, 11.0) for w in "xyz"]]
    result = combine(hyps, Judge(("p", "q", "r", "s", "t")), free_form=True, min_margin=0.5, weights=[2.0, 1.0])
    assert [times(d) for d in result.decisions] == [
        [("p", 0.0, 0.5), ("q", 0.5, 1.0)],
        [("r", 1.0, 1.5), ("s", 1.5, 2.0)],
        [("t", 2.0, 3.0)],
    ]
    assert all(d.time_source == 0 and "time_borrowed" in d.flags for d in result.decisions)
    untimed = combine(["a", "b"], Judge(("p",)), free_form=True).decisions[0]
    assert times(untimed) == [("p", None, None)]
    assert untimed.time_source is None and "time_borrowed" not in untimed.flags


def test_a_free_form_leaves_an_unchanged_slot_as_it_is():
    result = combine(["a b", "c d"], Judge(("a", "z")), free_form=True)
    first, second = result.decisions
    assert "arbitrated" in first.flags and "unproposed" not in first.flags
    assert {"arbitrated", "unproposed"} <= second.flags


def test_a_decision_that_a_policy_settled_ends_the_run():
    judge = Judge()
    Sources = ["a b c d", "a x y z"]
    ROVER(policies=[Protect({"w": {"y"}}, "abstain"), Arbitrate(judge)]).combine(Sources)
    assert [(s.left, s.right, s.forms[0].values) for s in judge.spans] == [
        (("a",), ("<?>", "d"), ("b",)),
        (("a", "b", "<?>"), (), ("d",)),
    ]


def test_an_arbitrated_decision_is_final_and_a_kept_one_is_not():
    judge = Judge([("x",), None])
    later = [Abstain(), Blend(lambda d, n: {"b": 9.0, "d": 9.0}, threshold=0.0)]
    result = ROVER(policies=[Arbitrate(judge), *later]).combine(["a b c d", "a x c y"])
    assert result.text == "a x c <?>"
    again = Judge()
    Arbitrate(again)(result)
    assert again.spans == []
    Protect({"w": {"b"}}, "abstain")(result)
    assert result.text == "a x c <?>"
    assert "critical_disagreement" in result.decisions[1].flags


@dataclass(frozen=True)
class Label:
    name: str


@pytest.mark.parametrize("a, b, c", [(1, 2, 3), (("n", 1), ("v", 2), ()), (Label("x"), Label("y"), Label("z"))])
def test_tokens_of_any_hashable_type(a, b, c):
    judge = Judge((c,))
    result = combine([[a], [b], [c]], judge)
    assert [f.values for f in judge.spans[0].forms] == [(a,), (b,), (c,)]
    assert result.values == [c]


def test_the_record_describe_chunks_and_contest_of_an_arbitrated_result():
    rover = ROVER(policies=[Arbitrate(Judge(("u", "v", "w")), free_form=True)])
    result = rover.combine(THREE)
    record = json.loads(json.dumps(result.to_dict()))
    assert record["text"] == "a u v w d e"
    assert [d["form"] for d in record["decisions"]] == ["a", "u v", "w", "d", "e"]
    assert record["decisions"][1]["supporters"] == []
    assert record["decisions"][1]["flags"] == ["arbitrated", "tie", "unproposed"]
    settings = describe(rover)["settings"]["policies"][0]
    assert settings["class"] == "pyrover.policies.Arbitrate"
    assert {k: v for k, v in settings["settings"].items() if k != "judge"} == {
        "context": 3, "free_form": True, "min_agreement": None, "min_margin": 0.0,
    }
    chunks = result.chunks(2)
    assert [t for chunk in chunks for t in chunk.tokens] == result.tokens
    assert contested([result]).unmatched == 2


@pytest.mark.parametrize("context", [-1, 1.5, True, None])
def test_context_is_an_int_of_0_or_more(context):
    with pytest.raises(ValueError, match="context"):
        Arbitrate(Judge(), context=context)


def test_the_forms_do_not_depend_on_the_hash_seed():
    code = (
        "from pyrover import ROVER, Arbitrate\n"
        "seen = []\n"
        "ROVER(policies=[Arbitrate(lambda s: seen.extend(f.values for f in s.forms))]).combine(['aa', 'bb', 'cc', 'dd', 'ee'])\n"
        "print(seen)\n"
    )
    outputs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": seed}).stdout
        for seed in ("0", "1", "2")
    }
    assert outputs == {"[('aa',), ('bb',), ('cc',), ('dd',), ('ee',)]\n"}
