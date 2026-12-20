from __future__ import annotations

from pathlib import Path

import pytest

import pyrover
from pyrover import Calibrate, Hypothesis, Token, carry

ROOT = Path(__file__).resolve().parent.parent


def scored(words, confs, **kw):
    return Hypothesis(tuple(Token(w, conf=c) for w, c in zip(words.split(), confs)), **kw)


def confs(hyp):
    return [t.conf for t in hyp.tokens]


def values(hyp):
    return [t.value for t in hyp.tokens]


SOURCE = scored("a b c", [0.9, 0.7, 0.8])


def test_the_recipe_case():
    out = carry(SOURCE, "a x c d")
    assert values(out) == ["a", "x", "c", "d"]
    assert confs(out) == [0.9, 0.0, 0.8, 0.0]


def test_default_none_and_a_number():
    assert confs(carry(SOURCE, "a x c d", default=None)) == [0.9, None, 0.8, None]
    assert confs(carry(SOURCE, "a x c d", default=0.25)) == [0.9, 0.25, 0.8, 0.25]
    assert confs(carry(SOURCE, "a x c d", default=1)) == [0.9, 1, 0.8, 1]


def test_times_and_meta_stay():
    target = Hypothesis(
        (Token("a", 0.0, 0.5, 0.1, meta="m1"), Token("x", 0.5, 1.0, 0.2, meta="m2"), Token("c", 1.0, 1.5, meta={"k": 1})),
        source="lm",
        weight=2.5,
    )
    out = carry(SOURCE, target, default=0.3)
    assert [(t.value, t.start, t.end, t.meta) for t in out.tokens] == [
        ("a", 0.0, 0.5, "m1"),
        ("x", 0.5, 1.0, "m2"),
        ("c", 1.0, 1.5, {"k": 1}),
    ]
    assert confs(out) == [0.9, 0.3, 0.8]
    assert (out.source, out.weight) == ("lm", 2.5)


def test_source_name_and_weight_for_a_plain_target():
    source = scored("a b c", [0.9, 0.7, 0.8], source="greedy", weight=3.0)
    out = carry(source, ["a", "x"])
    assert (out.source, out.weight) == ("greedy", 3.0)
    out = carry(source, Hypothesis((Token("a"),)))
    assert (out.source, out.weight) == ("", 1.0)


def test_plain_source_gives_none_on_matches():
    assert confs(carry("a b c", "a x c d")) == [None, 0.0, None, 0.0]
    assert confs(carry("a b c", "a x c d", default=None)) == [None] * 4


def test_a_token_without_conf_in_the_source_stays_none():
    source = Hypothesis((Token("a", conf=0.9), Token("b"), Token("c", conf=0.8)))
    assert confs(carry(source, "a b c", default=0.5)) == [0.9, None, 0.8]


def test_empty_source():
    out = carry("", "a b")
    assert values(out) == ["a", "b"] and confs(out) == [0.0, 0.0]
    assert confs(carry("", "a b", default=None)) == [None, None]


def test_empty_target():
    assert carry(SOURCE, "").tokens == ()
    assert carry("", "").tokens == ()


def test_equal_sequences_give_the_source_confs():
    assert confs(carry(SOURCE, "a b c")) == [0.9, 0.7, 0.8]


def test_the_input_is_not_changed():
    target = Hypothesis((Token("a", conf=0.1),))
    carry(SOURCE, target)
    assert target.tokens[0].conf == 0.1


def test_repeated_word_in_the_source_matches_the_last():
    # ref a a, hyp a: cost 1, one hit. The backtrace starts at the end and takes the pair first,
    # so the word aligns to the second "a" of the source.
    source = scored("a a", [0.9, 0.3])
    assert confs(carry(source, "a")) == [0.3]


def test_repeated_word_in_the_target_matches_the_last():
    # ref a, hyp a a: the backtrace pairs the second "a" of the target with the source word.
    source = scored("a", [0.9])
    assert confs(carry(source, "a a")) == [0.0, 0.9]


@pytest.mark.parametrize("bad", [1.5, -0.1, "x", True, False, float("nan"), float("inf")])
def test_a_bad_default_raises(bad):
    with pytest.raises(ValueError, match="default"):
        carry(SOURCE, "a", default=bad)


def test_exported_and_not_in_the_catalogue():
    assert "carry" in pyrover.__all__
    assert "carry" not in pyrover.catalogue()


def test_calibrate_learns_the_hit_rate_of_the_carried_output():
    # source 0: the plain output; source 1: the language model output with the confidences carried over.
    refs = ["a b c d", "a b c d"]
    greedy = [scored("a b c d", [0.9, 0.7, 0.8, 0.6]), scored("a b y d", [0.9, 0.7, 0.8, 0.6])]
    lm = ["a x c d", "a b c z"]
    items = [[g, carry(g, w)] for g, w in zip(greedy, lm)]
    assert confs(items[0][1]) == [0.9, 0.0, 0.8, 0.6]
    assert confs(items[1][1]) == [0.9, 0.7, 0.0, 0.0]
    calibrate = Calibrate(method="histogram", bins=2).fit(items, refs)
    # source 1: confs sorted 0, 0, 0, 0.6 | 0.7, 0.8, 0.9, 0.9; hits 0 1 0 1 | 1 1 1 1
    assert calibrate.calibrators[1].boundaries == [0.6, 0.9]
    assert calibrate.calibrators[1].shares == [0.5, 1.0]
    # source 0: 0.6 0.6 0.7 0.7 | 0.8 0.8 0.9 0.9; hits 1 1 1 1 | 1 0 1 1
    assert calibrate.calibrators[0].boundaries == [0.7, 0.9]
    assert calibrate.calibrators[0].shares == [1.0, 0.75]
    applied = calibrate.apply([items[0][0], items[0][1]])
    assert confs(applied[1]) == [1.0, 0.5, 1.0, 0.5]
    assert confs(applied[0]) == [0.75, 1.0, 0.75, 1.0]


def test_the_example_of_the_docs_runs_as_written(capsys):
    page = (ROOT / "docs" / "calibration.md").read_text()
    section = page.split("## Carry\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    exec(code, {})
    shown = [line[2:] for line in code.splitlines() if line.startswith("# ")]
    assert capsys.readouterr().out.strip() == "\n".join(shown)


def test_the_source_is_the_reference_of_the_alignment():
    # alignment(["a", "b"], ["b", "a"]) is: insert target b, match a, delete source b.
    # With the target as the reference the b would match instead.
    source = Hypothesis((Token("a", conf=0.9), Token("b", conf=0.7)))
    assert [t.conf for t in carry(source, "b a").tokens] == [0.0, 0.9]


def test_a_word_in_both_outputs_can_get_the_default():
    # Two paths have cost 2 and 2 hits: a-a, insert b, a-a, delete b; and a-a, delete a, b-b, insert a.
    # The backtrace from the end prefers the deletion of source "b" to the insertion of target "a": the first path.
    source = Hypothesis((Token("a", conf=0.9), Token("a", conf=0.3), Token("b", conf=0.5)))
    assert [t.conf for t in carry(source, "a b a").tokens] == [0.9, 0.0, 0.3]
