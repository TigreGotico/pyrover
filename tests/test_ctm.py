from __future__ import annotations

import math
from fractions import Fraction

import pytest

from pyrover import ROVER, Hypothesis, Token, read_ctm, write_ctm

# The example of the SCTK doc (infmts.htm, ctm): 8 records of waveform 7654, channels A and B.
SCTK_EXAMPLE = """;;
;;  Comments follow ';;'
;;
;;  The Blank lines are ignored
;;

7654 A 11.34 0.2  YES -6.763
7654 A 12.00 0.34 YOU -12.384530
7654 A 13.30 0.5  CAN 2.806418
7654 A 17.50 0.2  AS 0.537922
7654 B 1.34 0.2  I -6.763
7654 B 2.00 0.34 CAN -12.384530
7654 B 3.40 0.5  ADD 2.806418
7654 B 7.00 0.2  AS 0.537922
"""


def put(tmp_path, text, name="sys.ctm"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_the_sctk_example(tmp_path):
    out = read_ctm(put(tmp_path, SCTK_EXAMPLE))
    assert list(out) == [("7654", "A"), ("7654", "B")]
    a, b = out[("7654", "A")], out[("7654", "B")]
    assert a.source == b.source == "sys"
    assert a.tokens == (
        Token("YES", 11.34, 11.54, -6.763),
        Token("YOU", 12.0, 12.34, -12.38453),
        Token("CAN", 13.3, 13.8, 2.806418),
        Token("AS", 17.5, 17.7, 0.537922),
    )
    assert b.tokens == (
        Token("I", 1.34, 1.54, -6.763),
        Token("CAN", 2.0, 2.34, -12.38453),
        Token("ADD", 3.4, 3.9, 2.806418),
        Token("AS", 7.0, 7.2, 0.537922),
    )


def test_the_end_is_the_decimal_sum_of_the_begin_time_and_the_duration(tmp_path):
    h = read_ctm(put(tmp_path, "f A 0.1 0.2 w\n"))[("f", "A")]
    assert h.tokens[0].end == 0.3  # float addition gives 0.30000000000000004


def test_five_fields_have_no_confidence(tmp_path):
    h = read_ctm(put(tmp_path, "f A 0.5 0.25 w\nf A 1.0 0.5 x 0.0\n"))[("f", "A")]
    assert h.tokens == (Token("w", 0.5, 0.75, None), Token("x", 1.0, 1.5, 0.0))


def test_order_of_first_appearance_and_interleaved_keys(tmp_path):
    text = "g B 0.0 1.0 a\nf A 0.0 1.0 b\ng B 2.0 1.0 c\nf C 0.0 1.0 d\n"
    out = read_ctm(put(tmp_path, text))
    assert list(out) == [("g", "B"), ("f", "A"), ("f", "C")]
    assert [t.value for t in out[("g", "B")].tokens] == ["a", "c"]


def test_tabs_and_runs_of_white_space_separate_fields(tmp_path):
    h = read_ctm(put(tmp_path, "f\tA \t 0.5  0.25\tw\n"))[("f", "A")]
    assert h.tokens == (Token("w", 0.5, 0.75),)


def test_comments_and_blank_lines_are_skipped_and_a_bom_is_removed(tmp_path):
    p = tmp_path / "a.ctm"
    p.write_bytes(b"\xef\xbb\xbf;; header\n\n   \nf A 0.0 1.0 w\n;; end\n")
    assert read_ctm(p)[("f", "A")].tokens == (Token("w", 0.0, 1.0),)


def test_an_empty_file_gives_no_hypothesis(tmp_path):
    assert read_ctm(put(tmp_path, ";; nothing\n")) == {}


def test_the_hypotheses_feed_rover(tmp_path):
    one = read_ctm(put(tmp_path, "f A 0.0 1.0 a\nf A 1.0 1.0 b\n", "one.ctm"))[("f", "A")]
    two = read_ctm(put(tmp_path, "f A 0.0 1.0 a\nf A 1.0 1.0 c\n", "two.ctm"))[("f", "A")]
    three = read_ctm(put(tmp_path, "f A 0.0 1.0 a\nf A 1.0 1.0 b\n", "three.ctm"))[("f", "A")]
    assert ROVER().combine([one, two, three]).text == "a b"
    assert [h.source for h in (one, two, three)] == ["one", "two", "three"]


@pytest.mark.parametrize(
    "text, message",
    [
        ("f A 0.0 1.0\n", "line 1: expected 5 or 6 fields, got 4"),
        ("f A 0.0 1.0 w 0.5 extra\n", "line 1: expected 5 or 6 fields, got 7"),
        ("f A 0.0 1.0 w\nf A zero 1.0 w\n", "line 2: begin time"),
        ("f A 0.0 long w\n", "line 1: duration"),
        ("f A 0.0 1.0 w high\n", "line 1: confidence"),
        ("f A nan 1.0 w\n", "line 1: begin time"),
        ("f A 0.0 inf w\n", "line 1: duration"),
        ("f A 0.0 1.0 w nan\n", "line 1: confidence"),
        ("f A 0.0 -0.5 w\n", "line 1: negative duration"),
        ("f A 2.0 1.0 w\nf A 1.0 1.0 x\n", "line 2: begin time 1.0 is before 2.0"),
        ("f A * * <ALT_BEGIN>\n", "line 1: alternation tag <ALT_BEGIN>"),
        ("f A 1.0 1.0 <ALT>\n", "line 1: alternation tag <ALT>"),
        ("f A * * <ALT_END>\n", "line 1: alternation tag <ALT_END>"),
    ],
)
def test_errors_name_the_path_and_the_line(tmp_path, text, message):
    p = put(tmp_path, text)
    with pytest.raises(ValueError) as error:
        read_ctm(p)
    assert str(error.value).startswith(f"{p}, ")
    assert message in str(error.value)


@pytest.mark.parametrize(
    "text, message",
    [
        ("f A 1e400 1.0 w\n", "begin time"),
        ("f A 1.0 1e400 w\n", "duration"),
        ("f A 1.0 1.0 w 1e400\n", "confidence"),
        ("f A " + "9" * 400 + " 1.0 w\n", "begin time"),
        ("f A 1.0 " + "9" * 400 + " w\n", "duration"),
        ("f A 1.0 1.0 w " + "9" * 400 + "\n", "confidence"),
        ("f A 1e308 1e308 w\n", "end"),
        ("f A snan 1.0 w\n", "begin time"),
        ("f A 1e1000000 1.0 w\n", "begin time"),
        ("f A 1.0 1e1000000 w\n", "duration"),
    ],
)
def test_a_number_that_is_not_a_finite_float_raises_with_the_path_and_the_line(tmp_path, text, message):
    p = put(tmp_path, "f A 0.0 1.0 ok\n" + text)
    with pytest.raises(ValueError) as error:
        read_ctm(p)
    assert str(error.value).startswith(f"{p}, line 2: ")
    assert message in str(error.value)


def test_the_alternation_error_says_it_is_for_reference_files(tmp_path):
    with pytest.raises(ValueError, match="reference files"):
        read_ctm(put(tmp_path, "f A * * <ALT_BEGIN>\n"))


def test_begin_times_may_repeat_and_may_restart_on_another_key(tmp_path):
    out = read_ctm(put(tmp_path, "f A 5.0 1.0 a\nf A 5.0 1.0 b\nf B 1.0 1.0 c\nf A 6.0 1.0 d\n"))
    assert [t.value for t in out[("f", "A")].tokens] == ["a", "b", "d"]


# The writer.
def test_write_the_sctk_example_tokens(tmp_path):
    tokens = read_ctm(put(tmp_path, SCTK_EXAMPLE))
    out = tmp_path / "out.ctm"
    write_ctm(out, tokens)
    assert out.read_text(encoding="utf-8").splitlines() == [
        "7654 A 11.340 0.200 YES -6.763",
        "7654 A 12.000 0.340 YOU -12.38453",
        "7654 A 13.300 0.500 CAN 2.806418",
        "7654 A 17.500 0.200 AS 0.537922",
        "7654 B 1.340 0.200 I -6.763",
        "7654 B 2.000 0.340 CAN -12.38453",
        "7654 B 3.400 0.500 ADD 2.806418",
        "7654 B 7.000 0.200 AS 0.537922",
    ]


def test_a_round_trip_gives_the_same_tokens(tmp_path):
    original = read_ctm(put(tmp_path, SCTK_EXAMPLE))
    out = tmp_path / "out.ctm"
    write_ctm(out, {k: h.tokens for k, h in original.items()})
    again = read_ctm(out)
    assert {k: h.tokens for k, h in again.items()} == {k: h.tokens for k, h in original.items()}


def test_a_round_trip_with_decimals(tmp_path):
    tokens = (Token("a", 0.125, 0.375), Token("b", 1.5, 2.0, 0.25))
    out = tmp_path / "out.ctm"
    write_ctm(out, {("f", "A"): tokens}, decimals=3)
    assert out.read_text(encoding="utf-8") == "f A 0.125 0.250 a\nf A 1.500 0.500 b 0.25\n"
    assert read_ctm(out)[("f", "A")].tokens == tokens
    write_ctm(out, {("f", "A"): (Token("a", 1.0, 2.5),)}, decimals=1)
    assert out.read_text(encoding="utf-8") == "f A 1.0 1.5 a\n"


def test_write_a_result(tmp_path):
    one = Hypothesis((Token("a", 0.0, 0.5), Token("b", 0.5, 1.0)))
    two = Hypothesis((Token("a", 0.0, 0.5), Token("c", 0.5, 1.0)))
    result = ROVER().combine([one, one, two])
    out = tmp_path / "out.ctm"
    write_ctm(out, {("f", "A"): result})
    assert out.read_text(encoding="utf-8") == "f A 0.000 0.500 a\nf A 0.500 0.500 b\n"


def test_write_an_empty_item_writes_nothing_for_it(tmp_path):
    out = tmp_path / "out.ctm"
    write_ctm(out, {("f", "A"): (), ("f", "B"): (Token("a", 0.0, 1.0),)})
    assert out.read_text(encoding="utf-8") == "f B 0.000 1.000 a\n"


@pytest.mark.parametrize(
    "token, message",
    [
        (Token("a"), "has no times"),
        (Token("a", 1.0), "has no times"),
        (Token("a", 1.0, 0.5), "ends before it starts"),
        (Token("a b", 0.0, 1.0), "white space"),
        (Token("a\tb", 0.0, 1.0), "white space"),
        (Token("", 0.0, 1.0), "empty"),
    ],
)
def test_write_refuses_a_bad_token(tmp_path, token, message):
    with pytest.raises(ValueError, match=message):
        write_ctm(tmp_path / "out.ctm", {("f", "A"): (token,)})


def test_write_refuses_white_space_in_the_waveform_or_the_channel(tmp_path):
    with pytest.raises(ValueError, match="white space"):
        write_ctm(tmp_path / "out.ctm", {("f g", "A"): (Token("a", 0.0, 1.0),)})
    with pytest.raises(ValueError, match="white space"):
        write_ctm(tmp_path / "out.ctm", {("f", ""): (Token("a", 0.0, 1.0),)})


@pytest.mark.parametrize("conf", [math.nan, math.inf, -math.inf, True, False, "0.5", 10**400])
def test_write_refuses_a_confidence_that_is_not_a_finite_real_number(tmp_path, conf):
    with pytest.raises(ValueError, match="confidence"):
        write_ctm(tmp_path / "out.ctm", {("f", "A"): (Token("a", 0.0, 1.0, conf),)})


@pytest.mark.parametrize("key", [(";;f", "A"), ("f", ";;A"), (";;", "A")])
def test_write_refuses_a_waveform_or_channel_that_starts_with_a_comment_mark(tmp_path, key):
    with pytest.raises(ValueError, match=";;"):
        write_ctm(tmp_path / "out.ctm", {key: (Token("a", 0.0, 1.0),)})


@pytest.mark.parametrize("word", ["<ALT_BEGIN>", "<ALT>", "<ALT_END>"])
def test_write_refuses_an_alternation_tag_as_a_word(tmp_path, word):
    with pytest.raises(ValueError, match="alternation tag"):
        write_ctm(tmp_path / "out.ctm", {("f", "A"): (Token(word, 0.0, 1.0),)})


def test_write_gives_the_rounded_end_so_a_read_is_within_half_a_unit(tmp_path):
    out = tmp_path / "out.ctm"
    write_ctm(out, {("f", "A"): (Token("a", 0.0004, 0.0006),)}, decimals=3)
    assert out.read_text(encoding="utf-8") == "f A 0.000 0.001 a\n"
    (token,) = read_ctm(out)[("f", "A")].tokens
    assert (token.start, token.end) == (0.0, 0.001)
    assert abs(token.end - 0.0006) <= 0.0005


# the fields of CTM and RTTM are split on ASCII white space only

OTHER_SPACES = ["\xa0", "\x1c", "\x85", "\u2007", "\u2028", "\u3000"]


@pytest.mark.parametrize("space", OTHER_SPACES)
def test_a_space_outside_ascii_is_part_of_a_field(tmp_path, space):
    path = tmp_path / "s.ctm"
    word = f"10{space}000{space}"
    path.write_text(f"m 1 0 1 {word}\n", encoding="utf-8")
    (token,) = read_ctm(path)[("m", "1")].tokens
    assert (token.value, token.conf) == (word, None)
    out = tmp_path / "o.ctm"
    write_ctm(out, {(f"m{space}", "1"): [Token(word, 0.0, 1.0)]})
    assert read_ctm(out)[(f"m{space}", "1")].tokens[0].value == word


@pytest.mark.parametrize("space", [" ", "\t", "\n", "\r", "\f", "\v"])
def test_the_writer_refuses_ascii_white_space(tmp_path, space):
    with pytest.raises(ValueError, match="white space"):
        write_ctm(tmp_path / "o.ctm", {("m", "1"): [Token(f"a{space}b", 0.0, 1.0)]})


class Printed(float):
    """A float with its own repr, as a numpy scalar has."""

    def __repr__(self):
        return f"np.float64({float(self)})"


@pytest.mark.parametrize("conf", [Printed(0.5), Fraction(1, 2)])
def test_a_confidence_is_written_as_a_plain_number(tmp_path, conf):
    path = tmp_path / "o.ctm"
    write_ctm(path, {("m", "1"): [Token("a", 0.0, 1.0, conf)]})
    assert path.read_text() == "m 1 0.000 1.000 a 0.5\n"


def test_fraction_times_are_written(tmp_path):
    # 1/3 rounds to 0.333 and 1 to 1.000; the duration is their difference
    path = tmp_path / "o.ctm"
    write_ctm(path, {("m", "1"): [Token("a", Fraction(1, 3), 1)]})
    assert path.read_text() == "m 1 0.333 0.667 a\n"
