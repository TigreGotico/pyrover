from __future__ import annotations

import json
import locale
import sys

import pytest

from pyrover import (
    ROVER,
    Hypothesis,
    Token,
    cut,
    join_segments,
    read_crowd,
    read_ctm,
    read_rttm,
    read_segments,
    read_vosk,
    read_words,
    union_segments,
)


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_bytes(text.encode("utf-8"))
    return p


def test_tab_form(tmp_path):
    p = write(
        tmp_path,
        "a.tsv",
        "rec1\t0.5\t2.0\tthe red door\r\n"
        "rec1\t3.0\t4.0\t\r\n"
        "rec2\t0.0\t1.5\tit's a \"big\" day\n"
        "\n",
    )
    segs = read_segments(p)
    assert list(segs) == [("rec1", 0.5), ("rec1", 3.0), ("rec2", 0.0)]
    h = segs[("rec1", 0.5)]
    assert [t.value for t in h.tokens] == ["the", "red", "door"]
    assert all(t.start is None and t.end is None for t in h.tokens)
    assert h.source == "rec1"
    assert h.meta == {"start": 0.5, "end": 2.0}
    assert segs[("rec1", 3.0)].tokens == ()
    assert segs[("rec1", 3.0)].meta == {"start": 3.0, "end": 4.0}
    assert [t.value for t in segs[("rec2", 0.0)].tokens] == ["it's", "a", '"big"', "day"]


def test_spread_times(tmp_path):
    p = write(tmp_path, "a.tsv", "rec1\t12.40\t15.85\tone two three\n")
    h = read_segments(p, spread_times=True)[("rec1", 12.4)]
    s, e = 12.40, 15.85
    starts = [s, s + (e - s) * 1 / 3, s + (e - s) * 2 / 3]
    ends = [starts[1], starts[2], 15.85]
    assert [t.start for t in h.tokens] == starts
    assert [t.end for t in h.tokens] == ends
    assert h.tokens[-1].end == 15.85
    assert [t.value for t in h.tokens] == ["one", "two", "three"]
    for t in h.tokens:
        assert t.meta == {"time": "segment", "segment": ("rec1", 12.4)}


def test_repeated_key_names_line(tmp_path):
    p = write(tmp_path, "a.tsv", "r\t1.0\t2.0\ta\nr\t3.0\t4.0\tb\nr\t1.0\t2.0\tc\n")
    with pytest.raises(ValueError, match="line 3"):
        read_segments(p)


def test_wrong_field_count_names_line(tmp_path):
    p = write(tmp_path, "a.tsv", "r\t1.0\t2.0\ta\nr\t3.0\n")
    with pytest.raises(ValueError, match="line 2"):
        read_segments(p)


def test_space_form_name_from_stem(tmp_path):
    p = write(tmp_path, "rec7.txt", "0.0 1.0 hello there\n2.0 3.5 \n")
    segs = read_segments(p, sep=" ")
    assert list(segs) == [("rec7", 0.0), ("rec7", 2.0)]
    assert [t.value for t in segs[("rec7", 0.0)].tokens] == ["hello", "there"]
    assert segs[("rec7", 0.0)].source == "rec7"
    assert segs[("rec7", 2.0)].tokens == ()
    assert segs[("rec7", 2.0)].meta == {"start": 2.0, "end": 3.5}


def test_space_form_wrong_count(tmp_path):
    p = write(tmp_path, "rec7.txt", "0.0 1.0 a\n2.0\n")
    with pytest.raises(ValueError, match="line 2"):
        read_segments(p, sep=" ")


def test_union_segments(tmp_path):
    f1 = read_segments(write(tmp_path, "1.tsv", "b\t1.0\t2.0\tx\na\t5.0\t6.0\ty\n"))
    f2 = read_segments(write(tmp_path, "2.tsv", "a\t5.0\t6.0\tz\n"))
    f3 = read_segments(write(tmp_path, "3.tsv", "b\t1.0\t2.0\tw\na\t0.5\t1.0\tv\n"))
    u = union_segments([f1, f2, f3])
    assert list(u) == [("a", 0.5), ("a", 5.0), ("b", 1.0)]
    assert u[("a", 5.0)] == [f1[("a", 5.0)], f2[("a", 5.0)], Hypothesis((), source="a")]
    assert u[("a", 0.5)][0] == Hypothesis((), source="a")
    assert u[("a", 0.5)][1] == Hypothesis((), source="a")
    assert u[("a", 0.5)][2] == f3[("a", 0.5)]
    assert u[("b", 1.0)][1] == Hypothesis((), source="b")
    assert [t.value for t in u[("b", 1.0)][2].tokens] == ["w"]


def words(*items):
    return [{"word": w, "start": s, "end": e, "conf": c} for w, s, e, c in items]


def test_vosk_shape_a(tmp_path):
    obj = {
        "uid": "rec-9",
        "audio_s": 4.5,
        "decode_s": 1.25,
        "words": words(("one", 0.1, 0.4, 0.9), ("two", 0.5, 0.8, 0.7)),
    }
    h = read_vosk(write(tmp_path, "x.json", json.dumps(obj)))
    assert h.source == "rec-9"
    assert h.meta == {"audio_s": 4.5, "decode_s": 1.25}
    assert h.tokens == (Token("one", 0.1, 0.4, 0.9), Token("two", 0.5, 0.8, 0.7))
    assert h.tokens[0].meta is None


def test_vosk_shape_b_json_lines(tmp_path):
    lines = [
        {"result": words(("one", 0.1, 0.4, 0.9)), "text": "one"},
        {"text": ""},
        {"result": words(("two", 5.0, 5.3, 0.6)), "text": "two"},
    ]
    h = read_vosk(write(tmp_path, "rec.jsonl", "\n".join(json.dumps(x) for x in lines) + "\n"))
    assert h.source == "rec"
    assert h.meta is None
    assert h.tokens == (Token("one", 0.1, 0.4, 0.9), Token("two", 5.0, 5.3, 0.6))


def test_vosk_shape_b_array(tmp_path):
    arr = [
        {"result": words(("one", 0.1, 0.4, 0.9)), "text": "one"},
        {"text": ""},
        {"result": words(("two", 5.0, 5.3, 0.6)), "text": "two"},
    ]
    h = read_vosk(write(tmp_path, "rec.json", json.dumps(arr)))
    assert [t.value for t in h.tokens] == ["one", "two"]
    assert h.tokens[1].conf == 0.6


def test_vosk_single_shape_b(tmp_path):
    obj = {"result": words(("hi", 1.0, 1.5, 0.8)), "text": "hi"}
    h = read_vosk(write(tmp_path, "solo.json", json.dumps(obj)))
    assert h.tokens == (Token("hi", 1.0, 1.5, 0.8),)
    assert h.source == "solo"


def test_vosk_alternatives_raises(tmp_path):
    obj = {"alternatives": [{"text": "a", "result": []}]}
    with pytest.raises(ValueError, match="alternatives form of Vosk output is not supported"):
        read_vosk(write(tmp_path, "alt.json", json.dumps(obj)))


def test_vosk_unknown_shape_names_found(tmp_path):
    with pytest.raises(ValueError, match="foo"):
        read_vosk(write(tmp_path, "bad.json", json.dumps({"foo": 1})))


def test_vosk_decreasing_starts_raise(tmp_path):
    arr = [
        {"result": words(("one", 3.0, 3.4, 0.9))},
        {"result": words(("two", 1.0, 1.4, 0.9))},
    ]
    with pytest.raises(ValueError, match="word 1"):
        read_vosk(write(tmp_path, "dec.json", json.dumps(arr)))


def test_join_segments_keeps_segment():
    t1 = Token("a", 0.0, 1.0, meta={"time": "segment"})
    t2 = Token("b", 5.0, 6.0)
    t3 = Token("z", 0.0, 1.0)
    segs = {
        ("r", 5.0): Hypothesis((t2,), source="r"),
        ("r", 0.0): Hypothesis((t1,), source="r"),
        ("s", 0.0): Hypothesis((t3,), source="s"),
    }
    h = join_segments(segs, "r")
    assert h.source == "r"
    assert [t.value for t in h.tokens] == ["a", "b"]
    assert h.tokens[0].meta == {"time": "segment", "segment": ("r", 0.0)}
    assert h.tokens[1].meta == {"segment": ("r", 5.0)}
    assert t1.meta == {"time": "segment"}


def test_cut_half_open_midpoint():
    toks = (
        Token("a", 0.0, 2.0),  # midpoint 1.0
        Token("b", 1.5, 2.5),  # midpoint 2.0
        Token("c", 2.0, 4.0),  # midpoint 3.0
        Token("d", 3.0, 5.0),  # midpoint 4.0
    )
    h = Hypothesis(toks, source="r", weight=2.0, meta={"k": 1})
    out = cut(h, 1.0, 4.0)
    assert [t.value for t in out.tokens] == ["a", "b", "c"]
    assert (out.source, out.weight, out.meta) == ("r", 2.0, {"k": 1})
    assert [t.value for t in cut(h, 2.0, 4.0).tokens] == ["b", "c"]


def test_cut_without_times_raises():
    with pytest.raises(ValueError):
        cut(Hypothesis((Token("a"),)), 0.0, 1.0)


def test_round_trip_rover(tmp_path):
    a = {"words": words(("the", 0.0, 0.2, 0.9), ("cat", 0.3, 0.6, 0.9), ("sat", 0.7, 1.0, 0.9))}
    b = {"words": words(("the", 0.0, 0.25, 0.8), ("bat", 0.35, 0.65, 0.8), ("sat", 0.75, 1.1, 0.8))}
    c = {"words": words(("the", 0.0, 0.2, 0.7), ("cat", 0.32, 0.62, 0.7), ("sat", 0.7, 1.0, 0.7))}
    hyps = [read_vosk(write(tmp_path, f"{n}.json", json.dumps(o))) for n, o in [("a", a), ("b", b), ("c", c)]]
    result = ROVER().combine(hyps)
    assert result.text == "the cat sat"
    source_times = {(t.value, t.start, t.end) for h in hyps for t in h.tokens}
    assert len(result.tokens) == 3
    for t in result.tokens:
        assert (t.value, t.start, t.end) in source_times


def test_vosk_text_without_result_raises(tmp_path):
    lines = [{"result": words(("one", 0.1, 0.4, 0.9))}, {"text": "two three"}]
    p = write(tmp_path, "nt.jsonl", "\n".join(json.dumps(x) for x in lines))
    with pytest.raises(ValueError, match=r"nt\.jsonl.*item 1.*text but no word times"):
        read_vosk(p)


def test_vosk_empty_text_without_result_skipped(tmp_path):
    p = write(tmp_path, "e.json", json.dumps([{"text": ""}, {"result": words(("a", 0.0, 0.1, 1.0))}]))
    assert [t.value for t in read_vosk(p).tokens] == ["a"]


def test_bom_is_not_part_of_name(tmp_path):
    p = tmp_path / "bom.tsv"
    p.write_bytes("﻿rec1\t0.0\t1.0\thi\n".encode("utf-8"))
    assert list(read_segments(p)) == [("rec1", 0.0)]


def test_bom_vosk(tmp_path):
    p = tmp_path / "bom.json"
    p.write_bytes(("﻿" + json.dumps({"words": words(("a", 0.0, 0.1, 1.0))})).encode("utf-8"))
    assert read_vosk(p).tokens == (Token("a", 0.0, 0.1, 1.0),)


@pytest.mark.parametrize(
    "line",
    ["r\tabc\t2.0\ta", "r\t1.0\t\ta", "r\tnan\t2.0\ta", "r\t1.0\tinf\ta", "r\t3.0\t2.0\ta"],
)
def test_segment_bad_times_name_line(tmp_path, line):
    p = write(tmp_path, "bt.tsv", "r\t0.0\t1.0\tok\n" + line + "\n")
    with pytest.raises(ValueError, match=r"bt\.tsv.*line 2"):
        read_segments(p)


def test_segment_bad_time_space_form(tmp_path):
    p = write(tmp_path, "s.txt", "0.0 1.0 a\nx 2.0 b\n")
    with pytest.raises(ValueError, match=r"s\.txt.*line 2"):
        read_segments(p, sep=" ")


@pytest.mark.parametrize(
    "bad",
    [("x", 0.0, float("nan"), 1.0), ("x", float("inf"), 1.0, 1.0), ("x", 2.0, 1.0, 1.0)],
)
def test_vosk_bad_word_times(tmp_path, bad):
    arr = {"words": words(("a", 0.0, 0.1, 1.0), bad)}
    with pytest.raises(ValueError, match="word 1"):
        read_vosk(write(tmp_path, "bw.json", json.dumps(arr)))


def test_vosk_top_level_type(tmp_path):
    with pytest.raises(ValueError, match="int"):
        read_vosk(write(tmp_path, "n.json", "5"))


def test_vosk_result_not_list(tmp_path):
    with pytest.raises(ValueError, match="str"):
        read_vosk(write(tmp_path, "r.json", json.dumps({"result": "oops"})))


def test_vosk_shape_a_inside_list(tmp_path):
    lines = [{"result": words(("a", 0.0, 0.1, 1.0))}, {"words": words(("b", 1.0, 1.1, 1.0))}]
    p = write(tmp_path, "m.jsonl", "\n".join(json.dumps(x) for x in lines))
    with pytest.raises(ValueError, match="one object per file"):
        read_vosk(p)


def test_vosk_json_lines_u2028_and_crlf(tmp_path):
    lines = [
        {"result": words(("a b", 0.0, 0.1, 1.0))},
        {"result": words(("c", 1.0, 1.1, 1.0))},
    ]
    text = "\r\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\r\n"
    h = read_vosk(write(tmp_path, "u.jsonl", text))
    assert [t.value for t in h.tokens] == ["a b", "c"]


def test_join_segments_unknown_name():
    segs = {("r", 0.0): Hypothesis((Token("a", 0.0, 1.0),), source="r")}
    with pytest.raises(ValueError, match="nope"):
        join_segments(segs, "nope")


def test_cut_meta_is_a_copy():
    h = Hypothesis((Token("a", 0.0, 1.0),), meta={"k": 1})
    out = cut(h, 0.0, 1.0)
    assert out.meta == {"k": 1}
    assert out.meta is not h.meta


def test_cut_limits_the_segment_span_to_the_window():
    letters = "abcdefgh"
    long = Hypothesis(
        tuple(Token(w, i * 1.0, i * 1.0 + 0.8) for i, w in enumerate(letters)),
        source="A",
        meta={"start": 0.0, "end": 8.0, "k": 1},
    )
    window = cut(long, 4.0, 8.0)
    assert window.meta == {"start": 4.0, "end": 8.0, "k": 1}
    assert long.meta == {"start": 0.0, "end": 8.0, "k": 1}
    assert cut(long, -2.0, 10.0).meta == {"start": 0.0, "end": 8.0, "k": 1}
    # The untimed source has "z" before "e"; the span of the window starts at 4.0, not at 0.0.
    other = Hypothesis(tuple(Token(w) for w in "z e f g h".split()), source="B", weight=2.0)
    result = ROVER(segment_bounds=True).combine([window, other])
    assert [(t.value, t.start, t.end) for t in result.tokens][:2] == [("z", 4.0, 4.0), ("e", 4.0, 4.8)]


def test_cut_leaves_a_meta_without_numeric_span_alone():
    h = Hypothesis((Token("a", 0.0, 1.0),), meta={"start": "x", "end": float("nan")})
    out = cut(h, 0.5, 2.0)
    assert out.meta["start"] == "x"
    assert out.meta["end"] != out.meta["end"]


def test_hypothesis_meta_not_in_eq_or_hash():
    toks = (Token("a"),)
    a = Hypothesis(toks, meta={"x": 1})
    b = Hypothesis(toks, meta={"y": 2})
    assert a == b
    assert hash(a) == hash(b)


def test_vosk_conf_missing_is_none(tmp_path):
    arr = {"words": [{"word": "a", "start": 0.0, "end": 0.1}]}
    assert read_vosk(write(tmp_path, "nc.json", json.dumps(arr))).tokens == (Token("a", 0.0, 0.1, None),)


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("bad", [None, "0.1", True])
def test_vosk_time_wrong_type_names_word(tmp_path, field, bad):
    bad_word = {"word": "b", "start": 0.5, "end": 0.9, "conf": 1.0}
    bad_word[field] = bad
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [bad_word]}
    with pytest.raises(ValueError, match=rf"bw\.json: word 1: {field} must be a finite number"):
        read_vosk(write(tmp_path, "bw.json", json.dumps(arr)))


@pytest.mark.parametrize("bad", [None, "0.9", True, float("nan"), float("inf")])
def test_vosk_conf_wrong_type_names_word(tmp_path, bad):
    bad_word = {"word": "b", "start": 0.5, "end": 0.9, "conf": bad}
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [bad_word]}
    with pytest.raises(ValueError, match=r"cf\.json: word 1: conf must be a finite number"):
        read_vosk(write(tmp_path, "cf.json", json.dumps(arr)))


@pytest.mark.parametrize("key", ["word", "start", "end"])
def test_vosk_missing_key_names_word(tmp_path, key):
    bad_word = {"word": "b", "start": 0.5, "end": 0.9, "conf": 1.0}
    del bad_word[key]
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [bad_word]}
    with pytest.raises(ValueError, match=rf"mk\.json: word 1: .*'{key}'"):
        read_vosk(write(tmp_path, "mk.json", json.dumps(arr)))


@pytest.mark.parametrize("bad", ["a", 5, None])
def test_vosk_word_not_object_names_word(tmp_path, bad):
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [bad]}
    with pytest.raises(ValueError, match=r"no\.json: word 1: expected a JSON object"):
        read_vosk(write(tmp_path, "no.json", json.dumps(arr)))


@pytest.mark.parametrize("bad", [5, None])
def test_vosk_shape_a_words_not_list(tmp_path, bad):
    with pytest.raises(ValueError, match=r"wl\.json: 'words' must be a list"):
        read_vosk(write(tmp_path, "wl.json", json.dumps({"words": bad})))


def test_vosk_alternatives_names_item(tmp_path):
    arr = [{"result": words(("a", 0.0, 0.1, 1.0))}, {"alternatives": [{"text": "a", "result": []}]}]
    with pytest.raises(ValueError, match=r"alt\.json: item 1: the alternatives form of Vosk output is not supported"):
        read_vosk(write(tmp_path, "alt.json", json.dumps(arr)))


@pytest.mark.parametrize("field", ["start", "end", "conf"])
def test_vosk_integer_too_big_for_a_float_names_word(tmp_path, field):
    bad_word = {"word": "b", "start": 0.5, "end": 0.9, "conf": 1.0}
    bad_word[field] = 10**400
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [bad_word]}
    with pytest.raises(ValueError, match=rf"big\.json: word 1: {field} must be a finite number"):
        read_vosk(write(tmp_path, "big.json", json.dumps(arr)))


@pytest.mark.parametrize("bad", [None, 7, ["b"]])
def test_vosk_word_must_be_a_string(tmp_path, bad):
    arr = {"words": words(("a", 0.0, 0.1, 1.0)) + [{"word": bad, "start": 0.5, "end": 0.9}]}
    with pytest.raises(ValueError, match=r"ws\.json: word 1: word must be a string"):
        read_vosk(write(tmp_path, "ws.json", json.dumps(arr)))


def test_vosk_reports_the_first_bad_word(tmp_path):
    # word 2 starts before word 1; word 4 has a bad type. The error names word 2.
    good = words(("a", 0.0, 0.1, 1.0), ("b", 0.5, 0.6, 1.0), ("c", 0.2, 0.3, 1.0), ("d", 0.7, 0.8, 1.0))
    arr = {"words": good + [{"word": "e", "start": "x", "end": 0.9}]}
    with pytest.raises(ValueError, match=r"first\.json: the start of word 2 is before the start of word 1"):
        read_vosk(write(tmp_path, "first.json", json.dumps(arr)))


def test_vosk_index_counts_across_the_results_of_a_file(tmp_path):
    lines = [{"result": words(("a", 0.0, 0.1, 1.0), ("b", 0.2, 0.3, 1.0))}, {"result": [{"word": "c", "start": None, "end": 0.5}]}]
    with pytest.raises(ValueError, match=r"jl\.json: word 2: start must be a finite number"):
        read_vosk(write(tmp_path, "jl.json", "\n".join(json.dumps(l) for l in lines)))


def test_spread_times_near_the_float_limit_raise_with_the_line(tmp_path):
    # end - start = 3.4e308 overflows to inf, so the spread times are not finite.
    p = write(tmp_path, "big.tsv", "rec1\t0.0\t1.0\ta\nrec1\t-1.7e308\t1.7e308\ta b c\n")
    with pytest.raises(ValueError, match=r"big\.tsv, line 2: Token\.(start|end) must be a finite number"):
        read_segments(p, spread_times=True)


def spaced(*items):
    return [{"type": t, "text": w, "start": s, "end": e} for t, w, s, e in items]


def test_words_kind_keeps_only_word_items(tmp_path):
    items = spaced(
        ("spacing", " ", 0.0, 0.1),
        ("word", "red", 0.1, 0.4),
        ("audio_event", "laugh", 0.4, 0.5),
        ("word", "cup", 0.5, 0.9),
    )
    h = read_words(write(tmp_path, "kw.json", json.dumps({"words": items})), value="text", kind=("type", "word"), conf=None)
    assert h.tokens == (Token("red", 0.1, 0.4), Token("cup", 0.5, 0.9))
    assert h.source == "kw"


def test_words_bare_list(tmp_path):
    h = read_words(write(tmp_path, "bare.json", json.dumps(words(("one", 0.1, 0.4, 0.9)))))
    assert h.tokens == (Token("one", 0.1, 0.4, 0.9),)
    assert h.source == "bare"


def test_words_vosk_object_matches_read_vosk(tmp_path):
    obj = {"uid": "rec-9", "words": words(("one", 0.1, 0.4, 0.9), ("two", 0.5, 0.8, 0.7))}
    p = write(tmp_path, "v.json", json.dumps(obj))
    assert read_words(p).tokens == read_vosk(p).tokens


def test_words_missing_kept_key_names_item(tmp_path):
    items = spaced(("word", "a", 0.0, 0.1)) + [{"type": "word", "start": 0.2, "end": 0.3}]
    p = write(tmp_path, "mk.json", json.dumps({"words": items}))
    with pytest.raises(ValueError, match=r"mk\.json: word 1: missing the key 'text'"):
        read_words(p, value="text", kind=("type", "word"), conf=None)


@pytest.mark.parametrize("bad", ["NaN", "true", '"1.0"'])
def test_words_bad_time_names_item(tmp_path, bad):
    p = write(tmp_path, "bt.json", '{"words": [{"text": "a", "start": 0.0, "end": 0.1}, {"text": "b", "start": %s, "end": 0.5}]}' % bad)
    with pytest.raises(ValueError, match=r"bt\.json: word 1: start must be a finite number"):
        read_words(p, value="text", conf=None)


def test_words_start_after_end_names_item(tmp_path):
    items = spaced(("word", "a", 0.0, 0.1), ("word", "b", 0.9, 0.5))
    p = write(tmp_path, "se.json", json.dumps({"words": items}))
    with pytest.raises(ValueError, match=r"se\.json: word 1 needs finite times with start <= end"):
        read_words(p, value="text", kind=("type", "word"), conf=None)


def test_words_no_kept_items_gives_empty(tmp_path):
    items = spaced(("spacing", " ", 0.0, 0.1))
    h = read_words(write(tmp_path, "none.json", json.dumps({"words": items})), value="text", kind=("type", "word"), conf=None)
    assert h == Hypothesis((), source="none")


def test_read_words_names_the_value_key_in_the_error(tmp_path):
    path = tmp_path / "w.json"
    path.write_text('[{"text": 3, "start": 0.0, "end": 1.0}]')
    with pytest.raises(ValueError, match="word 0: text must be a string"):
        read_words(path, value="text")


def _words_file(tmp_path, items):
    path = tmp_path / "w.json"
    path.write_text(json.dumps(items))
    return path


def test_read_words_order_error_names_the_previous_kept_object(tmp_path):
    path = _words_file(tmp_path, [
        {"type": "word", "text": "a", "start": 5.0, "end": 6.0},
        {"type": "spacing", "text": " ", "start": 0.0, "end": 0.1},
        {"type": "spacing", "text": " ", "start": 0.1, "end": 0.2},
        {"type": "word", "text": "b", "start": 1.0, "end": 2.0},
    ])
    with pytest.raises(ValueError, match="the start of word 3 is before the start of word 0$"):
        read_words(path, value="text", kind=("type", "word"))


def test_read_words_index_counts_the_skipped_objects(tmp_path):
    path = _words_file(tmp_path, [{"type": "spacing"}, {"type": "word", "text": "a", "start": 0.0}])
    with pytest.raises(ValueError, match="word 1: missing the key 'end'"):
        read_words(path, value="text", kind=("type", "word"))


def test_read_words_does_not_check_a_skipped_object(tmp_path):
    path = _words_file(tmp_path, [{"type": "audio_event", "start": "x"}, {"type": "word", "text": "a", "start": 0.0, "end": 1.0}])
    assert read_words(path, value="text", kind=("type", "word")).tokens == (Token("a", 0.0, 1.0),)


def test_read_words_custom_keys(tmp_path):
    path = _words_file(tmp_path, [{"w": "a", "t0": 0.0, "t1": 1.0, "p": 0.5}])
    assert read_words(path, value="w", start="t0", end="t1", conf="p").tokens == (Token("a", 0.0, 1.0, 0.5),)


def test_read_words_bad_conf_under_a_custom_key(tmp_path):
    path = _words_file(tmp_path, [{"word": "a", "start": 0.0, "end": 1.0, "p": "bad"}])
    with pytest.raises(ValueError, match="word 0: p must be a finite number, found 'bad'"):
        read_words(path, conf="p")


def test_read_words_conf_none_ignores_the_conf_key(tmp_path):
    path = _words_file(tmp_path, [{"word": "a", "start": 0.0, "end": 1.0, "conf": "bad"}])
    assert read_words(path, conf=None).tokens == (Token("a", 0.0, 1.0),)


def test_read_words_a_non_object_item_under_a_filter(tmp_path):
    path = _words_file(tmp_path, [{"type": "word", "word": "a", "start": 0.0, "end": 1.0}, "b"])
    with pytest.raises(ValueError, match="word 1: expected a JSON object, found str"):
        read_words(path, kind=("type", "word"))


def test_read_words_object_without_words(tmp_path):
    with pytest.raises(ValueError, match="expected the key 'words', found \\['text'\\]"):
        read_words(_words_file(tmp_path, {"text": "a"}))


def test_read_words_words_not_a_list(tmp_path):
    with pytest.raises(ValueError, match="expected a list of words, found dict"):
        read_words(_words_file(tmp_path, {"words": {}}))


# errors name the file and the true line

def test_json_lines_error_names_the_line_of_the_file(tmp_path):
    path = tmp_path / "v.json"
    path.write_text('{"text":""}\n{"text":""}\n{"text":\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"v\.json, line 3, column 9: Expecting value"):
        read_vosk(path)


def test_json_lines_with_a_bad_first_line_names_line_1(tmp_path):
    path = tmp_path / "v.json"
    path.write_text('{"text":\n{"text":""}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"v\.json, line 1, "):
        read_vosk(path)


@pytest.mark.parametrize("reader", [read_vosk, read_words])
def test_a_pretty_printed_json_error_names_its_line(tmp_path, reader):
    path = tmp_path / "w.json"
    # the trailing comma of line 3 makes line 4 the first line that cannot follow
    path.write_text('{\n  "words": [\n    {"word": "a", "start": 0, "end": 1},\n  ]\n}\n', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        reader(path)
    line = 3 if sys.version_info >= (3, 13) else 4  # 3.13 reports the comma, earlier versions the bracket
    assert str(error.value).startswith(f"{path}, line {line}, column ")


@pytest.mark.parametrize("reader", [read_vosk, read_words, read_segments, read_ctm, read_rttm])
def test_an_encoding_error_names_the_file_and_the_line(tmp_path, reader):
    path = tmp_path / "lat.dat"
    path.write_bytes(b"\n\ncaf\xe9\n")
    with pytest.raises(ValueError) as error:
        reader(path)
    assert str(error.value).startswith(f"{path}, line 3: not valid utf-8: ")


def test_a_quoted_crowd_header_after_a_bom_is_read():
    text = '\ufeff"INPUT:audio"\t"OUTPUT:transcription"\t"ASSIGNMENT:worker_id"\n"c"\t"x y"\t"w"\n'
    answers = read_crowd(text)
    assert [(h.source, [t.value for t in h.tokens]) for h in answers["c"]] == [("w", ["x", "y"])]


@pytest.mark.parametrize("text, line", [
    ('  {"text":""}\n {"text":""}\n {bad\n', 3),
    ('  {bad\n  {"text":""}\n', 1),
    # the first line does not open an object, so this is one formatted value: the fault is after the array
    ('[\n{"word": "a", "start": 0, "end": 1}\n]]\n', 3),
])
def test_the_line_of_a_json_error(tmp_path, text, line):
    path = tmp_path / "v.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        read_vosk(path)
    assert str(error.value).startswith(f"{path}, line {line}, column ")


@pytest.mark.parametrize("reader, text, where", [
    (read_vosk, "[%s]", ""),
    (read_words, "[%s]", ""),
    (read_vosk, '{"text":""}\n{"text":%s}\n', ", line 2"),
])
def test_a_too_long_integer_names_the_file(tmp_path, reader, text, where):
    path = tmp_path / "v.json"
    path.write_text(text % ("1" * 5000), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        reader(path)
    assert str(error.value).startswith(f"{path}{where}: ")


@pytest.mark.parametrize("encoding", [None, "locale", "utf-8"])
def test_read_ctm_takes_the_encodings_that_open_takes(tmp_path, encoding):
    path = tmp_path / "s.ctm"
    path.write_text("m 1 0 1 a\n", encoding="ascii")
    assert [t.value for t in read_ctm(path, encoding=encoding)[("m", "1")].tokens] == ["a"]


@pytest.mark.parametrize("encoding", [None, "locale", "utf-8", "ascii"])
@pytest.mark.skipif(locale.getencoding().lower() != "utf-8", reason="the bad byte is valid in this locale")
def test_a_bad_byte_names_the_line_for_every_encoding_argument(tmp_path, encoding):
    path = tmp_path / "s.ctm"
    path.write_bytes(b"m 1 0 1 a\nm 1 1 1 caf\xe9\n")
    with pytest.raises(ValueError, match=r"s\.ctm, line 2: not valid (utf-8|ascii)"):
        read_ctm(path, encoding=encoding)
