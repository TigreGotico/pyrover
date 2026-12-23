from __future__ import annotations

import pytest

from pyrover import ROVER, Hypothesis
from pyrover.io import read_alto, read_hocr

HOCR = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title></title>
<meta name='ocr-system' content='invented'/></head><body>
<div class='ocr_page' id='page_1' title='image "a;b.png"; bbox 0 0 600 800; ppageno 0'>
 <p class='ocr_par'>
  <span class='ocr_line' title='bbox 10 10 300 40; baseline 0 0'>
   <span class='ocrx_word' title='bbox 10 10 60 40; x_wconf 96'>The</span>
   <span class='ocrx_word' title='bbox 70 10 130 40; x_wconf 71'>quick</span><br/>
  </span>
  <span class='ocr_line' title='bbox 10 50 300 80'>
   <span class='ocrx_word' title='bbox 10 50 90 80; x_wconf 88'><strong>bro</strong>wn</span>
   <span class='ocrx_word' title='bbox 100 50 150 80'>fox &amp; co</span>
   <span class='ocrx_word' title='bbox 160 50 170 80; x_wconf 50'>  </span>
  </span>
 </p>
</div>
<div class='ocr_page' title='bbox 0 0 600 800'>
 <span class='ocr_caption' title='bbox 1 2 30 40'>
  <span class='ocrx_word' title='bbox 1 2 3 4; x_wconf 100'>Fig</span>
  <span class='ocrx_word' title='bbox 5 2 9 4; x_wconf 0'>one</span>
 </span>
 <span class='ocrx_line' title='bbox 1 50 30 90'><span class='ocrx_word' title='bbox 1 50 3 90'>end</span></span>
</div>
</body></html>"""


def word(value, conf, bbox, page, line):
    return (value, conf, bbox, page, line)


def rows(hyp):
    return [(t.value, t.conf, t.meta["bbox"], t.meta["page"], t.meta["line"]) for t in hyp.tokens]


def test_hocr_lines_words_confidences_and_boxes():
    lines = read_hocr(HOCR)
    assert len(lines) == 4
    assert rows(lines[0]) == [
        ("The", 0.96, (10, 10, 60, 40), 0, 0),
        ("quick", 0.71, (70, 10, 130, 40), 0, 0),
    ]
    assert rows(lines[1]) == [
        ("brown", 0.88, (10, 50, 90, 80), 0, 1),
        ("fox & co", None, (100, 50, 150, 80), 0, 1),
    ]
    assert rows(lines[2]) == [("Fig", 1.0, (1, 2, 3, 4), 1, 0), ("one", 0.0, (5, 2, 9, 4), 1, 0)]
    assert rows(lines[3]) == [("end", None, (1, 50, 3, 90), 1, 1)]


def test_hocr_hypothesis_meta_holds_page_and_line():
    lines = read_hocr(HOCR)
    assert [h.meta for h in lines] == [
        {"page": 0, "line": 0},
        {"page": 0, "line": 1},
        {"page": 1, "line": 0},
        {"page": 1, "line": 1},
    ]


def test_hocr_page_unit_joins_the_lines_in_order():
    pages = read_hocr(HOCR, unit="page")
    assert [[t.value for t in p.tokens] for p in pages] == [
        ["The", "quick", "brown", "fox & co"],
        ["Fig", "one", "end"],
    ]
    assert [p.meta for p in pages] == [{"page": 0}, {"page": 1}]
    assert pages[1].tokens[2].meta["line"] == 1


def test_hocr_word_outside_a_line_is_its_own_line():
    text = (
        "<div class='ocr_page'><span class='ocr_line'><span class='ocrx_word' title='bbox 1 1 2 2'>a</span></span>"
        "<span class='ocrx_word' title='bbox 3 1 4 2'>b</span>"
        "<span class='ocr_line'><span class='ocrx_word' title='bbox 5 1 6 2'>c</span></span></div>"
    )
    lines = read_hocr(text)
    assert [[t.value for t in h.tokens] for h in lines] == [["a"], ["b"], ["c"]]
    assert [t.meta["line"] for h in lines for t in h.tokens] == [0, 1, 2]
    assert [t.value for t in read_hocr(text, unit="page")[0].tokens] == ["a", "b", "c"]


def test_hocr_document_without_a_page_is_one_page():
    text = "<span class='ocr_line'><span class='ocrx_word'>a</span></span><span class='ocr_line'><span class='ocrx_word'>b</span></span>"
    assert [t.value for t in read_hocr(text, unit="page")[0].tokens] == ["a", "b"]
    assert len(read_hocr(text, unit="page")) == 1


def test_hocr_other_line_classes():
    text = "<div class='ocr_page'>" + "".join(
        f"<span class='{c}'><span class='ocrx_word'>{c.split('_')[1]}</span><span class='ocrx_word'>w</span></span>"
        for c in ("ocr_header", "ocr_footer", "ocr_textfloat", "ocr_caption", "ocrx_line")
    ) + "</div>"
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [
        [name, "w"] for name in ("header", "footer", "textfloat", "caption", "line")
    ]


def test_hocr_element_needs_exactly_one_ocr_class():
    text = (
        "<div class='ocr_page'><span class='x ocr_line ocr_header'><span class='ocrx_word'>a</span><span class='ocrx_word'>c</span></span>"
        "<span class='ocr_line other'><span class='ocrx_word'>b</span></span></div>"
    )
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [["a"], ["c"], ["b"]]
    # the first span has two ocr_ classes, so it is no line: each of its words is a word outside a line


def test_hocr_container_line_without_words_is_not_a_line():
    text = (
        "<div class='ocr_page'><span class='ocr_textfloat'>"
        "<span class='ocr_line'><span class='ocrx_word'>a</span></span>"
        "<span class='ocr_line'><span class='ocrx_word'>b</span></span></span></div>"
    )
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [["a"], ["b"]]


def test_hocr_line_without_words_is_an_empty_hypothesis():
    text = "<div class='ocr_page'><span class='ocr_line'></span><span class='ocr_line'><span class='ocrx_word'>a</span></span></div>"
    lines = read_hocr(text)
    assert [len(h.tokens) for h in lines] == [0, 1]
    assert lines[1].tokens[0].meta["line"] == 1


def test_hocr_title_grammar_keeps_semicolon_in_quotes():
    text = "<span class='ocr_line'><span class='ocrx_word' title='x_foo \"a; bbox 9 9 9 9\"; bbox 1 2 3 4;x_wconf   55'>w</span></span>"
    token = read_hocr(text)[0].tokens[0]
    assert token.meta["bbox"] == (1, 2, 3, 4)
    assert token.conf == 0.55


def test_hocr_word_without_title_has_no_box():
    token = read_hocr("<span class='ocr_line'><span class='ocrx_word'>w</span></span>")[0].tokens[0]
    assert token.meta == {"bbox": None, "page": 0, "line": 0}
    assert token.conf is None


@pytest.mark.parametrize(
    "title, text",
    [
        ("bbox 1 2 3; x_wconf 5", "bbox"),
        ("bbox 1 2 3 4 5", "bbox"),
        ("bbox -1 2 3 4", "bbox"),
        ("bbox 1 2 3 4.5", "bbox"),
        ("bbox 1 2 3 x", "bbox"),
        ("bbox \u0661 \u0662 \u0663 \u0664", "bbox"),
        ("bbox", "bbox"),
        ("bbox 1 2 3 4; bbox 1 2 3 4", "bbox"),
        ("bbox 1 2 3 4; x_wconf 1; x_wconf 2", "x_wconf"),
        ('bbox 1 2 3 4; x_foo "open', "title"),
    ],
)
def test_hocr_malformed_title_raises(title, text):
    with pytest.raises(ValueError, match=text):
        read_hocr(f"<span class='ocr_line'><span class='ocrx_word' title='{title}'>w</span></span>")


@pytest.mark.parametrize("value", ["101", "-0.5", "100.01", "abc", "nan", "inf", "", "1_0"])
def test_hocr_confidence_outside_0_to_100_raises_and_names_the_word(value):
    with pytest.raises(ValueError, match=rf"'cat'.*{value!r}"):
        read_hocr(f"<span class='ocr_line'><span class='ocrx_word' title='bbox 1 2 3 4; x_wconf {value}'>cat</span></span>")


def test_hocr_confidence_boundaries_and_decimals():
    text = "<span class='ocr_line'>" + "".join(
        f"<span class='ocrx_word' title='x_wconf {c}'>w</span>" for c in ("0", "100", "87.5", "1e1")
    ) + "</span>"
    assert [t.conf for t in read_hocr(text)[0].tokens] == [0.0, 1.0, 0.875, 0.1]


def test_hocr_bad_unit_raises():
    with pytest.raises(ValueError, match="unit"):
        read_hocr(HOCR, unit="word")


ALTO_BODY = """<Description><MeasurementUnit>pixel</MeasurementUnit></Description>
<Layout>
 <Page ID="P1" WIDTH="600" HEIGHT="800">
  <PrintSpace>
   <TextBlock ID="B1">
    <TextLine ID="L1" HPOS="10" VPOS="10" WIDTH="300" HEIGHT="30">
     <String CONTENT="The" HPOS="10" VPOS="10" WIDTH="50" HEIGHT="30" WC="0.96"/>
     <SP WIDTH="10"/>
     <String CONTENT="quick" HPOS="70" VPOS="10" WIDTH="60" HEIGHT="30" WC="0.71" CC="0 1 2 3 4"/>
    </TextLine>
    <TextLine ID="L2">
     <String CONTENT="brown" HPOS="10.5" VPOS="50" WIDTH="80" HEIGHT="30"/>
     <String CONTENT="" HPOS="1" VPOS="1" WIDTH="1" HEIGHT="1" WC="0.5"/>
     <String CONTENT="fox" HPOS="100" WC="1"/>
    </TextLine>
   </TextBlock>
  </PrintSpace>
 </Page>
 <Page ID="P2">
  <PrintSpace><ComposedBlock><TextBlock>
    <TextLine><String CONTENT="end" HPOS="1" VPOS="2" WIDTH="3" HEIGHT="4" WC="0"/></TextLine>
  </TextBlock></ComposedBlock></PrintSpace>
 </Page>
</Layout>"""

NAMESPACES = [
    "http://www.loc.gov/standards/alto/ns-v2#",
    "http://www.loc.gov/standards/alto/ns-v3#",
    "http://www.loc.gov/standards/alto/ns-v4#",
    None,
]


def alto(body=ALTO_BODY, ns=None):
    attr = f' xmlns="{ns}"' if ns else ""
    return f'<?xml version="1.0" encoding="UTF-8"?><alto{attr}>{body}</alto>'


def alto_rows(hyp):
    return [(t.value, t.conf, t.meta["bbox"], t.meta["unit"], t.meta["page"], t.meta["line"]) for t in hyp.tokens]


@pytest.mark.parametrize("ns", NAMESPACES)
def test_alto_lines_words_confidences_and_boxes(ns):
    lines = read_alto(alto(ns=ns))
    assert len(lines) == 3
    assert alto_rows(lines[0]) == [
        ("The", 0.96, (10.0, 10.0, 60.0, 40.0), "pixel", 0, 0),
        ("quick", 0.71, (70.0, 10.0, 130.0, 40.0), "pixel", 0, 0),
    ]
    assert alto_rows(lines[1]) == [
        ("brown", None, (10.5, 50.0, 90.5, 80.0), "pixel", 0, 1),
        ("fox", 1.0, None, "pixel", 0, 1),
    ]
    assert alto_rows(lines[2]) == [("end", 0.0, (1.0, 2.0, 4.0, 6.0), "pixel", 1, 0)]
    assert [h.meta for h in lines] == [{"page": 0, "line": 0}, {"page": 0, "line": 1}, {"page": 1, "line": 0}]


def test_alto_box_sum_is_exact_in_decimals():
    body = '<Layout><Page><TextLine><String CONTENT="a" HPOS="0.1" VPOS="0.1" WIDTH="0.2" HEIGHT="0.2"/></TextLine></Page></Layout>'
    assert read_alto(alto(body))[0].tokens[0].meta["bbox"] == (0.1, 0.1, 0.3, 0.3)


def test_alto_without_measurement_unit():
    body = '<Layout><Page><TextLine><String CONTENT="a"/></TextLine></Page></Layout>'
    assert read_alto(alto(body))[0].tokens[0].meta == {"bbox": None, "unit": None, "page": 0, "line": 0}


def test_alto_page_unit():
    pages = read_alto(alto(), unit="page")
    assert [[t.value for t in p.tokens] for p in pages] == [["The", "quick", "brown", "fox"], ["end"]]
    assert [p.meta for p in pages] == [{"page": 0}, {"page": 1}]


HYPHEN = """<Layout><Page><PrintSpace><TextBlock>
 <TextLine><String CONTENT="a"/><SP/><String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"/><HYP CONTENT="-"/></TextLine>
 <TextLine><String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international"/><String CONTENT="b"/></TextLine>
 <TextLine><String CONTENT="Mr." SUBS_TYPE="Abbreviation" SUBS_CONTENT="Mister"/></TextLine>
</TextBlock></PrintSpace></Page></Layout>"""


def test_alto_hyphen_keep_gives_each_part_as_written():
    lines = read_alto(alto(HYPHEN))
    assert [[t.value for t in h.tokens] for h in lines] == [["a", "inter-"], ["national", "b"], ["Mr."]]
    assert read_alto(alto(HYPHEN), hyphen="keep")[0].tokens == lines[0].tokens


def test_alto_hyphen_join_merges_part_one_and_drops_part_two():
    lines = read_alto(alto(HYPHEN), hyphen="join")
    assert [[t.value for t in h.tokens] for h in lines] == [["a", "international"], ["b"], ["Mr."]]
    assert lines[0].tokens[1].meta["line"] == 0


def test_alto_hyphen_join_part_one_without_content_raises():
    body = '<Layout><Page><TextLine><String CONTENT="inter-" SUBS_TYPE="HypPart1"/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match="inter-"):
        read_alto(alto(body), hyphen="join")
    assert read_alto(alto(body))[0].tokens[0].value == "inter-"


def test_alto_hyphen_join_part_two_without_part_one_stays():
    body = '<Layout><Page><TextLine><String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international"/></TextLine></Page></Layout>'
    assert read_alto(alto(body), hyphen="join")[0].tokens[0].value == "national"


def test_alto_hyphen_join_across_pages():
    body = (
        '<Layout><Page><TextLine><String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"/></TextLine></Page>'
        '<Page><TextLine><String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international"/><String CONTENT="x"/></TextLine></Page></Layout>'
    )
    pages = read_alto(alto(body), hyphen="join", unit="page")
    assert [[t.value for t in p.tokens] for p in pages] == [["international"], ["x"]]


def test_alto_refusals():
    with pytest.raises(ValueError, match="root"):
        read_alto("<other><Layout/></other>")
    with pytest.raises(ValueError, match="root"):
        read_alto('<alto xmlns="http://example.org/ns"><Layout/></alto>')
    with pytest.raises(ValueError):
        read_alto("<alto><Layout></alto>")
    with pytest.raises(ValueError, match="unit"):
        read_alto(alto(), unit="word")
    with pytest.raises(ValueError, match="hyphen"):
        read_alto(alto(), hyphen="drop")


@pytest.mark.parametrize("value", ["1.01", "-0.1", "abc", "nan", "50"])
def test_alto_confidence_outside_0_to_1_raises_and_names_the_word(value):
    body = f'<Layout><Page><TextLine><String CONTENT="cat" WC="{value}"/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match=rf"'cat'.*{value!r}"):
        read_alto(alto(body))


def test_alto_malformed_position_and_missing_content_raise():
    body = '<Layout><Page><TextLine><String CONTENT="cat" HPOS="x" VPOS="1" WIDTH="1" HEIGHT="1"/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match="HPOS"):
        read_alto(alto(body))
    body = '<Layout><Page><TextLine><String HPOS="1"/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match="CONTENT"):
        read_alto(alto(body))


def hocr_page(lines):
    out = ["<div class='ocr_page'>"]
    for words in lines:
        out.append("<span class='ocr_line'>")
        for w in words:
            out.append(f"<span class='ocrx_word' title='bbox 0 0 1 1'>{w}</span>")
        out.append("</span>")
    out.append("</div>")
    return "".join(out)


def test_two_engines_three_lines_combined_by_line_index():
    engine_a = hocr_page([["the", "1ong"], ["road", "to"], ["Rome"]])
    engine_b = hocr_page([["the", "long"], ["r0ad", "to"], ["Rome"]])
    a, b = read_hocr(engine_a), read_hocr(engine_b)
    assert len(a) == len(b) == 3
    chars = ROVER(tokenizer=list, detokenizer="".join)
    out = [chars.combine(["".join(h.tokens[i].value + " " for i in range(len(h.tokens))).strip() for h in pair], weights=[1, 2]).text
           for pair in zip(a, b)]
    # engine B has the larger weight and so wins each tied character
    assert out == ["the long", "r0ad to", "Rome"]
    # equal weights: the first engine wins each tie
    first = ROVER(tokenizer=list, detokenizer="".join)
    out = [first.combine([" ".join(t.value for t in h.tokens) for h in pair]).text for pair in zip(a, b)]
    assert out == ["the 1ong", "road to", "Rome"]


def test_two_engines_combined_by_word_vote_with_confidence_tokens():
    a = read_hocr(hocr_page([["x"]]).replace("bbox 0 0 1 1", "x_wconf 90"))[0]
    b = read_hocr(hocr_page([["y"]]).replace("bbox 0 0 1 1", "x_wconf 80"))[0]
    assert (a.tokens[0].conf, b.tokens[0].conf) == (0.9, 0.8)
    assert ROVER().combine([Hypothesis(a.tokens, weight=1.0), Hypothesis(b.tokens, weight=3.0)]).text == "y"


def test_hocr_word_inside_a_word_is_text_of_the_outer_word():
    text = "<span class='ocr_line'><span class='ocrx_word' title='x_wconf 90'>a<span class='ocrx_word' title='x_wconf 10'>b</span>c</span></span>"
    token = read_hocr(text)[0].tokens[0]
    assert (token.value, token.conf) == ("abc", 0.9)


def test_hocr_stray_end_tag_closes_nothing():
    text = "<span class='ocr_line'><span class='ocrx_word'>a</span></div><span class='ocrx_word'>b</span></span>"
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [["a", "b"]]


def test_hocr_end_tag_closes_the_elements_left_open_inside():
    text = "<span class='ocr_line'><p><span class='ocrx_word'>a</span></span><span class='ocrx_word'>b</span>"
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [["a"], ["b"]]


def test_hocr_void_element_with_a_class_opens_nothing():
    text = (
        "<div class='ocr_page'><img class='ocr_line'><span class='ocr_line'><span class='ocrx_word'>a</span></span>"
        "<span class='ocrx_word'>c</span></div>"
    )
    assert [[t.value for t in h.tokens] for h in read_hocr(text)] == [["a"], ["c"]]


def test_hocr_text_that_ends_inside_a_word():
    assert read_hocr("<span class='ocr_line'><span class='ocrx_word'>abc")[0].tokens[0].value == "abc"
    assert read_hocr("<span class='ocr_line'><span class='ocrx_word'>abc ")[0].tokens[0].value == "abc"


def test_alto_unit_is_stripped_and_empty_unit_is_none():
    body = '<Description><MeasurementUnit>\n  mm10 \n</MeasurementUnit></Description><Layout><Page><TextLine><String CONTENT="a"/></TextLine></Page></Layout>'
    assert read_alto(alto(body))[0].tokens[0].meta["unit"] == "mm10"
    body = body.replace("\n  mm10 \n", "")
    assert read_alto(alto(body))[0].tokens[0].meta["unit"] is None


def test_alto_whitespace_content_gives_no_token():
    body = '<Layout><Page><TextLine><String CONTENT=" "/><String CONTENT="a"/></TextLine></Page></Layout>'
    assert [t.value for t in read_alto(alto(body))[0].tokens] == ["a"]


def test_alto_position_too_large_raises():
    body = '<Layout><Page><TextLine><String CONTENT="a" HPOS="1e400" VPOS="1" WIDTH="1" HEIGHT="1"/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match="HPOS"):
        read_alto(alto(body))


def test_alto_join_drops_only_the_part_two_that_follows_a_part_one():
    p1 = '<String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"/>'
    p2 = '<String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international"/>'
    body = f'<Layout><Page><TextLine>{p1}{p2}{p2}<String CONTENT="x"/>{p2}</TextLine></Page></Layout>'
    assert [t.value for t in read_alto(alto(body), hyphen="join")[0].tokens] == ["international", "national", "x", "national"]


def test_hocr_close_flushes_a_trailing_character_reference():
    assert read_hocr("<span class='ocr_line'><span class='ocrx_word'>a&amp")[0].tokens[0].value == "a&"


def layout(text):
    return [(h.meta["page"], h.meta["line"], [t.value for t in h.tokens]) for h in read_hocr(text)]


def test_hocr_new_page_closes_the_open_lines():
    text = (
        "<div class='ocr_page'><span class='ocr_line'><span class='ocrx_word'>a</span>"
        "<div class='ocr_page'><span class='ocr_line'><span class='ocrx_word'>b</span>"
    )
    assert layout(text) == [(0, 0, ["a"]), (1, 0, ["b"])]


def test_hocr_page_inside_a_line_before_any_page():
    text = "<span class='ocr_line'><div class='ocr_page'><span class='ocr_line'><span class='ocrx_word'>b</span></span>"
    assert layout(text) == [(0, 0, []), (1, 0, ["b"])]


def test_hocr_word_after_a_new_page_belongs_to_the_new_page():
    text = (
        "<div class='ocr_page'><span class='ocr_line'><span class='ocrx_word'>a</span>"
        "<div class='ocr_page'><span class='ocrx_word'>b</span></div></span><span class='ocrx_word'>c</span>"
    )
    assert layout(text) == [(0, 0, ["a"]), (1, 0, ["b"]), (1, 1, ["c"])]


def test_hocr_cdata_in_a_word_is_word_text():
    text = "<span class='ocr_line'><span class='ocrx_word'>a<![CDATA[b]]>c</span></span>"
    assert read_hocr(text)[0].tokens[0].value == "abc"
    assert read_hocr("<span class='ocr_line'>x<![CDATA[y]]></span>")[0].tokens == ()


def test_hocr_a_marked_section_that_is_not_cdata_gives_no_word_text():
    # Some Python releases pass this section to unknown_decl, and others do not.
    text = "<span class='ocr_line'><span class='ocrx_word'>a<![ignore[b]]>c</span></span>"
    assert read_hocr(text)[0].tokens[0].value == "ac"


def test_hocr_break_script_and_style_inside_a_word():
    text = "<span class='ocr_line'><span class='ocrx_word'>a<br>b<br/>c<script>d</script><style>e</style></span></span>"
    assert read_hocr(text)[0].tokens[0].value == "abcde"


def test_alto_negative_positions_are_kept():
    body = '<Layout><Page><TextLine><String CONTENT="a" HPOS="-5" VPOS="-3" WIDTH="2" HEIGHT="1"/></TextLine></Page></Layout>'
    assert read_alto(alto(body))[0].tokens[0].meta["bbox"] == (-5.0, -3.0, -3.0, -2.0)


def test_alto_join_with_empty_subs_content_raises_and_empty_content_part_one_joins():
    bad = '<Layout><Page><TextLine><String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT=""/></TextLine></Page></Layout>'
    with pytest.raises(ValueError, match="SUBS_CONTENT"):
        read_alto(alto(bad), hyphen="join")
    body = (
        '<Layout><Description/><Page><TextLine><String CONTENT="" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"'
        ' HPOS="1" VPOS="2" WIDTH="3" HEIGHT="4" WC="0.5"/>'
        '<String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international" WC="0.9"/></TextLine></Page></Layout>'
    )
    body = "<Description><MeasurementUnit>mm10</MeasurementUnit></Description>" + body.replace("<Description/>", "")
    token = read_alto(alto(body), hyphen="join")[0].tokens[0]
    assert (token.value, token.conf, token.meta["bbox"], token.meta["unit"]) == ("international", 0.5, (1.0, 2.0, 4.0, 6.0), "mm10")
    assert len(read_alto(alto(body), hyphen="join")[0].tokens) == 1


def test_alto_join_drops_part_two_only_when_next_string_with_a_token():
    p1 = '<String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"/>'
    p2 = '<String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international"/>'
    body = f'<Layout><Page><TextLine>{p1}<String CONTENT=""/><HYP CONTENT="-"/><SP/>{p2}</TextLine><TextLine>{p1}<String CONTENT="x"/>{p2}</TextLine></Page></Layout>'
    assert [[t.value for t in h.tokens] for h in read_alto(alto(body), hyphen="join")] == [
        ["international"],
        ["international", "x", "national"],
    ]


def test_hocr_other_declaration_in_a_word_adds_no_text():
    text = "<span class='ocr_line'><span class='ocrx_word'>a<![if IEEEEE]>b</span></span>"
    assert read_hocr(text)[0].tokens[0].value == "ab"


def test_hocr_container_line_after_another_line_is_dropped():
    text = (
        "<div class='ocr_page'><span class='ocr_line'><span class='ocrx_word'>a</span></span>"
        "<span class='ocr_textfloat'><span class='ocr_line'><span class='ocrx_word'>b</span></span></span></div>"
    )
    assert layout(text) == [(0, 0, ["a"]), (0, 1, ["b"])]
