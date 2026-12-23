import pytest

from pyrover import Hypothesis
from pyrover.io import read_crowd

HEAD = "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"


def words(h):
    return [t.value for t in h.tokens]


def test_items_in_first_appearance_order_and_answers_in_file_order():
    text = HEAD + "b.mp3\tred cup\tw1\na.mp3\tblue\tw2\nb.mp3\tred cap\tw3\na.mp3\tblue sky\tw1\n"
    got = read_crowd(text)
    assert list(got) == ["b.mp3", "a.mp3"]
    assert [words(h) for h in got["b.mp3"]] == [["red", "cup"], ["red", "cap"]]
    assert [h.source for h in got["b.mp3"]] == ["w1", "w3"]
    assert [h.source for h in got["a.mp3"]] == ["w2", "w1"]
    assert all(isinstance(h, Hypothesis) for h in got["a.mp3"])


def test_an_empty_answer_is_an_empty_hypothesis():
    got = read_crowd(HEAD + "a\t\tw1\na\tone\tw2\n")
    assert words(got["a"][0]) == [] and got["a"][0].source == "w1"
    assert words(got["a"][1]) == ["one"]


def test_quoted_fields_hold_quotes_tabs_and_line_breaks():
    text = HEAD + 'a\t"say ""hi""\r\nto\tyou"\tw1\na\tthe "big" tree\tw2\na\tit\'s\tw3\n'
    got = read_crowd(text)
    assert [words(h) for h in got["a"]] == [["say", '"hi"', "to", "you"], ["the", '"big"', "tree"], ["it's"]]
    assert [h.source for h in got["a"]] == ["w1", "w2", "w3"]


def test_columns_are_found_by_name_in_any_order():
    text = "worker\ttext\tclip\nw9\thello there\tc1\n"
    got = read_crowd(text, item="clip", answer="text", worker="worker")
    assert words(got["c1"][0]) == ["hello", "there"] and got["c1"][0].source == "w9"


def test_a_missing_column_names_it():
    with pytest.raises(ValueError, match="OUTPUT:transcription"):
        read_crowd("INPUT:audio\tASSIGNMENT:worker_id\na\tw1\n")
    with pytest.raises(ValueError, match="nope"):
        read_crowd(HEAD, worker="nope")


def test_a_row_with_the_wrong_field_count_raises_with_the_line():
    with pytest.raises(ValueError, match="line 3"):
        read_crowd(HEAD + "a\tone\tw1\na\ttwo\n")
    with pytest.raises(ValueError, match="line 2"):
        read_crowd(HEAD + "a\tone\tw1\tx\n")


def test_the_tokenizer_and_crlf_and_blank_lines():
    got = read_crowd(HEAD.replace("\n", "\r\n") + "a\tab\tw1\r\n\r\n", tokenizer=list)
    assert words(got["a"][0]) == ["a", "b"] and got["a"][0].source == "w1"


def test_no_input_at_all_raises():
    with pytest.raises(ValueError):
        read_crowd("")


def test_a_header_only_file_is_an_empty_dict():
    assert read_crowd(HEAD) == {}


def test_a_worker_who_answers_one_item_twice_gives_two_hypotheses():
    got = read_crowd(HEAD + "a\tone\tw1\na\ttwo\tw1\n")
    assert [words(h) for h in got["a"]] == [["one"], ["two"]]


def test_a_bare_carriage_return_in_an_unquoted_field_is_a_value_error_with_the_line():
    with pytest.raises(ValueError, match="line 2"):
        read_crowd(HEAD + "a\tone\rtwo\tw1\n")


def test_an_unclosed_quote_at_the_end_raises_with_the_end_line():
    with pytest.raises(ValueError, match="line 4"):
        read_crowd(HEAD + 'a\tone\tw1\na\t"two\nthree\tw2\n')


def test_a_stray_opening_quote_joins_the_following_lines():
    got = read_crowd(HEAD + 'a\t"one\tw1\nb\ttwo"\tw2\nc\tthree\tw3\n')
    assert list(got) == ["a", "c"]
    assert words(got["a"][0]) == ["one", "w1", "b", "two"] and got["a"][0].source == "w2"


def test_a_closing_quote_followed_by_text_raises():
    with pytest.raises(ValueError, match="line 2"):
        read_crowd(HEAD + 'a\t"one"two\tw1\n')


def test_one_leading_bom_is_not_part_of_the_first_column_name():
    got = read_crowd("\ufeff" + HEAD + "a\tone\tw1\n")
    assert words(got["a"][0]) == ["one"]
    with pytest.raises(ValueError, match="INPUT:audio"):
        read_crowd("\ufeff\ufeff" + HEAD)


def test_a_duplicate_column_name_raises():
    with pytest.raises(ValueError, match="more than once"):
        read_crowd(HEAD.rstrip("\n") + "\tINPUT:audio\na\tone\tw1\tb\n")
    with pytest.raises(ValueError, match="'x'"):
        read_crowd("x\tx\n" + "1\t2\n", item="x", answer="x", worker="x")


def test_a_line_of_spaces_is_a_row_with_one_field_and_raises():
    with pytest.raises(ValueError, match="line 3"):
        read_crowd(HEAD + "a\tone\tw1\n   \n")


def test_a_blank_first_line_is_no_header():
    with pytest.raises(ValueError, match="no header line"):
        read_crowd("\nINPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\na\tx\tw1\n")
