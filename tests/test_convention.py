from __future__ import annotations

from enum import Enum

import pytest

from pyrover import Hypothesis, SplitMergeROVER, Token
from pyrover.metrics import oracle_wer
from pyrover.policies import Abstain, Arbitrate, Blend, Protect
from pyrover.splitmerge import JoinSplits

TABLE = {"sopra tutto": "soprattutto", "sopratutto": "soprattutto"}
SM03 = ["mi piace sopra tutto", "mi piace soprattutto", "mi piace sopra tutto", "mi piace sopratutto"]


def combine(texts, **kwargs):
    return SplitMergeROVER(**kwargs).combine([Hypothesis.of(t) for t in texts])


def test_sm03_with_the_table():
    res = combine(SM03, convention=TABLE)
    assert res.text == "mi piace soprattutto"
    assert "convention" in res.decisions[2].flags
    assert "split_merge" not in res.decisions[2].flags


def test_sm03_without_the_table():
    assert combine(SM03).text == "mi piace sopra tutto"
    assert combine(SM03, convention=None).text == "mi piace sopra tutto"


def test_canonical_form_that_no_source_wrote():
    res = combine(["mi piace sopra tutto", "mi piace sopratutto"], convention=TABLE)
    assert res.text == "mi piace soprattutto"
    assert [sorted(d.flags) for d in res.decisions] == [[], [], ["convention", "joined"]]


def test_the_table_wins_over_the_weights():
    hyps = [
        Hypothesis.of("sopra tutto", weight=5.0),
        Hypothesis.of("sopratutto", weight=1.0),
    ]
    assert SplitMergeROVER(convention=TABLE).combine(hyps).text == "soprattutto"


def test_form_outside_the_table_is_not_folded():
    res = combine(["sopra tutto", "sopra tutto", "soprattutto"], convention={"sopratutto": "soprattutto"})
    assert res.text == "sopra tutto"
    assert all("convention" not in d.flags for d in res.decisions)


def test_decision_without_a_table_form_has_no_flag():
    res = combine(["mi piace", "mi piace", "mi piace"], convention=TABLE)
    assert res.text == "mi piace"
    assert all(d.flags == set() for d in res.decisions)


def test_canonical_form_with_a_space_gets_equal_parts():
    hyps = [
        Hypothesis((Token("soprattutto", 0.0, 2.0),)),
        Hypothesis((Token("soprattutto", 0.0, 2.0),)),
        Hypothesis((Token("sopra", 0.0, 1.0), Token("tutto", 1.0, 2.0))),
    ]
    res = SplitMergeROVER(convention={"soprattutto": "sopra tutto"}).combine(hyps)
    d = res.decisions[0]
    assert res.text == "sopra tutto"
    assert [(t.value, t.start, t.end) for t in d.tokens] == [("sopra", 0.0, 1.0), ("tutto", 1.0, 2.0)]
    assert "convention" in d.flags


def test_canonical_form_with_a_space_divides_the_span_of_a_merged_token():
    hyps = [
        Hypothesis((Token("soprattutto", 0.0, 3.0),)),
        Hypothesis((Token("soprattutto", 0.0, 3.0),)),
    ]
    res = SplitMergeROVER(convention={"soprattutto": "sopra tutto"}).combine(hyps)
    assert [(t.value, t.start, t.end) for t in res.decisions[0].tokens] == [
        ("sopra", 0.0, 1.5),
        ("tutto", 1.5, 3.0),
    ]


def test_canonical_form_with_a_space_keeps_the_own_parts_with_times():
    hyps = [
        Hypothesis((Token("sopra", 0.0, 1.0), Token("tutto", 1.0, 3.0))),
        Hypothesis((Token("soprattutto", 0.0, 3.0),)),
    ]
    res = SplitMergeROVER(convention={"soprattutto": "sopra tutto"}).combine(hyps)
    assert [(t.value, t.start, t.end) for t in res.decisions[0].tokens] == [
        ("sopra", 0.0, 1.0),
        ("tutto", 1.0, 3.0),
    ]


def test_single_token_key_keeps_its_times():
    hyps = [Hypothesis((Token("sopratutto", 1.0, 2.0, 0.5),)), Hypothesis((Token("sopratutto", 1.0, 2.0, 0.5),))]
    res = SplitMergeROVER(convention=TABLE).combine(hyps)
    assert [(t.value, t.start, t.end) for t in res.decisions[0].tokens] == [("soprattutto", 1.0, 2.0)]


def test_join_gives_the_canonical_value():
    joined = JoinSplits(convention=TABLE).join([Hypothesis.of("a sopra tutto b")])
    assert [t.value for t in joined[0].tokens] == ["a", "soprattutto", "b"]


def test_chain_is_an_error():
    with pytest.raises(ValueError, match="chain"):
        JoinSplits(convention={"a": "b", "b": "c"})
    with pytest.raises(ValueError, match="chain"):
        SplitMergeROVER(convention={"a": "b", "b": "c"})


def test_key_longer_than_max_n_is_an_error():
    with pytest.raises(
        ValueError, match=r"a key of 4 words is longer than the longest run that SplitMergeROVER joins \(3\)"
    ):
        JoinSplits(max_n=3, convention={"a b c d": "abcd"})
    JoinSplits(max_n=4, convention={"a b c d": "abcd"})


@pytest.mark.parametrize(
    "table",
    [
        {1: "a"},
        {"a": 1},
        {"a": None},
        {"": "a"},
        {"a": ""},
        {" a": "b"},
        {"a ": "b"},
        {"a": " b"},
        {"a": "b "},
        {"a  b": "ab"},
        {"a": "b  c"},
    ],
    ids=repr,
)
def test_malformed_table_is_an_error(table):
    with pytest.raises(ValueError):
        JoinSplits(convention=table)
    with pytest.raises(ValueError):
        SplitMergeROVER(convention=table)


def test_identity_entry_is_allowed():
    assert combine(["a x", "a x"], convention={"a": "a"}).text == "a x"
    res = combine(["a sopra tutto", "a sopra tutto"], convention={"sopra tutto": "sopra tutto"})
    assert res.text == "a sopra tutto"
    assert "convention" in res.decisions[1].flags


def test_chain_with_an_identity_entry_is_not_a_chain():
    JoinSplits(convention={"a": "a", "b": "a"})
    with pytest.raises(ValueError, match="chain"):
        JoinSplits(convention={"a": "b", "b": "b2", "b2": "b2"})


def replaced_by_a_policy(policy):
    hyps = [Hypothesis.of("a sopra tutto", source="A"), Hypothesis.of("a xyz", source="B")]
    res = SplitMergeROVER(convention=TABLE, policies=[policy]).combine(hyps)
    assert all("convention" not in d.flags for d in res.decisions)
    return res


def test_abstain_mask_removes_the_flag():
    assert replaced_by_a_policy(Abstain(min_margin=1.0)).text == "a <?>"


def test_abstain_null_removes_the_flag():
    assert replaced_by_a_policy(Abstain(min_margin=1.0, outcome="null")).text == "a"


def test_abstain_keep_anchor_removes_the_flag():
    assert replaced_by_a_policy(Abstain(min_margin=1.0, outcome="keep_anchor", anchor=1)).text == "a xyz"


def test_protect_keep_anchor_removes_the_flag():
    assert replaced_by_a_policy(Protect({"c": {"xyz"}}, action="keep_anchor", anchor=1)).text == "a xyz"


def test_blend_removes_the_flag():
    scorer = lambda d, n: {"xyz": 10.0, "soprattutto": 0.0}
    assert replaced_by_a_policy(Blend(scorer, threshold=1)).text == "a xyz"


def test_the_flag_is_set_per_slot():
    res = combine(
        ["soprattutto x sopratutto", "soprattutto y sopratutto", "soprattutto x sopratutto"],
        convention={"sopratutto": "soprattutto"},
    )
    assert res.text == "soprattutto x soprattutto"
    assert [sorted(d.flags) for d in res.decisions] == [[], [], ["convention"]]


def test_run_equal_to_a_canonical_form_with_spaces_is_joined_and_flagged():
    res = combine(["mi piace sopra tutto"] * 3, convention={"soprattutto": "sopra tutto"})
    assert res.text == "mi piace sopra tutto"
    assert [sorted(d.flags) for d in res.decisions] == [[], [], ["convention", "joined"]]


def test_part_one_join_whose_value_is_a_key_is_mapped():
    hyps = [
        Hypothesis.of("a sopra tutto b", weight=1.0),
        Hypothesis.of("a sopratutto b", weight=1.0),
        Hypothesis.of("a qqq b", weight=1.5),
    ]
    res = SplitMergeROVER(convention={"sopratutto": "soprattutto"}).combine(hyps)
    assert res.text == "a soprattutto b"
    assert "convention" in res.decisions[1].flags


def test_table_of_runs_only():
    res = combine(["mi piace sopra tutto", "mi piace sopra tutto"], convention={"sopra tutto": "soprattutto"})
    assert res.text == "mi piace soprattutto"
    assert "convention" in res.decisions[2].flags


def test_a_switch_to_a_tabled_candidate_writes_the_canonical_form():
    def switched(policy):
        hyps = [Hypothesis.of("a xyz", source="B", weight=2.0), Hypothesis.of("a sopra tutto", source="A")]
        res = SplitMergeROVER(convention={"sopra tutto": "soprattutto"}, policies=[policy]).combine(hyps)
        assert res.text == "a soprattutto"
        assert "convention" in res.decisions[1].flags
        assert "split_merge" not in res.decisions[1].flags

    switched(Protect({"c": {"xyz"}}, action="keep_anchor", anchor=1))
    switched(Blend(lambda d, n: {"soprattutto": 10.0, "xyz": 0.0}, threshold=1))


def test_keep_anchor_of_a_tabled_cell_writes_the_canonical_form():
    hyps = [Hypothesis.of("a sopratutto", source="A"), Hypothesis.of("a xyz", source="B")]
    res = SplitMergeROVER(convention=TABLE, policies=[Abstain(min_margin=1.0, outcome="keep_anchor", anchor=0)]).combine(hyps)
    assert res.text == "a soprattutto"
    assert sorted(res.decisions[1].flags) == ["convention", "kept_anchor", "tie"]


def test_oracle_counts_the_canonical_form():
    hyps = [Hypothesis.of("mi piace sopra tutto"), Hypothesis.of("mi piace sopratutto")]
    res = SplitMergeROVER(convention=TABLE).combine(hyps)
    assert res.text == "mi piace soprattutto"
    assert oracle_wer(res, "mi piace soprattutto").errors == 0


def test_the_caller_cannot_change_the_table_after_construction():
    table = dict(TABLE)
    r = SplitMergeROVER(convention=table)
    table.clear()
    assert r.combine([Hypothesis.of("sopratutto")]).text == "soprattutto"


def test_a_tabled_form_does_not_respell_a_slot_where_the_sources_wrote_the_canonical_form():
    # Slot 1 holds "email" as every source wrote it; slot 4 holds "e-mail", which the table maps.
    result = SplitMergeROVER(convention={"e-mail": "email"}).combine(["send email now then e-mail me"] * 2)
    assert result.text == "send email now then email me"
    assert [sorted(d.flags) for d in result.decisions] == [[], [], [], [], ["convention"], []]


# --- a word of the table in a cell of two tokens (the 2:1 move of `align21`) ---


def timed(*rows):
    return Hypothesis(tuple(Token(*row) for row in rows))


@pytest.mark.parametrize("table, texts, words", [
    ({"nyc": "New York"}, ["NewYorkcity", "nyc city", "nyc city"], ["New", "York", "city"]),
    ({"nyc": "New York"}, ["cityNewYork", "city nyc", "city nyc"], ["city", "New", "York"]),
    ({"sf": "San Jose", "nyc": "New York"}, ["SanJoseNewYork", "sf nyc", "sf nyc"], ["San", "Jose", "New", "York"]),
    ({"colour": "color"}, ["colorchart", "colour charts", "colour charts"], ["color", "charts"]),
])
def test_a_table_word_in_a_cell_of_two_tokens(table, texts, words):
    result = combine(texts, convention=table, align21=True)
    assert len(result.decisions) == 1
    assert [t.value for t in result.tokens] == words
    assert result.decisions[0].flags == {"convention", "joined"}


def test_a_cell_of_two_tokens_that_the_table_did_not_write_has_no_flag():
    result = combine(["colorchart", "color charts", "color charts"], convention={"colour": "color"}, align21=True)
    assert result.text == "color charts"
    assert result.decisions[0].flags == {"joined"}


def test_the_words_of_the_table_share_the_time_of_their_own_token():
    two = timed(("nyc", 0, 2, 0.5), ("city", 2, 5, 0.75))
    result = SplitMergeROVER(convention={"nyc": "New York"}, align21=True).combine([timed(("NewYorkcity", 0, 5, 0.5)), two, two])
    # "nyc" lasts from 0 to 2, so each of its two words has 1 s
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("New", 0, 1), ("York", 1, 2), ("city", 2, 5)]
    assert [t.conf for t in result.tokens] == [0.5, 0.5, 0.75]
    assert not any(t.parts for t in result.tokens)


def test_a_run_that_spells_the_canonical_form_keeps_its_times_in_a_cell_of_two_tokens():
    three = timed(("New", 0, 0.5), ("York", 0.5, 2), ("city", 2, 5))
    result = SplitMergeROVER(convention={"nyc": "New York"}, align21=True).combine([timed(("NewYorkcityy", 0, 5)), three, three])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("New", 0, 0.5), ("York", 0.5, 2), ("city", 2, 5)]


def test_words_with_times_in_a_cell_without_times_take_the_borrowed_span():
    # the three words take the 6 s of the other source in equal parts
    three = timed(("New", 0, 2), ("York", 2, 5), ("city",))
    result = SplitMergeROVER(convention={"nyc": "New York"}, align21=True).combine([timed(("NewYorkcityy", 0, 6)), three, three])
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("New", 0, 2), ("York", 2, 4), ("city", 4, 6)]
    assert "time_borrowed" in result.decisions[0].flags


def squash(values):
    return "".join(values).replace(" ", "").lower() or None


@pytest.mark.parametrize("front, words", [
    # one token of 6 s for three words
    ([("newyorkcity", 0, 6)], [("New", 0, 2), ("York", 2, 4), ("City", 4, 6)]),
    # two tokens: "New York" has the time of the first, "City" of the second
    ([("newyork", 0, 4), ("city", 4, 6)], [("New", 0, 2), ("York", 2, 4), ("City", 4, 6)]),
])
def test_with_a_key_one_cell_with_a_table_word_writes_the_whole_slot(front, words):
    # the form in front has the weight 2 and no word of the table
    sources = [timed(("newyorkcity", 0, 6)), timed(*front), timed(*front), timed(("nyc", 0, 4), ("City", 4, 6))]
    result = SplitMergeROVER(weights=[0.5, 1, 1, 1], convention={"nyc": "New York"}, align21=True, key=squash).combine(sources)
    assert [(t.value, t.start, t.end) for t in result.tokens] == words
    assert result.decisions[0].flags == {"convention", "joined"}


@pytest.mark.parametrize("policy, flags", [
    (Abstain(min_margin=2, outcome="keep_anchor", anchor=1), {"convention", "kept_anchor"}),
    (Blend(lambda d, n: {c.key: float(len(c.sources)) for c in d.candidates}, threshold=9), {"convention", "joined"}),
])
def test_a_policy_after_the_vote_writes_the_same_words(policy, flags):
    result = combine(["NewYorkcity", "nyc city", "nyc city"], convention={"nyc": "New York"}, align21=True, policies=[policy])
    assert [t.value for t in result.tokens] == ["New", "York", "city"]
    assert result.decisions[0].flags == flags


def test_a_mask_replaces_a_cell_with_a_table_word():
    result = combine(["NewYorkcity", "nyc city", "nyc city"], convention={"nyc": "New York"}, align21=True, policies=[Abstain(2)])
    assert result.text == "<?>"
    assert result.decisions[0].flags == {"abstained"}


def test_a_canonical_form_of_one_word_is_the_value_of_the_table():
    class Form(str, Enum):
        COLOR = "color"

    result = combine(["Color", "Color", "colour"], convention={"colour": Form.COLOR}, key=lambda v: "".join(v).lower() or None)
    assert result.tokens[0].value is Form.COLOR


# --- a cell of which only some words have times ---


def chosen(d, n):
    """Blend and Protect: the cell of two tokens."""
    return {c.key: float(isinstance(c.key, tuple)) for c in d.candidates}


@pytest.mark.parametrize("table, canonical", [(None, "newyork"), ({"new york": "new york"}, "new york")])
@pytest.mark.parametrize("policy", [
    Blend(chosen, threshold=0.5),
    Protect({"c": {"city"}}, action="keep_anchor", anchor=2),
    Abstain(min_margin=9, outcome="keep_anchor", anchor=2),
    Arbitrate(lambda span: ("new", "york", "city"), min_margin=9),
], ids=lambda p: type(p).__name__)
def test_the_words_of_a_cell_without_all_times_share_the_borrowed_span(policy, table, canonical):
    # "city" has no times, so the cell has none, and its three words take the 6 s of the other sources in equal parts
    sources = [timed(("newyork", 0, 6)), timed(("newyorkcityy", 0, 6)), timed(("new", 0, 2), ("york", 2, 5), ("city",))]
    result = SplitMergeROVER(weights=[1, 1, 0.5], convention=table, align21=True, policies=[policy]).combine(sources)
    assert [tuple(d.key) for d in result.decisions] == [(canonical, "city")]
    assert [(t.value, t.start, t.end) for t in result.tokens] == [("new", 0, 2), ("york", 2, 4), ("city", 4, 6)]
    assert "time_borrowed" in result.decisions[0].flags
    assert result.decisions[0].time_source == 0
