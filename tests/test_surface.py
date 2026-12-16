from __future__ import annotations

from pyrover import ROVER, ProgressiveAligner, Protect, Token, ZeroOne
from pyrover.network import default_key

T = Token
SAME = {"120": "120", "centoventi": "120"}
DATES = {"31/04/2031", "trentuno aprile duemilatrentuno", "trentuno quattro duemilatrentuno"}


def number_key(values):
    return default_key(tuple(SAME.get(v, v) for v in values))


def rover(key, **kwargs):
    return ROVER(aligner=ProgressiveAligner(key=key), **kwargs)


def test_nd02_the_form_with_the_most_summed_weight_is_the_output():
    result = rover(number_key).combine(
        ["punteggio 120 a 80", "punteggio centoventi a ottanta", "punteggio centoventi a ottanta"]
    )
    assert result.text == "punteggio centoventi a ottanta"


def date_key(values):
    return default_key(("D",) if " ".join(values) in DATES else values)


class DateCost(ZeroOne):
    """A merge of 2 or 3 tokens into one slot when they have the key of a date."""

    span = 3

    def match(self, tokens, slot, net):
        if len(tokens) == 1:
            return super().match(tokens, slot, net)
        return 0.0 if date_key(tuple(t.value for t in tokens)) in slot.weights else None


def date_rover():
    return ROVER(aligner=ProgressiveAligner(cost=DateCost(), key=date_key, boundary="unit"))


def test_nd05_the_date_form_of_the_heaviest_member_is_the_output():
    result = date_rover().combine(
        ["festa 31/04/2031", "festa trentuno aprile duemilatrentuno", "festa trentuno quattro duemilatrentuno"],
        weights=[1.0, 2.0, 1.0],
    )
    assert result.text == "festa trentuno aprile duemilatrentuno"


def test_nd05_two_members_of_one_form_outweigh_the_heavier_member_of_another():
    result = date_rover().combine(
        ["festa 31/04/2031", "festa trentuno aprile duemilatrentuno", "festa trentuno aprile duemilatrentuno"],
        weights=[1.5, 1.0, 1.0],
    )
    assert result.text == "festa trentuno aprile duemilatrentuno"


def test_a_tie_of_summed_weights_goes_to_the_form_of_the_best_supporter():
    srcs = [[T("120")], [T("120")], [T("centoventi")], [T("centoventi")]]
    result = rover(number_key).combine(srcs, weights=[1.0, 1.0, 1.5, 0.5])
    assert result.text == "centoventi"
    result = rover(number_key).combine(srcs, weights=[1.5, 0.5, 1.0, 1.0])
    assert result.text == "120"


def test_the_form_without_times_borrows_the_times_of_another_form_of_the_winner():
    srcs = [[T("120", 1.0, 2.0)], [T("centoventi")], [T("centoventi")]]
    result = rover(number_key).combine(srcs)
    assert result.tokens == [T("centoventi", 1.0, 2.0)]
    assert result.decisions[0].flags == {"time_borrowed"}


def test_a_timed_supporter_of_the_form_keeps_its_own_times():
    srcs = [[T("120", 1.0, 2.0)], [T("centoventi")], [T("centoventi", 5.0, 6.0)]]
    result = rover(number_key).combine(srcs)
    assert result.tokens == [T("centoventi", 5.0, 6.0)]
    assert result.decisions[0].flags == set()


def test_a_policy_switch_takes_the_form_of_the_most_weight():
    srcs = ["la porta DX", "la porta destra", "la porta destra", "la porta sinistra", "la porta sinistra"]
    weights = [1.0, 0.8, 0.8, 1.5, 1.5]
    mapped = {"DX": "destra"}
    key = lambda values: default_key(tuple(mapped.get(v, v) for v in values))
    classes = {"side": {"destra", "sinistra"}}
    result = rover(key, policies=[Protect(classes, action="keep_anchor", anchor=0)]).combine(srcs, weights)
    assert result.text == "la porta destra"
    assert result.decisions[2].key == "destra"
