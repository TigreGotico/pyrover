from __future__ import annotations

import sys

from pyrover import Hypothesis, MinRiskROVER, Token
from pyrover.voting import _add


def test_add_goes_in_sequence():
    assert _add([0.1] * 10) == 0.9999999999999999
    if sys.version_info >= (3, 12):
        assert sum([0.1] * 10) == 1.0


def test_min_risk_tie_is_broken_by_sequential_sums():
    # One slot, four sources with weights 0.3, 3.3, 3.3, 0.3 and mbr 0.5. Each term is
    # weight * (0.5 + 0.5 * edit distance). Risks added in sequence:
    #   a:    0.6 + 6.6 + 0.6 = 7.199999999999999 + 0.6 = 7.799999999999999
    #   cart: 0.75 + 6.6 + 0.44999999999999996 = 7.35 + 0.44999999999999996 = 7.8
    # Compensated `sum` gives 7.8 for both, and the tie goes to "cart".
    words = ["the", "a", "cart", "cut"]
    weights = [0.3, 3.3, 3.3, 0.3]
    hyps = [Hypothesis.of([Token(w)], weight=x) for w, x in zip(words, weights)]
    assert MinRiskROVER(mbr=0.5, null_penalty=1.0)(hyps) == "a"


def test_a_unanimous_slot_has_the_score_of_dev():
    # One candidate: the risk adds no terms. Built-in sum() gives the int 0, so the score is 0, not -0.0.
    from pyrover import Hypothesis, MinRiskROVER, Token

    result = MinRiskROVER(mbr=0.5).combine([Hypothesis.of([Token("a")])] * 2)
    assert repr(result.decisions[0].score) == "0"
