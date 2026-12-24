"""Values exactly at a limit, where one wrong comparison sign changes the result."""
from __future__ import annotations

import json
import random

import pytest

from pyrover import DOVER, IROVER, ROVER, DawidSkeneROVER, Hypothesis, Interval, MBRDecoding, Token
from pyrover.align import ProgressiveAligner, _anchors, _auto_size
from pyrover.cn import SUM_TOLERANCE, Bin, BinCost, ConfusionNetwork
from pyrover.gaps import MemberGaps
from pyrover.io import read_segments, read_words
from pyrover.network import Network, Slot
from pyrover.poa import POAligner
from pyrover.voting import ConfidenceVoter


def said(word, conf):
    return Hypothesis((Token(word, conf=conf),))


def test_a_slot_position_with_16_ngrams_is_indexed():
    slots = [Slot({}, {f"{c}{i}": 1.0 for c in "abcd"[:n]}) for i, n in enumerate((4, 2, 2))]  # 4 * 2 * 2 = 16
    net = Network([Hypothesis.of("a0 a1 a2")])
    assert _anchors(net.sources[0].tokens, slots, net, 3) == [(1, 1)]  # the inner pair of the run of three


def test_the_null_is_not_a_letter_of_the_alphabet():
    net = ProgressiveAligner(order="given").build([Hypothesis.of("a b a b a b"), Hypothesis.of("a b b a b")])
    # Two words, 6 tokens and 6 slots: the smallest n with 2**n >= 16 * 36 = 576 is 10.
    assert len(net.slots) == 6
    assert _auto_size(net.sources[0].tokens, net.slots, net) == 10


@pytest.mark.parametrize("exact_cells, approximate", [(16, False), (15, True)])
def test_exactly_exact_cells_is_aligned_with_no_anchor(exact_cells, approximate):
    engine = ROVER(aligner=ProgressiveAligner(anchor=1, exact_cells=exact_cells, order="given"))
    assert engine.combine(["a b c d", "a b c d"]).network.approximate is approximate  # 4 tokens by 4 slots


def test_a_negative_sum_of_confidences_gives_no_share():
    result = ROVER(voter=ConfidenceVoter(mode="share", alpha=0.0)).combine([said("a", -0.2), said("b", -0.6)])
    assert [c.score for c in result.decisions[0].candidates] == [0.0, 0.0]


def test_a_segment_can_have_no_duration(tmp_path):
    path = tmp_path / "a.tsv"
    path.write_text("a\t1.0\t1.0\thello\n")
    assert [[t.value for t in h.tokens] for h in read_segments(path).values()] == [["hello"]]


def test_two_words_can_start_together(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps([{"word": "a", "start": 1, "end": 2}, {"word": "b", "start": 1, "end": 2}]))
    assert [t.value for t in read_words(path).tokens] == ["a", "b"]


def test_the_order_of_dover_takes_the_mean_error():
    # The error of a source is the mean over the references that have speech. S0 is empty: 100 % against S1 and S2.
    # S1 (5 s) against S2 (2 s): 3 s of false alarm / 2 s = 150 %, and S0 has no speech, so the mean is 1.5.
    # S2 against S1: 3 s missed / 5 s = 60 %. The means are 1.0, 1.5 and 0.6; the sums would be 2.0, 1.5 and 0.6.
    sources = [[], [Interval(2, 7, "A")], [Interval(3, 5, "A")]]
    assert DOVER().combine(sources).order == (2, 0, 1)


def test_no_change_at_all_converges_with_a_tolerance_of_zero():
    engine = DawidSkeneROVER(tol=0.0)
    engine.fit([["a b", "a b", "a b"]] * 3)
    assert engine.converged


def test_a_posterior_above_1_inside_the_tolerance_of_the_sum():
    with pytest.raises(ValueError, match="1 or less"):
        Bin({"a": 1 + SUM_TOLERANCE / 2})


def test_the_cost_of_a_bin_follows_the_merge_order():
    class Fresh(BinCost):
        """No memo: every mean is computed again."""

        def _mean(self, slot, net):
            self._memo = None
            return super()._mean(slot, net)

    rng = random.Random(1)
    for _ in range(60):
        nets = [ConfusionNetwork.of([{rng.choice("abc"): 0.6, None: 0.4} for _ in range(4)]).to_hypothesis() for _ in range(4)]
        assert [s.cells for s in POAligner(BinCost()).build(nets).slots] == [s.cells for s in POAligner(Fresh()).build(nets).slots]


def test_the_rounding_of_a_sum_is_not_a_gain():
    texts = ["b b", "c a c", "c a c", "", "a c a"]
    exact = MBRDecoding(weights=[2, 1, 2, 3, 2]).combine(texts).text  # sums of integers have no rounding
    assert MBRDecoding(weights=[0.2, 0.1, 0.2, 0.3, 0.2]).combine(texts).text == exact == "c"


def test_a_null_that_no_source_gave_has_no_single_support():
    engine = IROVER(null_threshold=1.0, gaps=MemberGaps(min_len=1), order="given")
    engine.fit([["a b c d", "a b c d", "a x y d"]] * 3, ["a b c d"] * 3)
    second = engine.combine(["a b c d", "a x c d", "a"]).decisions[1]  # b against x, and the third source is silent
    assert second.key is None and [c.sources for c in second.candidates] == [(0,), (1,)]
    assert second.flags == {"classifier_choice", "member_gap", "tie"}
