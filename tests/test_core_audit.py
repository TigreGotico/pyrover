"""Silent sources in the null-first vote, non-str values in SplitMergeROVER, and the input checks of the engine."""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import pytest

from pyrover import (
    DOVER,
    ROVER,
    AcousticROVER,
    AvgConfidenceROVER,
    BayesROVER,
    BinCost,
    Calibrate,
    CharROVER,
    ISRIVote,
    ConfidenceSelect,
    ConfidenceVoter,
    ConfusionNetwork,
    CharVote,
    ConfusionNetworkCombination,
    ConsensusMT,
    MultiSkeletonMT,
    DOVERLap,
    GlobalMappingDOVER,
    MultiAnchorDOVER,
    WPDVWordROVER,
    FrequencyVoter,
    HybridSelect,
    Hypothesis,
    IntervalVote,
    IROVER,
    Labelling,
    LabelROVER,
    LVROVER,
    MajoritySelect,
    MBRSelect,
    MemberGaps,
    MinRiskROVER,
    MinRiskVoter,
    NaiveBayesROVER,
    NBestList,
    NBestROVER,
    Network,
    POAROVER,
    Protect,
    SplitMergeCost,
    SplitMergeROVER,
    TagPairROVER,
    TimeCost,
    Token,
    TwoLevelROVER,
    WeightedROVER,
    WeightedSumSelect,
    contested,
)
from pyrover import costs, tune
from pyrover.align import Step, align
from pyrover.network import Slot, Span


def test_a_silent_source_does_not_vote_for_the_null_with_null_first():
    def equal(candidates, slot, net):
        return [0.0] * len(candidates)

    sources, weights = ["a b c", "a c", ""], [2, 1, 4]
    result = AcousticROVER(equal, null_first=True, gaps=MemberGaps(2)).combine(sources, weights)
    scores = {c.key: c.score for c in result.decisions[1].candidates}
    assert scores["b"] == pytest.approx(0.5 * 2 / 7 + 0.5 * 0.5)
    assert scores[None] == pytest.approx(0.5 * 1 / 7 + 0.5 * 0.5)
    assert result.text == "a b c"


@pytest.mark.parametrize(
    "sources",
    [
        [[3, 1, 2], [31, 2], [3, 1, 2]],
        [["3", "1", "2"], [31, 2], ["3", "1", "2"]],
    ],
)
def test_split_merge_keeps_values_that_are_not_str(sources):
    assert SplitMergeROVER().combine(sources).values == sources[0]


def test_split_merge_does_not_join_str_tokens_to_a_value_that_is_not_a_str():
    network = SplitMergeROVER().align([["1", "2"], [12]])
    assert [t.value for t in network.sources[0].tokens] == ["1", "2"]


def test_split_merge_table_leaves_values_that_are_not_str():
    result = SplitMergeROVER(convention={"3": "three", "1 2": "12"}).combine([[3, 1, 2]])
    assert result.values == [3, 1, 2]


@pytest.mark.parametrize("sources", [[[12], [1, 2]], [["12"], [1, 2]], [[12], ["1", "2"]]])
def test_split_merge_align21_does_not_join_values_that_are_not_str(sources):
    network = SplitMergeROVER(align21=True).align(sources)
    assert [t.value for t in network.sources[1].tokens] == sources[1]
    assert all(len(cell) < 2 for slot in network.slots for cell in slot.cells.values())


def test_split_merge_joins_str_runs_beside_other_values():
    assert SplitMergeROVER().combine([[7, "go", "on"], [7, "goon"], [7, "goon"]]).values == [7, "goon"]


@pytest.mark.parametrize("conf", [math.nan, math.inf, -math.inf, True, False, "0.5", Decimal("0.5"), 10**400])
def test_token_refuses_a_conf_that_is_not_a_finite_number(conf):
    with pytest.raises(ValueError, match="conf"):
        Token("a", conf=conf)


def _nbest(entries):
    return NBestList(entries, [[0.0]] * len(entries))


BARE_STR = {
    "ROVER": lambda: ROVER()("the cat sat"),
    "POAROVER": lambda: POAROVER()("abc"),
    "ROVER.align": lambda: ROVER().align("abc"),
    "LVROVER": lambda: LVROVER(lexicon={"a"})("abc"),
    "MBRSelect": lambda: MBRSelect()("abc"),
    "ConfidenceSelect": lambda: ConfidenceSelect(default_conf=1.0)("abc"),
    "MajoritySelect": lambda: MajoritySelect()("abc"),
    "CharVote": lambda: CharVote()("abc"),
    "HybridSelect": lambda: HybridSelect()("abc"),
    "NBestROVER": lambda: NBestROVER()("abc"),
    "NBestList": lambda: NBestList("abc", [[0.0]] * 3),
    "ConfusionNetworkCombination": lambda: ConfusionNetworkCombination()("abc"),
    "CharROVER": lambda: CharROVER()("abc"),
    "ISRIVote": lambda: ISRIVote()("abc"),
    "TwoLevelROVER": lambda: TwoLevelROVER()("abc"),
    "ConsensusMT": lambda: ConsensusMT()("abc"),
    "MultiSkeletonMT": lambda: MultiSkeletonMT()("abc"),
    "combine_nbest lists": lambda: ConsensusMT().combine_nbest("abc"),
    "combine_nbest entry": lambda: ConsensusMT().combine_nbest(["a b c", "a b c"]),
    "LabelROVER": lambda: LabelROVER()("abc"),
    "LabelROVER.fit": lambda: LabelROVER().fit(["abc"], ["a"]),
    "TagPairROVER.fit": lambda: TagPairROVER().fit(["abc"], ["a"]),
    "BayesROVER.fit": lambda: BayesROVER().fit(["abc"], ["a"]),
    "NaiveBayesROVER.align": lambda: NaiveBayesROVER().align("abc"),
    "NaiveBayesROVER.fit": lambda: NaiveBayesROVER().fit(["abc"], ["a"]),
    "IROVER.fit": lambda: IROVER().fit(["abc"], ["a"]),
    "Calibrate.fit": lambda: Calibrate().fit(["abc"], ["a"]),
    "tune.select": lambda: tune.select(ROVER, [tune.Item("abc", "a", 1), tune.Item("abc", "a", 2)]),
    "IntervalVote": lambda: IntervalVote().combine("abc"),
    "DOVER": lambda: DOVER().combine("abc"),
    "DOVERLap": lambda: DOVERLap().combine("abc"),
    "MultiAnchorDOVER": lambda: MultiAnchorDOVER().combine("abc"),
    "GlobalMappingDOVER": lambda: GlobalMappingDOVER().combine("abc"),
    "WPDVWordROVER.fit": lambda: WPDVWordROVER().fit([["a"]], ["a"], "w"),
}


@pytest.mark.parametrize("call", BARE_STR.values(), ids=BARE_STR.keys())
def test_a_str_in_place_of_a_list_of_sources_raises(call):
    with pytest.raises(TypeError, match="pass a list"):
        call()


def test_calibrate_apply_refuses_a_str():
    calibrate = Calibrate().fit([[[Token("a", conf=0.5)]]], ["a"])
    with pytest.raises(TypeError, match="pass a list"):
        calibrate.apply("abc")


def test_time_cost_reads_the_cells_after_remove_and_merge():
    sources = [Hypothesis((Token("a", 0, 1), Token("b", 8, 9))), Hypothesis((Token("x", 5, 6),))]
    y = (Token("x", 5, 6),)
    cost, net = TimeCost(), Network(sources)
    net.seed(0)
    net.merge(1, [Step((0, 1), (0, 1)), Step((1, 1), (1, 2))])
    align(y, net.slots, cost, net)
    net.remove(1)
    net.merge(1, [Step((0, 0), (0, 1)), Step((0, 1), (1, 2))])
    # slot 1 holds x at 5 to 6
    assert Step((0, 1), (1, 2)) in align(y, net.slots, cost, net)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, True, "1"])
@pytest.mark.parametrize(
    "make",
    [
        lambda p: FrequencyVoter(p),
        lambda p: MinRiskVoter(null_penalty=p),
        lambda p: WeightedROVER([1], null_penalty=p),
        lambda p: MinRiskROVER(null_penalty=p),
        lambda p: SplitMergeROVER(null_penalty=p),
    ],
)
def test_a_voter_refuses_a_bad_null_penalty(make, bad):
    with pytest.raises(ValueError, match="null_penalty"):
        make(bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 5},
        {"alpha": -0.1},
        {"alpha": math.nan},
        {"alpha": True},
        {"null_conf": math.nan},
        {"null_conf": math.inf},
        {"default_conf": math.nan},
    ],
)
def test_confidence_classes_refuse_bad_parameters(kwargs):
    name = next(iter(kwargs))
    for make in (ConfidenceVoter, AvgConfidenceROVER):
        with pytest.raises(ValueError, match=name):
            make(**kwargs)


def test_confidence_select_refuses_a_nan_default_conf():
    with pytest.raises(ValueError, match="default_conf"):
        ConfidenceSelect(default_conf=math.nan)


@pytest.mark.parametrize("engine", [ROVER(), MBRSelect(), LVROVER(lexicon={"a"}), ConfusionNetworkCombination()])
def test_a_weight_total_that_overflows_raises(engine):
    with pytest.raises(ValueError, match="weight"):
        engine.combine(["a", "b", "b"], [1e308] * 3)


def test_a_network_refuses_a_weight_total_that_overflows():
    with pytest.raises(ValueError, match="weight"):
        Network([Hypothesis((), weight=1e308), Hypothesis((), weight=1e308)])


@pytest.mark.parametrize("weight", [Decimal(1), True, "1", 10**400])
def test_a_weight_that_is_not_a_finite_real_number_raises_value_error(weight):
    with pytest.raises(ValueError, match="weight"):
        ROVER()(["a", "b"], [weight, weight])


@pytest.mark.parametrize("make", [FrequencyVoter, MinRiskVoter])
def test_a_voter_takes_a_null_penalty_of_zero(make):
    # the null has two of three votes, and a penalty of 0 takes them away
    assert ROVER(voter=make(null_penalty=0))(["a", "", ""]) == "a"


def test_split_merge_looks_at_every_token_of_a_run():
    assert SplitMergeROVER().combine([["go", "on", 7], ["goon", 7]]).values == ["go", "on", 7]


def test_split_merge_cost_reads_a_cell_of_two_str_tokens():
    net = Network([Hypothesis.of(["a", "b"])])
    slot = Slot({0: (0, 1)}, {Span(("a", "b")): 1.0})
    # the form is equal, so the cost is 0 plus the 0.5 of a 2:1 move
    assert SplitMergeCost().match((Token("a"), Token("b")), slot, net) == 0.5


def test_int_weights_with_a_sum_that_is_too_large_raise_value_error():
    with pytest.raises(ValueError, match="weight"):
        ROVER()(["a", "b"], [10**308, 10**308])


class Narrow(float):
    """A float with a small range, as numpy.float32: a sum over 3e38 is inf and stays narrow."""

    def __add__(self, other):
        total = float(self) + float(other)
        return Narrow(total if total < 3e38 else math.inf)

    __radd__ = __add__


def test_weights_of_a_narrow_float_type_do_not_overflow():
    for engine in (ROVER(), WeightedSumSelect()):
        assert engine(["a", "b", "b"], [Narrow(2e38)] * 3) == "b"
    result = ROVER().combine(["a", "b", "b"], [Narrow(2e38)] * 3)
    assert result.decisions[0].agreement == pytest.approx(2 / 3)


def test_a_fraction_weight_keeps_its_type():
    assert Hypothesis((), weight=Fraction(1, 3)).weight == Fraction(1, 3)


def test_time_cost_reads_the_cells_of_a_slot_once(monkeypatch):
    calls = []
    read = costs._timed_cells
    monkeypatch.setattr(costs, "_timed_cells", lambda slot, net: calls.append(slot) or read(slot, net))
    net = Network([Hypothesis((Token("a", 0, 1), Token("b", 1, 2), Token("c", 2, 3)))])
    net.seed(0)
    cost = TimeCost()
    for _ in range(5):
        cost.pair_row(Token("a", 0, 1), net.slots, net)
    assert len(calls) == 3


NAN = float("nan")


def test_split_merge_takes_nan_values():
    result = SplitMergeROVER(convention={"a": "b"}).combine([[NAN], [NAN], ["a"]])
    assert result.values[0] is NAN


def test_two_level_rover_takes_nan_values():
    result = TwoLevelROVER(contested="no_majority").combine([[NAN], [NAN], ["a"], ["b"]])
    assert result.values[0] is NAN
    assert "char_vote" in result.decisions[0].flags


def test_protect_keeps_an_anchor_with_a_nan_value():
    policy = Protect({"drug": {"a"}}, "keep_anchor", anchor=0)
    result = ROVER(policies=[policy]).combine([[NAN], ["a"], [NAN]])
    assert result.values[0] is NAN
    assert result.decisions[0].flags == {"critical_disagreement", "kept_anchor"}


def test_protect_flags_no_override_when_the_anchor_and_the_winner_are_nan():
    result = ROVER(policies=[Protect({"drug": {"a"}}, anchor=0)]).combine([[NAN], ["a"], [NAN]])
    assert result.decisions[0].flags == {"critical_disagreement"}


def test_contested_counts_a_nan_winner():
    count = contested([ROVER().combine([[NAN], [NAN], ["a"]])])
    assert (count.wins, count.unmatched) == ((1, 1, 0), 0)


def test_to_dict_lists_the_supporters_of_a_nan_winner():
    decision = ROVER().combine([[NAN], [NAN], ["a"]]).to_dict()["decisions"][0]
    assert [s["source"] for s in decision["supporters"]] == [0, 1]


class Byte(int):
    """An integer whose product wraps at 256, as numpy.uint8."""

    def __mul__(self, other):
        return Byte((int(self) * int(other)) % 256)

    __rmul__ = __mul__


def test_interval_vote_weights_of_a_narrow_type_do_not_wrap():
    # the products are 16 * 16 = 256 for "a" and 1 * 16 twice for "b"
    labellings = [
        Labelling.of([(0, 1, label)], weight=Byte(weight)) for label, weight in (("a", 16), ("b", 1), ("b", 1))
    ]
    result = IntervalVote(weights=[Byte(16)] * 3).combine(labellings)
    assert [interval.label for interval in result.intervals] == ["a"]


def test_interval_vote_keeps_fraction_weights_exact():
    # each source has 1/3, 3/10 or 1/30 of the weight 2/3: "b" and "z" both have exactly half
    labellings = [
        Labelling.of([(0, 1, "b")], weight=Fraction(1, 3)),
        Labelling.of([(5, 6, "z")], weight=Fraction(1, 10)),
        Labelling.of([(5, 6, "z")], weight=Fraction(1, 10)),
    ]
    result = IntervalVote(weights=[1, 3, Fraction(1, 3)]).combine(labellings)
    assert [interval.label for interval in result.intervals] == ["b", "z"]


def test_bin_cost_reads_the_cells_after_remove_and_merge():
    sources = [ConfusionNetwork.of(bins).to_hypothesis() for bins in ([{"a": 1.0}, {"b": 1.0}], [{"x": 1.0}])]
    y = sources[1].tokens
    cost, net = BinCost(), Network(sources)
    net.seed(0)
    net.merge(1, [Step((0, 1), (0, 1)), Step((1, 1), (1, 2))])
    align(y, net.slots, cost, net)
    net.remove(1)
    net.merge(1, [Step((0, 0), (0, 1)), Step((0, 1), (1, 2))])
    # slot 1 holds the bin of x
    assert Step((0, 1), (1, 2)) in align(y, net.slots, cost, net)
