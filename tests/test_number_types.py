"""Numbers of narrow types, as numpy has them, give the result of the equal Python numbers.

`Half` and `Byte` stand in for numpy.float16 and numpy.uint8: an operation rounds to 11 bits, or wraps at 256.
`Long` stands in for numpy.int64, which is an `Integral` and no `int`."""
from __future__ import annotations

import json
import math
import operator
import struct
from fractions import Fraction
from numbers import Integral

import pytest

from pyrover import (
    AvgConfidenceROVER,
    Calibrate,
    DOVER,
    ConfidenceSelect,
    GlobalMappingDOVER,
    HistogramBinning,
    Hypothesis,
    Interval,
    IntervalVote,
    IROVER,
    Labelling,
    LogisticRegression,
    MultiAnchorDOVER,
    PlattScaling,
    RASA,
    ROVER,
    SCTKROVER,
    SequenceMajorityVoting,
    SequenceMaximumSimilarity,
    TimeROVER,
    Token,
    WeightedAverageSelect,
    WeightedSumSelect,
    ece,
    interval_error,
    nce,
)


def _half(x):
    try:
        return Half(struct.unpack("e", struct.pack("e", x))[0])
    except OverflowError:
        return Half(math.copysign(math.inf, x))


def _arithmetic(cls, plain, wrap):
    def method(op, swap):
        return lambda a, b: wrap(op(plain(b), plain(a)) if swap else op(plain(a), plain(b)))

    for name in ("add", "sub", "mul"):
        setattr(cls, f"__{name}__", method(getattr(operator, name), False))
        setattr(cls, f"__r{name}__", method(getattr(operator, name), True))


class Half(float):
    def __truediv__(self, other):
        return _half(float(self) / float(other))


class Byte(int):
    pass


_arithmetic(Half, float, _half)
_arithmetic(Byte, int, lambda x: Byte(x % 256))


class Long:
    def __init__(self, x):
        self.x = x

    def __int__(self):
        return self.x

    __index__ = __int__

    def __float__(self):
        return float(self.x)

    def __eq__(self, other):
        return self.x == other

    def __lt__(self, other):
        return self.x < other

    def __gt__(self, other):
        return self.x > other


Integral.register(Long)


def test_the_stand_ins_behave_as_the_narrow_types():
    assert Half(2048) + Half(1) == 2048 and Half(60000) + 60000 == math.inf
    assert sum([Byte(1)] * 300) == 44 and abs(Byte(3) - Byte(5)) == 254


@pytest.mark.parametrize("name", ["start", "end", "conf"])
def test_a_token_stores_a_narrow_number_as_an_int_or_a_float(name):
    for given, kind in ((_half(0.9), float), (Byte(3), int), (Long(1734900000000000001), int)):
        stored = getattr(Token("a", **{name: given}), name)
        assert type(stored) is kind and stored == given


@pytest.mark.parametrize("name", ["start", "end", "conf"])
def test_a_token_refuses_a_bool(name):
    with pytest.raises(ValueError, match=f"Token.{name} must be a finite number"):
        Token("a", **{name: True})


def test_integer_times_cut_an_array():
    audio = list(range(480))
    spans = [(Long(0), Long(160)), (Long(160), Long(400))]
    sources = [[Token(w, *span) for w, span in zip(text, spans)] for text in ("ab", "ac", "ab")]
    for engine in (ROVER(), TimeROVER()):
        a, b = engine.combine(sources).tokens
        assert (len(audio[a.start:a.end]), len(audio[b.start:b.end])) == (160, 240)


def test_a_weight_of_a_long_integer_is_exact():
    for number in (int, Long):
        weight = Hypothesis((), weight=number(2**60 + 1)).weight
        assert type(weight) is int and weight == 2**60 + 1


@pytest.mark.parametrize("name", ["start", "end", "conf"])
@pytest.mark.parametrize("given", [0.1, 1, 2**60 + 1, Fraction(1, 3)])
def test_a_token_keeps_an_int_a_float_and_a_fraction(name, given):
    token = Token("a", **{name: given})
    assert getattr(token, name) is given
    assert f"{name}={given!r}" in repr(token)


def test_int_and_fraction_confidences_stay_exact():
    thirds = Hypothesis((Token("a", conf=Fraction(1, 3)), Token("b", conf=Fraction(1, 6))), weight=1)
    assert ConfidenceSelect().combine([thirds]).scores == (Fraction(1, 4),)
    large = Hypothesis((Token("a", conf=2**60 + 1), Token("b", conf=-(2**60))), weight=1)
    assert ConfidenceSelect().combine([large]).scores == (0.5,)


def test_unsigned_times_do_not_wrap():
    # by hand, in seconds: "b" of the third source starts 1 s from the others, "a" 29 s
    sources = [[("a", 1, 6), ("b", 29, 36)], [("a", 0, 4), ("b", 31, 36)], [("b", 30, 34)]]
    texts = [
        TimeROVER()([[Token(w, number(s), number(e)) for w, s, e in source] for source in sources])
        for number in (int, Byte)
    ]
    assert texts == ["a b", "a b"]


def test_confidences_are_not_added_in_their_narrow_type():
    # the sum of 5,000 halves of 0.9 stops at 2,048
    long, short = ([Token("a", conf=_half(c))] * n for c, n in ((0.9, 5000), (0.6, 100)))
    selection = ConfidenceSelect().combine([long, short])
    assert selection.index == 0
    assert selection.scores == pytest.approx((float(_half(0.9)), float(_half(0.6))))


def test_the_weights_of_an_answer_are_not_added_in_their_narrow_type():
    # the sum of 5,000 halves of 0.9 stops at 2,048, which is a mean of 0.41
    texts, weights = ["a"] * 5000 + ["b"], [_half(0.9)] * 5000 + [_half(0.6)]
    mean = WeightedAverageSelect().combine(texts, weights)
    assert (mean.text, mean.score) == ("a", pytest.approx(float(_half(0.9))))
    share = WeightedSumSelect().combine(texts, weights)
    assert share.scores[-1] == pytest.approx(0.6 / 4500.6, rel=1e-3)


def test_a_narrow_default_confidence_is_not_added_in_its_type():
    long, short = (["a"] * 5000, [Token("a", conf=0.6)])
    assert ConfidenceSelect(default_conf=_half(0.9)).combine([long, short]).index == 0


def test_narrow_confidences_make_no_false_tie_and_no_overflow():
    # C is (0.5 + 0.7) / 2 for "a" and 0.6 for "b"; as halves 0.60009765625 and 0.60009765625 + 1/8192
    halves = [[Token(w, conf=_half(c))] for w, c in zip("aabb", (0.5, 0.7, 0.6, 0.6))]
    floats = [[Token(w, conf=float(_half(c)))] for w, c in zip("aabb", (0.5, 0.7, 0.6, 0.6))]
    assert AvgConfidenceROVER()(halves) == AvgConfidenceROVER()(floats)
    # 0.2 / 2 + 0.8 * 0.9 = 0.82 for "a", 0.42 for "b"; 170,000 is above the largest half
    pair = [[Token("b", conf=_half(0.4))], [Token("a", conf=_half(0.9))]]
    decision = AvgConfidenceROVER().combine(pair, [1.7e5] * 2).decisions[0]
    assert decision.key == "a" and decision.score == pytest.approx(0.82, abs=1e-3)


@pytest.mark.parametrize("make", [AvgConfidenceROVER, lambda **kw: SCTKROVER("avgconf", 0.3, **kw)])
def test_narrow_default_and_null_confidences(make):
    sources = [["a", "b"], ["a"], ["c", "b"]]
    narrow, wide = (
        make(default_conf=number(0.9), null_conf=number(0.4)).combine(sources, [1.7e5] * 3)
        for number in (_half, lambda x: float(_half(x)))
    )
    assert narrow.to_dict() == wide.to_dict()


ROWS = [(200, 1), (190, 40), (1, 200)]


def _embeds():
    return [lambda h, number=number: [number(x) for x in ROWS[int(h.tokens[0].value)]] for number in (float, _half, Byte)]


@pytest.mark.parametrize("choose", [
    lambda embed: SequenceMajorityVoting(embed, weights=[400, 1, 1]),
    lambda embed: SequenceMaximumSimilarity(embed, weights=[400, 1, 1]),
    lambda embed: RASA(embed, [400, 1, 1]),
], ids=["SequenceMajorityVoting", "SequenceMaximumSimilarity", "RASA"])
def test_embeddings_are_not_added_in_their_narrow_type(choose):
    results = [choose(embed).combine("0 1 2".split()) for embed in _embeds()]
    assert results[0].scores == results[1].scores == results[2].scores
    if not isinstance(choose(None), SequenceMaximumSimilarity):
        # the mean is (400 (200, 1) + (190, 40) + (1, 200)) / 402
        x, y = (400 * 200 + 190 + 1) / 402, (400 + 40 + 200) / 402
        expected = [(a * x + b * y) / math.hypot(a, b) / math.hypot(x, y) for a, b in ROWS]
        assert results[1].index == 0 and results[1].scores == pytest.approx(expected)


def test_a_fit_of_rasa_does_not_add_embeddings_in_their_narrow_type():
    floats, halves, bytes_ = (RASA(embed).fit([["0", "1", "2"], ["1", "1", "0"]]) for embed in _embeds())
    assert (halves.reliabilities, halves.iterations) == (bytes_.reliabilities, bytes_.iterations) == (floats.reliabilities, floats.iterations)


CONFIDENCES = [0.9] * 305
LABELS = [Byte(1)] * 300 + [Byte(0)] * 5


def test_labels_are_not_counted_in_their_narrow_type():
    assert HistogramBinning(1).fit(CONFIDENCES, LABELS)(0.9) == 300 / 305
    assert ece(CONFIDENCES, LABELS) == pytest.approx(300 / 305 - 0.9)
    p = 300 / 305
    entropy = -(300 * math.log2(p) + 5 * math.log2(1 - p))
    assert nce(CONFIDENCES, LABELS) == pytest.approx((entropy + 300 * math.log2(0.9) + 5 * math.log2(0.1)) / entropy)
    # one value of the feature: the sigmoid gives the mean target of Lin et al., (300 * 301/302 + 5 * 1/7) / 305
    assert PlattScaling().fit(CONFIDENCES, LABELS)(0.9) == pytest.approx((300 * 301 / 302 + 5 / 7) / 305, abs=1e-6)


def test_a_logistic_regression_counts_narrow_labels_and_adds_narrow_rows():
    assert LogisticRegression().fit([[0]] * 256, [Byte(1)] * 256).predict_proba([[1]])[0] == pytest.approx(257 / 258)
    rows, labels = [[0.1 * (i % 7)] for i in range(300)], [int(i % 7 > 3) for i in range(300)]
    halves, floats = ([[number(v) for v in r] for r in rows] for number in (_half, lambda x: float(_half(x))))
    narrow, wide = (LogisticRegression().fit(x, labels) for x in (halves, floats))
    assert narrow.predict_proba(halves) == wide.predict_proba(floats)


@pytest.mark.parametrize("make", [lambda: HistogramBinning(3), PlattScaling, lambda: PlattScaling("conf")])
def test_a_calibrator_reads_narrow_confidences(make):
    confidences, labels = [0.1, 0.35, 0.6, 0.85, 0.9995, 1.0] * 5, [0, 1, 0, 1, 1, 1] * 5
    halves = [_half(c) for c in confidences]
    floats = [float(c) for c in halves]
    narrow, wide = make().fit(halves, labels), make().fit(floats, labels)
    assert [narrow(c) for c in halves] == [wide(c) for c in floats]
    assert (nce(halves, labels), ece(halves, labels)) == (nce(floats, labels), ece(floats, labels))


def test_calibrate_and_irover_take_narrow_confidences():
    items = [[[Token("a", conf=_half(0.9))], [Token("b", conf=_half(0.3))]]] * 4
    assert Calibrate().fit(items, [["a"]] * 4).apply(items[0])[0].tokens[0].conf == 1.0
    assert IROVER().fit(items, [["a"]] * 4)(items[0]) == "a"


def test_a_record_with_narrow_or_fraction_numbers_is_json():
    for number in (_half, Byte, Long, Fraction):
        sources = [
            Hypothesis((Token(w, number(1), number(2), number(1)),), weight=number(3)) for w in ("a", "a", "b")
        ]
        record = ROVER().combine(sources).to_dict()
        assert json.loads(json.dumps(record)) == record
        decision = record["decisions"][0]
        assert decision["tokens"] == [{"value": "a", "start": 1.0, "end": 2.0, "conf": 1.0}]
        assert decision["agreement"] == pytest.approx(2 / 3)
        assert record["sources"][0]["weight"] == 3


def test_the_record_of_a_chunk_with_fraction_times_is_json():
    source = [Token("a", Fraction(1, 2), Fraction(3, 2)), Token("b", Fraction(5, 2), Fraction(7, 2))]
    chunks = ROVER().combine([source] * 2).chunks(1)
    assert [json.loads(json.dumps(c.to_dict()))["span"] for c in chunks] == [[0, 1, 0.5, 1.5], [1, 2, 2.5, 3.5]]


@pytest.mark.parametrize("text", ["0.5", b"0.5"])
@pytest.mark.parametrize("make", [lambda: HistogramBinning(3), PlattScaling, lambda: PlattScaling("conf")])
def test_a_calibrator_refuses_text(make, text):
    fitted = make().fit([0.1, 0.4, 0.6, 0.9], [0, 0, 1, 1])
    with pytest.raises(TypeError):
        fitted(text)


def test_a_logistic_regression_refuses_text():
    for rows, labels in (([["0"], ["1"]], [0, 1]), ([[0], [1]], ["0", "1"])):
        with pytest.raises(TypeError):
            LogisticRegression().fit(rows, labels)
    with pytest.raises(TypeError):
        LogisticRegression().fit([[0], [1]], [0, 1]).predict_proba([["1"]])


@pytest.mark.parametrize("number, kind", [(_half, float), (Byte, int), (Long, int)])
def test_an_interval_stores_a_narrow_time_as_an_int_or_a_float(number, kind):
    interval = Interval(number(1), number(3), "a")
    assert (type(interval.start), type(interval.end)) == (kind, kind) and interval == Interval(1, 3, "a")


def test_interval_error_with_unsigned_times():
    # the reference has 200 + 200 = 400, and the hypothesis misses 100 of the first and all of the second: 0.75
    a, b = ([(Byte(s), Byte(e), label) for s, e, label in side] for side in (
        [(0, 200, "x"), (50, 250, "y")], [(0, 100, "x")],
    ))
    errors = interval_error(a, b)
    assert (errors.missed, errors.reference_time, errors.rate) == (300, 400, 0.75)


def test_interval_error_with_an_unsigned_collar():
    # the zones are -30 to 70 and 150 to 250 around the boundaries 20 and 200, so 70 to 150 is scored
    errors = interval_error([(20, 200, "x")], [(20, 120, "x")], collar=Byte(50))
    assert (errors.missed, errors.reference_time) == (30, 80)


@pytest.mark.parametrize("cls", [MultiAnchorDOVER, GlobalMappingDOVER])
def test_the_dover_classes_take_unsigned_times_and_weights(cls):
    rows = ([(0, 90, "a"), (90, 250, "b")], [(0, 100, "c"), (100, 250, "d")], [(0, 200, "e"), (200, 250, "f")])

    def run(number):
        sources = [[Interval(number(s), number(e), x) for s, e, x in source] for source in rows]
        return cls(weights=[number(200), number(100), number(150)]).combine(sources)

    assert run(Byte) == run(int)


def test_the_rank_weights_of_dover_are_not_rounded_to_a_narrow_type():
    labellings = [Labelling.of([(0, 1, "a")], weight=_half(w)) for w in (0.9, 0.7)]
    weights = DOVER(order="given").combine(labellings).weights
    assert weights == (float(_half(0.9)), float(_half(0.7)) * 2**-0.1)


@pytest.mark.parametrize("weight, given", [(Byte(16), Byte(16)), (Byte(16), 16), (16, Byte(16)), (_half(300), _half(300))])
def test_the_product_of_two_interval_weights_is_not_narrow(weight, given):
    # 16 * 16 wraps to 0 in a byte, and 300 * 300 is above the largest half
    result = IntervalVote(weights=[given]).combine([Labelling.of([(0, 1, "a")], weight=weight)])
    assert result.weights == (int(weight) * int(given),)
