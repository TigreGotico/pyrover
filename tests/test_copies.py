"""Copies of the engines: `copy.copy` of a fitted one has its own model, and `pickle` takes every class of the catalogue."""
from __future__ import annotations

import copy
import pickle
import threading

import pytest
from helpers import public_objects

import pyrover
from pyrover import Interval, NBestList, Token
from pyrover.irover import LogisticRegression

VOTE = [["x"], ["y"], ["y"]]
X_RIGHT = ([VOTE] * 6, [["x"]] * 6)
Y_RIGHT = ([VOTE] * 6, [["y"]] * 6)
CONFIDENT = [[[Token("x", conf=0.9)]]] * 4
NUMBERS = [0.2, 0.4, 0.6, 0.8]


def vote(engine):
    return [(d.key, d.score) for d in engine.combine(VOTE).decisions]


def scores(engine):
    return engine.combine(VOTE).scores


def counts(hypothesis):
    return [sum(t.value == v for t in hypothesis.tokens) for v in "abcxy"]


# class: (constructor arguments, the arguments of a first fit, those of a second fit, what the fitted engine gives)
FITTED = {
    "Calibrate": ((), (CONFIDENT, [["x"]] * 4), (CONFIDENT, [["y"]] * 4), lambda e: e.apply(CONFIDENT[0])),
    "HistogramBinning": ((), (NUMBERS, [0, 0, 1, 1]), (NUMBERS, [1, 1, 0, 0]), lambda e: e(0.3)),
    "PlattScaling": ((), (NUMBERS, [0, 0, 1, 1]), (NUMBERS, [1, 1, 0, 0]), lambda e: e(0.3)),
    "LogisticRegression": (
        (), ([[0], [1]] * 4, [0, 1] * 4), ([[0], [1]] * 4, [1, 0] * 4), lambda e: e.predict_proba([[0], [1]]),
    ),
    "ClassAwareROVER": (({"first": {"x"}},), X_RIGHT, Y_RIGHT, vote),
    "AgreementROVER": ((), ([[["x"], ["y"], ["y"]]] * 6,), ([[["x"], ["x"], ["y"]]] * 6,), vote),
    "OneCoinROVER": ((), ([[["x"], ["y"], ["y"]]] * 6,), ([[["x"], ["x"], ["y"]]] * 6,), vote),
    "DawidSkeneROVER": ((), ([VOTE, [["x"]] * 3] * 6,), ([VOTE, [["y"]] * 3] * 6,), vote),
    "CATD": ((), ([[["x"], ["y"], ["y"]]] * 6,), ([[["x"], ["x"], ["y"]]] * 6,), vote),
    "LabelROVER": ((), X_RIGHT, Y_RIGHT, lambda e: e.qualities),  # the majority vote does not use the fit
    **{name: ((), X_RIGHT, Y_RIGHT, vote) for name in ("TotPrecisionROVER", "TagPrecisionROVER", "PrecisionRecallROVER")},
    **{
        name: ((), X_RIGHT, Y_RIGHT, vote)
        for name in ("BayesROVER", "NaiveBayesROVER", "TagPairROVER", "WPDVROVER", "WPDVContextROVER", "MemoryBasedROVER")
    },
    "WPDVWordROVER": ((), (*X_RIGHT, [["w"]] * 6), (*Y_RIGHT, [["w"]] * 6), lambda e: e.combine(VOTE, ["w"]).text),
    "RASA": ((counts,), ([[["x"], ["y"], ["y"]]] * 6,), ([[["x"], ["x"], ["y"]]] * 6,), scores),
    "HRRASA": ((counts,), ([[["x"], ["y"], ["y"]]] * 6,), ([[["x"], ["x"], ["y"]]] * 6,), scores),
    "WeightedWordVote": ((), X_RIGHT, Y_RIGHT, scores),
    "BAYCOM": ((), X_RIGHT, Y_RIGHT, scores),
    "WeightedCharVote": ((), X_RIGHT, Y_RIGHT, lambda e: e.combine(VOTE).text),
    "IROVER": ((), X_RIGHT, Y_RIGHT, lambda e: e.combine(VOTE).text),
}


def test_the_table_holds_every_public_class_with_a_fit():
    with_fit = {name for name, value in public_objects().items() if hasattr(value, "fit")}
    assert set(FITTED) == with_fit - {"StackedROVER"}  # an abstract base


@pytest.mark.parametrize("name", FITTED)
def test_a_fit_of_a_copy_or_of_the_original_leaves_the_other_as_it_is(name):
    args, first, second, use = FITTED[name]
    make = public_objects()[name]
    fits_first, fits_second = use(make(*args).fit(*first)), use(make(*args).fit(*second))
    assert fits_first != fits_second

    original = make(*args).fit(*first)
    refitted = copy.copy(original)
    assert use(refitted) == fits_first
    refitted.fit(*second)
    assert (use(original), use(refitted)) == (fits_first, fits_second)

    kept = copy.copy(original)
    original.fit(*second)
    assert (use(original), use(kept)) == (fits_second, fits_first)


def test_copies_of_a_naive_bayes_rover_merge_by_their_own_accuracies():
    # two pairs of items: source 0 is right in the first fit, source 1 in the second
    items = [[["x"], ["y"]]] * 4
    original = pyrover.NaiveBayesROVER().fit(items, [["x"]] * 4)
    other = copy.copy(original).fit(items, [["y"]] * 4)
    assert original.align([["x"], ["y"]]).order == (0, 1)
    assert other.align([["x"], ["y"]]).order == (1, 0)


def test_a_fit_trains_the_classifier_that_the_caller_gave():
    classifier = LogisticRegression()
    assert pyrover.IROVER(classifier=classifier).fit(*X_RIGHT).classifier is classifier
    assert classifier.weights is not None


def longest(candidates, slot, net):
    return [float(len(str(c.key))) for c in candidates]


class Bigrams:
    order, bos, eos = 2, "<s>", "</s>"

    def logprob(self, context, value):
        return -float(ord(value[0]) % 5 + len(context))


ARGUMENTS = {
    "WeightedROVER": ([1, 2, 1.5],),
    "SystemWeightedConfidenceROVER": ([1, 2, 1.5], 0.5, 0.5),
    "AcousticROVER": (longest,),
    "LMROVER": (Bigrams(),),
    "LMNetworkROVER": (Bigrams(),),
    "LMSearchROVER": (Bigrams(),),
    "SequenceMajorityVoting": (counts,),
    "SequenceMaximumSimilarity": (counts,),
}


def words(text):
    return pyrover.Hypothesis(tuple(Token(w, i, i + 1, 0.5 + 0.1 * i) for i, w in enumerate(text.split())))


def outcome(name, engine):
    if "intervals" in pyrover.catalogue()[name].needs:
        labellings = [[Interval(0, 2, "s")], [Interval(1, 3, "s")], [Interval(0, 3, "s")]]
        return engine.combine(labellings).intervals
    sources = [words("a b c"), words("a c c"), words("a b b")]
    if name in FITTED or name in ("ConsensusMT", "MultiSkeletonMT"):
        sources = [words("x"), words("y"), words("y")]
    if name == "NBestROVER":
        sources = [NBestList(sources, [[0.0], [-1.0], [-2.0]]), NBestList(sources[1:], [[0.0], [-1.0]])]
    more = (["a", "b", "b"],) if name.startswith("Oracle") else (["w"],) if name == "WPDVWordROVER" else ()
    result = engine.combine(sources, *more)
    return result.scores if hasattr(result, "scores") else result.to_dict()


@pytest.mark.parametrize("name", pyrover.catalogue())
def test_every_class_of_the_catalogue_pickles(name):
    if name in FITTED:
        args, first, _, _ = FITTED[name]
        engine = getattr(pyrover, name)(*args).fit(*first)
    else:
        engine = getattr(pyrover, name)(*ARGUMENTS.get(name, ()))
    assert outcome(name, pickle.loads(pickle.dumps(engine))) == outcome(name, engine)


class Locked(LogisticRegression):
    """A classifier that `copy.deepcopy` refuses."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()


def test_a_copy_of_an_irover_shares_a_classifier_that_cannot_be_copied_until_a_fit():
    original = pyrover.IROVER(classifier=Locked()).fit(*X_RIGHT)
    other = copy.copy(original)
    assert original.combine(VOTE).text == other.combine(VOTE).text == "x"
    for engine in (original, other):
        with pytest.raises(TypeError, match="classifier"):
            engine.fit(*Y_RIGHT)
    assert original.combine(VOTE).text == other.combine(VOTE).text == "x"
    other.classifier = Locked()
    assert other.fit(*Y_RIGHT).combine(VOTE).text == "y"
    assert original.combine(VOTE).text == "x"


def test_an_irover_that_was_never_copied_fits_again_without_a_copy_of_its_classifier():
    classifier = Locked()
    engine = pyrover.IROVER(classifier=classifier).fit(*X_RIGHT).fit(*Y_RIGHT)
    assert engine.classifier is classifier and engine.combine(VOTE).text == "y"


def test_copies_of_an_irover_before_the_first_fit():
    original = pyrover.IROVER()
    first, second = copy.copy(original), copy.copy(original)
    original.fit(*X_RIGHT)
    first.fit(*Y_RIGHT)
    copy.copy(first).fit(*X_RIGHT)
    assert (original.combine(VOTE).text, first.combine(VOTE).text) == ("x", "y")
    with pytest.raises(RuntimeError, match="needs fit"):
        second.combine(VOTE)


class InPlace:
    """A classifier whose `fit` changes its model in place. It learns the rate of the right labels for each vote rank."""

    def __init__(self):
        self.rates = {}

    def fit(self, rows, labels):
        for rank in {row[1] for row in rows}:
            of_rank = [y for row, y in zip(rows, labels) if row[1] == rank]
            self.rates[rank] = sum(of_rank) / len(of_rank)

    def predict_proba(self, rows):
        return [self.rates[row[1]] for row in rows]


def test_a_copy_of_an_irover_does_not_share_a_model_that_changes_in_place():
    original = pyrover.IROVER(classifier=InPlace()).fit(*X_RIGHT)
    other = copy.copy(original).fit(*Y_RIGHT)
    assert (original.combine(VOTE).text, other.combine(VOTE).text) == ("x", "y")


class Failing(LogisticRegression):
    fails = False

    def fit(self, rows, labels):
        super().fit(rows, labels)
        if self.fails:
            raise RuntimeError("no")
        return self


def test_a_copy_whose_fit_fails_votes_as_before():
    original = pyrover.IROVER(classifier=Failing()).fit(*X_RIGHT)
    other = copy.copy(original)
    original.classifier.fails = True
    with pytest.raises(RuntimeError, match="no"):
        other.fit(*Y_RIGHT)
    assert original.combine(VOTE).text == other.combine(VOTE).text == "x"


SUBCLASSES = {
    base.__name__: type(f"Slotted{base.__name__}", (base,), {"__slots__": ("extra",)})
    for base in (pyrover.IROVER, pyrover.NaiveBayesROVER, pyrover.LabelROVER)
}


@pytest.mark.parametrize("name", SUBCLASSES)
def test_a_copy_keeps_the_subclass_and_its_attributes(name):
    engine = SUBCLASSES[name](*FITTED[name][0]).fit(*X_RIGHT)
    engine.extra, engine.note = ["slot"], ["dict"]
    other = copy.copy(engine)
    assert type(other) is type(engine)
    assert other.extra is engine.extra and other.note is engine.note


def test_a_copy_of_a_naive_bayes_rover_keeps_the_given_order():
    # source 1 has the better accuracy
    engine = pyrover.NaiveBayesROVER(order="given").fit([[["x"], ["y"]]] * 4, [["y"]] * 4)
    assert copy.copy(engine).align([["x"], ["y"]]).order == (0, 1)


def last_first(hypotheses):
    return list(range(len(hypotheses)))[::-1]


def test_a_copy_of_a_naive_bayes_rover_keeps_the_aligner_that_the_caller_set():
    engine = pyrover.NaiveBayesROVER().fit([[["x"], ["y"]]] * 4, [["x"]] * 4)
    engine.aligner = pyrover.ProgressiveAligner(order=last_first)
    assert copy.copy(engine).align([["x"], ["y"]]).order == engine.align([["x"], ["y"]]).order == (1, 0)


@pytest.mark.parametrize("aligner", ["StarAligner", "POAligner", "IterativeAligner", "PositionalAligner"])
def test_a_copy_of_a_naive_bayes_rover_with_an_aligner_of_another_kind(aligner):
    engine = pyrover.NaiveBayesROVER(order="given", aligner=getattr(pyrover, aligner)()).fit(*X_RIGHT)
    other = copy.copy(engine)
    assert other.combine(VOTE).text == "x"
    other.fit(*Y_RIGHT)
    assert (engine.combine(VOTE).text, other.combine(VOTE).text) == ("x", "y")


def test_a_fit_of_an_irover_forgets_the_classifier_that_it_shared():
    never_copied = pyrover.IROVER().fit(*Y_RIGHT)
    engine = pyrover.IROVER().fit(*X_RIGHT)
    copy.copy(engine)
    engine.fit(*Y_RIGHT)
    assert len(pickle.dumps(engine)) == len(pickle.dumps(never_copied))

    engine = pyrover.IROVER(classifier=Locked()).fit(*X_RIGHT)
    copy.copy(engine)
    engine.classifier = LogisticRegression()
    engine.fit(*Y_RIGHT)
    assert pickle.loads(pickle.dumps(engine)).combine(VOTE).text == "y"
