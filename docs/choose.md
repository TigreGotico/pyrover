# Choose a class
<!-- agent-hint
covers: the class to start with for each kind of input
source: pyrover/algorithms.py:catalogue
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py -q
see: tune.md
-->

**In short.** pyrover has many classes (ways to vote), for different kinds of input. This page tells you which one to try first. If you have sentences from three or more speech recognisers or typists, and nothing else, start with `ROVER`: you do not need this page. For OCR text, translations, tags or whole answers, read the table.

New to this? Read [Letters, labels, answers and speakers](guide/other-data.md) first.

```python
from pyrover import ROVER

print(ROVER()(["the cat sad", "a cat sat", "the bat sat"]))  # the cat sat
```

The vote removed the one wrong word of each text, with no setting.

## Common tasks

- I want the class for my kind of input: [the class for your input](#the-class-for-your-input).
- My input fits more than one row: [when more than one row matches](#when-more-than-one-row-matches).
- My systems say how sure they are: [are the confidences probabilities?](#are-the-confidences-probabilities)
- I want to use word times and confidences: [times and confidences together](#times-and-confidences-together).

## The class for your input

Find the row that matches what you have, and start with the class that it names. When more than one row matches, see [the questions](#when-more-than-one-row-matches). The column "Label" is the [label](labels.md) of the class.

Most classes have the same pattern: build one, then call `combine` with the sources of one item. Some need more:

- A class that learns needs `fit` on a development set first.
- `OracleROVER` and `OracleSelect` need the reference.
- `WPDVWordROVER` needs the words.

Each linked page shows the input that its class takes.

A development set is a set of items with correct answers (references) that you use to choose settings. Keep it apart from the items that measure the final result.

| What you have | Start with | What to know | Label |
| :--- | :--- | :--- | :--- |
| Plain words from three or more sources, and no confidences or no development set | [`ROVER`](algorithms/ROVER.md) | It needs no setting. In the [benchmark](benchmark.md), no other class is better than `ROVER()` on all six sets | recommended |
| Two sources only | A third source | With two sources of equal weight and no confidences, each difference is a tie, and `ROVER` returns the first source | — |
| Plain words and a development set | [`tune.select`](tune.md) with `ROVER` | It chooses the sources, their number and the parameters | recommended |
| Confidences from only some of the sources | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) with `default_conf` | A token without a confidence gets `default_conf`. No rule gives its value: choose it on a development set with [`tune.select`](tune.md). With no development set, use `ROVER`. In Python, a list can mix `Hypothesis` objects with confidences and plain strings. Not measured on real data | recommended |
| Confidences that are close to probabilities, and a development set | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | `alpha` is the weight of the vote share against the confidence, and `null_conf` is the confidence of "no word". Choose both with [`tune.select`](tune.md). With informative confidences and these two values chosen, its word error rate (WER) is below that of `ROVER` in all 15 [simulated cases](shared-errors.md#all-classes). These cases do not test the default values. Not measured on real data, so measure it on your data | recommended |
| Confidences on another scale, and a development set | [`Calibrate`](calibration.md), then `MaxConfidenceROVER` | The class reads a confidence as a probability: see [how to check](#are-the-confidences-probabilities). Not measured on real data | recommended |
| Measured word times, and an output that needs them in order or a source that leaves out or repeats whole parts | [`TimeROVER`](algorithms/TimeROVER.md) | It aligns by the word times, as the `rover -T` program of NIST does. Not measured on real data | recommended |
| N-best lists with log scores | [`NBestROVER`](algorithms/NBestROVER.md) | All hypotheses of all lists vote. No gain shown: on the lists of one recogniser it did not beat the first hypothesis | recommended |
| Characters, for example OCR text | [`CharROVER`](algorithms/CharROVER.md) | It aligns and votes on characters. On crowd transcripts of speech it had more word errors than `ROVER` | recommended |
| One label for each token, for example part-of-speech tags | [`LabelROVER`](algorithms/LabelROVER.md) | Each source gives the same number of labels | recommended |
| One whole answer from each source, for example a category | [`MajoritySelect`](algorithms/MajoritySelect.md) | It returns the answer that most sources give | recommended |
| Labelled time intervals, with the same label names in all sources | [`IntervalVote`](algorithms/IntervalVote.md) | It votes on each region of time. Not measured on real data | recommended |
| Speaker turns, one speaker at each time in each source, with speaker names that each source chose | [`DOVER`](algorithms/DOVER.md) | It maps the names, then votes. See [RTTM files](io.md#rttm-files) | recommended |
| Speaker turns with overlapping speech, with speaker names that each source chose | [`DOVERLap`](algorithms/DOVERLap.md) | It maps the names of all sources at once, then keeps several speakers at one time. See [RTTM files](io.md#rttm-files) | recommended |
| Translations, where word order differs between sources | [`ConsensusMT`](algorithms/ConsensusMT.md) | It reorders the translations, then aligns and votes. Not measured on real data | recommended |

### Labels from crowd workers

With no references, call `fit` first and use one of these:

- [`OneCoinROVER(by="source")`](algorithms/OneCoinROVER.md), when each worker labels many items and one accuracy for each worker is enough.
- [`DawidSkeneROVER(by="source")`](algorithms/DawidSkeneROVER.md), when workers confuse the labels in one direction (that case is [not measured](benchmark.md#planned-comparisons)).

### The four classes that vote on labels

Start with `LabelROVER`. The four classes differ in what they know about each source:

- [`LabelROVER`](algorithms/LabelROVER.md) counts one vote for each source. It needs no qualities and no references.
- [`PrecisionRecallROVER`](algorithms/PrecisionRecallROVER.md) uses the precision and the recall of each source on each label. Use it when you have references and the quality of a source differs by label.
- [`TotPrecisionROVER`](algorithms/TotPrecisionROVER.md) uses one accuracy for each source. Its label is [alternative](labels.md). Use it when the references hold too few tokens of each label to count a quality by label.
- [`TagPrecisionROVER`](algorithms/TagPrecisionROVER.md) uses the precision of each source on each label, and not the recall. Its label is [alternative](labels.md). Use it when a source must not add to the vote for a label that it did not give.

What is known about the differences:

- `PrecisionRecallROVER` had fewer errors than `LabelROVER` in the [simulation](algorithms/LabelROVER.md#simulation) of sources whose quality differs by label.
- `TotPrecisionROVER` gives the output of a fitted `LabelROVER` with three sources that are each right on more than half of the tokens, and `ties="accuracy"` (the default). With `ties="order"`, the two outputs can differ.
- The difference between the four classes on [real tags](algorithms/LabelROVER.md#which-class-to-choose) has no interval.

### All classes

The [list of all pages](pages.md#classes-by-family) lists every class with what it needs. `pyrover classes` prints the same list.

## When more than one row matches

A set of CTM files, for example, holds plain words, times and confidences. Answer the questions in this order, and stop at the first class. A development set is the one that this page defines above.

1. Is each source one transcript in words? OCR text is not: you vote on its characters. If not (labels, N-best lists, characters, whole answers, intervals, speaker turns or translations), take the row of your input. Stop.
2. Do you have three or more sources? If not, get a third source. With two sources of equal weight and no confidences, `ROVER` returns the first one where they differ.
3. Do you need what word times give? Word times are not a reason by themselves. Start with [`TimeROVER`](algorithms/TimeROVER.md) and stop when each word has a measured start and end time, and one of these is true:
   - The output needs its times in order, for example a CTM file that you read again.
   - A source leaves out or repeats whole parts, so that equal words far apart must not be paired.
4. Do you have [confidences](#are-the-confidences-probabilities) and a development set? If yes, start with `MaxConfidenceROVER`, after `Calibrate` when the confidences are not probabilities. It is not measured on real data.
5. In all other cases, start with `ROVER`. With a development set, `tune.select` can then choose the sources.

### Compare `TimeROVER` with `ROVER`

If question 3 stops at `TimeROVER` and you also have confidences and a development set, see [times and confidences](#times-and-confidences-together).

`TimeROVER` is not measured on real data. In a [simulation](algorithms/FrameROVER.md#simulation), its word error rate with three sources was below that of `ROVER` with a boundary noise of 10 ms or less (95 % interval below 0 in 5 of 6 rows), and above it with 50 ms (above 0 in 3 of 3 rows).

That simulation does not leave out whole parts. So with references, [compare](measure.md) the two.

### An example of the two reasons

The next example shows the two reasons. All the sources hold words of one recording, and they leave out parts of it. In the first case, two sources hold only the first three words. `ROVER` reads no times. `TimeROVER` pairs words that stand at the same times.

```python
from pyrover import ROVER, Hypothesis, TimeROVER, Token

def timed(text, start=0.0):
    return Hypothesis(tuple(Token(w, start + i * 0.5, start + i * 0.5 + 0.4) for i, w in enumerate(text.split())))

full, short = timed("yes we can go home yes we can"), timed("yes we can")
for cls in (ROVER, TimeROVER):
    print([(t.value, t.start) for t in cls().combine([full, short, short]).tokens])

w = full.tokens
parts = [Hypothesis(w[2:]), Hypothesis(w[:3] + w[7:]), Hypothesis(w[:3] + w[6:])]
for cls in (ROVER, TimeROVER):
    print([(t.value, t.start) for t in cls().combine(parts).tokens])
```

Output:

```text
[('yes', 2.5), ('we', 3.0), ('can', 3.5)]
[('yes', 0.0), ('we', 0.5), ('can', 1.0)]
[('yes', 2.5), ('we', 3.0), ('can', 1.0), ('can', 3.5)]
[('yes', 0.0), ('we', 0.5), ('can', 1.0), ('we', 3.0), ('can', 3.5)]
```

In the first case, `ROVER` pairs the short sources with the second `yes we can`. In the second case, `ROVER` writes a word that starts before the word that is before it. `TimeROVER` does not do that here, but it gives [no guarantee of the order](times.md#limits).

## Times and confidences together

`TimeROVER` takes a voter. Give it a `ConfidenceVoter` from `pyrover.voting` to align by times and to vote with confidences. These settings are the defaults of `MaxConfidenceROVER`:

```python
from pyrover import Hypothesis, TimeROVER, Token
from pyrover.voting import ConfidenceVoter


def source(*words):
    return Hypothesis(tuple(Token(word, start, end, conf=conf) for word, start, end, conf in words))


sources = [
    source(("the", 0.0, 0.3, 0.9), ("cat", 0.3, 0.7, 0.4), ("sat", 0.7, 1.0, 0.9)),
    source(("the", 0.0, 0.3, 0.9), ("bat", 0.3, 0.7, 0.9), ("sat", 0.7, 1.0, 0.9)),
    source(("the", 0.0, 0.3, 0.9), ("hat", 0.3, 0.7, 0.5), ("sat", 0.7, 1.0, 0.9)),
]
voter = ConfidenceVoter("max", alpha=0.7, null_conf=0.6)
print(TimeROVER()(sources))
print(TimeROVER(voter=voter)(sources))
```

```text
the cat sat
the bat sat
```

Each of the three words in the middle has one vote, so `TimeROVER()` takes the word of the first source. The voter adds the confidence, and "bat" has the highest one.

Give the settings: `ConfidenceVoter()` alone has `alpha=1.0`, and then the confidences do not count. Choose `alpha` and `null_conf` on a development set with [`tune.select`](tune.md). No measurement of `TimeROVER` with a `ConfidenceVoter` exists.

## Are the confidences probabilities?

A confidence of 0.8 is a probability when 80 % of the words with that confidence are right. To check this, give `Calibrate().fit(hyps_list, references)` the sources and the references of your development set. Then read `report`, which has one entry for each source, or `None` for a source without confidences:

- `ece_before` is the expected calibration error of the confidences as they are. It is near 0 for calibrated confidences.
- `nce_before` below 0 means that the confidences are worse than one constant value for all words. It is `None` when all words of a source are right, or all are wrong.

pyrover sets no limit that says "close". If you are not sure, run `MaxConfidenceROVER` with and without `Calibrate` and [compare](measure.md) the two on items that did not fit the calibrator. [Calibration](calibration.md) gives the measures and the methods.

---
[← The ROVER family](variants.md) · [Home](index.md) · [Tune →](tune.md)
