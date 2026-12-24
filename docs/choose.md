# Choose a class
<!-- agent-hint
covers: the class to start with for each kind of input
source: pyrover/algorithms.py:catalogue
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py -q
see: tune.md
-->

Find the row that matches what you have, and start with the class that it names. All classes have the same pattern: build one, then call `combine` with the sources of one item. Each linked page shows the input that its class takes. The column "Label" is the [label](labels.md) of the class.

A development set is a set of items with correct answers (references) that you use to choose settings. Keep it apart from the items that measure the final result.

| What you have | Start with | What to know | Label |
| :--- | :--- | :--- | :--- |
| Plain words from three or more sources, and no confidences or no development set | [`ROVER`](algorithms/ROVER.md) | It needs no setting. In the [benchmark](benchmark.md), no other class is better than `ROVER()` on all six sets | recommended |
| Two sources only | A third source | With two sources of equal weight, each difference is a tie, and `ROVER` returns the first source | — |
| Plain words and a development set | [`tune.select`](tune.md) with `ROVER` | It chooses the sources, their number and the parameters | recommended |
| Confidences from only some of the sources | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) with `default_conf` | A token without a confidence gets `default_conf`. No rule gives its value: choose it on a development set with [`tune.select`](tune.md). With no development set, use `ROVER`. In Python, a list can mix `Hypothesis` objects with confidences and plain strings. Not measured on real data | recommended |
| Confidences that are close to probabilities, and a development set | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | `alpha` is the weight of the vote share against the confidence, and `null_conf` is the confidence of "no word". Choose both with [`tune.select`](tune.md). With informative confidences and these two values chosen, its word error rate (WER) is below that of `ROVER` in all 15 [simulated cases](shared-errors.md#all-classes). These cases do not test the default values. Not measured on real data, so measure it on your data | recommended |
| Confidences on another scale, and a development set | [`Calibrate`](calibration.md), then `MaxConfidenceROVER` | The class reads a confidence as a probability. Not measured on real data | recommended |
| A start and an end time for each word | [`TimeROVER`](algorithms/TimeROVER.md) | It aligns by the word times, as the `rover -T` program of NIST does. Not measured on real data | recommended |
| N-best lists with log scores | [`NBestROVER`](algorithms/NBestROVER.md) | All hypotheses of all lists vote. No gain shown: on the lists of one recogniser it did not beat the first hypothesis | recommended |
| Characters, for example OCR text | [`CharROVER`](algorithms/CharROVER.md) | It aligns and votes on characters. On crowd transcripts of speech it had more word errors than `ROVER` | recommended |
| One label for each token, for example part-of-speech tags | [`LabelROVER`](algorithms/LabelROVER.md) | Each source gives the same number of labels | recommended |
| One whole answer from each source, for example a category | [`MajoritySelect`](algorithms/MajoritySelect.md) | It returns the answer that most sources give | recommended |
| Labelled time intervals, with the same label names in all sources | [`IntervalVote`](algorithms/IntervalVote.md) | It votes on each region of time. Not measured on real data | recommended |
| Speaker turns, one speaker at each time in each source, with speaker names that each source chose | [`DOVER`](algorithms/DOVER.md) | It maps the names, then votes | recommended |
| Speaker turns with overlapping speech, with speaker names that each source chose | [`DOVERLap`](algorithms/DOVERLap.md) | It maps the names of all sources at once, then keeps several speakers at one time | recommended |
| Translations, where word order differs between sources | [`ConsensusMT`](algorithms/ConsensusMT.md) | It reorders the translations, then aligns and votes. Not measured on real data | recommended |

Four classes vote on labels, and they differ in what they know about each source:

- [`LabelROVER`](algorithms/LabelROVER.md) counts one vote for each source. Use it when you have no references.
- [`PrecisionRecallROVER`](algorithms/PrecisionRecallROVER.md) uses the precision and the recall of each source on each label. Use it when you have references and the quality of a source differs by label. In the [simulation](algorithms/LabelROVER.md#simulation) of that case, it had fewer errors than `LabelROVER`.
- [`TotPrecisionROVER`](algorithms/TotPrecisionROVER.md) uses one accuracy for each source. Use it when the references hold too few tokens of each label to count a quality by label. With three sources that are each right on more than half of the tokens, it gives the output of a fitted `LabelROVER`.
- [`TagPrecisionROVER`](algorithms/TagPrecisionROVER.md) uses the precision of each source on each label, and not the recall. Use it when a source must not add to the vote for a label that it did not give.

The difference between the four classes on [real tags](algorithms/LabelROVER.md#which-class-to-choose) has no interval.

The [index](index.md#classes-by-family) lists every class with what it needs. `pyrover classes` prints the same list.

---
[← Concepts](concepts.md) · [Home](index.md) · [Tune →](tune.md)
