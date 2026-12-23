# Choose a class
<!-- agent-hint
covers: the class to start with for each kind of input
source: pyrover/algorithms.py:catalogue
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py -q
see: tune.md
-->

Find the row that matches what you have, and start with the class that it names. All classes have the same pattern: build one, then call `combine` with the sources of one item. Each linked page shows the input that its class takes.

A development set is a set of items with correct answers (references) that you use to choose settings. Keep it apart from the items that measure the final result.

| What you have | Start with | What to know |
| :--- | :--- | :--- |
| Plain words from three or more sources, and no confidences or no development set | [`ROVER`](algorithms/ROVER.md) | It needs no setting. In the [benchmark](benchmark.md), no other class is better than `ROVER()` on all six sets |
| Two sources only | A third source | With two sources of equal weight, each difference is a tie, and `ROVER` returns the first source |
| Plain words and a development set | [`tune.select`](tune.md) with `ROVER` | It chooses the sources, their number and the parameters |
| Confidences from only some of the sources | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) with `default_conf` | A token without a confidence gets `default_conf`. No rule gives its value: choose it on a development set with [`tune.select`](tune.md). With no development set, use `ROVER`. In Python, a list can mix `Hypothesis` objects with confidences and plain strings |
| Confidences that are close to probabilities, and a development set | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | `alpha` is the weight of the vote share against the confidence, and `null_conf` is the confidence of "no word". Choose both with [`tune.select`](tune.md). With informative confidences and these two values chosen, its word error rate (WER) is below that of `ROVER` in all 15 [simulated cases](shared-errors.md#all-classes). These cases do not test the default values. No public set tests the class, so measure it on your data |
| Confidences on another scale, and a development set | [`Calibrate`](calibration.md), then `MaxConfidenceROVER` | The class reads a confidence as a probability |
| A start and an end time for each word | [`TimeROVER`](algorithms/TimeROVER.md) | It aligns by the word times, as the `rover -T` program of NIST does |
| N-best lists with log scores | [`NBestROVER`](algorithms/NBestROVER.md) | All hypotheses of all lists vote |
| Characters, for example OCR text | [`CharROVER`](algorithms/CharROVER.md) | It aligns and votes on characters |
| One label for each token, for example part-of-speech tags | [`LabelROVER`](algorithms/LabelROVER.md) | Each source gives the same number of labels |
| One whole answer from each source, for example a category | [`MajoritySelect`](algorithms/MajoritySelect.md) | It returns the answer that most sources give |
| Labelled time intervals, with the same label names in all sources | [`IntervalVote`](algorithms/IntervalVote.md) | It votes on each region of time |
| Speaker turns, with speaker names that each source chose | [`DOVER`](algorithms/DOVER.md) | It maps the names, then votes. For overlapping speech, see [`DOVERLap`](algorithms/DOVERLap.md) |
| Translations, where word order differs between sources | [`ConsensusMT`](algorithms/ConsensusMT.md) | It reorders the translations, then aligns and votes |

The [index](index.md#classes-by-family) lists every class with what it needs. `pyrover classes` prints the same list.

---
[← Concepts](concepts.md) · [Home](index.md) · [Tune →](tune.md)
