# IntervalVote

**In short.** Several people mark stretches of the same line, such as a timeline, and name each stretch. The class gives one marking: at each place, the name that wins the vote. All of them must use the same names.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

Three inspectors mark stretches of a rail of 100 m with a defect class. The classes are in one space.

```python
from pyrover import IntervalVote

a = [(0, 30, "wear"), (30, 60, "crack"), (70, 100, "wear")]
b = [(0, 28, "wear"), (28, 62, "crack"), (62, 100, "wear")]
c = [(5, 35, "wear"), (35, 60, "crack"), (75, 100, "wear")]
result = IntervalVote().combine([a, b, c])
for i in result.intervals:
    print(i.start, i.end, i.label)
# 0 30 wear
# 30 60 crack
# 70 100 wear
```

The output has a gap from 60 to 70:

- Between 60 and 62 only inspector B has a label. The summed weight is 1 of 3, which is less than half, so no label is kept.
- From 62 to 70 B is alone again.
- From 70 to 75 A and B give `wear` (2 of 3), and the output continues to 100.

## When to use it

- Use it when all sources use the same set of names, such as types of sound or types of damage.
- Do not use it when each source invents its own names, such as speaker 1 and speaker 2 (use [DOVER](DOVER.md)).

**Label: recommended.** Not measured on real data: in a simulation, `IntervalVote` had lower error than the best source ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). A region is a stretch with no start or end of any source inside it. The tally of a label is the summed weight of the sources that give it.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, finite and greater than 0. It multiplies `Labelling.weight`. `None` keeps the weights of the labellings, 1.0 by default. A product that is 0 as a float raises `ValueError`. |
| `speech` | `"total"` | `"total"` or `"winner"`. |
| `tie` | `"first"` | The only value. A tie goes to the earliest supporter. |

`combine(labellings)` takes a list. Each item is a `Labelling`, or an iterable of `Interval` or `(start, end, label)` tuples. The intervals of one source must not overlap: a source with overlapping intervals raises `ValueError`. Touching intervals are valid.

## Result

`IntervalResult` has these fields:

| Field | Content |
| :--- | :--- |
| `intervals` | The output `Interval` objects, sorted |
| `regions` | One `RegionVote` for each region: `start`, `end`, `tally` (label and summed weight, in order of first support), `winner`, `tie`, `speech_weight` and `label` (the output label, or `None`) |
| `mapping` | Empty for `IntervalVote` |
| `order`, `weights` | The order of the sources and their weights |

## Algorithm

`IntervalVote` combines several labellings of one axis, for example time, into one. Each source marks intervals and gives each interval a label. The vote runs region by region, and a region is a segment between two consecutive boundaries of any source. In each region the label with the highest summed weight wins.

The labels of all sources must be in one space, for example event classes. For anonymous labels use [DOVER](DOVER.md), which maps the labels first.

`IntervalVote` is the voting step of DOVER (Stolcke and Yoshioka 2019, section 2.2), without the label mapping: "The combined (or consensus) labeling is then obtained by stringing the majority labels for all regions together."

### The steps

1. Take all starts and ends of all sources. Sort them. The segments between consecutive values are the regions. The regions cover the axis from the first start to the last end. A gap that no source labels is a region too.
2. In each region, add up the weight of each label over the sources that have it. The labels are in the order of the first source that supports them.
3. The winner is the label with the highest tally. A tie goes to the label of the earliest source that supports it, and the region record has the flag `tie`.
4. The region keeps the winner only when [the speech rule](#the-speech-rule) passes.
5. Adjacent regions with the same output label become one interval. A region with no output label ends the interval.

### Ties

The tie rule is that of section 2.3 of the paper: "we break ties by picking the first label". The paper names two other ways, a random label and an equal division of the region between the tied labels. This class has neither of them.

## The speech rule

The rule decides whether a region has a label at all:

| `speech` | Rule | Source |
| :--- | :--- | :--- |
| `"total"` (default) | The summed weight of all sources that have a label in the region is at least half of the total weight | The text, and the example of section 2.3 |
| `"winner"` | The tally of the winner is at least half of the total weight | Figure 1 |

pyrover chooses the text rule as the default, because only it gives the example of the paper. The option `"winner"` gives Figure 1.

### Where the two rules come from

Stolcke and Yoshioka (2019) state the rule in the text and in the pseudo-code of Figure 1, and the two differ.

The text (PDF p. 2, section 2.2):

> Speech/nonspeech decisions are aggregated by outputting a speaker label if and only if the total vote tally for all speaker labels is at least half the total of all inputs, i.e., the probability of speech is >= 0.5.

Figure 1 (PDF p. 3) tests only the tally of the winner: `if T(l*) >= 1/2 w`.

### The example that decides the default

The example of section 2.3 (PDF p. 2) has a region where "each of the labels "A1", "A2" and "C2" had only one vote". The paper keeps this region and breaks the tie "by picking the first label".

There are three sources, so half of the total is 1.5:

- One vote for each label is a total tally of 3, which is at least half of 3.
- The tally of the winner is 1, which is less than half of 3.

Only the text rule keeps that region.

## Run on simulated data

In a simulation with five sources, `IntervalVote` had fewer errors than the best source. The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `IntervalVote` against the best source in the rows "intervals". All other rows and comparisons are exploratory.

In the rows "intervals", the five sources have one quality and independent errors, so a vote against the best source is favoured by construction. The labels of all sources are in one space, which is the case of `IntervalVote`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| intervals | `IntervalVote` | interval error | 9.80 [9.55, 10.08] | -0.128 [-0.260, +0.014] to `DOVER` | -17.362 [-18.165, -16.583] |
| intervals | `DOVER` | interval error | 9.93 [9.69, 10.19] | - | -17.234 [-18.002, -16.479] |
| intervals | best source | interval error | 27.16 [26.42, 27.90] | +17.234 [+16.479, +18.002] to `DOVER` | - |

On simulated data, `IntervalVote` had 17.362 points fewer errors than the best source [-18.165, -16.583], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `IntervalVote` is lower. This is a main comparison of the planned runs.

![Lowest error rate by point value on simulated data: IntervalVote on intervals, MultiAnchorDOVER on speakers and WPDVROVER on tags.](../img/sim-labels.png)

`docs/img/plot_results.py` makes this figure from `docs/data/simulations.json`.

## Limits

- The sources must not overlap inside one source. A source that marks two labels at one point is not supported.
- A tie goes to the earliest source. The order of the caller decides it.
- The labels must be in one space. Use [DOVER](DOVER.md) for anonymous labels.
- The measurements of this class are on simulated data only.

## Source

Key `stolcke2019`: Stolcke and Yoshioka 2019, sections 2.2 and 2.3 and Figure 1 (PDF pp. 2 and 3), the vote, the speech rule and the tie rule. The use on labels that are in one space from the start is a choice of pyrover. See [sources](../sources.md).

---
[← OracleSelect](OracleSelect.md) · [Home](../index.md) · [DOVER →](DOVER.md)
