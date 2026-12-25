# MultiAnchorDOVER

**In short.** It does the job of `DOVER` several times. Each time, a different source sets the names that the others are matched to. Then it votes on all the results.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import MultiAnchorDOVER

a = [(0, 30, "x"), (30, 60, "y"), (70, 100, "x")]
b = [(0, 28, "p"), (28, 62, "q"), (62, 100, "p")]
c = [(5, 35, 1), (35, 60, 2), (75, 100, 1)]
for i in MultiAnchorDOVER().combine([a, b, c]).intervals:
    print(i.start, i.end, i.label)
# 0 30 0:0:x
# 30 60 0:0:y
# 70 100 0:0:x
```

In `0:0:x`, the last part is the name that a source gave. The numbers before it say in which run and in which source it was found.

Three people mark a rail of 100 m, each with their own names. The class found which names belong together and gave one marking. On this easy case `DOVER` gives the same stretches. The [longer example](#a-longer-example) shows how the starting source changes a result.

## When to use it

- Use it when you do not want one source to set the names for all the others, and you can pay the extra time.
- Do not use it when speed matters (use [DOVER](DOVER.md)): on real meetings no difference was shown.
- Do not use it when people talk at the same time (use [DOVERLap](DOVERLap.md)).

**Label: alternative.** No difference shown: On AMI meetings, there is no difference shown between `MultiAnchorDOVER` and `DOVER()` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

The words of this page:

- A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)).
- The anchor of a run is the source that comes first.
- A greedy mapping takes the sources one after the other and does not go back.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, in caller order. It multiplies `Labelling.weight`. The N runs use it, and the last run does not. |
| `speech` | `"total"` | `"total"` or `"winner"`, as in [IntervalVote](IntervalVote.md). All runs use it. |

## Result

`IntervalResult` as in [DOVER](DOVER.md#result), for the last run. A source of the last run is the output of one run:

- `mapping`: one dictionary for each run, from the label in the output of the run to the common label.
- `regions`: the votes of the outputs.
- `order` and `weights`: `0, 1, ..., N - 1`, and 1.0 for each run.

The label `"2:C3"` in an output is the label C3 of source 2. A common label has the index of the run in front: `"0:0:A1"` is the label A1 of source 0 in the output of run 0.

## Algorithm

`MultiAnchorDOVER` combines several labellings of one axis when the labels of each source are anonymous, as [DOVER](DOVER.md) does. The label mapping of DOVER depends on the source that comes first. This class runs DOVER once with each source as the first one, and combines the outputs with DOVER again.

Use it when no source is a clear choice for the anchor, and when the time for N + 1 runs is available. With `DOVER`, the anchor is the source with the lowest mean error against the others, or the first source of the caller.

### The steps

1. For each source k, run DOVER with k first. The mapping, the vote and the rule for ties are those of [DOVER](DOVER.md), with the rule of pyrover for [label maps that are equal](DOVER.md#label-maps-that-are-equal).
2. Run DOVER on the N outputs, with the weight 1 for each output.

### What the paper says

The paper is Stolcke and Yoshioka (2019), key `stolcke2019`, section 2.4 (PDF p. 2). The paper has no printed page numbers. The label mapping of DOVER is greedy, and "The choice of the first input, in particular, could affect the quality of results, since it anchors the computation of all label mappings."

The paper names two strategies for the anchor. One is the input with the smallest summed error against the others. The other is this class:

"Another, more costly, approach is to run the algorithm N times, once for each input as the anchor. Then, the N DOVER outputs are themselves combined again (with equal weights) in another run of the algorithm. For N inputs, this multiplies the overall computation by a factor of N + 1."

The paper gives this strategy no name and no result. The name of the class comes from pyrover.

### Choices of pyrover

The paper does not say these points:

- **The order of the other sources.** In run k, the source k comes first and the other sources follow in caller order.
- **The order of the last run.** The outputs come in the order of their anchors, so the output of run 0 is the anchor of the last run. The result can thus still depend on the caller order.
- **No rank weights.** The weights `1 / i^0.1` of `DOVER` belong to the other strategy: "In our experiments we use a variant of the centroid approach" (PDF p. 3). The N runs use the weights of the caller.

The points in [Where the source is not exact](DOVER.md#where-the-source-is-not-exact) apply to each run, except the two on the order.

## A longer example

The three sources of Figure 2 of the paper. The figure has no time axis, so the times are the widths of the figure on a scale of 100.

```python
from pyrover import MultiAnchorDOVER

a = [(0, 38, "A1"), (38, 76, "A2"), (76, 100, "A1")]
b = [(0, 50, "B1"), (50, 88, "B2"), (88, 100, "B3")]
c = [(0, 41, "C1"), (41, 59, "C2"), (59, 84, "C3"), (84, 100, "C1")]
result = MultiAnchorDOVER().combine([a, b, c])
for names in result.mapping:
    print(names)
for i in result.intervals:
    print(i.start, i.end, i.label)
```

```text
{'0:A1': '0:0:A1', '0:A2': '0:0:A2'}
{'1:B1': '0:0:A1', '1:B2': '0:0:A2'}
{'2:C1': '0:0:A1', '2:C2': '0:0:A2', '2:C3': '2:2:C3'}
0 41 0:0:A1
41 84 0:0:A2
84 100 0:0:A1
```

The three runs give three outputs:

| Anchor | Output |
| :--- | :--- |
| a | A1 to 41, A2 to 84, A1 to 100 |
| b | B1 to 50, B2 to 84, B1 to 100 |
| c | C1 to 41, C2 to 76, C3 to 84, C1 to 100 |

Between 41 and 50, the three sources have three different labels in runs a and b, and the anchor wins the tie. The same occurs in run c between 76 and 84. The last run has two votes against one in both stretches.

## Measurement

The data are three diarization outputs (VB, SC, RPN) for the 16 meetings of the AMI test set, with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group.

The error rate is the diarization error in percent against the full reference (9.4 hours of speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README of dover-lap, so its choice has seen the test set.

[Run on AMI](DOVER.md#run-on-ami) gives the method and all rows.

| System | Kind | Error rate, 95 % interval | Difference to `DOVER`, 95 % interval | Difference to VB, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| VB | one source | 21.50 [16.33, 27.00] | -3.059 [-4.760, -1.595] | - |
| `DOVER` | comparator | 24.56 [19.21, 29.84] | - | +3.059 [+1.595, +4.760] |
| `MultiAnchorDOVER` | main | 24.62 [19.29, 29.90] | +0.060 [+0.005, +0.127] | +3.119 [+1.621, +4.856] |

The class gets the outputs with one label in each overlap, and VB is scored as it is.

`MultiAnchorDOVER` had 0.060 points more errors than `DOVER()` [+0.005, +0.127], p = 0.109375. The interval does not hold 0, but the sign-flip test with the Holm correction decides. After the Holm correction over the 18 main comparisons (Holm p = 0.586794), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

On these outputs, the run gives no reason to take this class in place of [DOVER](DOVER.md). It needs N + 1 runs of `DOVER`.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

In the rows "other label names", each source has its own label names, which is the case of the classes that map them. The five sources have one quality and independent errors, so a vote against the best source is favoured by construction.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| other label names | `MultiAnchorDOVER` | diarization error | 9.92 [9.65, 10.19] | -0.049 [-0.271, +0.196] to `DOVER` | -17.613 [-18.313, -16.948] |
| other label names | `DOVER` | diarization error | 9.96 [9.71, 10.23] | - | -17.564 [-18.194, -16.939] |
| other label names | best source | diarization error | 27.53 [26.75, 28.33] | +17.564 [+16.939, +18.194] to `DOVER` | - |

## Limits

- The intervals of one source must not overlap, as in `DOVER`. `combine` raises `ValueError` for a `Labelling(overlap=True)`.
- The result has no mapping from the labels of a source to the common labels. A label of a source can have another partner in each run.
- The time is that of N + 1 runs of `DOVER` with `order="given"`.

## Source

Key `stolcke2019` in [sources](../sources.md): section 2.4.

---
[← DOVER](DOVER.md) · [Home](../index.md) · [GlobalMappingDOVER →](GlobalMappingDOVER.md)
