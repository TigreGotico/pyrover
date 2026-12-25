# GlobalMappingDOVER

**In short.** It does the job of `DOVER`, but it matches the speaker names of all sources at once, and not one source after the other.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import GlobalMappingDOVER

a = [(0, 30, "x"), (30, 60, "y"), (70, 100, "x")]
b = [(0, 28, "p"), (28, 62, "q"), (62, 100, "p")]
c = [(5, 35, 1), (35, 60, 2), (75, 100, 1)]
for i in GlobalMappingDOVER().combine([a, b, c]).intervals:
    print(i.start, i.end, i.label)
# 0 30 0:x
# 30 60 0:y
# 70 100 0:x
```

The `0:` before a name says that the name is that of the first source.

Three people mark a rail of 100 m, each with their own names. The class found which names belong together and gave one marking. On this easy case `DOVER` gives the same stretches.

## When to use it

- Use it when the matching of names must not depend on which source is ranked first.
- Do not use it when people talk at the same time (use [DOVERLap](DOVERLap.md)).
- Do not use it when you have no reason to: on real meetings no difference from the simpler `DOVER` was shown (use [DOVER](DOVER.md)).

**Label: alternative.** No difference shown: On AMI meetings, there is no difference shown between `GlobalMappingDOVER` and `DOVER()` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). A tuple here is one label from each source. A greedy matching takes the best tuple first and does not go back.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `max_tuples` | `1_000_000` | The largest number of tuples of the cost tensor. A larger tensor raises `ValueError`. |

The other parameters are those of [DOVER](DOVER.md#parameters): `weights`, `order`, `rank_weights` and `speech`. `order` changes the votes, the ties and the rank weights, not the mapping.

## Result

`IntervalResult` as in [DOVER](DOVER.md#result). A common label is the string `"{source index}:{label}"`. It names the member of the group that comes from the source of the lowest index in the caller list.

## Algorithm

`GlobalMappingDOVER` combines several labellings of one axis when the labels of each source are anonymous. It is [DOVER](DOVER.md) with another label mapping: the one of [DOVERLap](DOVERLap.md), which looks at the labels of all sources at once.

Use it when each place has one label at most, and the mapping must not depend on the order of the sources by their error. Use `DOVERLap` when the output can have more than one label at one place.

The paper is Raj et al. (2021), key `raj2021`. The copy that was read has no printed page numbers, so page numbers are PDF pages.

The method is the row "+ global mapping (proposed)" of Table 1 (p. 5), below the row "DOVER". Section 3.3 (p. 5) defines it: "We replaced the DOVER label mapping with our proposed global algorithm".

### Label mapping

A greedy matching takes the tuples from the lowest cost up, in rounds, until every label is in a tuple (pp. 3 and 4, section 2.3 and Algorithm 1). [DOVERLap](DOVERLap.md#algorithm) has the details.

- The cost of a tuple of labels, one from each source, is minus the sum of the relative overlaps of its pairs.
- The relative overlap is the common time over the sum of the two speaking times, as the paper says.

### Order, weights and vote

These are those of `DOVER`:

- The sources are ranked by their mean error against the others, and the source of rank i has the weight 1 / i^0.1.
- In each region the label with the highest tally wins, and a tie goes to the first source of the order.

The paper describes the ranking, the weights and the vote of DOVER on p. 3 (section 2.2 and Eq. 2).

### Where the paper is not exact

**A source with overlap.** pyrover refuses it. This is a choice of pyrover, not a rule of the paper. `DOVER` in pyrover refuses such a source too, with `ValueError`. The paper says this about overlap:

- Table 1 is for the outputs of systems that can give several speakers at one time, and the output of DOVER has one speaker at most in each region.
- "DOVER is not designed to handle overlapping speaker assignments", and its missed speech "is equal to the overlap durations" (p. 5).
- Eq. 2 (p. 3) gives each source one label in a region, and the paper has no rule for the vote of a source with two.

**Two tuples with the same cost.** The paper has no rule for this case. The first one in the order of the labels wins, with the [tie rule](DOVERLap.md#totals-and-costs-that-are-tied) on the costs. The labels are in caller order of the sources, then in order of first appearance.

**A label in two rounds.** A label can be in a tuple of a later round again. It keeps its first partner, as in [DOVERLap](DOVERLap.md#labels-that-are-left-after-the-first-round).

**A region where most sources have no label.** Eq. 2 has no rule for it. pyrover keeps the rule of `DOVER`, the parameter `speech`.

## A longer example

Three annotators mark a rail of 20 m. Each uses its own labels.

```python
from pyrover import GlobalMappingDOVER

a = [(0, 10, "A"), (10, 20, "B")]
b = [(0, 6, "P"), (6, 20, "Q")]
c = [(0, 5, "X"), (5, 10, "Y"), (10, 15, "X"), (15, 20, "Z")]
result = GlobalMappingDOVER(order="given", rank_weights=False).combine([a, b, c])
for names in result.mapping:
    print(names)
for i in result.intervals:
    print(i.start, i.end, i.label)
```

```text
{'A': '0:A', 'B': '0:B'}
{'P': '0:A', 'Q': '0:B'}
{'X': '0:A', 'Y': '2:Y', 'Z': '0:B'}
0 10 0:A
10 20 0:B
```

The class makes the groups in this order:

1. The tuple (B, Q, Z) has the lowest cost: B and Q share 10 of 10 + 14, B and Z 5 of 10 + 5, and Q and Z 5 of 14 + 5. The sum is 1.013.
2. The next tuple with other labels is (A, P, X), with 6/16 + 5/20 + 5/16 = 0.938.
3. The label Y is left, and it gets a group of its own.

Between 6 and 10 the three sources have three different labels, and the first source wins the tie.

## Measurement

The data are three diarization outputs (VB, SC, RPN) for the 16 meetings of the AMI test set, with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group.

The error rate is the diarization error in percent against the full reference (9.4 hours of speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README of dover-lap, so its choice has seen the test set.

[Run on AMI](DOVER.md#run-on-ami) gives the method and all rows.

| System | Kind | Error rate, 95 % interval | Difference to `DOVER`, 95 % interval | Difference to VB, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| VB | one source | 21.50 [16.33, 27.00] | -3.059 [-4.760, -1.595] | - |
| `DOVER` | comparator | 24.56 [19.21, 29.84] | - | +3.059 [+1.595, +4.760] |
| `GlobalMappingDOVER` | main | 24.56 [19.21, 29.84] | +0.000 [+0.000, +0.000] | +3.059 [+1.595, +4.760] |

`GlobalMappingDOVER` had the same error as `DOVER()`: +0.000 [+0.000, +0.000], p = 1.000000. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

On these outputs, the run gives no reason to take this class in place of [DOVER](DOVER.md). Other sources can get another mapping.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

In the rows "other label names", each source has its own label names, which is the case of the classes that map them. The five sources have one quality and independent errors, so a vote against the best source is favoured by construction.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| other label names | `GlobalMappingDOVER` | diarization error | 9.92 [9.66, 10.19] | -0.044 [-0.212, +0.093] to `DOVER` | -17.608 [-18.283, -16.963] |
| other label names | `DOVER` | diarization error | 9.96 [9.71, 10.23] | - | -17.564 [-18.194, -16.939] |
| other label names | best source | diarization error | 27.53 [26.75, 28.33] | +17.564 [+16.939, +18.194] to `DOVER` | - |

## Limits

- The intervals of one source must not overlap. `combine` raises `ValueError` for a `Labelling(overlap=True)`.
- The cost tensor has one entry for each tuple of labels, one from each source. Its size is the product of the label counts, and `max_tuples` limits it.
- Very large times, such as seconds since 1970, together with very short turns give a worse result. The [tie rule](DOVERLap.md#totals-and-costs-that-are-tied) then ties costs and error rates that differ. Subtract an origin from such times.
- The matching is greedy. It does not find the best mapping, which is NP-hard for K > 2 (p. 3).
- The numbers of Table 1 are for recordings with overlapping speech, and the class refuses sources with overlap. The [measurement](#measurement) keeps one label in each overlap, so it does not repeat them.

## Source

Key `raj2021` in [sources](../sources.md): section 2.3, Algorithm 1, section 3.3 and Table 1. Key `stolcke2019` for DOVER.

---
[← MultiAnchorDOVER](MultiAnchorDOVER.md) · [Home](../index.md) · [DOVERLap →](DOVERLap.md)
