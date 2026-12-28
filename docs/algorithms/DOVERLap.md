# DOVERLap

**In short.** Several programs say who speaks when in a recording, and two people can speak at the same time. Each program invents its own names for the speakers. The class first finds out which names mean the same speaker, then votes on how many people speak at each moment, and who they are.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import DOVERLap

a = [(0, 30, "Ann"), (20, 60, "Bob")]  # start and end in seconds, speaker
b = [(0, 32, "spk1"), (22, 60, "spk2")]
c = [(0, 29, "A"), (19, 60, "B")]
for i in DOVERLap().combine([a, b, c]).intervals:
    print(i.start, i.end, i.label)
# 0 30 0:Ann
# 20 60 0:Bob
```

The three programs agree on two speakers who overlap, but not on the exact seconds. The output keeps both speakers from 20 to 30. The `0:` before a name says that the name is that of the first source.

## When to use it

- Use it when each source has its own names and people can talk at the same time.
- Do not use it when only one name can hold at one time (use [`DOVER`](DOVER.md)).
- Do not use it when all sources use the same names (use [`IntervalVote`](IntervalVote.md)).

**Label: recommended.** On AMI meetings, which have overlapping speech, `DOVERLap` had fewer errors than `DOVER` and than the best single output (exploratory) ([run on AMI](../algorithms/DOVER.md#run-on-ami)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, in caller order. It multiplies `Labelling.weight` and the rank weight. |
| `overlap` | `"sum"` | The form of M_ij: `"sum"` or `"iou"`. |
| `tie` | `"split"` | `"split"` or `"keep"`. |
| `rank` | `"paper"` | `"paper"`, `"centroid"` or `"none"`. |
| `max_tuples` | `1_000_000` | The largest number of tuples of the cost tensor. A larger tensor raises `ValueError`. |

### How the weight of a source is made

- With `rank="none"`, the weights are the weights of the caller divided by their sum.
- Otherwise, the rank weights are 1 / rank^0.1, divided by their sum. They are multiplied by the weights of the caller and divided by the sum again.

A weight that is 0 as a float after the multiplication or the division raises `ValueError`.

A total is the correctly rounded sum (`math.fsum`) of the M_ij of the source. So it does not depend on the order of the values or on the Python version. A tie in the total overlap keeps the order of the caller. See [Totals and costs that are tied](#totals-and-costs-that-are-tied).

### A source with no label

Leave out a source with no label. It has total overlap 0. With `rank="paper"` it has rank 1, so it has the largest weight and lowers the number of speakers.

For example, `DOVERLap().combine([[], [(0, 1, "a")]])` gives no interval, and the reverse order of the two sources gives one interval, 0 to 1.

### What a source can be

A source of `combine` is a `Labelling` or a list of `(start, end, label)`.

- A list can have overlap.
- Two intervals of one label must not overlap.
- The labels of one source must have different strings.
- A source with no interval takes no part in the mapping.

## Algorithm

`DOVERLap` combines several labellings of one axis when the labels of each source are anonymous and a source can have more than one label at one place. Overlapping speech in speaker diarization is the main case.

The class knows nothing about speech. A source is a list of intervals, and each interval has a label. Intervals of different labels can overlap.

[DOVER](DOVER.md) keeps one label in each region. DOVERLap keeps as many labels as the sources have on average. It also maps the labels of all sources to one common space at once, and not one source after the other.

To read and write the labellings as files, see [RTTM files](../io.md#rttm-files).

The paper is Raj et al. (2021), key `raj2021`. Page numbers are PDF pages. The reference code (MIT licence, commit 0166e2d) is key `doverlap_code`. The page says where pyrover follows the code and not the paper.

### The steps of the paper

**Regions** (p. 3, section 2.2): a region is "the maximal segment delimited by any of the original speaker boundaries from the input hypotheses". The regions are the same as in [DOVER](DOVER.md).

**Pair weights** (p. 3, section 2.3): M_ij = common time / (speaking time of i + speaking time of j).

- The section says: "Mij computed here must be "relative" overlap ratios computed with respect to the total speaking time, otherwise a hypothesis which contains all the speakers for the entire duration will incur the lowest cost."
- The text of Figure 3 gives the weight of two labels: "the total overlapping duration between a4 and b3, divided by the sum of their speaking durations".

**Cost tensor** (p. 3, Eq. 3 and 4): for K sources with N_k labels each, the tensor C has one entry for each tuple (i_1, ..., i_K) with one label of each source. The entry is minus the sum of M over the K(K-1)/2 pairs of the tuple.

**Label mapping** (p. 4, Algorithm 1) is a greedy maximal matching:

1. Take the tuples that hold at least one label that is not in the matching M, and sort them by cost.
2. Go through them, and add a tuple when none of its labels is already in the matching of the same round.
3. Start another round, until every label is in a tuple.

**Voting** (p. 4, section 2.4): in a region, source k has n_k labels. The number of speakers is the weighted mean of the n_k, "rounded to the nearest integer" (Eq. 5). The labels with the highest tally get the places. "In case of ties, we uniformly divide the region and assign each speaker to one of the sub-regions."

**Weights** (p. 4, section 2.4): "ranking the hypotheses in increasing order of their total relative overlap duration with all other hypotheses". The weight of rank i is 1 / i^0.1, as in DOVER.

## How pyrover follows the paper and the code

Where the paper and the code differ, the default is the paper. The option for the code is in the last column. Line numbers are lines of the code file.

| Point | Paper (default) | Code | Option |
| :--- | :--- | :--- | :--- |
| M_ij | Common time over the sum of the two speaking times (p. 3, text of Figure 3). | Common time over the time with i or j (intersection over union): `map_utils.py` line 9 and line 32. | `overlap="iou"` |
| Tie at the last place | Divide the region into equal sub-regions, one for each tied speaker (p. 4). | Keep every tied speaker: `rankdata(..., method="min")` and `spk_rank <= num_spks[i]`, `average.py` lines 44 to 52. This can give more than n speakers. | `tie="keep"` |
| Rounding of n | "nearest integer" (p. 4). The paper does not say how to round a half. | `np.round`, half to even: `average.py` line 38. pyrover uses half to even, so 0.5 gives 0, 1.5 gives 2 and 2.5 gives 2. | none |
| Smoothing | None. | A Gaussian filter on the region matrix: `average.py` lines 32 to 35, with the default sigma 0.01. At this sigma the filter has no effect. | not implemented |
| Two sources | Algorithm 1 for any K. | For two sources the code uses the Hungarian method and a weight from the DER: `label_mapping.py` line 23. | not implemented. pyrover uses Algorithm 1 for two sources. The greedy matching of two sources can differ from the best one-to-one map. |
| Second matching | None. | `second_maximal`, `greedy_label_mapping.py` lines 134 to 148. | not implemented |

### The rank of a source

The paper and the code agree on the rank. The source with the least total overlap with the others gets rank 1 and the largest weight. This is the reverse of DOVER, where the source that agrees most with the others ranks first.

- `rank="paper"` (default) does what the paper and the code do.
- `rank="centroid"` ranks by decreasing total overlap, as DOVER does.

The simulation below measures both.

In the code, `greedy_label_mapping.py` lines 29 to 34 sum the overlap of each source with all others (the costs are negative, so the weight is positive). `doverlap.py` lines 55 to 67 give rank 1 to the smallest weight.

`rank="none"` takes out the rank weights, so each source has the same weight. This is a system of the paper: "we applied DL to combine the hypotheses, with and without rank-based weighting (denoted by wk in Equation (5))" (p. 5, section 3.3).

- On the AMI test set, the paper has a diarization error rate of 22.8 % without the rank weights and 20.5 % with them (p. 5, Table 1).
- Ties occur more often without them: "Since we use rank-based weighting of the hypotheses, such ties only occur in very few regions" (p. 4).
- No run of pyrover measures this option.

### What pyrover does not copy from the code

Three more facts about the code, not copied by pyrover:

- A source with exactly one label has weight 0 in the code. The filter `x.shape[i] != 1` on `greedy_label_mapping.py` line 32 leaves out its pairs. pyrover sums the pairs of every source.
- The code sorts the tensor with `np.argsort`. Its default sort is not stable, so tuples with equal cost can come in any order. pyrover keeps tied costs in the lexicographic order of the label indexes.
- The code names the labels of a source in sorted order. pyrover names them in order of first appearance, so that a renaming of the labels does not change the result.

### Labels that are left after the first round

Round 1 picks tuples so that each label is in at most one tuple. A source with more labels than the smallest source has labels left.

A later round looks at the tuples that hold at least one such label. It builds a new matching from them, and a label that is already mapped can be in a tuple again (`_apply_maximal_matching`, `greedy_label_mapping.py` lines 116 to 160, and `_contradicts`, line 210).

The contradiction test compares the labels of a tuple with the tuples of the current round only, and only in the same source position.

When a label is in a tuple of a later round, the label that is already mapped keeps its first group. Only the labels that were left take the new group. So a left label joins the other left labels of its tuple. It never joins a group of an earlier round.

A tuple of a later round that holds one left label gives that label a group of its own.

### Common labels

A common label is the string `"{source index}:{label}"`. It names the member of the group that comes from the source of the lowest index in the caller list.

The group of a tuple is its position in the list of tuples. The order of the common labels is the order of the groups. This order decides the sub-regions of a tie.

## Rule for ties

With `tie="split"` (the default), tied labels share the time of a region in equal parts. In a region with n places, the labels with a tally above the tally of the last place take the whole region.

Let m labels have the tally of the last place, and let r of the n places be free for them (1 <= r <= m).

- When m = r, all m labels take the whole region.
- Otherwise the region is cut into m equal sub-regions, and each tied label gets r/m of the region.
- For r = 1, sub-region j (j = 0 to m - 1) goes to tied label j.
- For r > 1, sub-region j goes to the tied labels j, j + 1, ..., j + r - 1 (modulo m), counted in the order of the common labels.

The paper does not say what to do for r > 1. The rule for r > 1 is a choice of pyrover.

## Totals and costs that are tied

Totals and tuple costs are sums of rounded ratios of time differences, so two that are equal in exact arithmetic can differ in the last digits. The rounding of a difference of two times grows with the size of the times.

pyrover ranks the values with one rule. Two values a and b are tied when |a - b| <= 1e-12 * max(|a|, |b|, s). The scale s is the largest absolute time of the call, in the unit of the values:

| Value | s |
| :--- | :--- |
| A common duration | T, the largest absolute time |
| The summed duration of a [label map](DOVER.md#label-maps-that-are-equal) | T |
| A mean error rate of `DOVER` | the mean, over the rates, of T / (reference time of the rate); the largest of these means |
| A total | T times the sum of 1 / (divisor of M_ij) over the M_ij above 0 of a source; the largest of these sums |
| A tuple cost | T times the sum of 1 / (divisor of M_ij) over the pairs of the tuple. Each tuple has its own s |

Two tuple costs are compared with the larger of their two s.

The values are taken in rank order. A value that is tied with the value before it is in its tie. So a chain of such neighbours is one tie, also when its two ends are further apart.

Tied sources keep the order of the caller, and tied tuples keep the order of the label indexes.

## Result

`IntervalResult` as in [DOVER](DOVER.md), with these values:

- `intervals`: the output. Intervals of different labels can overlap. Use `Labelling(result.intervals, overlap=True)` to score them.
- `regions`: one `OverlapRegionVote` for each region, with `tally`, `count` (the number of speakers), `labels` and `tie`.
- `mapping`: one dictionary for each source, in caller order, from its label to the common label.
- `order`: the indexes of the sources in rank order, or in caller order with `rank="none"`.
- `weights`: the final weight of each source, in caller order.

## A longer example

Three annotators mark the stretches of a wall of 60 m. Each uses its own names for the two kinds of mark. The marks of the first kind and the second kind can lie on the same stretch.

```python
from pyrover import DOVERLap

a = [(0, 40, "x"), (20, 60, "y")]
b = [(10, 50, 1), (20, 60, 2)]
c = [(0, 30, "p"), (40, 60, "q")]
result = DOVERLap().combine([a, b, c])
print(result.mapping)
for i in result.intervals:
    print(i.start, i.end, i.label)
# ({'x': '0:x', 'y': '0:y'}, {1: '0:x', 2: '0:y'}, {'p': '0:x', 'q': '0:y'})
# 0 30 0:x
# 20 35.0 0:y
# 35.0 40 0:x
# 40 60 0:y
```

**From 20 to 30.** The label x is in all three sources and y is in two. The number of speakers is 2 (2 minus the weight of the third source, at most 0.37, rounds to 2). So both labels are in the output, and DOVER would keep only x.

**From 30 to 40.** The sources a and b have two labels and c has none. The number is 2 (w_a + w_b) = 1.3, which rounds to 1. The labels x and y have the same tally, so one place is shared.

The region is cut into two halves. The label y has the first half, because its group is the first group: the tuple (y, 2, q) has the lowest cost, with M of 1/2, 1/3 and 1/3.

## Simulation

On simulated speech with overlap, `DOVERLap` has fewer errors than the best source in all 5 seeds.

### How the data are made

The reference has 600 units with 4 labels. One speaker has the turn, and a second speaker talks inside 75% of the turns of 12 units or more. The overlap is 15% of the speech time (measured: 0.15 on the mean of 100 items).

Each of 5 sources:

- renames its labels at random;
- moves each boundary by up to 3 units;
- confuses the label of 12% of the intervals;
- drops 6% of them and adds false stretches.

Sources 0 to 2 keep about 60% of the overlapping stretches of the reference, and sources 3 and 4 keep none. Moved boundaries and false stretches also make some overlap in all five sources. For each seed there are 20 items.

`bench/dover.py` writes the numbers to `docs/data/dover.json` and prints the table. The generator is in `bench/generators.py`.

### How the error is counted

The rate is the summed errors over the summed reference time, with `pyrover.intervals.interval_error` against the overlapping reference.

DOVER cannot take overlap. It gets the same 5 sources with the overlap removed: in each stretch with two or more labels, it keeps the label that has the longest total time in the source, and the first label on a tie.

The paired bootstrap (B = 1000, alpha = 0.025, so a 95 % interval) is over the 20 items of a seed, on counts in units of 0.01. A negative difference means a lower error for the first system.

### The numbers

![The 95 % interval of DOVERLap minus the best source is below 0 in every seed. Against DOVER it is below 0 in 4 of 5 seeds and holds 0 in the other.](../img/doverlap.png)

`docs/img/plot_results.py` makes this figure from `docs/data/dover.json`.

| Seed | Mean source | Best source | DOVER | DOVERLap | DOVERLap, centroid | DOVERLap minus best, 95% interval | DOVERLap minus DOVER, 95% interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 0.3907 | 0.3691 | 0.2273 | 0.2131 | 0.2107 | -0.1561 [-0.1793, -0.1332] | -0.0143 [-0.0210, -0.0086] |
| 1 | 0.3792 | 0.3549 | 0.2254 | 0.2137 | 0.2091 | -0.1412 [-0.1647, -0.1179] | -0.0117 [-0.0198, -0.0033] |
| 2 | 0.3650 | 0.3459 | 0.2216 | 0.2060 | 0.2093 | -0.1399 [-0.1706, -0.1137] | -0.0156 [-0.0230, -0.0093] |
| 3 | 0.3820 | 0.3597 | 0.2131 | 0.2065 | 0.2053 | -0.1532 [-0.1787, -0.1282] | -0.0066 [-0.0160, +0.0025] |
| 4 | 0.3871 | 0.3684 | 0.2155 | 0.2013 | 0.2023 | -0.1671 [-0.1948, -0.1398] | -0.0142 [-0.0202, -0.0079] |

- DOVERLap has a lower rate than the best source in all seeds.
- It has a lower rate than DOVER in all seeds, and the interval of seed 3 includes 0.
- The two rank options differ by at most 0.005 in the rate. The data do not show that one rank option is better.
- For the difference of `rank="paper"` and `rank="centroid"`, the interval includes 0 in all 5 seeds (the closest is seed 1, from -0.0008 to +0.0109).

The sources have independent noise. This simulation does not test sources that share errors. For words, see [shared errors](../shared-errors.md).

## Run on AMI

On real meetings, `DOVERLap` had fewer errors than `DOVER` and than the best single output, VB.

The data are three diarization outputs (VB, SC, RPN) for the 16 meetings of the AMI test set, with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group.

The error rate is the diarization error in percent against the full reference (9.4 hours of speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README of dover-lap, so its choice has seen the test set.

[DOVER](DOVER.md#run-on-ami) gives the method and all rows.

| System | Kind | Error rate, 95 % interval | Difference to `DOVER`, 95 % interval | Difference to VB, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| VB | one source | 21.50 [16.33, 27.00] | -3.059 [-4.760, -1.595] | - |
| `DOVER` | comparator | 24.56 [19.21, 29.84] | - | +3.059 [+1.595, +4.760] |
| `DOVERLap` | exploratory | 19.84 [15.03, 25.05] | -4.713 [-6.376, -3.227] | -1.654 [-2.889, -0.568] |

With one label in each overlap, the error rates are VB 25.74 % (21.50 % as it is), SC 26.40 % (23.56 % as it is), RPN 28.78 % (25.43 % as it is). For VB the difference is +4.241 [+2.774, +6.013]. For the two other outputs, no interval of this difference exists.

`DOVERLap` had 4.713 points fewer errors than `DOVER` [-6.376, -3.227]. Against VB the difference is -1.654 [-2.889, -0.568]. These comparisons are exploratory.

`DOVERLap` takes the outputs as they are and can give several labels in one region. The three classes of the DOVER family cannot. The run does not measure how much of the difference comes from this, and how much from the label mapping and the weights.

## Relation to other programs

- With `overlap="iou"` and `tie="keep"`, the cost tensor, the label mapping and the weights follow the code of the paper (commit 0166e2d, key `doverlap_code`).
- That code sorts the tensor with the default `np.argsort`, which is not stable. With equal costs in the tensor, it can give another mapping than pyrover.
- The repository runs no comparison with that code, because it needs numpy and scipy.
- `tests/test_doverlap.py` compares `interval_error` with a count of frames of 0.01 s on 200 random cases with overlap, with and without a collar.
- The count follows the rules of `md-eval.pl` v22 (key `nist_md_eval`). With a collar, the maps with the same joint time can give different numbers, and the test accepts each of them.

## Limits

- The cost tensor grows exponentially with the number of sources. It has one entry for each tuple of labels, one from each source, so its size is the product of the label counts. `max_tuples` limits it.
- The paper gives O(K N^K log N) for the sort.
- The mapping is greedy. It does not find the best mapping, which is NP-hard for K > 2 (p. 3).
- There is no smoothing of the region matrix.
- Equal tallies are equal floating-point numbers. A tie that is only equal in exact arithmetic can be missed.
- Two values that are not equal and differ by no more than the tolerance count as tied. See [Times far from 0](#times-far-from-0).
- A source with exactly one label counts like any other source. The code gives it weight 0.

### Times far from 0

Subtract an origin from times far from 0, such as seconds since 1970. The [tolerance of a tie](#totals-and-costs-that-are-tied) grows with T, so such times make it large.

Very large times together with very short turns give a worse result. A short turn makes a large s, so values that differ are tied. The label index order or the caller order then replaces the rank order.

## Source

Key `raj2021`: Raj et al. 2021. Key `doverlap_code` for the reference code. Key `stolcke2019` for DOVER. See [sources](../sources.md).

---
[← GlobalMappingDOVER](GlobalMappingDOVER.md) · [Home](../index.md)
