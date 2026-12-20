# DOVERLap

`DOVERLap` combines several labellings of one axis when the labels of each source are anonymous and a source can have more than one label at one place. Overlapping speech in speaker diarization is the main case. The class knows nothing about speech. A source is a list of intervals, and each interval has a label. Intervals of different labels can overlap.

[DOVER](DOVER.md) keeps one label in each region. DOVERLap keeps as many labels as the sources have on average. It also maps the labels of all sources to one common space at once, and not one source after the other.

## Algorithm

The paper is Raj et al. (2021), key `raj2021`. Page numbers are PDF pages. The reference code (MIT licence, commit 0166e2d) is key `doverlap_code`. The page says where pyrover follows the code and not the paper.

**Regions** (p. 3, section 2.2): a region is "the maximal segment delimited by any of the original speaker boundaries from the input hypotheses". The regions are the same as in [DOVER](DOVER.md).

**Pair weights** (p. 3, section 2.3): "Mij computed here must be "relative" overlap ratios computed with respect to the total speaking time, otherwise a hypothesis which contains all the speakers for the entire duration will incur the lowest cost." The text of Figure 3 gives the weight of two labels: "the total overlapping duration between a4 and b3, divided by the sum of their speaking durations". So M_ij = common time / (speaking time of i + speaking time of j).

**Cost tensor** (p. 3, Eq. 3 and 4): for K sources with N_k labels each, the tensor C has one entry for each tuple (i_1, ..., i_K) with one label of each source. The entry is minus the sum of M over the K(K-1)/2 pairs of the tuple.

**Label mapping** (p. 4, Algorithm 1): the algorithm takes the tuples that hold at least one label that is not in the matching M, and sorts them by cost. It goes through them and adds a tuple when none of its labels is already in the matching of the same round. This is a greedy maximal matching. The rounds go on until every label is in a tuple.

**Voting** (p. 4, section 2.4): in a region, source k has n_k labels. The number of speakers is the weighted mean of the n_k, "rounded to the nearest integer" (Eq. 5). The labels with the highest tally get the places. "In case of ties, we uniformly divide the region and assign each speaker to one of the sub-regions."

**Weights** (p. 4, section 2.4): "ranking the hypotheses in increasing order of their total relative overlap duration with all other hypotheses". The weight of rank i is 1 / i^0.1, as in DOVER.

## How pyrover follows the paper and the code

Where the paper and the code differ, the default is the paper. The option for the code is in the last column. Line numbers are lines of the saved file of the code.

| Point | Paper (default) | Code | Option |
| :--- | :--- | :--- | :--- |
| M_ij | Common time over the sum of the two speaking times (p. 3, text of Figure 3). | Common time over the time with i or j (intersection over union): `map_utils.py` line 9 and line 32. | `overlap="iou"` |
| Tie at the last place | Divide the region into equal sub-regions, one for each tied speaker (p. 4). | Keep every tied speaker: `rankdata(..., method="min")` and `spk_rank <= num_spks[i]`, `average.py` lines 44 to 52. This can give more than n speakers. | `tie="keep"` |
| Rounding of n | "nearest integer" (p. 4). The paper does not say how to round a half. | `np.round`, half to even: `average.py` line 38. pyrover uses half to even, so 0.5 gives 0, 1.5 gives 2 and 2.5 gives 2. | none |
| Smoothing | None. | A Gaussian filter on the region matrix: `average.py` lines 32 to 35, with the default sigma 0.01. At this sigma the filter has no effect. | not implemented |
| Two sources | Algorithm 1 for any K. | For two sources the code uses the Hungarian method and a weight from the DER: `label_mapping.py` line 23. | not implemented. pyrover uses Algorithm 1 for two sources. The greedy matching of two sources can differ from the best one-to-one map. |
| Second matching | None. | `second_maximal`, `greedy_label_mapping.py` lines 134 to 148. | not implemented |

The paper and the code agree on the rank. The source with the least total overlap with the others gets rank 1 and the largest weight. In the code, `greedy_label_mapping.py` lines 29 to 34 sum the overlap of each source with all others (the costs are negative, so the weight is positive), and `doverlap.py` lines 55 to 67 give rank 1 to the smallest weight. This is the reverse of DOVER, where the source that agrees most with the others ranks first. `rank="paper"` (default) does what the paper and the code do. `rank="centroid"` ranks by decreasing total overlap, as DOVER does. The simulation below measures both.

Three more facts about the code, not copied by pyrover:

- A source with exactly one label has weight 0 in the code. The filter `x.shape[i] != 1` on `greedy_label_mapping.py` line 32 leaves out its pairs. pyrover sums the pairs of every source.
- The code sorts the tensor with `np.argsort`. Its default sort is not stable, so tuples with equal cost can come in any order. pyrover keeps equal costs in the lexicographic order of the label indexes.
- The code names the labels of a source in sorted order. pyrover names them in order of first appearance, so that a renaming of the labels does not change the result.

### Labels that are left after the first round

Round 1 picks tuples so that each label is in at most one tuple. A source with more labels than the smallest source has labels left. A later round looks at the tuples that hold at least one such label. It builds a new matching from them, and a label that is already mapped can be in a tuple again (`_apply_maximal_matching`, `greedy_label_mapping.py` lines 116 to 160, and `_contradicts`, line 210). The contradiction test compares the labels of a tuple with the tuples of the current round only, and only in the same source position.

When a label is in a tuple of a later round, the label that is already mapped keeps its first group. Only the labels that were left take the new group. So a left label joins the other left labels of its tuple. It never joins a group of an earlier round. A tuple of a later round that holds one left label gives that label a group of its own.

### Common labels

The group of a tuple is its position in the list of tuples. A common label is the string `"{source index}:{label}"`. It names the member of the group that comes from the source of the lowest index in the caller list. The order of the common labels is the order of the groups. This order decides the sub-regions of a tie.

## Rule for ties

In a region with n places, the labels with a tally above the tally of the last place take the whole region. Let m labels have the tally of the last place, and let r of the n places be free for them (1 <= r <= m). When m = r, all m labels take the whole region. Otherwise the region is cut into m equal sub-regions. The paper does not say what to do for r > 1. pyrover gives sub-region j (j = 0 to m - 1) to the tied labels j, j + 1, ..., j + r - 1 (modulo m), counted in the order of the common labels. This is the rule of pyrover. Each tied label gets r/m of the region. For r = 1, sub-region j goes to tied label j.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, in caller order. It multiplies `Labelling.weight` and the rank weight. |
| `overlap` | `"sum"` | The form of M_ij: `"sum"` or `"iou"`. |
| `tie` | `"split"` | `"split"` or `"keep"`. |
| `rank` | `"paper"` | `"paper"` or `"centroid"`. |
| `max_tuples` | `1_000_000` | The largest number of tuples of the cost tensor. A larger tensor raises `ValueError`. |

The rank weights are 1 / rank^0.1, divided by their sum. They are multiplied by the weights of the caller and divided by the sum again. A tie in the total overlap keeps the order of the caller. A source with no label has total overlap 0. With `rank="paper"` it has rank 1, so it has the largest weight and lowers the number of speakers. For example, `DOVERLap().combine([[], [(0, 1, "a")]])` gives no interval, and the reverse order of the two sources gives one interval, 0 to 1. Leave out a source with no label.

A source of `combine` is a `Labelling` or a list of `(start, end, label)`. A list can have overlap. Two intervals of one label must not overlap. The labels of one source must have different strings. A source with no interval takes no part in the mapping.

## Result

`IntervalResult` as in [DOVER](DOVER.md), with these values:

- `intervals`: the output. Intervals of different labels can overlap. Use `Labelling(result.intervals, overlap=True)` to score them.
- `regions`: one `OverlapRegionVote` for each region, with `tally`, `count` (the number of speakers), `labels` and `tie`.
- `mapping`: one dictionary for each source, in caller order, from its label to the common label.
- `order`: the indexes of the sources in rank order.
- `weights`: the final weight of each source, in caller order.

## Example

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

In the stretch from 20 to 30, the label x is in all three sources and y is in two. The number of speakers is 2 (2 minus the weight of the third source, at most 0.37, rounds to 2). So both labels are in the output, and DOVER would keep only x. In the stretch from 30 to 40, the sources a and b have two labels and c has none. The number is 2 (w_a + w_b) = 1.3, which rounds to 1. The labels x and y have the same tally, so one place is shared. The region is cut into two halves. The label y has the first half, because its group is the first group: the tuple (y, 2, q) has the lowest cost, with M of 1/2, 1/3 and 1/3.

## Simulation

The test `test_dover_lap_beats_the_mean_source_and_is_compared_with_dover_and_the_best` builds a reference of 600 units with 4 labels. One speaker has the turn, and a second speaker talks inside 75% of the turns of 12 units or more. The overlap is 15% of the speech time (measured: 0.15 on the mean of 100 items). Each of 5 sources renames its labels at random, moves each boundary by up to 3 units, confuses the label of 12% of the intervals, drops 6% of them and adds false stretches. Sources 0 to 2 keep 60% of the overlapping stretches. Sources 3 and 4 have none. For each seed there are 20 items. The rate is the summed errors over the summed reference time, with `interval_error` against the overlapping reference.

DOVER cannot take overlap. It gets the same 5 sources with the overlap removed: in each stretch with two or more labels, it keeps the label that has the longest total time in the source, and the first label on a tie. The paired bootstrap (B = 1000) is over the 20 items of a seed, on counts in units of 0.01. A negative difference means a lower error for the first system.

| Seed | Mean source | Best source | DOVER | DOVERLap | DOVERLap, centroid | DOVERLap minus best, 95% interval | DOVERLap minus DOVER, 95% interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 0.3907 | 0.3691 | 0.2273 | 0.2131 | 0.2107 | -0.1561 [-0.1761, -0.1373] | -0.0143 [-0.0196, -0.0096] |
| 1 | 0.3792 | 0.3549 | 0.2254 | 0.2137 | 0.2091 | -0.1412 [-0.1608, -0.1212] | -0.0117 [-0.0185, -0.0046] |
| 2 | 0.3650 | 0.3459 | 0.2216 | 0.2060 | 0.2093 | -0.1399 [-0.1635, -0.1169] | -0.0156 [-0.0217, -0.0102] |
| 3 | 0.3820 | 0.3597 | 0.2131 | 0.2065 | 0.2053 | -0.1532 [-0.1748, -0.1308] | -0.0066 [-0.0145, +0.0012] |
| 4 | 0.3871 | 0.3684 | 0.2155 | 0.2013 | 0.2023 | -0.1671 [-0.1897, -0.1444] | -0.0142 [-0.0192, -0.0089] |

DOVERLap has a lower rate than the best source in all seeds. It has a lower rate than DOVER in all seeds, and the interval of seed 3 includes 0. The two rank options differ by at most 0.005 in the rate. For the difference of `rank="paper"` and `rank="centroid"`, the interval includes 0 in all 5 seeds (the closest is seed 1, from -0.0001 to +0.0100). The data do not show that one rank option is better. The sources have independent noise. With sources that share errors, a vote gains less.

## Checks against other programs

- The code of the paper (commit 0166e2d) was run from the saved files in a scratch environment with numpy and scipy, which are not dependencies of pyrover. With `overlap="iou"`, `tie="keep"` and sigma 0.01, 1000 random cases of 3 to 5 sources agree with pyrover in the label mapping, the weights and the output when `np.argsort` is made stable. With the default sort of numpy, 995 of 1000 cases agree. The other 5 cases are ties in the cost tensor.
- `interval_error` against `md-eval.pl` v22 (key `nist_md_eval`) on 198 random overlapping cases, with the hypothesis cut to the span of the reference: the rates agree to 0.005 percentage points, the rounding of `md-eval.pl`. With a collar, the cases where two maps have the same joint time can give different numbers. In each such case the value of `md-eval.pl` is the value of one of the best maps.

## Limits

- The cost tensor has one entry for each tuple of labels, one from each source. Its size is the product of the label counts, so it grows exponentially with the number of sources. `max_tuples` limits it. The paper gives O(K N^K log N) for the sort.
- The mapping is greedy. It does not find the best mapping, which is NP-hard for K > 2 (p. 3).
- There is no smoothing of the region matrix.
- Equal tallies and equal costs are equal floating-point numbers. A tie that is only equal in exact arithmetic can be missed.
- A source with exactly one label counts like any other source. The code gives it weight 0.

## Source

Key `raj2021`: Raj et al. 2021. Key `doverlap_code` for the reference code. Key `stolcke2019` for DOVER. See [sources](../sources.md).
