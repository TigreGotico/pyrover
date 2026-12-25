# MaxPosteriorCombination

**In short.** Like `ConfusionNetworkCombination`, this class takes several possible words for each position, each with a number for how likely it is. It does not add the numbers up: the single largest number wins. So one very sure system can beat several that are less sure.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination

sure = ConfusionNetwork.of([{"a": 0.6, "b": 0.4}])
other = ConfusionNetwork.of([{"b": 0.5, "c": 0.5}])
print(ConfusionNetworkCombination()([sure, other, other]))    # b
print(MaxPosteriorCombination()([sure, other, other]))        # a
```

The sums are .6 for `a`, 1.4 for `b` and 1.0 for `c`. The largest single numbers are .6 for `a`, .5 for `b` and .5 for `c`, so `a` wins.

## When to use it

- Use it when you want one very sure system to be able to win, and you can test this on your own data.
- **Do not use it as your first choice** (use [`ConfusionNetworkCombination`](ConfusionNetworkCombination.md)): in a simulation it made many more errors.

**Label: alternative.** Higher error (simulation): In a simulation, `MaxPosteriorCombination` had higher error than `ConfusionNetworkCombination()` ([planned comparisons](../benchmark.md#planned-comparisons)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

The parameters are those of [ConfusionNetworkCombination](ConfusionNetworkCombination.md#parameters). The voter is `pyrover.cn.MaxPosteriorVoter`.

## Algorithm

`MaxPosteriorCombination` is [ConfusionNetworkCombination](ConfusionNetworkCombination.md) with another vote: the word with the largest single posterior wins, not the word with the largest sum. One sure system can win against several systems that are less sure.

Original to pyrover. Hoffmeister et al. 2006 (`hoffmeister2006`, Eq. 3) add the posteriors.

The input, the alignment and the times are those of [ConfusionNetworkCombination](ConfusionNetworkCombination.md). The score of a word `w` in a bin, with `p_l(w)` the posterior of `w` in the bin of source `l` (0 when absent), `lambda_l` the weight of the source, and `L` the sum of all weights:

```
score(w) = max over l of lambda_l * p_l(w)  /  L
```

Ties go, in order, to the larger summed weight of the sources whose bin holds the word, and to the earlier source in the merge order.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `MaxPosteriorCombination` against `ConfusionNetworkCombination` in the rows "equal error rates, share 0.5". All other rows and comparisons are exploratory.

The form of the posteriors is a choice of this study, and the size of the difference depends on it. The best word of each bin is the word of the source. The share is the part of the bins with a wrong word in which the other word is the right one.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates, share 0.5 | `MaxPosteriorCombination` | word error rate | 9.74 [9.58, 9.89] | +7.269 [+7.140, +7.402] to `ConfusionNetworkCombination` | -2.105 [-2.286, -1.930] |
| equal error rates, share 0.5 | `ConfusionNetworkCombination` | word error rate | 2.47 [2.38, 2.56] | - | -9.374 [-9.528, -9.221] |
| equal error rates, share 0.5 | best source | word error rate | 11.84 [11.68, 11.98] | +9.374 [+9.221, +9.528] to `ConfusionNetworkCombination` | - |
| equal error rates, share 0.0 | `MaxPosteriorCombination` | word error rate | 9.72 [9.56, 9.88] | +7.191 [+7.055, +7.325] to `ConfusionNetworkCombination` | -2.120 [-2.305, -1.943] |
| equal error rates, share 0.0 | `ConfusionNetworkCombination` | word error rate | 2.53 [2.44, 2.62] | - | -9.311 [-9.464, -9.161] |
| equal error rates, share 0.0 | best source | word error rate | 11.84 [11.68, 11.98] | +9.311 [+9.161, +9.464] to `ConfusionNetworkCombination` | - |
| equal error rates, share 1.0 | `MaxPosteriorCombination` | word error rate | 9.76 [9.60, 9.92] | +7.336 [+7.203, +7.470] to `ConfusionNetworkCombination` | -2.085 [-2.267, -1.912] |
| equal error rates, share 1.0 | `ConfusionNetworkCombination` | word error rate | 2.42 [2.33, 2.51] | - | -9.421 [-9.573, -9.270] |
| equal error rates, share 1.0 | best source | word error rate | 11.84 [11.68, 11.98] | +9.421 [+9.270, +9.573] to `ConfusionNetworkCombination` | - |
| one good source, share 0.5 | `MaxPosteriorCombination` | word error rate | 9.54 [9.38, 9.70] | +5.988 [+5.808, +6.169] to `ConfusionNetworkCombination` | +1.866 [+1.591, +2.112] |
| one good source, share 0.5 | `ConfusionNetworkCombination` | word error rate | 3.55 [3.44, 3.66] | - | -4.122 [-4.279, -3.968] |
| one good source, share 0.5 | best source | word error rate | 7.67 [7.47, 7.87] | +4.122 [+3.968, +4.279] to `ConfusionNetworkCombination` | - |
| one good source, share 0.0 | `MaxPosteriorCombination` | word error rate | 9.54 [9.38, 9.71] | +5.726 [+5.534, +5.924] to `ConfusionNetworkCombination` | +1.869 [+1.586, +2.123] |
| one good source, share 0.0 | `ConfusionNetworkCombination` | word error rate | 3.81 [3.70, 3.93] | - | -3.857 [-4.015, -3.701] |
| one good source, share 0.0 | best source | word error rate | 7.67 [7.47, 7.87] | +3.857 [+3.701, +4.015] to `ConfusionNetworkCombination` | - |
| one good source, share 1.0 | `MaxPosteriorCombination` | word error rate | 9.53 [9.38, 9.70] | +6.502 [+6.336, +6.671] to `ConfusionNetworkCombination` | +1.863 [+1.597, +2.105] |
| one good source, share 1.0 | `ConfusionNetworkCombination` | word error rate | 3.03 [2.94, 3.12] | - | -4.639 [-4.814, -4.477] |
| one good source, share 1.0 | best source | word error rate | 7.67 [7.47, 7.87] | +4.639 [+4.477, +4.814] to `ConfusionNetworkCombination` | - |
| two noise sources, share 0.5 | `MaxPosteriorCombination` | word error rate | 13.72 [13.56, 13.88] | +10.388 [+10.228, +10.550] to `ConfusionNetworkCombination` | -2.015 [-2.283, -1.743] |
| two noise sources, share 0.5 | `ConfusionNetworkCombination` | word error rate | 3.34 [3.22, 3.46] | - | -12.403 [-12.616, -12.197] |
| two noise sources, share 0.5 | best source | word error rate | 15.74 [15.51, 15.97] | +12.403 [+12.197, +12.616] to `ConfusionNetworkCombination` | - |
| two noise sources, share 0.0 | `MaxPosteriorCombination` | word error rate | 13.72 [13.57, 13.87] | +10.226 [+10.071, +10.384] to `ConfusionNetworkCombination` | -2.015 [-2.280, -1.746] |
| two noise sources, share 0.0 | `ConfusionNetworkCombination` | word error rate | 3.50 [3.38, 3.62] | - | -12.241 [-12.446, -12.040] |
| two noise sources, share 0.0 | best source | word error rate | 15.74 [15.51, 15.97] | +12.241 [+12.040, +12.446] to `ConfusionNetworkCombination` | - |
| two noise sources, share 1.0 | `MaxPosteriorCombination` | word error rate | 13.74 [13.58, 13.89] | +10.479 [+10.311, +10.646] to `ConfusionNetworkCombination` | -2.000 [-2.265, -1.730] |
| two noise sources, share 1.0 | `ConfusionNetworkCombination` | word error rate | 3.26 [3.15, 3.37] | - | -12.479 [-12.696, -12.272] |
| two noise sources, share 1.0 | best source | word error rate | 15.74 [15.51, 15.97] | +12.479 [+12.272, +12.696] to `ConfusionNetworkCombination` | - |

On simulated data, `MaxPosteriorCombination` had 7.269 points more errors than `ConfusionNetworkCombination()` [+7.140, +7.402], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `MaxPosteriorCombination` is higher. This is a main comparison of the planned runs.

![Lowest word error rate by point value with posteriors on simulated data, share 0.5: ConfusionNetworkCombination on equal, ConfusionNetworkCombination on one good and ConfusionNetworkCombination on two noise.](../img/sim-posterior.png)

`docs/img/plot_results.py` makes this figure from `docs/data/simulations.json`.

## Limits

- The scores of the words of a bin do not add to 1, and the score is the confidence of the output token.
- With texts as sources, every posterior is 1. All words of a bin then tie when the source weights are equal, and the summed weight decides: the output is that of `ConfusionNetworkCombination`.
- The [limits](ConfusionNetworkCombination.md#limits) of `ConfusionNetworkCombination` apply.
- The measurements of this class are on simulated data only.

## Source

Key `original`: original to pyrover. See [sources](../sources.md).

---
[← ConfusionNetworkCombination](ConfusionNetworkCombination.md) · [Home](../index.md) · [NBestROVER →](NBestROVER.md)
