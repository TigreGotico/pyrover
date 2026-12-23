# MaxPosteriorCombination

`MaxPosteriorCombination` is [ConfusionNetworkCombination](ConfusionNetworkCombination.md) with another vote: the word with the largest single posterior wins, not the word with the largest sum. One sure system can win against several systems that are less sure.

Original to pyrover. Hoffmeister et al. 2006 (`hoffmeister2006`, Eq. 3) add the posteriors.

## Algorithm

The input, the alignment and the times are those of [ConfusionNetworkCombination](ConfusionNetworkCombination.md). The score of a word `w` in a bin, with `p_l(w)` the posterior of `w` in the bin of source `l` (0 when absent), `lambda_l` the weight of the source, and `L` the sum of all weights:

```
score(w) = max over l of lambda_l * p_l(w)  /  L
```

Ties go, in order, to the larger summed weight of the sources whose bin holds the word, and to the earlier source in the merge order.

## Parameters

The parameters are those of [ConfusionNetworkCombination](ConfusionNetworkCombination.md#parameters). The voter is `pyrover.cn.MaxPosteriorVoter`.

## Example

```python
from pyrover import ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination

sure = ConfusionNetwork.of([{"a": 0.6, "b": 0.4}])
other = ConfusionNetwork.of([{"b": 0.5, "c": 0.5}])
print(ConfusionNetworkCombination()([sure, other, other]))    # b
print(MaxPosteriorCombination()([sure, other, other]))        # a
```

The sums are .6 for `a`, 1.4 for `b` and 1.0 for `c`. The largest posteriors are .6, .5 and .5.

## Limits

- The scores of the words of a bin do not add to 1, and the score is the confidence of the output token.
- With texts as sources, every posterior is 1. All words of a bin then tie when the source weights are equal, and the summed weight decides: the output is that of `ConfusionNetworkCombination`.
- The [limits](ConfusionNetworkCombination.md#limits) of `ConfusionNetworkCombination` apply. pyrover has no measurement of this vote.

## Source

Key `original`: original to pyrover. See [sources](../sources.md).
