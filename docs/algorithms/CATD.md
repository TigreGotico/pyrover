# CATD

**Label: alternative.** No difference shown: This class is not measured: no run compares it with `OneCoinROVER`, so there is no interval. [The three labels](../labels.md).

`CATD` (Confidence-Aware Truth Discovery) is a ROVER whose sources vote with learned weights. The class learns the weights from many items, without references. The weight of a source grows when the source is close to the others, and it is small when the source gave few answers. The paper calls this the "long-tail phenomenon": most sources give very few answers.

## Algorithm

The paper is Li et al. (2014), key `li2014`. An entity has one truth, and each source can make one claim about it. In pyrover, an entity is a slot of the network, and a claim is the key of the source in the slot. The null candidate is a key too.

**Truth** (section 3.2.1, p. 428, Eq. 1): the weighted mean of the claims.

```
x*_n = sum over the sources s of entity n of w_s * x_n^s  /  sum of w_s
```

**Weight** (section 3.2.2, p. 430, Eq. 7): |N_s| is the number of claims of source s, and x*(0) is the initial truth.

```
w_s is proportional to  chi2_(alpha/2, |N_s|)  /  sum over the claims of s of (x_n^s - x*_n(0))^2
```

chi2_(alpha/2, n) is the value that a chi-square variable with n degrees of freedom stays below with the probability alpha/2. The weight is 1 divided by the upper end of the confidence interval of the error variance (Eq. 5, p. 429). For few claims, this interval is wide. P. 430: "a source's weight is inversely proportional to the upper bound of the (1 − α) confidence interval for its real variance".

**Categories** (section 3.2.4, p. 430): "We propose to represent categorical data using vectors." The vector of a claim has a 1 at the claimed value and a 0 at each other value. The error is "the square of L2-norm" of the difference "between the claim vectors and the initial truth vectors". A key is a category, so pyrover uses this form. The truth of a slot is then one share of the weight for each key, and the key with the largest share is the output.

**Algorithm 1** (p. 430):

1. "Remove outliers in claims".
2. "Initialize truths".
3. "Compute source weights {ws} according to Eq.(7) based on the initial truths".
4. For each entity, update the truth by Eq. 1.

The weights are computed once. P. 430 adds: "To achieve a more accurate result, we can adopt an iterative procedure on both source weights and truth computation. In each iteration, the proposed CATD method improves the variance estimation using the latest truths". The experiments of the paper use it (p. 431).

## Steps in pyrover

`fit(hyps_list)` takes one list of sources for each item. It needs no references.

1. The engine aligns each item, and each slot is an entity. A source that a [MemberGaps](../gaps.md) rule silences has no claim in the slot.
2. The initial truth of a slot is the mean of the vectors, which is the vote share of each key. With `start="mode"` it is the key with the most votes.
3. The weight of each source comes from Eq. 7.
4. With `rounds` above 1, the truths come from Eq. 1 and step 3 runs again.

The weights are divided by their sum, as in the constraint of Eq. 6 (p. 429). `combine` aligns the sources and votes with these weights. The score of a candidate is its share, which is Eq. 1.

These points are choices of pyrover, because the paper does not state them:

- **Outliers.** The paper does not say how to find them. No claim is removed.
- **The initial truth.** The paper names three: "such as the mean, median or mode of the claims" (p. 429). A category has no median. pyrover has the other two, and `"mean"` is the default. In a tie, the mode is the key of the first source.
- **A source with no error.** Eq. 7 divides by 0. pyrover divides by `floor` when the summed squared error is smaller.
- **The number of rounds.** The paper names a limit of the iterations or a threshold, and gives no value. pyrover has the limit. The default is 1, which is Algorithm 1.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `reliabilities` | `None` | One weight greater than 0 for each source. With `by="source"`, a mapping from a source name to a weight. With `None`, call `fit` before `combine`. |
| `by` | `"index"` | `"index"`: the key of a source is its index in the list of the caller, and every item of a fit has the same number of sources. `"source"`: the key is `Hypothesis.source`, and items can have different sources. |
| `alpha` | 0.05 | The significance level, between 0 and 1. The value of the paper (p. 431). |
| `start` | `"mean"` | The initial truth: `"mean"` or `"mode"`. |
| `rounds` | 1 | How many times the weights are computed. An integer of at least 1. |
| `floor` | 1e-5 | The smallest summed squared error of a source. A number greater than 0. |

The other keyword arguments go to [ROVER](ROVER.md). `voter` raises `TypeError`. The class takes no `weights`, in the constructor or in `combine`: "the reliabilities are the weights". The `weight` of a `Hypothesis` has no effect.

After `fit`, `reliabilities` holds the weights: a tuple, or with `by="source"` a dict with sorted names. A name that the fit did not see raises `ValueError` in `combine`. Fit on the items that you vote on, as the paper does. A policy that reads the weight of a candidate, such as `Abstain`, reads the learned weights.

## Example

Worker w3 answered one item. Its error there is no larger than the mean error of w1. In the last item it stands against w1, and it comes first.

```python
from pyrover import CATD, ROVER, Hypothesis

def item(*pairs):
    return [Hypothesis.of(text, source=worker) for worker, text in (p.split(":") for p in pairs)]

items = [item("w1:a", "w2:a", "w3:a", "w4:b")] + [item("w1:a", "w2:a", "w4:b")] * 9
rover = CATD(by="source").fit(items)
print({w: round(r, 4) for w, r in rover.reliabilities.items()})
# {'w1': 0.4468, 'w2': 0.4468, 'w3': 0.0023, 'w4': 0.1041}
last = item("w3:y", "w1:x")
print(ROVER()(last), rover(last))    # y x
```

By hand: item 1 has the shares 3/4 for a and 1/4 for b, so the squared error of a is 1/8, and that of b is 9/8. Each other item has 2/3 and 1/3, with the errors 2/9 and 8/9. The sums are 2.125 for w1 and w2, 0.125 for w3 and 9.125 for w4. The quantile is 3.2470 for 10 answers and 0.00098 for one answer.

## Limits

- **A source with no error.** A source whose answers all stand in unanimous slots has the error 0. With the default `floor`, its weight is then very large, also with one answer. This is the opposite of what the method is for. It occurs when a source has few answers. A larger `floor` prevents it: `floor=1` is about the error of one wrong answer.
- **More rounds.** The truth moves toward the source with the largest weight, so the error of that source gets smaller and its weight larger. With many rounds, one source can decide alone, as in [RASA](RASA.md#the-iteration-collapses).
- **Shared errors.** "we assume that all sources make their claims independently, i.e., they do not copy from each other" (p. 429). Sources that make the same errors get large weights. See [shared errors](../shared-errors.md).
- With `by="index"`, all sources have the same number of slots when no gap rule is set. The quantile is then the same for each source, and only the error counts.
- An alignment error counts as an error of the sources.

[RASA](RASA.md#the-tail-of-the-quantile) adapts this weight to embeddings of whole answers, with the other tail of the quantile. [OneCoinROVER](OneCoinROVER.md) learns one accuracy for each source with a probability model, and `prior` draws a source with few answers to the mean.

## Source

Key `li2014`: Li et al. 2014, sections 3.2.1, 3.2.2 and 3.2.4, Eq. 1 to 7 and Algorithm 1 (pp. 428 to 431). The use on the slots of a network is pyrover's own. See [sources](../sources.md).

---
[← DawidSkeneROVER](DawidSkeneROVER.md) · [Home](../index.md) · [LabelROVER →](LabelROVER.md)
