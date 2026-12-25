# CATD

**In short.** Several people (or programs) answered the same questions, and you do not have the correct answers. This class guesses how reliable each one is from how close it is to the others. It trusts a person less when that person gave only a few answers: one good answer can be luck.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import CATD, ROVER, Hypothesis

def item(**answers):
    return [Hypothesis.of(text, source=worker) for worker, text in answers.items()]

items = [item(ann="a", bob="a", cai="a", dan="b")] + [item(ann="a", bob="a", dan="b")] * 9
model = CATD(by="source").fit(items)

new = item(cai="y", ann="x")
print(ROVER()(new))  # y
print(model(new))    # x
```

Ann and Cai give different answers to the new question, so `ROVER` takes the first one. Both agreed with the majority each time, but Ann answered ten questions and Cai answered one. So this class takes the answer of Ann.

## When to use it

- Use it when many people answered your questions, most of them answered only a few, and you have no correct answers. Pass `by="source"`, so that the class follows each person by name.
- Do not use it when you have correct answers to learn from (use [`BayesROVER`](BayesROVER.md)).
- Do not use it when the sources copy each other or make the same errors (use [`BayesROVER`](BayesROVER.md) with correct answers, or [`ROVER`](ROVER.md)): it then trusts the copies.
- Do not use it on questions outside `fit` when a person has very few answers and no error in them, before you read the [limits](#limits): that person then gets a very large weight.
- When you want a method that pyrover has measured on crowd answers, use [`OneCoinROVER`](OneCoinROVER.md).

**Label: alternative.** No difference shown: This class is not measured: no run compares it with `OneCoinROVER`, so there is no interval. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `reliabilities` | `None` | One weight greater than 0 for each source. With `by="source"`, a mapping from a source name to a weight. With `None`, call `fit` before `combine`. |
| `by` | `"index"` | `"index"`: the key of a source is its index in the list of the caller, and every item of a fit has the same number of sources. `"source"`: the key is `Hypothesis.source`, and items can have different sources. |
| `alpha` | 0.05 | The significance level, at least 1e-6 and less than 1. The value of the paper (p. 431). |
| `start` | `"mean"` | The initial truth: `"mean"` or `"mode"`. |
| `rounds` | 1 | How many times the weights are computed. An integer of at least 1. |
| `floor` | 1e-5 | The smallest summed squared error of a source. A number of at least 1e-100. |

The other keyword arguments go to [ROVER](ROVER.md). `voter` raises `TypeError`.

The class takes no `weights`, in the constructor or in `combine`: "the reliabilities are the weights". The `weight` of a `Hypothesis` has no effect, not even on `order="weight"`.

### The learned weights

After `fit`, `reliabilities` holds the weights: a tuple, or with `by="source"` a dict with sorted names. Fit on the items that you vote on, as the paper does.

- A name that the fit did not see raises `ValueError` in `combine`.
- A policy that reads the weight of a candidate, such as `Abstain`, reads the learned weights.

## Algorithm

`CATD` (Confidence-Aware Truth Discovery) is a ROVER whose sources vote with learned weights. The class learns the weights from many items, without references.

The weight of a source grows when the source is close to the others, and it is small when the source gave few answers. The paper calls this the "long-tail phenomenon": most sources give very few answers.

### The words of the paper

The paper is Li et al. (2014), key `li2014`. An entity has one truth, and each source can make one claim about it. In pyrover, an entity is a [slot](../concepts.md#glossary) of the network, and a claim is the key of the source in the slot. The [null](../concepts.md#glossary) candidate is a key too.

### The truth and the weight

**Truth** (section 3.2.1, p. 428, Eq. 1): the weighted mean of the claims.

```
x*_n = sum over the sources s of entity n of w_s * x_n^s  /  sum of w_s
```

**Weight** (section 3.2.2, p. 430, Eq. 7): |N_s| is the number of claims of source s, and x*(0) is the initial truth.

```
w_s is proportional to  chi2_(alpha/2, |N_s|)  /  sum over the claims of s of (x_n^s - x*_n(0))^2
```

chi2_(alpha/2, n) is the value that a chi-square variable with n degrees of freedom stays below with the probability alpha/2.

The weight is 1 divided by the upper end of the confidence interval of the error variance (Eq. 5, p. 429). For few claims, this interval is wide. P. 430: "a source's weight is inversely proportional to the upper bound of the (1 − α) confidence interval for its real variance".

### Answers are categories

**Categories** (section 3.2.4, p. 430): "We propose to represent categorical data using vectors." The vector of a claim has a 1 at the claimed value and a 0 at each other value. The error is "the square of L2-norm" of the difference "between the claim vectors and the initial truth vectors".

A key is a category, so pyrover uses this form. The truth of a slot is then one share of the weight for each key, and the key with the largest share is the output.

### The order of the steps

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

### Choices of pyrover

The paper does not state these points:

- **Outliers.** The paper does not say how to find them. No claim is removed.
- **The initial truth.** The paper names three: "such as the mean, median or mode of the claims" (p. 429). A category has no median. pyrover has the other two, and `"mean"` is the default.
- **A tie of the mode.** When keys tie for the most votes, the mode is the key of the first source.
- **A source with no error.** Eq. 7 divides by 0. pyrover divides by `floor` when the summed squared error is smaller.
- **The number of rounds.** The paper names a limit of the iterations or a threshold, and gives no value. pyrover has the limit. The default is 1, which is Algorithm 1.

## The example by hand

The learned weights of the example are:

```python
print({w: round(r, 4) for w, r in model.reliabilities.items()})
# {'ann': 0.4468, 'bob': 0.4468, 'cai': 0.0023, 'dan': 0.1041}
```

The squared errors with the initial truth `"mean"`:

| Item | Share of a | Share of b | Error of an "a" | Error of a "b" |
| :--- | ---: | ---: | ---: | ---: |
| item 1 | 3/4 | 1/4 | 1/8 | 9/8 |
| each other item | 2/3 | 1/3 | 2/9 | 8/9 |

The sums are 2.125 for Ann and Bob, 0.125 for Cai and 9.125 for Dan. The quantile is 3.2470 for 10 answers and 0.00098 for one answer.

## Limits

### A source with no error

A source whose answers all stand in unanimous slots has the error 0. With the default `floor`, its weight is then very large, also with one answer. This is the opposite of what the method is for. It occurs when a source has few answers.

- In the items of the fit, with `start="mean"`, such a source changes nothing, because all agree in its slots.
- In other items, it decides. For those, a larger `floor` limits its weight: `floor=1` is about the error of one wrong answer.

### Other limits

- **More rounds.** The truth moves toward the source with the largest weight, so the error of that source gets smaller and its weight larger. With many rounds, one source can decide alone, as in [RASA](RASA.md#the-iteration-collapses).
- **Shared errors.** "we assume that all sources make their claims independently, i.e., they do not copy from each other" (p. 429). Sources that make the same errors get large weights. See [shared errors](../shared-errors.md).
- With `by="index"`, all sources have the same number of slots when no gap rule is set. The quantile is then the same for each source, and only the error counts.
- An alignment error counts as an error of the sources.

### Related classes

- [RASA](RASA.md#the-tail-of-the-quantile) adapts this weight to embeddings of whole answers, with the other tail of the quantile.
- [OneCoinROVER](OneCoinROVER.md) learns one accuracy for each source with a probability model, and `prior` draws a source with few answers to the mean.

## Source

Key `li2014`: Li et al. 2014, sections 3.2.1, 3.2.2 and 3.2.4, Eq. 1 to 7 and Algorithm 1 (pp. 428 to 431). The use on the slots of a network is pyrover's own. See [sources](../sources.md).

---
[← DawidSkeneROVER](DawidSkeneROVER.md) · [Home](../index.md) · [LabelROVER →](LabelROVER.md)
