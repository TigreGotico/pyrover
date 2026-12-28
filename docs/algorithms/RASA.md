# RASA

**In short.** Several people answer many questions. The class learns, without the right answers, whose answers are usually near the group, and trusts those people more. For each question it then gives back one person's answer. You supply a function that turns a text into numbers.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

Worker w3 is careless. The second item has two answers, and the one of w3 comes first.

```python
from pyrover import RASA, Hypothesis, SequenceMajorityVoting

def item(*pairs):
    return [Hypothesis.of(text, source=worker) for worker, text in (p.split(":") for p in pairs)]

def letters(hypothesis):
    text = " ".join(t.value for t in hypothesis.tokens)
    return [text.count(c) for c in " abcdefghijklmnopqrstuvwxyz"]

items = [
    item("w1:the red cup", "w2:the red cup", "w3:a bad cap"),
    item("w3:he said dawn", "w1:we sat down"),
]
rasa = RASA(letters, by="source").fit(items)
print(rasa(items[1]))                              # we sat down
print(SequenceMajorityVoting(letters)(items[1]))   # he said dawn
```

The class learned from both items that w1 is more reliable than w3, so it takes the answer of w1. A choice by the plain average takes the answer of w3, and so does plain `ROVER()`, which gives a tie to the first source.

## When to use it

- Use it when the same workers or systems answer many items, and you can compare their answers as lists of numbers.
- Do not use it when you combine transcripts with a function that only counts pairs of neighbouring letters: it had more errors than `ROVER()` on three of four splits ([embedding classes](../domains/crowd.md#embedding-classes)). Use [ROVER](ROVER.md).
- Do not use it when you cannot check the result: one source can take over and decide alone (see [the iteration collapses](#the-iteration-collapses)).
- Do not use it when you have only one item (use [SequenceMajorityVoting](SequenceMajorityVoting.md)).

**Label: alternative.** Higher error (exploratory): On crowd transcripts, with character pairs as the embedding, `RASA` had more errors than `ROVER()` on three of four splits and fewer on none ([embedding classes](../domains/crowd.md#embedding-classes)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## About the example

With two answers, neither one has a majority, and the cosine to the plain mean is higher for the longer vector. The reliabilities come from both items.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `embed` | required | `embed(hypothesis)` gives a sequence of finite numbers. All vectors of one item must have the same length, else `ValueError`. |
| `reliabilities` | `None` | One number greater than 0 for each source. With `by="source"`, a mapping from a source name to a number. With `None`, call `fit` before `combine`. |
| `by` | `"index"` | `"index"`: the key of a source is its index in the list of the caller, and every item has the same number of sources. `"source"`: the key is `Hypothesis.source`. |
| `default` | `None` | With `by="source"`, the reliability of a name that `reliabilities` lacks. `fit` sets it. With `None`, such a name raises `ValueError`. |
| `alpha` | 0.05 | The significance level of the quantile, between 0 and 1. |
| `max_iter` | 1000 | The largest number of rounds. An integer of at least 1. |
| `tol` | 1e-7 | The summed squared change that stops the loop. A finite number of at least 0. |
| `floor` | 1e-5 | The smallest sum of squared distances of a source. A number greater than 0. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

The class takes no `weights`: "the reliabilities are the weights".

### Crowd answers need `by="source"`

The paper estimates one reliability for each worker, so crowd answers need `by="source"`. Items may then have different numbers of sources. Two sources of one item with the same name raise `ValueError`.

### A worker that the fit did not see

The paper has no rule for such a worker. `default` is a choice of pyrover: the equation of beta for one source that gave all the answers of the fit. It has the same role as the pooled accuracy of [BayesROVER](BayesROVER.md#worker-key).

### The scale of `tol` and `floor`

`tol` and `floor` are squared distances, so their effect depends on the scale of the embedding. The defaults fit vectors with a length of about 1.

## Algorithm

`RASA` (Reliability Aware Sequence Aggregation) returns the source whose embedding is closest to a weighted mean embedding. The weight of a source is its reliability. The class learns the reliabilities from many items, without references. The caller gives the embedding function. The class builds no network and changes no word.

| Term | Meaning |
| :--- | :--- |
| source | one output that takes part in the vote ([glossary](../concepts.md#glossary)) |
| embedding | a list of numbers that stands for a text |
| cosine similarity | a number for two lists, which is high when they point the same way |
| reliability | the weight of a source in the average |
| quantile of the chi-square distribution | a number from a standard statistics table |

### What the paper says

Li and Fukumoto (2019), section 3.3, p. 26: "Both SMV and SMS do not consider the worker reliability." SMV is [SequenceMajorityVoting](SequenceMajorityVoting.md) and SMS is [SequenceMaximumSimilarity](SequenceMaximumSimilarity.md).

The steps are (pp. 26 and 27):

1. Encode the answers.
2. Estimate "the embeddings of the true answers considering worker reliability".
3. For each question, extract "a worker answer which is most similar with the embeddings of the estimated true answer".

P. 27: "We define the worker reliability as β. The method iteratively estimates β_k and ê_i until convergence". The equations, read from the page image:

```
beta_k  = chi2_(alpha/2, |V_k|) / sum over the questions i of worker k of ( e(a_i^k) - e_hat_i )^2
e_hat_i = sum_k beta_k * e(a_i^k) / sum_k beta_k
```

- a_i^k is the answer of worker k to question i, e is the encoder, and |V_k| is the number of answers of worker k.
- The square is the squared Euclidean distance of two vectors.

P. 27: "the significance level α is set as 0.05 empirically. We initialize ê_i by using the SMV approach."

## Steps in pyrover

`fit(hyps_list)` takes one list of sources for each item. It needs no references.

1. `embed` maps each source of each item to a vector. The tokenizer and the normalizer run first.
2. The first estimate of each item is the mean of its vectors.
3. The reliability of each source is the equation of beta. The sum of the squared distances is at least `floor`.
4. The estimate of each item is the mean of its vectors, weighted by the reliabilities.
5. Steps 3 and 4 repeat. They stop when the squared change of the estimates, summed over all items, is at most `tol`, or after `max_iter` rounds. This is the stop rule of the code of the authors.

`combine` computes the weighted mean of one item with the learned reliabilities, and the score of a source is the cosine between its vector and that mean. For an item of the fit, this is the last estimate.

The sums use `math.fsum`, so the order of the items and of the sources does not change the reliabilities.

### What `fit` sets

`fit` returns the object, and a second `fit` replaces the values.

| Attribute | Value after `fit` |
| :--- | :--- |
| `reliabilities` | the values |
| `iterations` | the number of rounds |
| `converged` | `True` when the loop stopped because of `tol` |

### Rare cases

- An item with one answer counts in |V_k| and adds the distance 0. The paper has no rule for it.
- A zero vector has the cosine 0.0 with every vector.
- Ties go to the source with the higher `Hypothesis.weight`, then to the first source in the order of the caller. The `weight` has no other effect.

## The iteration collapses

One source can take over and decide alone each item that it answered. A small `max_iter` stops the loop before that. This is another method than the "until convergence" of the paper.

### Why it happens

1. An estimate moves toward the source with the highest reliability.
2. The distance of that source then gets smaller, so its reliability gets larger.
3. The estimate moves again.

Without a floor, the distance goes to 0 and the reliability has no bound. The paper does not mention this.

### The floor

pyrover uses the floor of Crowd-Kit, 1e-5, on the sum of the squares. A worker with the distance 0 then has the reliability quantile / `floor`, which is about 5e5 for one answer.

The code of the authors has no floor: its limits are the stop rule and 1,000 rounds. It has a rule for one case only: when the signed sum of all the differences of a worker is 0, the reliability of the worker is 1. Two kinds of worker are such a case:

- a worker whose answers equal the estimates;
- a worker whose differences cancel, at any distance.

pyrover does not have this rule.

### Example of a collapse

Question 1 has the answers (1, 0) of w1, (0.8, 0.6) of w2 and (0, 1) of w3. Question 2 has (0, 1) of w1 and (0.6, 0.8) of w2.

```python
from pyrover import RASA, Hypothesis

vectors = {"a": (1, 0), "b": (0.8, 0.6), "c": (0, 1), "d": (0.6, 0.8)}
answers = [{"w1": "a", "w2": "b", "w3": "c"}, {"w1": "c", "w2": "d"}]
items = [[Hypothesis.of(text, source=worker) for worker, text in answer.items()] for answer in answers]
for max_iter in (1, 2, 3, 1000):
    rasa = RASA(lambda h: vectors[h.tokens[0].value], by="source", max_iter=max_iter).fit(items)
    print(rasa.iterations, rasa.converged, [round(r, 2) for r in rasa.reliabilities.values()])
# 1 False [13.55, 51.08, 8.7]
# 2 False [12.21, 295.52, 6.56]
# 3 False [9.77, 7905.35, 6.3]
# 5 True [9.22, 737775.89, 6.28]
```

By hand for round 1:

- The means are (0.6, 0.5333) and (0.3, 0.9).
- The summed squared distances are 0.5444 for w1, 0.1444 for w2 and 0.5778 for w3.
- The quantile is 7.3778 for the two answers of w1 and w2, and 5.0239 for the one answer of w3.

The last value of w2 is 7.3778 / 1e-5. At that point w2 decides alone each item that it answered.

## The tail of the quantile

At the same mean distance, the large quantile gives a worker with few answers a higher reliability than a worker with many. pyrover uses it, because the code of the authors does.

The paper writes chi2_(alpha/2, |V_k|) and does not say which tail it means. The code of the authors has `chi2.isf(q=0.025, df=nw)`: the number that a chi-square variable exceeds with the probability alpha/2. This is the large quantile.

### CATD uses the small quantile

The paper adapts CATD (Li et al. 2014), and CATD uses the small quantile. Its Eq. 7 (p. 430) has the same form. Table 5 (p. 429) gives the upper bound 3.9498 for 2 claims with the variance 0.1. That is 2 * 0.1 / 0.0506, and 0.0506 is the 0.025 quantile.

CATD does this to lower the weight of a source with few claims: such a source "may have a real variance that is much bigger than the sample variance, and therefore, should not be assigned a high weight" (p. 430).

### The two quantiles compared

The large quantile does the opposite. The table has the quantile for one answer, which is the reliability at a mean squared distance of 1:

| Answers n | Large quantile / n (pyrover, code of the authors) | Small quantile / n (CATD) |
| ---: | ---: | ---: |
| 1 | 5.02 | 0.00098 |
| 2 | 3.69 | 0.025 |
| 10 | 2.05 | 0.32 |
| 100 | 1.30 | 0.74 |

At the same mean distance, a worker with one answer has 3.9 times the reliability of a worker with 100 answers. With the small quantile it has 0.0013 times.

When all sources answer the same number of items, the two quantiles give the same choices, except for the effect of `floor`.

### Example of the large quantile

In this example, x and y agree on item 1, and n gave only one answer. x and y disagree on three other items.

```python
from pyrover import RASA, Hypothesis, SequenceMajorityVoting

vectors = {"yes": (1, 0), "no": (0, 1), "left": (2, 0), "right": (0, 2)}
embed = lambda h: vectors[h.tokens[0].value]
answers = [{"x": "yes", "y": "yes", "n": "no"}] + [{"x": "left", "y": "right"}] * 3
items = [[Hypothesis.of(text, source=worker) for worker, text in answer.items()] for answer in answers]
rasa = RASA(embed, by="source", max_iter=1).fit(items)
print({w: round(r, 2) for w, r in rasa.reliabilities.items()})   # {'n': 5.65, 'x': 1.79, 'y': 1.79}
print(rasa(items[0]), SequenceMajorityVoting(embed)(items[0]))   # no yes
```

One round is enough for n to win against two workers that agree. With the small quantile, the reliabilities of the same round are 0.0011 for n and 0.078 for x and y, and the output is "yes".

## Results

The class has a higher pooled word error rate than `ROVER()` on three of the four splits of CrowdSpeech, by +0.62 to +1.27 points. On dev-other the difference is +0.34, and its interval holds 0. The embedding is counts of character pairs, with `by="source"`. A neural encoder is not measured. The tables are in [Embedding classes](../domains/crowd.md#embedding-classes).

| Split | Pooled rate against `ROVER()`, 95 % interval | Pooled rate against `SequenceMajorityVoting`, 95 % interval |
| :--- | :--- | :--- |
| dev-clean | higher, above 0 | higher, holds 0 |
| dev-other | higher, holds 0 | higher, holds 0 |
| test-clean | higher, above 0 | higher, above 0 |
| test-other | higher, above 0 | higher, above 0 |

[SequenceMajorityVoting](SequenceMajorityVoting.md) is the same choice with equal reliabilities.

The mean over recordings gives the same order on three splits. On dev-other the mean of the class is lower: 13.67 against 13.69 for `ROVER()` and 13.92 for `SequenceMajorityVoting`. No interval of the mean is computed.

## Limits

- The estimate starts from the plain mean, so a group of weak sources that agree can get high reliabilities. The paper says it (p. 27): "RASA thus may strengthen the answer by a low-quality worker."
- In an item with one collapsed source, the output is the answer of that source. Read `reliabilities`: a value near quantile / `floor` is a collapsed source.
- `fit` drops a coordinate only when it is 0 in every vector of the item. The time grows with the coordinates that are left and with the number of rounds, so a dense encoder is slow.
- The fits of CrowdSpeech need [108 to 153 rounds](../domains/crowd.md#embedding-classes).
- A worker with few answers collapses with little evidence, because few distances have to get small.
- The quality of the choice depends on the embedding function. The class has none, and `combine` calls it again for the items of the fit.
- The reliability belongs to a worker, not to one answer. [HRRASA](HRRASA.md) adds a second reliability for each answer inside its item.

## Source

Key `li2019`: Li and Fukumoto 2019, section 3.3, pp. 26 and 27, and the code of the authors for the quantile and the stop rule. Key `li2014`: Li et al. 2014, Eq. 5 and Table 5 (p. 429) and Eq. 7 (p. 430). Key `crowdkit_rasa`: Crowd-Kit, for the floor. pyrover copies no code from either program. See [sources](../sources.md).

---
[← SequenceMaximumSimilarity](SequenceMaximumSimilarity.md) · [Home](../index.md) · [HRRASA →](HRRASA.md)
