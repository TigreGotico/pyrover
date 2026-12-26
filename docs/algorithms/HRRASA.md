# HRRASA

**In short.** Several people answer many questions. The class learns, without the right answers, which people are usually near the group. It also looks at each question alone: an answer that resembles the other answers of the same question counts more. For each question it gives back one person's answer.

New to this? Read [Trust some sources more](../guide/weights.md) first, then [RASA](RASA.md). This class adds one step to `RASA`.

## Example

```python
import math
from pyrover import HRRASA, RASA, Hypothesis

def item(*texts):
    return [Hypothesis.of(text, source=worker) for worker, text in zip(("w1", "w2", "w3"), texts)]

def letters(hypothesis):
    text = " ".join(t.value for t in hypothesis.tokens)
    counts = [text.count(c) for c in "abcdefghijklmnopqrstuvwxyz"]
    length = math.hypot(*counts)
    return [n / length for n in counts]

items = [
    item("the red cup", "the red cup", "a red cap"),
    item("cloths door", "close the door", "close the door"),
    item("a cold warning", "a cold morning", "a cold warning"),
]
rasa = RASA(letters, by="source").fit(items)
hrrasa = HRRASA(letters, by="source").fit(items)
print(rasa(items[1]))     # cloths door
print(hrrasa(items[1]))   # close the door
```

`letters` turns a text into numbers: how often it has each letter, scaled to the length 1.

`RASA` learned to trust w1 most, and takes the answer of w1. In the second item, w2 and w3 agree with each other and w1 stands alone. `HRRASA` sees that, and learns to trust w2 most.

## When to use it

- Use it when the same workers or systems answer many items, and you can compare their answers as lists of numbers.
- Use it in place of [RASA](RASA.md) when you want an answer that resembles its neighbours to count more.
- Do not use it when you cannot check the result: one source can take over and decide alone, as in `RASA` (see [Limits](#limits)).
- Do not use it when you want a vote on each word (use [OneCoinROVER](OneCoinROVER.md)): this class gives back one whole answer.

**Label: alternative.** No difference shown: This class is not measured: no run compares it with `RASA` or with `ROVER()`, so there is no interval. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `embedding_share` | 0.5 | The share of the embedding in the local reliability, from 0 to 1. It is lambda_emb of the paper. The word similarity has the rest, lambda_seq. |
| `similarity` | `pyrover.metrics.gleu` | `similarity(a, b)` compares two lists of token values and gives a number from 0 to 1. |

All other parameters are those of [RASA](RASA.md#parameters): `embed`, `reliabilities`, `by`, `default`, `alpha`, `max_iter`, `tol`, `floor` and the tokenizer group. So are the attributes that `fit` sets. The class takes no `weights`: "the reliabilities are the weights".

`embed` must give vectors of about the length 1: see [the length of the vectors](#the-length-of-the-vectors).

## Algorithm

HRRASA (Hybrid Reliability and Representation Aware Sequence Aggregation) is the method of Li (2020), section 2.3. It is "hybrid" in two ways:

- **Two reliabilities.** The global one, beta, belongs to a worker. The local one, gamma, belongs to one answer inside its question.
- **Two representations.** The local one compares the answers as embeddings and as words.

### The local reliability

For the answer of worker k to question i, with the embedding e_i^k, the text a_i^k, and the workers U_i of the question:

```
gamma_emb = mean over the other workers k' of exp( -|e_i^k - e_i^k'|^2 / (|e_i^k|^2 * |e_i^k'|^2) )   (Eq. 4)
gamma_seq = mean over the other workers k' of sim_seq(a_i^k, a_i^k')                                  (Eq. 6)
gamma     = lambda_emb * gamma_emb + lambda_seq * gamma_seq                                           (Eq. 5)
```

The paper sets both shares to 0.5 and uses GLEU for sim_seq. It allows "any similarity measure on two text sequences, e.g., GLEU and METEOR".

[`gleu`](../metrics.md#gleu) is the score of Wu et al. (2016): the runs of 1 to 4 words that two texts share, as a part of the runs of the longer text.

### The fit

The first estimate of each question is the mean of its embeddings (Eq. 2). Then these two steps repeat (Eq. 3):

```
beta_k  = chi2_(alpha/2, |V_k|) / sum over the questions i of worker k of ( |e_i^k - e_hat_i|^2 / gamma_i^k )
e_hat_i = sum_k gamma_i^k * beta_k * e_i^k / sum_k gamma_i^k * beta_k
```

With each gamma at 1, these are the equations of `RASA`. The gammas do not change during the fit.

### The choice

The answer with the highest score wins (Eq. 7). `Selection.scores` holds the scores:

```
s_i^k = beta_k * exp( -|e_i^k - e_hat_i|^2 / (|e_i^k|^2 * |e_hat_i|^2) ) + gamma_i^k
```

`RASA` takes the answer with the highest cosine to the estimate, and beta is not in that score. Here beta is a factor, so a worker with a high beta wins more easily.

## One round by hand

Question 1 has the answers (1, 0) of w1, (0.8, 0.6) of w2 and (0, 1) of w3. Question 2 has (0, 1) of w1 and (0.6, 0.8) of w2. The words are all different, so `embedding_share=1` leaves them out.

```python
vectors = {"a": (1, 0), "b": (0.8, 0.6), "c": (0, 1), "d": (0.6, 0.8)}
answers = [{"w1": "a", "w2": "b", "w3": "c"}, {"w1": "c", "w2": "d"}]
rows = [[Hypothesis.of(text, source=worker) for worker, text in answer.items()] for answer in answers]
one = HRRASA(lambda h: vectors[h.tokens[0].value], by="source", embedding_share=1, max_iter=1).fit(rows)
print({w: round(r, 2) for w, r in one.reliabilities.items()})   # {'w1': 5.89, 'w2': 32.28, 'w3': 2.54}
```

- The squared distances in question 1 are 0.4 for w1 and w2, 2 for w1 and w3, and 0.8 for w2 and w3. In question 2 the distance is 0.4.
- gamma in question 1 is (e^-0.4 + e^-2) / 2 = 0.403 for w1, 0.560 for w2 and 0.292 for w3. In question 2 it is e^-0.4 = 0.670 for both.
- The means are (0.6, 0.533) and (0.3, 0.9). The squared distances to them are 0.444 and 0.1 for w1.
- beta of w1 is 7.378 / (0.444 / 0.403 + 0.1 / 0.670) = 5.89.

`RASA` gives 13.55, 51.08 and 8.7 in the same round. w3, which is far from the others, loses the most.

## The length of the vectors

The exponential of the paper is not free of scale. The squared distance grows with the square of the length, and its divisor grows with the fourth power. So long vectors make all exponentials almost 1, and the local reliability no longer tells the answers apart.

```python
for size in (1, 10):
    long = HRRASA(lambda h: [size * x for x in vectors[h.tokens[0].value]], [1, 1, 1])
    print([round(s, 2) for s in long.combine(["a", "b", "c"]).scores])
# [0.81, 1.25, 0.51]
# [1.49, 1.5, 1.48]
```

Divide each vector by its length when your encoder does not do it.

## Choices of pyrover

The paper has no rule for these cases:

- **One answer.** Eq. 4 and 6 divide by the number of other workers, which is 0 here. The local reliability is 1.
- **No resemblance.** gamma is at least `floor`, because Eq. 3 divides by it.
- **A zero vector.** The exponential is 1 for two equal vectors, and 0 for a zero vector and another vector.
- **Two empty texts.** Their GLEU is 1.
- **The tail of the quantile, the floor of the distances and the stop rule.** They are those of `RASA`: see [the tail](RASA.md#the-tail-of-the-quantile) and [the floor](RASA.md#the-floor).
- **Ties.** They go to the source with the higher `Hypothesis.weight`, then to the first source in the order of the caller.

### The code of Crowd-Kit

Crowd-Kit has a class with the same name (key `crowdkit_hrrasa`). It differs from the paper in these points, and pyrover follows the paper:

- It scores an answer by the cosine distance to the estimate, not by Eq. 7.
- Its first estimate is the mean weighted by the local reliability. The paper starts from the plain mean (Eq. 2).
- It leaves the questions with one answer out of the fit.
- It splits only one of the two texts into words for GLEU. The other stays a string, so its runs are runs of characters, and two equal texts can have the score 0.

## Limits

- **One source can take over.** The iteration has the same weakness as that of `RASA`: see [the iteration collapses](RASA.md#the-iteration-collapses).
- **The first example is such a case.** After the fit, w2 has the reliability 934840 and decides all three items alone. In the third item it wins against two workers that agree.
- **The cost.** The local reliability compares all pairs of answers of an item, once for the fit and again for each `combine`.
- **Translations.** The paper reports a higher GLEU than for `RASA` on its three sets of translations (Tables 3 and 4).
- **Transcripts.** Pavlichenko et al. (2021) report a higher mean error than for ROVER on all four sets: see [Crowd transcripts](../domains/crowd.md).

## Source

Key `li2020`: Li 2020, section 2.3, Eq. 2 to 7. Key `wu2016`: Wu et al. 2016, p. 8, for GLEU. Key `crowdkit_hrrasa`: Crowd-Kit, for the comparison. pyrover copies no code from it. See [sources](../sources.md).

---
[← RASA](RASA.md) · [Home](../index.md) · [HybridSelect →](HybridSelect.md)
