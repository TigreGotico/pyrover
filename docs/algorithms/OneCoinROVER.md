# OneCoinROVER

**In short.** Several people (or programs) answered the same questions, and you do not have the correct answers. This class guesses how reliable each one is from how often their answers agree. Then it votes, and a reliable one counts for more.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import Hypothesis, ROVER, OneCoinROVER

def item(**answers):
    return [Hypothesis.of(text, source=worker) for worker, text in answers.items()]

items = [item(ann="cat", bob="cat", eve="dog"), item(ann="red", bob="tin", eve="red"),
         item(ann="two", bob="two", eve="ten"), item(ann="yes", bob="yes", eve="no")]
model = OneCoinROVER(by="source").fit(items)

new = item(eve="bus", ann="car", bob="van")
print(ROVER()(new))  # bus
print(model(new))    # car
```

All three answers to the new question differ, so `ROVER` takes the first one. In the four earlier questions, Ann agreed with the others most often, so this class takes her answer. `by="source"` follows each worker by name, also when not all workers answer every question.

## When to use it

- Use it when you have many questions, the same workers or programs answer them, and you have no correct answers. For crowd workers, pass `by="source"`.
- **Do not use it when sources copy each other or share a model** (use [`BayesROVER`](BayesROVER.md) with correct answers, or [`ROVER`](ROVER.md)): it can then trust the weak copies more than the good source.
- Do not use it with fewer than three sources (use [`ROVER`](ROVER.md)).
- Do not use it when you have correct answers to learn from (use [`BayesROVER`](BayesROVER.md)).
- Do not use it for the transcripts of speech recognisers (use [`ROVER`](ROVER.md)): on the six public speech sets it did not beat `ROVER`, and on two it was worse.

**Label: special case.** With one accuracy for each crowd worker, `OneCoinROVER` had fewer errors than `ROVER()` on all four splits (exploratory) ([crowd answers](../domains/crowd.md#worker-keyed-classes)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `accuracies` | `None` | One accuracy for each source. With `None`, call `fit` before `combine`. |
| `labels` | 10 | The number k of labels of a slot. An integer of at least 2. |
| `start` | `"vote"` | The start of EM: `"vote"` or `"moments"` ([the moment start](#the-moment-start)). |
| `max_iter` | 100 | The largest number of rounds. An integer of at least 1. |
| `tol` | 1e-6 | The change of an accuracy that stops the loop. A finite number of at least 0. |

The other keyword arguments go to `ROVER`. The class sets its own voter, so `voter` raises `TypeError`. It takes no `weights`, in the constructor or in `combine`: "the accuracies are the weights".

The default `labels=10` is a choice of pyrover. No source gives it. A small `labels` makes one good source win against two weak sources that agree. A large `labels` makes an agreement strong evidence. See [BayesROVER](BayesROVER.md).

## Algorithm

`OneCoinROVER` is a ROVER whose vote weighs each source by its accuracy. The class learns the accuracies without references. It runs EM on the one-coin model of Zhang et al. (2016) over the [slots](../concepts.md#glossary) of many items.

- **EM** (expectation-maximisation) repeats two steps until nothing changes: guess the true labels from the accuracies, then count the accuracies from those guesses.
- **The one-coin model** (Zhang et al. 2016, Eq. 12, p. 13) has one accuracy p_i for each source, for all keys, as in section 6 of Zhang et al.
- **The model of Dawid and Skene** has a full table of error rates for each observer, for a small set of labels: see [DawidSkeneROVER](DawidSkeneROVER.md).

### The two steps

- E step (Zhang et al., Eq. 14, p. 14): q_jl is proportional to exp( sum_i [ I(z_ij = l) log p_i + I(z_ij != l) log((1 - p_i) / (k - 1)) ] ), and the sum over the k labels is 1.
- M step (Eq. 15, p. 14): p_i = (1/n) sum_j sum_l q_jl I(z_ij = l).

### The start and the order

Dawid and Skene start with the vote shares, "Eq. 3.1" on p. 24, then run the M step first and the E step second, until the result converges (pp. 23 and 24). pyrover follows that order. That is `start="vote"`, the default.

Zhang et al. start with a method of moments: see [the moment start](#the-moment-start).

Dawid and Skene say: "The EM algorithm is only guaranteed to converge to a local maximum" (p. 24). The start from the vote shares is a fixed start, so the result is the same for the same data. Another start can give another result.

### The moment start

`start="moments"` is step (1) and step (2) of Algorithm 2 of Zhang et al. (p. 14). It reads how often each two sources agree. The paper proves the result for this start with enough items (Theorem 6, pp. 14 and 15). With few items, a moment is a noisy number, and the vote can be the better start.

No run compares the two starts.

#### The formula

For two sources a and b (p. 13), n is the number of items:

```
N_ab = (k - 1)/k * (sum_j I(z_aj = z_bj) / n - 1/k)
```

When the sources are independent, N_ab is near (p_a - 1/k)(p_b - 1/k). So three pairs of sources give the size of one factor.

For a source i, a_i and b_i are the two other sources with the largest |N_ab| (p. 13). Eq. 13 is:

```
p_i = 1/k + sign(N_(i a_1)) * sqrt(N_(i a_i) * N_(i b_i) / N_(a_i b_i))
```

Here a_1 is the first partner of source 1, and its own sign is +.

Then:

- Step (2) replaces each p_i by 2/k - p_i when the mean of the p_i is below 1/k.
- Step (3) is EM from these accuracies: an E step first, then the M step.

Example: for 20 items with two answers, sources 1 and 2 agree in 17 items, 1 and 3 in 14, and 2 and 3 in 13. The moments are 0.175, 0.1 and 0.075, and p_1 starts at 1/2 + sqrt(0.175 * 0.1 / 0.075) = 0.983.

#### What the start needs

- three sources;
- a common slot of each two sources;
- for each source, two others that do not agree exactly as often as chance.

`fit` raises `ValueError` without them. In crowd data, two workers often have no common item, and then `fit` raises.

#### Rules that pyrover adds

- The paper takes the case where each worker answers each item. It says that "with proper normalization, the algorithm can be easily adapted" to the other case (p. 13). In pyrover, n is the number of slots where both sources have a cell.
- Eq. 13 has a product under the root that can be negative on real counts. pyrover takes the absolute value, as the proof does (Eq. 76, p. 38).
- With N_(i a_1) = 0, the sign is +. The usual sign(0) = 0 would put p_i at 1/k.
- The start is clipped to [1e-6, 1 - 1e-6], as in step 5 [below](#steps-in-pyrover).
- Equal values of |N_ab| go to the first pair, in the order of the sources, or of the sorted names with `by="source"`.

## Steps in pyrover

A slot of the network is an item. A label is the key of a candidate, and the [null](../concepts.md#glossary) candidate is a label.

1. `fit(hyps_list)` aligns each item with the engine: its tokenizer, normalizer and aligner.
2. Each slot becomes a pattern: the sorted tuple of (source, label number) pairs.
3. The engine counts how often each pattern occurs. EM needs only these counts, so the cost of one round does not grow with the number of slots.
4. The start value of q is the vote share in each pattern. With `start="moments"`, it is the E step on the start accuracies. A label that no source gave starts at 0.
5. One round is an M step, then an E step. After the M step, each accuracy is clipped to [1e-6, 1 - 1e-6].
6. The loop stops when the largest change of an accuracy between two rounds is at most `tol`, or after `max_iter` rounds. The first round has no earlier round, so the loop stops after round 2 at the earliest.
7. The sums over the patterns use `math.fsum`.

Details of the steps:

- **The pattern (step 2).** The label numbers follow the first appearance, in the order of the caller. A source without a cell in the slot has no pair. A `MemberGaps` rule makes a source silent. With `by="source"`, the pair holds the worker name.
- **The clip (step 5)** is a choice of pyrover.
- **A silent source (step 5).** A source that is silent in some slots is divided by the number of slots where it has a cell.
- **The number of labels.** `labels` sets k. A slot has k = max(`labels`, c) labels, with c the number of different labels that the sources gave in it. The k - c labels that nobody gave count in the normalisation of Eq. 14.

### Outcome of a fit

After `fit`, these attributes hold the outcome:

| Attribute | Meaning |
| :--- | :--- |
| `accuracies` | The tuple of the accuracies, in the order of the sources. |
| `iterations` | The number of rounds that ran. |
| `converged` | `True` when the loop stopped because of `tol`. |
| `log_likelihood` | The sum over the slots of log of the sum over the labels of (1/k) times the product of the likelihoods of the sources. The prior is uniform. |

`fit` returns the engine. A second `fit` replaces the accuracies. It raises `ValueError` in these cases:

- With `by="index"`, an item has another number of sources. The error names the index of the item.
- The list is empty.
- A source has no cell in any slot, because its accuracy has no data.

The voter is `pyrover.reliability.ReliabilityVoter`, described in [BayesROVER](BayesROVER.md).

## Worker key

`by="source"` keys the accuracies by the name of a source, `Hypothesis.source`, and not by the index in the list of the caller. Use it when the sources of one item are not the same as in the next item, as in [crowd answers](../domains/crowd.md).

A worker name is the key of the published models: Dawid and Skene (1979) model one error rate for each observer over all patients, and Zhang et al. (2016) model one accuracy for each worker. The parameters `by`, `accuracies`, `default` and `prior` are those of [BayesROVER](BayesROVER.md#worker-key).

### What changes with `by="source"`

- **Items.** The items of a fit may have different numbers of sources, at least one each. Two sources of one item with the same name raise `ValueError`.
- **New workers.** A worker that the table lacks gets `default`. After `fit`, `default` is p of the last M step (see below).
- **Silent workers.** A worker whose cells are all silenced by a `MemberGaps` rule is not in the table.
- **Patterns.** A pattern of a slot is the tuple of the pairs (worker, label) of the workers that have a cell, in the order of the sorted names. The labels are numbered by first appearance in the order of the caller.
- **Cost.** The number of cells of a pattern is the number of workers of the slot, so the cost does not grow with the number of workers of the whole set.

### The prior of a worker

The prior pulls a sparse worker toward the pooled accuracy p in each M step. It is a choice of pyrover.

The accuracy of worker w is (h_w + k p) / (n_w + k) with p = (H + 1) / (N + 2) and k = `prior`, kept in [1e-6, 1 - 1e-6]. In each M step:

- h_w is the sum of q over the slots where worker w has a cell;
- n_w is the number of those slots;
- H and N are the sums over all workers.

With k = 0 it is the M step of the section above. With k = 0 and the same names at every index, the accuracies, `iterations`, `converged` and `log_likelihood` equal those of `by="index"` bit for bit. The sums use `math.fsum`, so the order of the terms does not change them.
- The prior is a choice of pyrover. A sparse worker moves toward p in each M step.

With `by="index"` the class is the class of the sections above, bit for bit.

## A longer example

The training set has 12 items with 3 sources. The second source is the most accurate. The three sources disagree on the test item, so `ROVER` takes the word of the first source. The learned vote takes the word of the second source.

```python
from pyrover import ROVER, OneCoinROVER

items = [["a", "a", "a"]] * 6 + [["a", "a", "b"], ["b", "a", "a"], ["a", "a", "c"],
                                 ["c", "a", "a"], ["a", "b", "a"], ["c", "c", "c"]]

rover = OneCoinROVER().fit(items)
print([round(p, 3) for p in rover.accuracies])    # [0.829, 0.917, 0.829]
print(rover.iterations, rover.converged)          # 8 True
print(ROVER()(["y", "x", "z"]))                   # y
print(rover(["y", "x", "z"]))                     # x
```

## Limit: sources that make the same errors

The model assumes that the sources err independently given the true label. Dawid and Skene state it as an assumption: "The responses given by a single patient to successive clinicians or to repeated questioning by a single clinician are independent, given the true response." (p. 21).

When this is false, EM can rate the weak sources above the good one. Ghahramani and Kim (2003), section 3, p. 5: "Consider several poor classifiers that make highly correlated mistakes and one good classifier. Assuming independence results in performance biased toward majority voting".

Example with invented data: one source is right in 90 percent of the items. Four copies of one weak source are right in 60 percent. The copies always agree, so EM takes their word as the truth.

| Class | Accuracy of the good source | Accuracy of each copy |
| :--- | ---: | ---: |
| `OneCoinROVER` | 0.56 | 0.999999 |
| `BayesROVER`, which counts the accuracies against references | 0.90 | 0.62 |

The test suite asserts the result of `OneCoinROVER`.

Use `OneCoinROVER` only with sources that err on their own. Sources that share a model, a training set or a decoder do not.

## Run on crowd labels

The data is part 1 of NetEaseCrowd, with three choices for each task, and `bench/crowd_labels.py` makes these numbers. The method is in [Run on crowd labels](DawidSkeneROVER.md#run-on-crowd-labels).

The file holds 401,088 answers to 75,763 tasks in 137 task sets. A task set is a group.

| System | Kind | Wrong answers, percent, 95 % interval | Difference to `OneCoinROVER(labels=3)`, 95 % interval | Difference to the mean worker, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| `OneCoinROVER(labels=3)` | comparator | 2.85 [2.03, 3.87] | - | -13.734 [-16.456, -11.363] |
| `OneCoinROVER(labels=10)` | exploratory | 3.15 [2.05, 4.42] | +0.298 [-0.181, +0.894] | -13.436 [-15.591, -11.488] |
| `DawidSkeneROVER` | main | 7.45 [5.65, 10.11] | +4.599 [+3.166, +6.801] | -9.136 [-12.373, -5.407] |
| mean worker | one source | 16.59 [13.90, 19.77] | +13.734 [+11.363, +16.456] | - |

The default, `labels=10`, is an exploratory row: `OneCoinROVER(labels=10)` had 0.298 points more errors than `OneCoinROVER(labels=3)` [-0.181, +0.894]. No difference is shown. This is not proof of equality.

The class differs by design from the one-coin model of crowd-kit: it has a uniform class prior and, with `by="source"`, it pulls each accuracy toward the pooled accuracy. With the default `by="index"`, each accuracy is the plain share.

## Limits

- On the public sets of the [benchmark](../benchmark.md), no interval of this class is below 0 against `ROVER()`. On two of the six sets (MLS and VoxPopuli) the interval is above 0.
- The model assumes errors that are independent given the true label. See [the section above](#limit-sources-that-make-the-same-errors).
- With two sources, the model has two accuracies, but the data shows only how often the sources agree. Many pairs of accuracies fit equally well, and EM returns one of them. Use at least three sources.
- EM finds a local maximum, not always the global one.
- The accuracy is one number for each source. It does not depend on the word, on the position or on the confidence.
- A source that deletes words gets a miss for each deleted word, because the null is a label.
- An alignment error counts as an error of the sources.
- The policies `Abstain`, `Protect` and `Blend` and the agreement of `HybridSelect` count the sources. They do not read the posterior. With the accuracies 0.99 and 0.6 and two different words, `Abstain()` masks the slot although the posterior is 0.98 against 0.01.

## Source

Key `zhang2016`: Zhang, Chen, Zhou and Jordan (2016), section 6, Eq. 12 on p. 13 and Algorithm 2 with Eq. 13 to 15 on p. 14. Key `dawid1979`: Dawid and Skene (1979), pp. 21, 23 and 24. Key `ghahramani2003`: Ghahramani and Kim (2003), section 3, p. 5. See [sources](../sources.md).

---
[← AgreementROVER](AgreementROVER.md) · [Home](../index.md) · [DawidSkeneROVER →](DawidSkeneROVER.md)
