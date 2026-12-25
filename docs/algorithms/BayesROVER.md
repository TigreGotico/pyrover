# BayesROVER

**In short.** `BayesROVER` takes the answers of several sources and gives some sources more say than others. It learns how much from practice items that have the correct answer. A source that was right more often counts for more.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, BayesROVER

dev = [["a", "a", "a"], ["b", "b", "b"], ["c", "c", "x"], ["d", "d", "d"], ["x", "e", "e"],
       ["f", "f", "y"], ["y", "g", "g"], ["h", "h", "h"], ["z", "i", "i"], ["j", "x", "j"]]
references = list("abcdefghij")

rover = BayesROVER().fit(dev, references)
print(rover.accuracies)                 # (0.6666666666666666, 0.8333333333333334, 0.75)
print(ROVER()(["y", "x", "z"]))         # y
print(rover(["y", "x", "z"]))           # x
```

The three sources disagree, so plain `ROVER` takes the word of the first source. `BayesROVER` takes the word of the second source, which was right most often on the practice items.

## When to use it

- Use it when you have items with correct answers, and some sources are clearly better than others.
- Use it when crowd workers give the answers and the workers differ from item to item (see [Worker key](#worker-key)).
- Do not use it when you have no correct answers (use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md)).
- Do not use it when the sources copy the same mistakes from each other: the vote counts each one as separate proof.

**Label: special case.** With one accuracy for each crowd worker, `BayesROVER` had fewer errors than `ROVER()` on three splits (exploratory) ([crowd answers](../domains/crowd.md#worker-keyed-classes)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

The one-coin model has one number for each source: the chance that the source is right. The posterior is the probability of an answer after the class sees the votes. EM is a method that estimates such numbers in repeated rounds. Other words are in the [glossary](../concepts.md#glossary).

`BayesROVER` is a ROVER whose vote weighs each source by its accuracy. The class counts the accuracy of each source on a development set that has a reference for each item. The vote then follows the posterior probability of the one-coin model, Eq. 14 of Zhang et al. (2016).

Original to pyrover: the rule of Eq. 14 with accuracies counted on a development set. [BAYCOM](BAYCOM.md) has a related aim, but it chooses one whole hypothesis and reads the confidences.

## About the example

The development set has 10 items with 3 sources. The second source is the most accurate. The three sources disagree on the test item, so `ROVER` takes the word of the first source.

By hand: the first source has 7 hits in 10 slots, and (7 + 1) / (10 + 2) = 2/3. The second has 9 hits, and (9 + 1) / 12 = 5/6. The third has 8 hits, and (8 + 1) / 12 = 3/4.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `accuracies` | `None` | One accuracy for each source. With `None`, call `fit` before `combine`. |
| `labels` | 10 | The number k of labels of a slot. An integer of at least 2. |

The other keyword arguments go to `ROVER`. The class sets its own voter, so `voter` raises `TypeError`. It takes no `weights`, in the constructor or in `combine`: "the accuracies are the weights". `combine` without a `fit` and without `accuracies` raises `ValueError`.

### The value of `labels`

The default `labels=10` is a choice of pyrover. No source gives it. The value changes the vote:

- A small `labels` makes one good source win against two weak sources that agree. With `labels=3`, sources with the accuracies 0.9, 0.6 and 0.6 that say x, y and y give x. The score of x is 9/14.
- A large `labels` makes an agreement strong evidence, because two sources that agree on one of many labels rarely do so by chance. With `labels=10`, the same sources give y.

With an accuracy below 1 / k, the word of a source is evidence against that word. This follows from Eq. 14, and the limit moves with `labels`.

Choose `labels` on a development set. Sources that share errors agree on a wrong word more often than the model expects, and a smaller `labels` gives such an agreement less weight.

## Algorithm

The model is the one-coin model of Zhang et al. (2016), section 6. Source i gives the true label with probability p_i. It gives each of the other k - 1 labels with probability (1 - p_i) / (k - 1) (Eq. 12, p. 13).

For a slot j with the labels z_ij that the sources gave, the probability of the label l is (Eq. 14, p. 14):

```
q_jl  is proportional to  exp( sum_i [ I(z_ij = l) log p_i + I(z_ij != l) log((1 - p_i) / (k - 1)) ] )
```

The values q_jl add up to 1 over the k labels. The paper uses Eq. 14 as the E step of an EM algorithm. `BayesROVER` uses it as the vote.

In pyrover, a slot of the network is an item, and a label is the key of a candidate. The null candidate is a label. `labels` sets k.

## The voter

`pyrover.reliability.ReliabilityVoter(accuracies, labels=10, tie_break=None, *, default=None)` computes the score. `BayesROVER` and `OneCoinROVER` build it, and `ROVER(voter=ReliabilityVoter(...))` can use it.

- The score of a candidate is its q_jl, with `accuracies[i]` for the source at index i of the caller. The index is the position in the list that the caller gives, not the position in the merge order.
- `accuracies` can be a mapping from a source name to an accuracy instead. See [A mapping of names](#a-mapping-of-names).
- Only the sources that have a cell in the slot vote. A source that a `MemberGaps` rule silences has no cell, so it does not count.
- A slot has k = max(`labels`, c) labels, with c the number of candidates. The k - c labels that no source gave are in the sum that normalises the scores. When c is larger than `labels`, the slot uses k = c.
- The logarithms and the sum that normalises the scores are added with `math.fsum`. Thus the score does not depend on the order of the sources, and an even split between sources with equal accuracies is an exact tie.
- Each accuracy is a finite number with 0 < p < 1, else `ValueError`. `labels` is an integer of at least 2. A network with another number of sources than `len(accuracies)` raises `ValueError` with both numbers.

### A mapping of names

With a mapping, the voter reads the accuracy of a source through `Hypothesis.source`. It gives a name that the mapping lacks the accuracy `default`. See [Worker key](#worker-key). Each of these cases raises `ValueError`:

- The mapping lacks a name, and `default` is `None`. The error names it.
- Two sources of one vote have the same name.

`default` needs a mapping.

### Rare cases

A q_jl below the smallest normal float (about 2.2e-308) cannot keep the order of the candidates. This needs many sources. The score of such a candidate is a multiple of the smallest float (about 4.9e-324) that follows the order of the logarithms. It is not the value of q_jl.

## Steps in pyrover

`fit(hyps_list, references)` takes one list of sources for each item and one reference for each item.

1. For each item, the engine aligns the reference and the sources together. It uses its own tokenizer, normalizer and aligner. The reference is the first source.
2. The true label of a slot is the key of the reference cell.
3. `hits_i` is the number of slots where source i has that key. `n_i` is the number of slots where source i has a cell.
4. The accuracy is `(hits_i + 1) / (n_i + 2)`. The add-one smoothing is a choice of pyrover. It keeps each accuracy between 0 and 1.

`fit` returns the engine and sets `accuracies`, a tuple of floats in the order of the sources. A second `fit` replaces the accuracies.

- With `by="index"`, every item must have the same number of sources, else `ValueError` names the index of the item.
- An empty list, or a number of references that differs from the number of items, raises `ValueError`.

### Rare cases of the fit

With a `MemberGaps` rule, a source that is silent in a slot has no cell there, so the slot is not in its `n_i`. The reference is never silent. A word that only the reference has makes no slot in a vote, so it does not count in the length of a gap.

With `TimeCost`, the reference needs times too, or the cost needs `untimed`. An error names the item and the untimed sequence, for example `the reference of item 0, token 0 ('a') has no times`.

## Worker key

Use `by="source"` when the sources of one item are not the same as in the next item, as in [crowd answers](../domains/crowd.md): a worker is one source, whatever its position.

- By default, `by="index"`, the accuracies belong to the index of a source in the list of the caller. The index is the case where the observers are fixed systems.
- `by="source"` keys them by the name of the source instead, `Hypothesis.source`.

Dawid and Skene (1979) model one error rate for each observer over all patients, and Zhang et al. (2016) model one accuracy for each worker, so the name of a worker is the key of their models.

```python
from pyrover import BayesROVER, Hypothesis

def item(*pairs):
    return [Hypothesis.of(w, source=n) for n, w in (p.split(":") for p in pairs)]

items = [item("a:x", "b:x", "c:y"), item("c:x", "b:z", "a:x"), item("b:x", "a:w")]
rover = BayesROVER(by="source", prior=2).fit(items, ["x", "x", "x"])
print(rover.accuracies)   # {'a': 0.64, 'b': 0.64, 'c': 0.55}
print(rover.default)      # 0.6
```

By hand: worker a has 2 hits in 3 slots, b has 2 in 3 and c has 1 in 2.

- So H = 5 and N = 8, and the pooled accuracy is (5 + 1) / (8 + 2) = 3/5.
- With k = 2, a has (2 + 2 * 3/5) / (3 + 2) = 0.64 and c has (1 + 2 * 3/5) / (2 + 2) = 0.55.

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `by` | `"index"` | `"index"` or `"source"`. Another value raises `ValueError`. |
| `accuracies` | `None` | With `by="source"`, a mapping from a source name to an accuracy. |
| `default` | `None` | With `by="source"`, the accuracy of a name that `accuracies` lacks. `fit` sets it to the pooled accuracy. With `None`, a vote over a name that the table lacks raises `ValueError` that names it. |
| `prior` | 10 | With `by="source"`, the weight k of the pooled accuracy. A number of at least 0, else `ValueError`. With `by="index"`, a value other than 10 raises `TypeError`. |

### The accuracy of a worker

With `by="source"`, the accuracy of worker w is (h_w + k p) / (n_w + k), where:

- h_w is the number of slots where w has the key of the reference.
- n_w is the number of slots where w has a cell.
- p = (H + 1) / (N + 2), with H and N the sums of h_w and n_w over all workers.
- k is `prior`.

A worker with few answers moves toward p. A worker with many answers keeps its own rate. With k = 0, the accuracy is h_w / n_w. For every k, the value is kept in [1e-6, 1 - 1e-6] as in `ClassAwareROVER`.

### Rules of the worker key

- The prior is a choice of pyrover. The sparse-worker rule has the same role as `k` of [ClassAwareROVER](ClassAwareROVER.md): no source gives the value 10.
- The items of a fit may have different numbers of sources, at least one each.
- Two sources of one item with the same name raise `ValueError` that names the item and the name. A vote does the same. A source without a name has the name `""`, so two of them raise it too.
- `accuracies` is a dict that follows the sorted names. `ReliabilityVoter` takes the same mapping and `default`: `ReliabilityVoter({"a": 0.9}, default=0.6)`.
- With `by="index"` the class is the class of the sections above, bit for bit.

## Limits

- On the public sets of the [benchmark](../benchmark.md), no interval of this class is below 0 against `ROVER()`. The accuracies of the sources that vote differ by less than 0.06 on each set.
- The accuracy is one number for each source. It does not depend on the word, on the position or on the confidence.
- The sources must err independently of each other given the true label. See [OneCoinROVER](OneCoinROVER.md) for the effect of shared errors.
- The development set must look like the data. The accuracies are counts on that set.
- A source that deletes words gets a miss for each deleted word, because the null is a label.
- An alignment error counts as an error of the sources.
- The policies `Abstain`, `Protect` and `Blend` and the agreement of `HybridSelect` count the sources. They do not read the posterior. With the accuracies 0.99 and 0.6 and two different words, `Abstain()` masks the slot although the posterior is 0.98 against 0.01.
- The accuracy needs one reference for each item. Without references, use [OneCoinROVER](OneCoinROVER.md).

## Source

Key `original`: the vote is Eq. 14 of Zhang et al. (2016), key `zhang2016` in [sources](../sources.md), pages 13 and 14. The count on a development set and the add-one smoothing are original to pyrover.

Background: Dawid and Skene (1979, `dawid1979`, Eq. 1.1, p. 21, and Case 1, pp. 22 and 23) count error rates on known answers and then use the theorem of Bayes, with one rate for each pair of a true and a given answer. This class has one accuracy for each source.

[NaiveBayesROVER](NaiveBayesROVER.md) has a rate for each pair. The related method for whole hypotheses is [BAYCOM](BAYCOM.md).

---
[← OracleROVER](OracleROVER.md) · [Home](../index.md) · [ClassAwareROVER →](ClassAwareROVER.md)
