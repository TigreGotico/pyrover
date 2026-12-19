# BayesROVER

`BayesROVER` is a ROVER whose vote weighs each source by its accuracy. The class counts the accuracy of each source on a development set that has a reference for each item. The vote then follows the posterior probability of the one-coin model, Eq. 14 of Zhang et al. (2016).

Original to pyrover: the rule of Eq. 14 with accuracies counted on a development set. BAYCOM (Sankar 2005) has a related aim. That paper was not read, and this class does not claim to be BAYCOM.

## Algorithm

The model is the one-coin model of Zhang et al. (2016), section 6. Source i gives the true label with probability p_i. It gives each of the other k - 1 labels with probability (1 - p_i) / (k - 1) (Eq. 12, p. 13).

For a slot j with the labels z_ij that the sources gave, the probability of the label l is (Eq. 14, p. 14):

```
q_jl  is proportional to  exp( sum_i [ I(z_ij = l) log p_i + I(z_ij != l) log((1 - p_i) / (k - 1)) ] )
```

The values q_jl add up to 1 over the k labels. The paper uses Eq. 14 as the E step of an EM algorithm. `BayesROVER` uses it as the vote.

In pyrover, a slot of the network is an item, and a label is the key of a candidate. The null candidate is a label. `labels` sets k.

## The voter

`ReliabilityVoter(accuracies, labels=10, tie_break=None)` computes the score. `BayesROVER` and `DawidSkeneROVER` build it, and `ROVER(voter=ReliabilityVoter(...))` can use it.

- The score of a candidate is its q_jl, with `accuracies[i]` for the source at index i of the caller. The index is the position in the list that the caller gives, not the position in the merge order.
- Only the sources that have a cell in the slot vote. A source that a `MemberGaps` rule silences has no cell, so it does not count.
- A slot has k = max(`labels`, c) labels, with c the number of candidates. The k - c labels that no source gave are in the sum that normalises the scores. When c is larger than `labels`, the slot uses k = c.
- The logarithms are added with `math.fsum`. Thus the score does not depend on the order of the sources, and an even split between sources with equal accuracies is an exact tie.
- Each accuracy is a finite number with 0 < p < 1, else `ValueError`. `labels` is an integer of at least 2. A network with another number of sources than `len(accuracies)` raises `ValueError` with both numbers.

## Steps in pyrover

`fit(hyps_list, references)` takes one list of sources for each item and one reference for each item.

1. For each item, the engine aligns the reference and the sources together. It uses its own tokenizer, normalizer and aligner. The reference is the first source.
2. The true label of a slot is the key of the reference cell.
3. `hits_i` is the number of slots where source i has that key. `n_i` is the number of slots where source i has a cell.
4. The accuracy is `(hits_i + 1) / (n_i + 2)`. The add-one smoothing is a choice of pyrover. It keeps each accuracy between 0 and 1.

`fit` returns the engine and sets `accuracies`, a tuple of floats in the order of the sources. A second `fit` replaces the accuracies. Every item must have the same number of sources, else `ValueError` names the index of the item. An empty list, or a number of references that differs from the number of items, raises `ValueError`.

With a `MemberGaps` rule, a source that is silent in a slot has no cell there, so the slot is not in its `n_i`. The reference is never silent. A word that only the reference has makes no slot in a vote, so it does not count in the length of a gap.

With `TimeCost`, the reference needs times too, or the cost needs `untimed`.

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

## Example

The development set has 10 items with 3 sources. The second source is the most accurate. The three sources disagree on the test item, so `ROVER` takes the word of the first source.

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

By hand: the first source has 7 hits in 10 slots, and (7 + 1) / (10 + 2) = 2/3. The second has 9 hits, and (9 + 1) / 12 = 5/6. The third has 8 hits, and (8 + 1) / 12 = 3/4.

## Limits

- On the public sets of the [benchmark](../benchmark.md), no interval of this class is below 0 against `ROVER()`. The accuracies of the sources that vote differ by less than 0.06 on each set.
- The accuracy is one number for each source. It does not depend on the word, on the position or on the confidence.
- The sources must err independently of each other given the true label. See [DawidSkeneROVER](DawidSkeneROVER.md) for the effect of shared errors.
- The development set must look like the data. The accuracies are counts on that set.
- A source that deletes words gets a miss for each deleted word, because the null is a label.
- An alignment error counts as an error of the sources.
- The policies `Abstain`, `Protect` and `Blend` and the agreement of `HybridSelect` count the sources. They do not read the posterior. With the accuracies 0.99 and 0.6 and two different words, `Abstain()` masks the slot although the posterior is 0.98 against 0.01.
- The accuracy needs one reference for each item. Without references, use [DawidSkeneROVER](DawidSkeneROVER.md).

## Source

Key `original`: the vote is Eq. 14 of Zhang et al. (2016), key `zhang2016` in [sources](../sources.md), pages 13 and 14. The count on a development set and the add-one smoothing are original to pyrover. BAYCOM is `sankar2005` (not read).
