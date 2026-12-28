# ConfusionNetworkCombination

**In short.** Some systems give, for each position, not one word but several possible words, each with a number for how likely it is. This class lines up these lists, adds up the numbers for each word at each position, and takes the word with the largest total.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import ROVER, ConfusionNetwork, ConfusionNetworkCombination

a = ConfusionNetwork.of([{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}])
b = ConfusionNetwork.of([{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}])
print(ROVER()(["the cat", "the hat sat"]))    # the cat
print(ConfusionNetworkCombination()([a, b]))  # the hat sat
```

`None` means "no word here". `ROVER` sees only the most likely text of each system, and each difference is a draw. This class also uses the numbers, so "hat" and "sat" win.

## When to use it

- Use it when your systems give several words for each position, each with its probability.
- Do not use it when each system gives one text (use [`ROVER`](ROVER.md)).
- Do not use it when your systems give a list of whole guesses with scores (use [`NBestROVER`](NBestROVER.md)).

**Label: special case.** In a simulation with posteriors, `MaxPosteriorCombination` had higher error than this class ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, finite and greater than 0. `combine(weights=...)` wins over this value. A weight on a `ConfusionNetwork` is used when no weight is given here. |
| `order` | `"given"` | The merge order of the sources, as for `ROVER`. |
| `policies` | `()` | The policies to run after the vote, in order. See [Policies](#policies). |
| `tokenizer`, `detokenizer` | `str.split`, `" ".join` | For text sources and for `Result.text`. |

`Result.text` and the other fields of `Result` work as for `ROVER`. The tokens of `Result.network` hold `Bin` objects.

## Input

`ConfusionNetworkCombination` combines confusion networks. A confusion network is a list of bins. Each bin holds the words that a system considers for one position, with a posterior for each word. A posterior is the probability of the word.

The class aligns the networks, adds the posteriors of each word over the systems, and takes the word with the largest sum in each bin. It cannot read a lattice. The bins must be given: it does not build them.

A source is one of these:

- a `ConfusionNetwork`, made with `ConfusionNetwork.of(bins, source="", weight=1.0, normalize=False)`
- a `Hypothesis` or text. `ConfusionNetwork.from_hypothesis` turns it into one bin `{word: 1.0}` for each token. The bin has the times and the `own_times` of the token.

### How to give a bin

A bin is a mapping from a word to its posterior, a list of (word, posterior) pairs, or a `pyrover.cn.Bin`. The key `None` is the null word: the system hears no word at that position.

### What a `Bin` accepts

- A `Bin` holds finite posteriors from 0 to 1 and at least one entry.
- The posteriors sum to 1 within 1e-6, or the caller passes `normalize=True`, which divides all posteriors by their sum.
- A sum that is not finite raises `ValueError`.

### The order inside a `Bin`

A `Bin` stores the entries sorted by posterior (largest first), then by `repr` of the word, with the null word last. So two bins with the same posteriors and the same times compare equal and have the same hash, whatever the order of the input.

## Alignment cost

The alignment compares whole bins, not single words. The cost is original to pyrover.

`ConfusionNetworkCombination` turns each network into a source whose tokens are the bins. A bin whose best entry is the null word stays in the source, because the alignment needs its evidence. `BinCost` aligns the sources progressively, as `ROVER` does, with only 1:1, insert and delete moves.

### Not the cost of the paper

The method of Hoffmeister et al. 2006 refers to the alignment of confusion networks in Evermann and Woodland 2000 (`evermann2000`). That paper was not read, so `pyrover.cn.BinCost` is a cost that pyrover defines. It is not a copy of the original method.

### The formula

For a slot, let `q(w)` be the mean of the bins of the sources in the slot, weighted by the source weight. A source with an empty cell counts as the bin `{None: 1}`. For a bin with posteriors `p`:

```
pair(p, slot)  = 1 - sum over words w of min(p(w), q(w))
insert(p)      = 1 - p(None)
delete(slot)   = 1 - q(None)
```

The sum includes the null word. `1 - sum` is 0 for two equal distributions and 1 for two distributions with no common word. Equal keys do not cost 0 in a slot of mixed bins, so the alignment never anchors on equal keys.

## Vote

The word with the largest score wins. In the formula, for a word `w` in a bin:

- `p_l(w)` is the posterior of `w` in the bin of source `l` (0 when absent)
- `lambda_l` is the weight of the source
- `L` is the sum of all weights.

```
score(w) = sum over l of lambda_l * p_l(w)  /  L
```

A winning word gives one token with the word as value and the score as confidence. A null winner gives no token.

### Ties

Ties go, in order, to the larger summed weight of the sources whose bin holds the word, and to the earlier source in the merge order.

The candidates of a slot are the words with a posterior above 0 in any bin. Their order is the first occurrence in the merge order, then the bin order.

### Times of the output

The times are those of the bin of one supporter: the one with the largest `lambda_l * p_l(w)` among the supporters whose bin has both times. A tie goes to the earlier source. When no supporter has times, the token has none. The rules of [Output times](../times.md) for interpolation then apply as for `ROVER`.

## A longer example

Two systems, weights 1 and 1.

```
A  the:1   cat:.6 hat:.4   None:.6 sat:.4
B  the:1   hat:.7 cat:.3   sat:.9 None:.1
```

| Slot | Word | Score | |
| :--- | :--- | :--- | :--- |
| 1 | the | (1 + 1) / 2 = 1 | |
| 2 | hat | (.4 + .7) / 2 = .55 | wins |
| 2 | cat | (.6 + .3) / 2 = .45 | |
| 3 | sat | (.4 + .9) / 2 = .65 | wins |
| 3 | null | (.6 + .1) / 2 = .35 | |

The output is "the hat sat".

### The same bins with weights 3 and 1

- In slot 2, `cat` has (3 * .6 + .3) / 4 = .525 and wins.
- In slot 3, `sat` has (3 * .4 + .9) / 4 = .525 and the null word has (3 * .6 + .1) / 4 = .475, so `sat` wins.

The output is "the cat sat".

### Why the null word stays in a bin

The bin of A in slot 3 has the null word as best entry. When A has no bin there, its cell is the bin `{None: 1}`. Then `sat` has .9 / 2 = .45 and the null word has (1 + .1) / 2 = .55. The output is "the hat".

### The two outputs in code

```python
from pyrover import ConfusionNetwork, ConfusionNetworkCombination

a = ConfusionNetwork.of([{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}])
b = ConfusionNetwork.of([{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}])
print(ConfusionNetworkCombination()([a, b]))                  # the hat sat
print(ConfusionNetworkCombination(weights=[3, 1])([a, b]))    # the cat sat
```

## Policies

`Abstain`, `Protect`, `Blend` and `Arbitrate` work on the result. The [rules for confusion networks](../policies.md#confusion-networks) say how each one reads the bins.

In the example, the margin of slot 2 is .55 - .45 = .1, and the margin of slot 3 is .65 - .35 = .3. With a limit of .15, only slot 2 is contested:

```python
from pyrover import Abstain, ConfusionNetwork, ConfusionNetworkCombination

a = ConfusionNetwork.of([{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}])
b = ConfusionNetwork.of([{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}])
print(ConfusionNetworkCombination(policies=[Abstain(0.15)])([a, b]))  # the <?> sat
print(ConfusionNetworkCombination(policies=[Abstain(0.15, outcome="keep_anchor", anchor=0)])([a, b]))  # the cat sat
```

## Input of 1-best hypotheses

With text sources, every bin is `{word: 1.0}`. The vote is then the frequency vote of `ROVER`, or of `WeightedROVER` with `weights`. The alignment is not the same:

| Move | `ZeroOne`, the cost of `ROVER` | `BinCost` |
| :--- | :--- | :--- |
| pair a token with a slot | cost 0 when the slot holds the word | a cost graded by the share of the word in the slot |
| delete a slot | cost 0 when the slot holds a null cell | cost `1 - q(None)` |

### How often the output differs

Measured by `python bench/cnc.py` on 2,000 random cases (2 to 5 sources of 0 to 12 tokens from the 4 letters a to d):

![The slot layout differs from that of ROVER in 44.5 % of the random cases, and the text in 32.7 %. With weights, the text differs from that of WeightedROVER in 33.8 %.](../img/cnc-cases.png)

`docs/img/plot_results.py` makes this figure from `docs/data/cnc.json`.

| Comparison | Cases with a different text | Cases with a different slot layout |
| :--- | :--- | :--- |
| `ROVER` | 654 | 891 |
| `WeightedROVER`, weights 1 to 3 | 675 | (not counted) |

In every case where the two slot layouts are equal, the texts are equal: 0 cases differ. All differences come from the alignment.

### Word error rate on simulated sources

On simulated sources with 30 % errors, the class had fewer errors than `ROVER`: the 95 % interval of the difference is below 0. At 10 and 20 % errors the intervals hold 0, so these data do not show a difference there.

The measurement does not show that one alignment is better than the other in general.

The same script makes 450 cases with `pyrover.sim`, 150 for each error rate. Each case has a 30-word reference from a 200-word vocabulary and 5 sources. The error rates are 10, 20 and 30 % (substitutions 60 %, deletions and insertions 20 % each of the errors).

The WER is in percent. The difference is the WER of the class minus the WER of `ROVER`, with the 95 % interval of the paired bootstrap (2000 samples):

![Of the three error rates of the sources, only 30 % has a 95 % interval below 0, at -0.49 points. The intervals at 10 and 20 % hold 0. Over all cases the difference is -0.21 points.](../img/cnc-wer.png)

`docs/img/plot_results.py` makes this figure from `docs/data/cnc.json`.

| Source errors | `ROVER` | `ConfusionNetworkCombination` | Difference, points |
| :--- | ---: | ---: | ---: |
| 10 % | 0.29 | 0.22 | -0.07 [-0.16, +0.00] |
| 20 % | 1.33 | 1.24 | -0.09 [-0.22, +0.04] |
| 30 % | 4.82 | 4.33 | -0.49 [-0.80, -0.22] |
| all | 2.15 | 1.93 | -0.21 [-0.33, -0.10] |

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `MaxPosteriorCombination` against `ConfusionNetworkCombination` in the rows "equal error rates, share 0.5". All other rows and comparisons are exploratory.

The form of the posteriors is a choice of this study, and the size of the difference depends on it. The best word of each bin is the word of the source. The share is the part of the bins with a wrong word in which the other word is the right one.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates, share 0.5 | `ConfusionNetworkCombination` | word error rate | 2.47 [2.38, 2.56] | - | -9.374 [-9.528, -9.221] |
| equal error rates, share 0.5 | `MaxPosteriorCombination` | word error rate | 9.74 [9.58, 9.89] | +7.269 [+7.140, +7.402] to `ConfusionNetworkCombination` | -2.105 [-2.286, -1.930] |
| equal error rates, share 0.5 | best source | word error rate | 11.84 [11.68, 11.98] | +9.374 [+9.221, +9.528] to `ConfusionNetworkCombination` | - |
| equal error rates, share 0.0 | `ConfusionNetworkCombination` | word error rate | 2.53 [2.44, 2.62] | - | -9.311 [-9.464, -9.161] |
| equal error rates, share 0.0 | `MaxPosteriorCombination` | word error rate | 9.72 [9.56, 9.88] | +7.191 [+7.055, +7.325] to `ConfusionNetworkCombination` | -2.120 [-2.305, -1.943] |
| equal error rates, share 0.0 | best source | word error rate | 11.84 [11.68, 11.98] | +9.311 [+9.161, +9.464] to `ConfusionNetworkCombination` | - |
| equal error rates, share 1.0 | `ConfusionNetworkCombination` | word error rate | 2.42 [2.33, 2.51] | - | -9.421 [-9.573, -9.270] |
| equal error rates, share 1.0 | `MaxPosteriorCombination` | word error rate | 9.76 [9.60, 9.92] | +7.336 [+7.203, +7.470] to `ConfusionNetworkCombination` | -2.085 [-2.267, -1.912] |
| equal error rates, share 1.0 | best source | word error rate | 11.84 [11.68, 11.98] | +9.421 [+9.270, +9.573] to `ConfusionNetworkCombination` | - |
| one good source, share 0.5 | `ConfusionNetworkCombination` | word error rate | 3.55 [3.44, 3.66] | - | -4.122 [-4.279, -3.968] |
| one good source, share 0.5 | `MaxPosteriorCombination` | word error rate | 9.54 [9.38, 9.70] | +5.988 [+5.808, +6.169] to `ConfusionNetworkCombination` | +1.866 [+1.591, +2.112] |
| one good source, share 0.5 | best source | word error rate | 7.67 [7.47, 7.87] | +4.122 [+3.968, +4.279] to `ConfusionNetworkCombination` | - |
| one good source, share 0.0 | `ConfusionNetworkCombination` | word error rate | 3.81 [3.70, 3.93] | - | -3.857 [-4.015, -3.701] |
| one good source, share 0.0 | `MaxPosteriorCombination` | word error rate | 9.54 [9.38, 9.71] | +5.726 [+5.534, +5.924] to `ConfusionNetworkCombination` | +1.869 [+1.586, +2.123] |
| one good source, share 0.0 | best source | word error rate | 7.67 [7.47, 7.87] | +3.857 [+3.701, +4.015] to `ConfusionNetworkCombination` | - |
| one good source, share 1.0 | `ConfusionNetworkCombination` | word error rate | 3.03 [2.94, 3.12] | - | -4.639 [-4.814, -4.477] |
| one good source, share 1.0 | `MaxPosteriorCombination` | word error rate | 9.53 [9.38, 9.70] | +6.502 [+6.336, +6.671] to `ConfusionNetworkCombination` | +1.863 [+1.597, +2.105] |
| one good source, share 1.0 | best source | word error rate | 7.67 [7.47, 7.87] | +4.639 [+4.477, +4.814] to `ConfusionNetworkCombination` | - |
| two noise sources, share 0.5 | `ConfusionNetworkCombination` | word error rate | 3.34 [3.22, 3.46] | - | -12.403 [-12.616, -12.197] |
| two noise sources, share 0.5 | `MaxPosteriorCombination` | word error rate | 13.72 [13.56, 13.88] | +10.388 [+10.228, +10.550] to `ConfusionNetworkCombination` | -2.015 [-2.283, -1.743] |
| two noise sources, share 0.5 | best source | word error rate | 15.74 [15.51, 15.97] | +12.403 [+12.197, +12.616] to `ConfusionNetworkCombination` | - |
| two noise sources, share 0.0 | `ConfusionNetworkCombination` | word error rate | 3.50 [3.38, 3.62] | - | -12.241 [-12.446, -12.040] |
| two noise sources, share 0.0 | `MaxPosteriorCombination` | word error rate | 13.72 [13.57, 13.87] | +10.226 [+10.071, +10.384] to `ConfusionNetworkCombination` | -2.015 [-2.280, -1.746] |
| two noise sources, share 0.0 | best source | word error rate | 15.74 [15.51, 15.97] | +12.241 [+12.040, +12.446] to `ConfusionNetworkCombination` | - |
| two noise sources, share 1.0 | `ConfusionNetworkCombination` | word error rate | 3.26 [3.15, 3.37] | - | -12.479 [-12.696, -12.272] |
| two noise sources, share 1.0 | `MaxPosteriorCombination` | word error rate | 13.74 [13.58, 13.89] | +10.479 [+10.311, +10.646] to `ConfusionNetworkCombination` | -2.000 [-2.265, -1.730] |
| two noise sources, share 1.0 | best source | word error rate | 15.74 [15.51, 15.97] | +12.479 [+12.272, +12.696] to `ConfusionNetworkCombination` | - |

## Limits

- No lattice input. The caller gives the bins.
- `agreement` and `supporters` count every source whose bin has the word with a posterior above 0, whatever the posterior. The posterior is in `score`.
- The `normalizer`, `gaps` and `segment_bounds` options of `ROVER` are not available.
- The alignment cost is original to pyrover. Evermann and Woodland 2000 was not read, so the cost may differ from the method of Hoffmeister et al.
- The cost of the alignment grows with the product of the lengths, as for `ROVER`. A run of 5 sources of 1,000 bins with 3 entries each takes about 2.5 s.

## Source

Key `hoffmeister2006`: Eq. 3, the sum. [MaxPosteriorCombination](MaxPosteriorCombination.md) takes the maximum, which is not in the paper.

Mangu et al. 2000 (`mangu2000` in [sources](../sources.md)): "Given an alignment and posterior probabilities, it is easy to see that the hypothesis with the lowest expected word error is obtained by picking the word with the highest posterior at each position in the alignment. We call this the consensus hypothesis."

### The formula in the paper

Hoffmeister et al. 2006 (`hoffmeister2006`), section 3 "CNC": "A generalized ROVER algorithm is used to align the CNs derived from several systems [4]. The result is a new CN. The word posterior probabilities for the ith confusion set in the super CN can easily be calculated as the joint probability of the system specific posteriors":

p(w|i) = sum over systems l of p(S_l|i) p(w|S_l, i).

### The weights of the sources

Section 4.2 of the same paper, about the frame-based combination: "The system priors p(S_l|t, x) are approximated by a system dependent constant λ_l." pyrover uses the same approximation for the system priors p(S_l|i) of the CNC formula.

The weight of a source is `λ_l`; the sum is divided by the summed weight so that the scores add to 1.

---
[← AcousticROVER](AcousticROVER.md) · [Home](../index.md) · [MaxPosteriorCombination →](MaxPosteriorCombination.md)
