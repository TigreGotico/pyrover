# ConfusionNetworkCombination

`ConfusionNetworkCombination` combines confusion networks. A confusion network is a list of bins. Each bin holds the words that a system considers for one position, with a posterior for each word. The class aligns the networks, adds the posteriors of each word over the systems, and takes the word with the largest sum in each bin.

## Input

A source is one of these:

- a `ConfusionNetwork`, made with `ConfusionNetwork.of(bins, source="", weight=1.0, normalize=False)`. Each bin is a mapping from a word to its posterior, a list of (word, posterior) pairs, or a `pyrover.cn.Bin`. The key `None` is the null word: the system hears no word at that position.
- a `Hypothesis` or text. `ConfusionNetwork.from_hypothesis` turns it into one bin `{word: 1.0}` for each token. The bin has the times and the `own_times` of the token.

A `Bin` holds finite posteriors from 0 to 1 and at least one entry. The posteriors sum to 1 within 1e-6, or the caller passes `normalize=True`, which divides all posteriors by their sum. A sum that is not finite raises `ValueError`. A `Bin` stores the entries sorted by posterior (largest first), then by `repr` of the word, with the null word last. So two bins that hold the same posteriors compare equal and have the same hash, whatever the order of the input.

The class cannot read a lattice. The bins must be given: it does not build them.

## Alignment cost

Original to pyrover. The method of Hoffmeister et al. 2006 refers to the alignment of confusion networks in Evermann and Woodland 2000 (`evermann2000`). That paper is not read, so `pyrover.cn.BinCost` is a cost that pyrover defines. It is not a copy of the original method.

`ConfusionNetworkCombination` turns each network into a source whose tokens are the bins. A bin whose best entry is the null word stays in the source, because the alignment needs its evidence. `BinCost` aligns the sources progressively, as `ROVER` does, with only 1:1, insert and delete moves.

For a slot, let `q(w)` be the mean of the bins of the sources in the slot, weighted by the source weight. A source with an empty cell counts as the bin `{None: 1}`. For a bin with posteriors `p`:

```
pair(p, slot)  = 1 - sum over words w of min(p(w), q(w))
insert(p)      = 1 - p(None)
delete(slot)   = 1 - q(None)
```

The sum includes the null word. `1 - sum` is 0 for two equal distributions and 1 for two distributions with no common word. Equal keys do not cost 0 in a slot of mixed bins, so the alignment never anchors on equal keys.

## Vote

The score of a word `w` in a bin, with `p_l(w)` the posterior of `w` in the bin of source `l` (0 when absent), `lambda_l` the weight of the source, and `L` the sum of all weights:

```
score(w) = sum over l of lambda_l * p_l(w)  /  L
```

Ties go, in order, to the larger summed weight of the sources whose bin holds the word, and to the earlier source in the merge order. The candidates of a slot are the words with a posterior above 0 in any bin. Their order is the first occurrence in the merge order, then the bin order.

A winning word gives one token with the word as value and the score as confidence. The times are those of the bin of the supporter with the largest `lambda_l * p_l(w)` among the supporters whose bin has both times. A tie goes to the earlier source. When no supporter has times, the token has none. The rules of [Output times](../times.md) for interpolation then apply as for `ROVER`. A null winner gives no token.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, finite and greater than 0. `combine(weights=...)` wins over this value. A weight on a `ConfusionNetwork` is used when no weight is given here. |
| `order` | `"given"` | The merge order of the sources, as for `ROVER`. |
| `tokenizer`, `detokenizer` | `str.split`, `" ".join` | For text sources and for `Result.text`. |

`Result.text` and the other fields of `Result` work as for `ROVER`. The tokens of `Result.network` hold `Bin` objects.

## Example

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

The output is "the hat sat". With weights 3 and 1, `cat` has (3 * .6 + .3) / 4 = .525 and wins slot 2. In slot 3, `sat` has (3 * .4 + .9) / 4 = .525 and the null word has (3 * .6 + .1) / 4 = .475, so `sat` wins: "the cat sat".

The bin of A in slot 3 has the null word as best entry. When A has no bin there, its cell is the bin `{None: 1}`. Then `sat` has .9 / 2 = .45 and the null word has (1 + .1) / 2 = .55. The output is "the hat".

```python
from pyrover import ConfusionNetwork, ConfusionNetworkCombination

a = ConfusionNetwork.of([{"the": 1}, {"cat": 0.6, "hat": 0.4}, {None: 0.6, "sat": 0.4}])
b = ConfusionNetwork.of([{"the": 1}, {"hat": 0.7, "cat": 0.3}, {"sat": 0.9, None: 0.1}])
print(ConfusionNetworkCombination()([a, b]))                  # the hat sat
print(ConfusionNetworkCombination(weights=[3, 1])([a, b]))    # the cat sat
```

## Input of 1-best hypotheses

With text sources, every bin is `{word: 1.0}`. The vote is then the frequency vote of `ROVER`, or of `WeightedROVER` with `weights`. The alignment is not the same: `ZeroOne` pairs a token with a slot at cost 0 when the slot holds the word, and `BinCost` grades the cost by the share of the word in the slot. Also, `ZeroOne` deletes a slot at cost 0 when it holds a null cell, and `BinCost` at cost `1 - q(None)`.

Measured by `python bench/cnc.py` on 2,000 random cases (2 to 5 sources of 0 to 12 tokens from the 4 letters a to d):

![The slot layout differs from that of ROVER in 44.5 % of the random cases, and the text in 32.7 %. With weights, the text differs from that of WeightedROVER in 33.8 %.](../img/cnc-cases.png)

`docs/img/plot_results.py` makes this figure from `docs/data/cnc.json`.

| Comparison | Cases with a different text | Cases with a different slot layout |
| :--- | :--- | :--- |
| `ROVER` | 654 | 891 |
| `WeightedROVER`, weights 1 to 3 | 675 | (not counted) |

In every case where the two slot layouts are equal, the texts are equal: 0 cases differ. All differences come from the alignment.

The word error rate against a reference, on simulated sources (`pyrover.sim`, the same script): 450 cases of a 30-word reference from a 200-word vocabulary, 5 sources with error rates of 10, 20 and 30 % (substitutions 60 %, deletions and insertions 20 % each of the errors), 150 cases for each rate. The WER is in percent. The difference is the WER of the class minus the WER of `ROVER`, with the 95 % interval of the paired bootstrap (2000 samples):

![Of the three error rates of the sources, only 30 % has a 95 % interval below 0, at -0.49 points. The intervals at 10 and 20 % hold 0. Over all cases the difference is -0.21 points.](../img/cnc-wer.png)

`docs/img/plot_results.py` makes this figure from `docs/data/cnc.json`.

| Source errors | `ROVER` | `ConfusionNetworkCombination` | Difference, points |
| :--- | ---: | ---: | ---: |
| 10 % | 0.29 | 0.22 | -0.07 [-0.16, +0.00] |
| 20 % | 1.33 | 1.24 | -0.09 [-0.22, +0.04] |
| 30 % | 4.82 | 4.33 | -0.49 [-0.80, -0.22] |
| all | 2.15 | 1.93 | -0.21 [-0.33, -0.10] |

Only the interval of the sources with 30 % errors is below 0. At 10 and 20 % the intervals hold 0, so these data do not show a difference there. The sources are simulated. The measurement does not show that one alignment is better than the other in general.

## Limits

- No lattice input. The caller gives the bins.
- No policies. `Abstain`, `Protect`, `Arbitrate` and `Blend` read the source tokens and the source weights of a candidate, and the token of a confusion network is a `Bin`, so a value of `policies` that is not empty raises `TypeError`. Do not set the attribute `policies` after the construction. To use a policy, give it to `ROVER(policies=[...])` with the words of each system, or read `Decision.candidates` in your own code.
- `agreement` and `supporters` count every source whose bin has the word with a posterior above 0, whatever the posterior. The posterior is in `score`.
- The `normalizer`, `gaps` and `segment_bounds` options of `ROVER` are not available.
- The alignment cost is original to pyrover. Evermann and Woodland 2000 is not read, so the cost may differ from the method of Hoffmeister et al.
- The cost of the alignment grows with the product of the lengths, as for `ROVER`. A run of 5 sources of 1,000 bins with 3 entries each takes about 2.5 s.

## Source

Key `hoffmeister2006`: Eq. 3, the sum. [MaxPosteriorCombination](MaxPosteriorCombination.md) takes the maximum, which is not in the paper. Mangu et al. 2000 (`mangu2000` in [sources](../sources.md)): "Given an alignment and posterior probabilities, it is easy to see that the hypothesis with the lowest expected word error is obtained by picking the word with the highest posterior at each position in the alignment. We call this the consensus hypothesis."

Hoffmeister et al. 2006 (`hoffmeister2006`), section 3 "CNC": "A generalized ROVER algorithm is used to align the CNs derived from several systems [4]. The result is a new CN. The word posterior probabilities for the ith confusion set in the super CN can easily be calculated as the joint probability of the system specific posteriors": p(w|i) = sum over systems l of p(S_l|i) p(w|S_l, i). Section 4.2 of the same paper, about the frame-based combination: "The system priors p(S_l|t, x) are approximated by a system dependent constant λ_l." pyrover uses the same approximation for the system priors p(S_l|i) of the CNC formula. The weight of a source is `λ_l`; the sum is divided by the summed weight so that the scores add to 1.
