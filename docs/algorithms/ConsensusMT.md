# ConsensusMT

`ConsensusMT` combines machine translation outputs. Translations differ in word order, and a monotone alignment (as in [ROVER](ROVER.md)) puts a moved phrase into slots of one source each, where the null candidate wins. `ConsensusMT` reorders each hypothesis to a skeleton with [TER](../ter.md) shifts, then aligns and votes as `ROVER` does.

The method follows Rosti et al. (2007, section 5, `rosti2007`), who extend Sim et al. (2007, `sim2007`; cited by Rosti et al., not read). The use of every hypothesis as the skeleton follows Matusov et al. (2006, `matusov2006`).

## Steps

1. Choose the skeleton (see below).
2. For each other source, run `ter(source, skeleton)` and take `shifted` as its reordered hypothesis. A reordered hypothesis is a new `Hypothesis` with the same `Token` objects in the shifted order, and the same `source` and `weight`. The tokens do not change.
3. The skeleton seeds the network. The reordered hypotheses merge with the progressive alignment of pyrover (cost `ZeroOne`), in caller order. Rosti et al., who extend Sim et al., align each hypothesis to the skeleton: the merge order is a choice of pyrover.
4. The normal voter votes. The default is `FrequencyVoter` with the source weights.

`Result.network.sources` holds the reordered hypotheses, in caller order. A caller maps a token back to the source token by identity. `Decision.cells` index the reordered tokens. `Result.network.skeleton` is the index of the skeleton in `network.sources`. `Result.network.order` starts with it.

## The skeleton

| `skeleton` | Choice |
| :--- | :--- |
| `"mbr"` (default) | Eq. 8 of Rosti et al.: `E_r = argmin_i sum_j TER(E_j, E_i)`, the hypothesis that best agrees with the others on average. "This may be viewed as the MBR hypothesis under TER given uniform target sentence posterior distribution." `TER(E_j, E_i)` is the number of edits of `E_j` against the reference `E_i`. The paper does not say which argument is the reference. This direction is a reading of pyrover. A tie goes to the earliest source in caller order (a choice of pyrover). |
| `"given"` | The first source. |
| an `int` | That source. |
| `"all"` | Every source in turn, see below. |

The sums use the edits, not the rates: the rate has a different divisor for each `i`. This is a choice of pyrover.

## Every source as skeleton

Matusov et al. write: "we let every hypothesis play the role of the primary translation once". They reorder with word alignments from GIZA++, trained on the test corpus, and unite the M networks in one lattice: "For each sentence, we obtain a total of M confusion networks and unite them in a single lattice." pyrover aligns with TER for every skeleton, and does not unite the networks. With `skeleton="all"`:

1. For each source `k`, build the network with `k` as skeleton and vote it. The weight of `k` in its own network is multiplied by `1 + primary_bonus`. Matusov et al. write: "We assign a higher probability to each arc of the primary (unreordered) translation in each of the M confusion networks." The multiplication is the reading of pyrover, and it changes the votes inside the network of `k`.
2. The output of each vote is a consensus `c_k`. Choose the consensus with the lowest `sum_j TER(E_j, c_k)` over the original, unreordered sources `E_j`. This rule is a choice of pyrover, in the spirit of Eq. 8 and in the same direction: the edits of `E_j` against the reference `c_k`.
3. A tie goes to the consensus with the lower `sum_j TER(c_k, E_j)`, then to the skeleton earliest in caller order. These tie rules are choices of pyrover.

The original word order is the evidence that the reordering cannot hide: every network agrees with its own skeleton order after the reordering, so only the original sources can tell which order the majority wrote. For N-best input the sums run over the rank-1 entries.

The weight in `network.sources` of the chosen skeleton includes the bonus. `primary_bonus` needs `skeleton="all"`, else `ValueError`.

## N-best lists

`combine_nbest(lists, weights=None)` takes the N-best list of each system, best first. Rosti et al. write: "aligning more than one hypothesis (N = 10) from each system to the skeleton improves the combination outputs. However, only the rank-1 hypotheses were considered as skeletons". "The confidence score assigned to each word was chosen to be 1/(1 + rank) where the rank was based on the rank of the aligned hypothesis in the system's N-best."

- The entry of rank `r` (counted from 1) of system `i` becomes a source with the weight `w_i / (1 + r)`. The best entry has `w_i / 2`. The paper does not state the base of the rank: counting from 1 is a choice of pyrover. `w_i` is 1 without `weights`.
- Only rank-1 entries can be the skeleton. For `"mbr"`, the sums run over the rank-1 entries only (a choice of pyrover). An `int` skeleton counts systems.
- Every entry is reordered to the skeleton. The entries merge system by system, best first. `Result.network.skeleton` indexes the entries.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `skeleton` | `"mbr"` | `"mbr"`, `"given"`, `"all"` or a source index. |
| `primary_bonus` | `0.0` | A finite number of at least 0. Needs `skeleton="all"`. |
| `max_shift`, `max_distance` | 10, 50 | The limits of [TER](../ter.md). |

The other keyword arguments go to `ROVER` (`voter`, `policies`, `weights`, `normalizer`, `detokenizer`, `gaps`, `segment_bounds`). `order`, `cost`, `aligner` and a `tokenizer` other than `str.split` raise `ValueError` that names the argument. All parameters are keyword-only. A wrong value raises `ValueError`.

## Example

Three translations that put "last night" in three places. `ROVER` puts it in three slots, and the null candidate wins each of them. `ConsensusMT` moves it:

```python
from pyrover import ROVER, ConsensusMT

hyps = [
    "i saw him last night at the park",
    "last night i saw him at the park",
    "i saw him at the park last night",
]
print(ROVER()(hyps))
result = ConsensusMT().combine(hyps)
print(result.text, result.network.skeleton)
```

```text
i saw him at the park
i saw him last night at the park 0
```

The three sentences tie in Eq. 8 (one shift each way), so the first one is the skeleton.

## Limits

- The output depends on the order of the sources. The skeleton of `"mbr"` does not, when the lowest sum is unique. A tie goes to the earliest source, and the other sources merge in caller order, which changes a progressive alignment.
- TER is greedy and is not symmetric: `ter(a, b)` and `ter(b, a)` can differ.
- `skeleton="all"` builds and votes M networks. With M sources it makes `M(M-1) + 2M^2` TER calls (`3M - 1` for each skeleton), and `"mbr"` makes `M^2 - 1`. For 5 systems of 60 distinct words, `"mbr"` took 1.9 s and `"all"` took 5.0 s for one sentence on the machine of [performance](../performance.md).
- A reordered hypothesis has the times of its tokens in a different order. With a CTM, the output follows the skeleton order, so the times of the output words can be out of order. [contract](../contract.md) allows this. Use `ConsensusMT` for text.
- With `skeleton="all"`, each policy runs once for each skeleton, and the choice uses the output after the policies. `Abstain` can change which consensus wins.
- `combine_nbest` sets the weight of each entry to `w / (1 + rank)`. A weight in a `Hypothesis` of the list is replaced.
- The networks of `result.chunks(n)` have no `skeleton` attribute.

## Simulation

150 sentences of 8 to 14 words, 5 systems, 5 seeds. Each system replaces a word with probability 0.1 and moves one block with a probability that depends on the setting. The tables give the corpus WER and TER in per cent against the reference, and the paired bootstrap interval of the difference to `ROVER` (system minus `ROVER`; B = 2000, 0.025 for each tail, so a two-sided interval of 95 %). "best single" is the system with the lowest WER. The generator is in `tests/test_mt.py`. The setting "hard" runs in the tests only with the environment variable `PYROVER_MT_HARD=1`.

Limits of the simulation: the TER column uses the same `ter` that `"all"` uses to choose its output, so part of the TER lead of `"all"` comes from the method. The WER is independent of it. The generator uses distinct words in each sentence and moves one block for each system, which is easier than real output.

### Moderate: a block of 1 to 3 words moves with probability 0.3

WER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.99 | 2.65 [-0.47, +1.98] | 0.42 [-2.29, -0.89] | 17.29 [+12.81, +17.84] |
| 1 | 1.60 | 1.84 [-0.96, +1.42] | 0.12 [-2.40, -0.73] | 16.81 [+12.61, +17.83] |
| 2 | 1.48 | 2.53 [-0.19, +2.43] | 0.74 [-1.48, +0.12] | 17.73 [+13.77, +18.72] |
| 3 | 1.09 | 0.79 [-1.01, +0.36] | 0.30 [-1.38, -0.31] | 17.44 [+13.99, +18.70] |
| 4 | 1.01 | 1.19 [-0.77, +1.16] | 0.36 [-1.36, -0.12] | 15.88 [+12.41, +17.35] |
| mean | 1.43 | 1.80 | 0.39 | 17.03 |

TER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.81 | 0.96 [-1.54, -0.18] | 0.18 [-2.38, -0.92] | 12.53 [+8.97, +12.48] |
| 1 | 1.60 | 0.74 [-1.74, -0.12] | 0.06 [-2.46, -0.78] | 12.94 [+9.41, +13.24] |
| 2 | 1.48 | 0.93 [-1.21, +0.12] | 0.31 [-1.79, -0.62] | 13.03 [+9.87, +13.17] |
| 3 | 1.03 | 0.42 [-1.22, -0.06] | 0.18 [-1.46, -0.37] | 12.84 [+10.32, +13.25] |
| 4 | 0.90 | 0.42 [-1.01, +0.00] | 0.18 [-1.28, -0.24] | 11.64 [+9.14, +12.40] |
| mean | 1.36 | 0.69 | 0.18 | 12.60 |

`ROVER` already has a WER of 1 to 2 %, because each system moves a block in only 30 % of the sentences and the vote outvotes it. `ConsensusMT("mbr")` lowers the TER in every seed (mean 0.69 against 1.36), and the interval excludes 0 in seeds 0, 1 and 3 (the upper end is +0.12 in seed 2 and 0.00 in seed 4). Its WER is not lower: the mean is 1.80 against 1.43, and every interval includes 0. A moved block is one edit in TER and up to six in the WER. `ConsensusMT("all")` has the lowest error of the three: the whole TER interval is below 0 in every seed, and the WER interval is below 0 in four seeds (the upper end is +0.12 in seed 2).

### Hard: a block of 2 to 4 words moves with probability 0.8

WER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 21.75 | 20.30 [-5.16, +1.99] | 12.53 [-12.36, -6.33] | 38.55 [+13.60, +20.21] |
| 1 | 23.50 | 19.63 [-7.21, -0.60] | 13.37 [-13.06, -7.11] | 40.37 [+13.65, +20.37] |
| 2 | 25.39 | 23.78 [-5.21, +1.73] | 18.47 [-10.29, -3.87] | 39.22 [+9.70, +17.86] |
| 3 | 22.29 | 19.81 [-5.66, +0.60] | 13.14 [-12.15, -6.25] | 38.46 [+12.61, +19.69] |
| 4 | 21.67 | 17.91 [-6.40, -1.06] | 13.19 [-11.04, -6.02] | 35.88 [+10.04, +18.42] |
| mean | 22.92 | 20.29 | 14.14 | 38.50 |

TER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 15.84 | 5.42 [-12.33, -8.64] | 3.67 [-14.07, -10.34] | 19.88 [+1.65, +6.53] |
| 1 | 16.38 | 5.52 [-12.76, -9.00] | 4.17 [-14.06, -10.37] | 19.20 [+0.19, +5.56] |
| 2 | 18.22 | 6.30 [-13.87, -10.05] | 4.76 [-15.31, -11.77] | 19.46 [-1.50, +3.84] |
| 3 | 17.20 | 5.33 [-13.62, -10.13] | 3.88 [-15.07, -11.66] | 17.93 [-1.57, +2.79] |
| 4 | 15.88 | 4.78 [-13.17, -9.15] | 3.70 [-14.11, -10.27] | 17.67 [-0.96, +4.39] |
| mean | 16.71 | 5.47 | 4.04 | 18.83 |

Each system moves a block in 4 of 5 sentences, and `ROVER` has a WER of 22 to 25 %. `ConsensusMT("mbr")` has a lower WER and TER than `ROVER` in every seed. The WER interval excludes 0 in seeds 1 and 4 only, and the TER interval excludes 0 in every seed. `ConsensusMT("all")` has the whole interval below 0 for both rates in every seed. The best single system is worse than every combination in both settings. In the hard setting its TER interval against `ROVER` includes 0 in seeds 2 to 4.
