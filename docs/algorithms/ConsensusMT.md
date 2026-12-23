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
- `skeleton="all"` builds and votes M networks. With M sources it makes `M(M-1) + 2M^2` TER calls (`3M - 1` for each skeleton), and `"mbr"` makes `M(M-1)`. For 5 systems, each a copy of one sentence of 60 distinct words (`random.Random(2).sample` of `w0` to `w299`) with one moved block of 1 to 8 words, `"mbr"` took 0.09 s and `"all"` took 0.28 s for the sentence on the machine of [performance](../performance.md).
- A reordered hypothesis has the times of its tokens in a different order. With a CTM, the output follows the skeleton order, so the times of the output words can be out of order. [contract](../contract.md) allows this. Use `ConsensusMT` for text.
- With `skeleton="all"`, each policy runs once for each skeleton, and the choice uses the output after the policies. `Abstain` can change which consensus wins.
- `combine_nbest` sets the weight of each entry to `w / (1 + rank)`. A weight in a `Hypothesis` of the list is replaced.
- The networks of `result.chunks(n)` have no `skeleton` and no `originals` attribute.

## Simulation

150 sentences of 8 to 14 words, 5 systems, 5 seeds. Each system replaces a word with probability 0.1 and moves one block with a probability that depends on the setting. The tables give the corpus WER and TER in per cent against the reference, and the paired bootstrap interval of the difference to `ROVER` (system minus `ROVER`; B = 2000, 0.025 for each tail, so a two-sided interval of 95 %). "best single" is the system with the lowest WER. `bench/consensus_mt.py` writes the numbers to `docs/data/consensus-mt.json` and prints the tables. The generator is in `tests/test_mt.py`. The setting "hard" runs in the tests only with the environment variable `PYROVER_MT_HARD=1`.

Limits of the simulation: the TER column uses the same `ter` that `"all"` uses to choose its output, so part of the TER lead of `"all"` comes from the method. The WER is independent of it. The generator uses distinct words in each sentence and moves one block for each system, which is easier than real output.

### Moderate: a block of 1 to 3 words moves with probability 0.3

![In the moderate setting, the TER of ConsensusMT("all") is below that of ROVER in every seed, with the whole 95 % interval below 0. The mean TER is 0.17 %, against 0.73 % for "mbr" and 1.36 % for ROVER.](../img/consensus-mt-moderate.png)

`docs/img/plot_results.py` makes this figure from `docs/data/consensus-mt.json`.

WER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.99 | 2.89 [-0.24, +2.27] | 0.30 [-2.64, -0.85] | 17.29 [+12.81, +17.84] |
| 1 | 1.60 | 1.53 [-1.13, +1.02] | 0.12 [-2.40, -0.73] | 16.81 [+12.61, +17.83] |
| 2 | 1.48 | 2.84 [+0.00, +2.88] | 0.68 [-1.55, +0.06] | 17.73 [+13.77, +18.72] |
| 3 | 1.09 | 0.79 [-1.01, +0.36] | 0.30 [-1.38, -0.31] | 17.44 [+13.99, +18.70] |
| 4 | 1.01 | 1.37 [-0.65, +1.41] | 0.36 [-1.36, -0.18] | 15.88 [+12.41, +17.35] |
| mean | 1.43 | 1.89 | 0.35 | 17.03 |

TER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.81 | 1.02 [-1.44, -0.18] | 0.18 [-2.38, -0.91] | 12.53 [+8.97, +12.48] |
| 1 | 1.60 | 0.67 [-1.80, -0.13] | 0.06 [-2.46, -0.78] | 12.82 [+9.31, +13.07] |
| 2 | 1.48 | 1.05 [-1.16, +0.31] | 0.25 [-1.85, -0.68] | 12.91 [+9.78, +13.02] |
| 3 | 1.03 | 0.42 [-1.22, -0.06] | 0.18 [-1.46, -0.37] | 12.72 [+10.23, +13.12] |
| 4 | 0.90 | 0.48 [-0.97, +0.12] | 0.18 [-1.27, -0.29] | 11.64 [+9.14, +12.40] |
| mean | 1.36 | 0.73 | 0.17 | 12.52 |

`ROVER` already has a WER of 1 to 2 %, because each system moves a block in only 30 % of the sentences and the vote outvotes it. `ConsensusMT("mbr")` lowers the TER in every seed (mean 0.73 against 1.36), and the interval excludes 0 in seeds 0, 1 and 3 (the upper end is +0.31 in seed 2 and +0.12 in seed 4). Its WER is not lower: the mean is 1.89 against 1.43, and every interval includes 0 (the interval of seed 2 is [+0.00, +2.88], and its lower end is exactly 0). A moved block is one edit in TER and up to six in the WER. `ConsensusMT("all")` has the lowest error of the three: the whole TER interval is below 0 in every seed, and the WER interval is below 0 in four seeds (the upper end is +0.06 in seed 2).

### Hard: a block of 2 to 4 words moves with probability 0.8

![In the hard setting, the TER of ConsensusMT("all") is below that of ROVER in every seed, with the whole 95 % interval below 0. The mean TER is 3.70 %, against 5.25 % for "mbr" and 16.61 % for ROVER.](../img/consensus-mt-hard.png)

`docs/img/plot_results.py` makes this figure from `docs/data/consensus-mt.json`.

WER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 21.75 | 20.06 [-5.41, +1.91] | 11.69 [-13.13, -7.07] | 38.55 [+13.60, +20.21] |
| 1 | 23.50 | 20.55 [-6.34, +0.43] | 12.52 [-14.01, -8.05] | 40.37 [+13.65, +20.37] |
| 2 | 25.39 | 22.67 [-6.37, +0.67] | 16.86 [-11.91, -5.43] | 39.22 [+9.70, +17.86] |
| 3 | 22.29 | 18.78 [-6.69, -0.37] | 11.93 [-13.19, -7.45] | 38.46 [+12.61, +19.69] |
| 4 | 21.67 | 17.61 [-6.67, -1.45] | 12.60 [-11.76, -6.52] | 35.88 [+10.04, +18.42] |
| mean | 22.92 | 19.93 | 13.12 | 38.50 |

TER (per cent):

| Seed | ROVER | ConsensusMT("mbr") | ConsensusMT("all") | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 15.84 | 5.24 [-12.45, -8.82] | 3.49 [-14.23, -10.53] | 18.98 [+0.78, +5.58] |
| 1 | 16.20 | 5.21 [-12.88, -9.13] | 3.62 [-14.39, -10.74] | 18.96 [+0.24, +5.52] |
| 2 | 18.22 | 6.18 [-13.94, -10.23] | 4.39 [-15.53, -12.18] | 19.21 [-1.79, +3.70] |
| 3 | 17.20 | 4.97 [-14.02, -10.42] | 3.63 [-15.25, -11.92] | 17.93 [-1.60, +2.84] |
| 4 | 15.58 | 4.66 [-12.83, -9.14] | 3.34 [-14.10, -10.37] | 17.55 [-0.60, +4.49] |
| mean | 16.61 | 5.25 | 3.70 | 18.52 |

Each system moves a block in 4 of 5 sentences, and `ROVER` has a WER of 22 to 25 %. `ConsensusMT("mbr")` has a lower WER and TER than `ROVER` in every seed. The WER interval excludes 0 in seeds 3 and 4 only, and the TER interval excludes 0 in every seed. `ConsensusMT("all")` has the whole interval below 0 for both rates in every seed. The best single system is worse than every combination in both settings. In the hard setting its TER interval against `ROVER` includes 0 in seeds 2 to 4.
