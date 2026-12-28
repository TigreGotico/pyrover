# ConsensusMT

**In short.** `ConsensusMT` combines several translations of one sentence. Translations often say the same thing in a different word order, so the class first moves the phrases into one order and then votes word by word.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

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

The three translations put `last night` in three places. Plain `ROVER` loses the phrase. `ConsensusMT` lines the phrase up first and keeps it. The number `0` says that the first translation gave the word order.

## When to use it

- Use it when you combine translations, or other texts in which whole phrases move.
- Do not use it when the sources keep the same word order, as speech recognisers do (use [ROVER](ROVER.md)).
- Do not use it when the output must keep the word times of the input.

**Label: recommended.** Not measured on real data: in a simulation with moved blocks of words, `ConsensusMT` had a lower [TER](../ter.md) (the number of changes to reach the correct text, where a moved phrase is one change) than `ROVER`, with the interval below 0 in 8 of 10 runs ([simulation](../algorithms/ConsensusMT.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

The words of this page (others are in the [glossary](../concepts.md#glossary)):

- TER, translation edit rate, counts the edits that change one sentence into another, and a moved block counts as one edit.
- The skeleton is the translation whose word order the others follow.
- MBR, minimum Bayes risk, here means the sentence closest to all the others.
- An N-best list is the N best outputs of one system.

`ConsensusMT` combines machine translation outputs, which differ in word order. A monotone alignment (as in [ROVER](ROVER.md)) puts a moved phrase into slots of one source each, where the null candidate wins. `ConsensusMT` reorders each hypothesis to a skeleton with [TER](../ter.md) shifts, then aligns and votes as `ROVER` does.

The method follows Rosti et al. (2007, section 5, `rosti2007`), who extend Sim et al. (2007, `sim2007`; cited by Rosti et al., not read). [MultiSkeletonMT](MultiSkeletonMT.md) uses every hypothesis as the skeleton.

## About the example

Three translations that put "last night" in three places. `ROVER` puts it in six slots, two for each place, and the null candidate wins each of them. `ConsensusMT` moves it.

The three sentences tie in Eq. 8 (one shift each way), so the first one is the skeleton.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `skeleton` | `"mbr"` | `"mbr"`, `"given"` or a source index. |
| `max_shift`, `max_distance` | 10, 50 | The limits of [TER](../ter.md). |

The other keyword arguments go to `ROVER` (`voter`, `policies`, `weights`, `normalizer`, `detokenizer`, `gaps`, `segment_bounds`). All parameters are keyword-only.

`order`, `cost`, `aligner` and a `tokenizer` other than `str.split` raise `TypeError` that names the argument. A wrong value raises `ValueError`.

## Steps

1. Choose the skeleton (see below).
2. For each other source, run `pyrover.mt.ter(source, skeleton)` and take `shifted` as its reordered hypothesis.
3. The skeleton seeds the network. The reordered hypotheses merge with the progressive alignment of pyrover (cost `ZeroOne`), in caller order.
4. The normal voter votes. The default is `pyrover.voting.FrequencyVoter` with the source weights.

A reordered hypothesis is a new `Hypothesis` with the same `Token` objects in the shifted order, and the same `source` and `weight`. The tokens do not change.

Rosti et al., who extend Sim et al., align each hypothesis to the skeleton: the merge order is a choice of pyrover.

### What the result holds

- `Result.network.sources` holds the reordered hypotheses, in caller order. A caller maps a token back to the source token by identity.
- `Decision.cells` index the reordered tokens.
- `Result.network.skeleton` is the index of the skeleton in `network.sources`.
- `Result.network.order` starts with it.

## The skeleton

| `skeleton` | Choice |
| :--- | :--- |
| `"mbr"` (default) | The hypothesis that best agrees with the others on average ([Eq. 8](#the-rule-of-mbr) of Rosti et al.). A tie goes to the earliest source in caller order (a choice of pyrover). |
| `"given"` | The first source. |
| an `int` | That source. |

### The rule of `mbr`

Eq. 8 of Rosti et al. is `E_r = argmin_i sum_j TER(E_j, E_i)`. "This may be viewed as the MBR hypothesis under TER given uniform target sentence posterior distribution."

`TER(E_j, E_i)` is the number of edits of `E_j` against the reference `E_i`. The paper does not say which argument is the reference. This direction is a reading of pyrover.

The sums use the edits, not the rates: the rate has a different divisor for each `i`. This is a choice of pyrover.

## N-best lists

`combine_nbest(lists, weights=None)` takes the N-best list of each system, best first. Every entry is reordered to the skeleton. The entries merge system by system, best first. `Result.network.skeleton` indexes the entries.

### The weight of an entry

The entry of rank `r` (counted from 1) of system `i` becomes a source with the weight `w_i / (1 + r)`. The best entry has `w_i / 2`. `w_i` is 1 without `weights`.

Rosti et al. write: "The confidence score assigned to each word was chosen to be 1/(1 + rank) where the rank was based on the rank of the aligned hypothesis in the system's N-best." The paper does not state the base of the rank: counting from 1 is a choice of pyrover.

### The skeleton of the lists

Only rank-1 entries can be the skeleton. For `"mbr"`, the sums run over the rank-1 entries only (a choice of pyrover). An `int` skeleton counts systems.

Rosti et al. write: "aligning more than one hypothesis (N = 10) from each system to the skeleton improves the combination outputs. However, only the rank-1 hypotheses were considered as skeletons".

## Simulation

When phrases move, `ConsensusMT` had a lower TER than `ROVER` on invented data. The interval is below 0 in 8 of 10 runs.

### The data and the tables

- **Data.** 150 sentences of 8 to 14 words, 5 systems, 5 seeds. Each system replaces a word with probability 0.1 and moves one block with a probability that depends on the setting.
- **Rates.** The tables give the corpus WER and TER in per cent against the reference. "best single" is the system with the lowest WER.
- **Intervals.** The brackets hold the paired bootstrap interval of the difference to `ROVER` (system minus `ROVER`; B = 2000, 0.025 for each tail, so a two-sided interval of 95 %).

The generator is in `bench/consensus_mt.py`. The script writes the numbers to `docs/data/consensus-mt.json` and prints the tables. The setting "hard" runs only in the slow tests (`pytest -m slow`).

### Limits of the simulation

- The TER column uses the same `ter` that [MultiSkeletonMT](MultiSkeletonMT.md) uses to choose its output, so part of the TER lead of `MultiSkeletonMT` comes from the method. The WER is independent of it.
- The generator uses distinct words in each sentence and moves one block for each system, which is easier than real output.

### Moderate: a block of 1 to 3 words moves with probability 0.3

![In the moderate setting, the TER of MultiSkeletonMT is below that of ROVER in every seed, with the whole 95 % interval below 0. The mean TER is 0.17 %, against 0.73 % for ConsensusMT and 1.36 % for ROVER.](../img/consensus-mt-moderate.png)

`docs/img/plot_results.py` makes this figure from `docs/data/consensus-mt.json`.

WER (per cent):

| Seed | ROVER | ConsensusMT | MultiSkeletonMT | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.99 | 2.89 [-0.24, +2.27] | 0.30 [-2.64, -0.85] | 17.29 [+12.81, +17.84] |
| 1 | 1.60 | 1.53 [-1.13, +1.02] | 0.12 [-2.40, -0.73] | 16.81 [+12.61, +17.83] |
| 2 | 1.48 | 2.84 [+0.00, +2.88] | 0.68 [-1.55, +0.06] | 17.73 [+13.77, +18.72] |
| 3 | 1.09 | 0.79 [-1.01, +0.36] | 0.30 [-1.38, -0.31] | 17.44 [+13.99, +18.70] |
| 4 | 1.01 | 1.37 [-0.65, +1.41] | 0.36 [-1.36, -0.18] | 15.88 [+12.41, +17.35] |
| mean | 1.43 | 1.89 | 0.35 | 17.03 |

TER (per cent):

| Seed | ROVER | ConsensusMT | MultiSkeletonMT | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 1.81 | 1.02 [-1.44, -0.18] | 0.18 [-2.38, -0.91] | 12.53 [+8.97, +12.48] |
| 1 | 1.60 | 0.67 [-1.80, -0.13] | 0.06 [-2.46, -0.78] | 12.82 [+9.31, +13.07] |
| 2 | 1.48 | 1.05 [-1.16, +0.31] | 0.25 [-1.85, -0.68] | 12.91 [+9.78, +13.02] |
| 3 | 1.03 | 0.42 [-1.22, -0.06] | 0.18 [-1.46, -0.37] | 12.72 [+10.23, +13.12] |
| 4 | 0.90 | 0.48 [-0.97, +0.12] | 0.18 [-1.27, -0.29] | 11.64 [+9.14, +12.40] |
| mean | 1.36 | 0.73 | 0.17 | 12.52 |

- **`ROVER`** already has a WER of 1 to 2 %, because each system moves a block in only 30 % of the sentences and the vote outvotes it.
- **`ConsensusMT`, TER.** It is lower than that of `ROVER` in every seed (mean 0.73 against 1.36). The interval excludes 0 in seeds 0, 1 and 3 (the upper end is +0.31 in seed 2 and +0.12 in seed 4).
- **`ConsensusMT`, WER.** It is not lower: the mean is 1.89 against 1.43. Every interval includes 0 (that of seed 2 is [+0.00, +2.88], and its lower end is exactly 0).
- **`MultiSkeletonMT`** has the lowest point values of the three (no interval against `ConsensusMT`). Against `ROVER`, the whole TER interval is below 0 in every seed, and the WER interval is below 0 in four seeds (the upper end is +0.06 in seed 2).

A moved block is one edit in TER and up to six in the WER.

### Hard: a block of 2 to 4 words moves with probability 0.8

![In the hard setting, the TER of MultiSkeletonMT is below that of ROVER in every seed, with the whole 95 % interval below 0. The mean TER is 3.70 %, against 5.25 % for ConsensusMT and 16.61 % for ROVER.](../img/consensus-mt-hard.png)

`docs/img/plot_results.py` makes this figure from `docs/data/consensus-mt.json`.

WER (per cent):

| Seed | ROVER | ConsensusMT | MultiSkeletonMT | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 21.75 | 20.06 [-5.41, +1.91] | 11.69 [-13.13, -7.07] | 38.55 [+13.60, +20.21] |
| 1 | 23.50 | 20.55 [-6.34, +0.43] | 12.52 [-14.01, -8.05] | 40.37 [+13.65, +20.37] |
| 2 | 25.39 | 22.67 [-6.37, +0.67] | 16.86 [-11.91, -5.43] | 39.22 [+9.70, +17.86] |
| 3 | 22.29 | 18.78 [-6.69, -0.37] | 11.93 [-13.19, -7.45] | 38.46 [+12.61, +19.69] |
| 4 | 21.67 | 17.61 [-6.67, -1.45] | 12.60 [-11.76, -6.52] | 35.88 [+10.04, +18.42] |
| mean | 22.92 | 19.93 | 13.12 | 38.50 |

TER (per cent):

| Seed | ROVER | ConsensusMT | MultiSkeletonMT | best single |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 15.84 | 5.24 [-12.45, -8.82] | 3.49 [-14.23, -10.53] | 18.98 [+0.78, +5.58] |
| 1 | 16.20 | 5.21 [-12.88, -9.13] | 3.62 [-14.39, -10.74] | 18.96 [+0.24, +5.52] |
| 2 | 18.22 | 6.18 [-13.94, -10.23] | 4.39 [-15.53, -12.18] | 19.21 [-1.79, +3.70] |
| 3 | 17.20 | 4.97 [-14.02, -10.42] | 3.63 [-15.25, -11.92] | 17.93 [-1.60, +2.84] |
| 4 | 15.58 | 4.66 [-12.83, -9.14] | 3.34 [-14.10, -10.37] | 17.55 [-0.60, +4.49] |
| mean | 16.61 | 5.25 | 3.70 | 18.52 |

- **`ROVER`** has a WER of 22 to 25 %. Each system moves a block in 4 of 5 sentences.
- **`ConsensusMT`** has a lower WER and TER than `ROVER` in every seed. The WER interval excludes 0 in seeds 3 and 4 only, and the TER interval excludes 0 in every seed.
- **`MultiSkeletonMT`** has the whole interval below 0 for both rates in every seed.
- **The best single system** has higher rates than every combination in both settings. Only the difference to `ROVER` has an interval. In the hard setting its TER interval against `ROVER` includes 0 in seeds 2 to 4.

## Limits

- The output depends on the order of the sources, because the other sources merge in caller order, which changes a progressive alignment. The skeleton of `"mbr"` does not depend on it when the lowest sum is unique. A tie goes to the earliest source.
- TER is greedy and is not symmetric: `ter(a, b)` and `ter(b, a)` can differ.
- With M sources, `"mbr"` makes `M(M-1)` TER calls.
- Use `ConsensusMT` for text. A reordered hypothesis has the times of its tokens in a different order. With a CTM, the output follows the skeleton order, so the times of the output words can be out of order. [contract](../contract.md) allows this.
- `combine_nbest` sets the weight of each entry to `w / (1 + rank)`. A weight in a `Hypothesis` of the list is replaced.
- The networks of `result.chunks(n)` have no `skeleton` and no `originals` attribute.

## Source

Keys `rosti2007` (the method), `sim2007` (cited by `rosti2007`, not read) and `snover2006` (TER). See [sources](../sources.md).

---
[← TwoLevelROVER](TwoLevelROVER.md) · [Home](../index.md) · [MultiSkeletonMT →](MultiSkeletonMT.md)
