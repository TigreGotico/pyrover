# Aligners

**In short.** An aligner is the part of pyrover that puts the versions side by side, word by word, before the vote. This page compares the aligners, for people who want to change the default one. You do not need this page to use ROVER.

New to this? Read [Inside ROVER](guide/inside.md) first.

## A first example

```python
from pyrover import ROVER

print(ROVER().align(["the cat sat", "the cat sat down", "a cat sat"]).pretty())
```

```text
the cat sat *
the cat sat down
a   cat sat *
```

Each line is one source and each column is one position, called a [slot](concepts.md#glossary). `*` means that the source has no word there.

## Common tasks

- I want to see which aligners exist -> [The aligners](#the-aligners)
- I want to know what the columns of the tables mean -> [Measures](#measures)
- I want to see which aligner makes the fewest errors -> [Substitutions, deletions and insertions](#substitutions-deletions-and-insertions)
- I want to see the case where no word is missing or added -> [Substitutions only](#substitutions-only)
- I want to know what decides between two alignments of equal cost -> [Ties of the alignment](order.md#ties-of-the-alignment)
- I want to know what the results do not show -> [Limits](#limits)

## The aligners

An aligner puts the sources into one network of slots. Seven aligner classes decide the slots in different ways, and the vote on the network gives a different text when the slots differ.

| Aligner | How it builds the network |
| :--- | :--- |
| `ProgressiveAligner(order="given")` | Merges the sources one by one into the network, in caller order. The default of `ROVER`. |
| `ProgressiveAligner(order="centroid")` | The same, with the source of the lowest summed edit distance first. See [source order](order.md). |
| `StarAligner()` | The source of the lowest summed edit distance is the centre, and every other source is aligned to the centre alone. See [StarROVER](algorithms/StarROVER.md). |
| `IterativeAligner(base)` | Builds the network of `base`, then realigns each source with the others, for 2 rounds by default. See [IterativeROVER](algorithms/IterativeROVER.md). |
| `TreeAligner(base)` | Builds the network of `base`, then cuts the sources into two groups at each edge of a tree and aligns the groups again. See [TreeAligner](algorithms/TreeAligner.md). The tables of this page do not include it. |
| `POAligner()` | Aligns the sources one by one to a partial order graph. Each group of aligned nodes becomes a slot. See [POAROVER](algorithms/POAROVER.md) and [Alignment compared](algorithms/alignment-compared.md). The tables of this page do not include it. |
| `PositionalAligner()` | Slot `j` holds token `j` of every source. The sources must have equal length. |
| `MBRAligner()` | Aligns every source with the word sequence that the loop of [MBRDecoding](algorithms/MBRDecoding.md) ends with. The tables of this page do not include it. |

The rows of the iterative aligners in the tables are:

| Row | Aligner |
| :--- | :--- |
| `iterative` | `IterativeAligner(ProgressiveAligner())`, with the defaults: 2 rounds, `keep="always"` |
| `iter_better` | The same with `keep="better"` |
| `iter_stable` | The same with `rounds=10, until="stable"` |
| `iter_centroid` | `IterativeAligner(ProgressiveAligner(order="centroid"))`, with the defaults |

## Measures

- Sum of pairs (`pyrover.metrics.sum_of_pairs`): for each pair of sources, the slots where the two keys differ, summed over the pairs. A lower score is a tighter alignment. The centre-star bound is about this score (Shamir 1999, Theorem 5.3; see [sources](sources.md)).
- Order sensitivity: the share of (item, permutation) pairs where the output text of `ROVER` changes when the sources are given in another order. Each item has 3 random permutations, and all aligners get the same permutations.
- WER of the vote of `ROVER` against the reference. `delta` is the WER of the aligner minus the WER of `order="given"`, with a paired bootstrap (B = 2000, 0.025 in each tail, a two-sided 95 % interval; see [confidence intervals](evaluation.md)).

## Measurement

The data are simulated. The script is `bench/aligners.py`. It writes the counts of every item to `docs/data/aligners.json` and prints the tables of this page.

- Each seed makes 200 reference sentences of 10 to 20 words from 50 invented words.
- A source is the reference with a substitution at 12 %, a deletion at 5 % and an insertion at 5 % of the words, drawn at random.
- Each item has 5 sources.

These rates, the lengths and the number of words are choices of the script. The result depends on them.

### Substitutions, deletions and insertions

With missing and added words, `order="centroid"` and each form of iteration have a lower WER than the default. No aligner is shown to beat `order="centroid"`.

![Against given, every aligner except star has a 95 % interval below 0, and iter_centroid has the lowest WER, 2.03 % against 2.66 %. No aligner has an interval below 0 against centroid.](img/aligners-mixed.png)

`docs/img/plot_results.py` makes this figure from `docs/data/aligners.json`.

| Seed | Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Interval |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0 | `given` | 58.37 | 0.3200 | 0.0255 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `centroid` | 57.45 | 0.0000 | 0.0211 | -0.0044 | [-0.0105, +0.0017] |
| 0 | `star` | 58.79 | 0.0100 | 0.0296 | +0.0041 | [-0.0014, +0.0097] |
| 0 | `iterative` | 57.79 | 0.2000 | 0.0197 | -0.0058 | [-0.0102, -0.0020] |
| 0 | `iter_better` | 57.54 | 0.2267 | 0.0187 | -0.0068 | [-0.0110, -0.0033] |
| 0 | `iter_stable` | 57.79 | 0.2000 | 0.0197 | -0.0058 | [-0.0102, -0.0020] |
| 0 | `iter_centroid` | 57.53 | 0.0000 | 0.0180 | -0.0075 | [-0.0132, -0.0021] |
| 1 | `given` | 60.03 | 0.3550 | 0.0296 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `centroid` | 58.94 | 0.0000 | 0.0213 | -0.0083 | [-0.0136, -0.0033] |
| 1 | `star` | 60.07 | 0.0133 | 0.0323 | +0.0027 | [-0.0034, +0.0089] |
| 1 | `iterative` | 59.23 | 0.2417 | 0.0233 | -0.0063 | [-0.0098, -0.0032] |
| 1 | `iter_better` | 58.95 | 0.2550 | 0.0220 | -0.0077 | [-0.0108, -0.0047] |
| 1 | `iter_stable` | 59.23 | 0.2400 | 0.0233 | -0.0063 | [-0.0098, -0.0032] |
| 1 | `iter_centroid` | 59.00 | 0.0000 | 0.0203 | -0.0093 | [-0.0141, -0.0050] |
| 2 | `given` | 58.74 | 0.3033 | 0.0244 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `centroid` | 57.99 | 0.0000 | 0.0194 | -0.0050 | [-0.0102, +0.0000] |
| 2 | `star` | 59.05 | 0.0083 | 0.0244 | +0.0000 | [-0.0059, +0.0060] |
| 2 | `iterative` | 58.09 | 0.2300 | 0.0221 | -0.0023 | [-0.0050, +0.0000] |
| 2 | `iter_better` | 57.85 | 0.2333 | 0.0211 | -0.0033 | [-0.0059, -0.0013] |
| 2 | `iter_stable` | 58.09 | 0.2300 | 0.0221 | -0.0023 | [-0.0050, +0.0000] |
| 2 | `iter_centroid` | 57.95 | 0.0000 | 0.0191 | -0.0053 | [-0.0105, -0.0007] |
| 3 | `given` | 59.84 | 0.3083 | 0.0246 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `centroid` | 59.20 | 0.0000 | 0.0220 | -0.0026 | [-0.0080, +0.0029] |
| 3 | `star` | 60.15 | 0.0150 | 0.0263 | +0.0016 | [-0.0036, +0.0071] |
| 3 | `iterative` | 59.55 | 0.2317 | 0.0250 | +0.0003 | [-0.0029, +0.0035] |
| 3 | `iter_better` | 59.19 | 0.2567 | 0.0223 | -0.0023 | [-0.0042, -0.0003] |
| 3 | `iter_stable` | 59.55 | 0.2283 | 0.0250 | +0.0003 | [-0.0029, +0.0035] |
| 3 | `iter_centroid` | 59.27 | 0.0000 | 0.0214 | -0.0033 | [-0.0085, +0.0019] |
| 4 | `given` | 59.61 | 0.3433 | 0.0288 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `centroid` | 58.84 | 0.0000 | 0.0232 | -0.0056 | [-0.0109, -0.0007] |
| 4 | `star` | 59.98 | 0.0083 | 0.0285 | -0.0003 | [-0.0066, +0.0057] |
| 4 | `iterative` | 59.05 | 0.2283 | 0.0232 | -0.0056 | [-0.0092, -0.0026] |
| 4 | `iter_better` | 58.73 | 0.2517 | 0.0225 | -0.0063 | [-0.0093, -0.0036] |
| 4 | `iter_stable` | 59.05 | 0.2283 | 0.0232 | -0.0056 | [-0.0092, -0.0026] |
| 4 | `iter_centroid` | 58.90 | 0.0000 | 0.0229 | -0.0060 | [-0.0116, -0.0007] |

The sum of pairs, the order sensitivity and the WER are means over the 5 seeds. `delta` and its interval come from one paired bootstrap over the 1,000 items of all seeds. The mean of the five seed deltas can differ from the pooled `delta` in the last digit.

| Aligner | Sum of pairs (mean) | Order sensitivity (mean) | WER (mean) | Pooled `delta` vs `given` | Pooled interval |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `given` | 59.32 | 0.3260 | 0.0266 | +0.0000 | [+0.0000, +0.0000] |
| `centroid` | 58.49 | 0.0000 | 0.0214 | -0.0052 | [-0.0076, -0.0028] |
| `star` | 59.61 | 0.0110 | 0.0282 | +0.0016 | [-0.0009, +0.0041] |
| `iterative` | 58.74 | 0.2263 | 0.0227 | -0.0039 | [-0.0054, -0.0024] |
| `iter_better` | 58.45 | 0.2447 | 0.0213 | -0.0053 | [-0.0066, -0.0041] |
| `iter_stable` | 58.74 | 0.2253 | 0.0227 | -0.0039 | [-0.0054, -0.0024] |
| `iter_centroid` | 58.53 | 0.0000 | 0.0203 | -0.0063 | [-0.0086, -0.0040] |

The same bootstrap for the two other measures of the table, the mean sum of pairs and the order sensitivity, with the paired 95 % interval. Below 0 is a lower value than that of the base:

| Aligner | Sum of pairs vs `given` | Sum of pairs vs `centroid` | Order sensitivity vs `given` |
| :--- | ---: | ---: | ---: |
| `centroid` | -0.83 [-1.00, -0.67] | - | -0.326 [-0.350, -0.303] |
| `star` | +0.29 [+0.12, +0.49] | +1.12 [+0.97, +1.27] | -0.315 [-0.339, -0.292] |
| `iterative` | -0.58 [-0.70, -0.46] | +0.26 [+0.13, +0.39] | -0.100 [-0.117, -0.083] |
| `iter_better` | -0.86 [-0.98, -0.76] | -0.03 [-0.16, +0.10] | -0.081 [-0.097, -0.066] |
| `iter_stable` | -0.58 [-0.70, -0.46] | +0.26 [+0.13, +0.39] | -0.101 [-0.118, -0.084] |
| `iter_centroid` | -0.79 [-0.95, -0.63] | +0.04 [-0.04, +0.12] | -0.326 [-0.350, -0.303] |

#### `centroid` and `star`

- Among `given`, `centroid` and `star`, `order="centroid"` gives the lowest sum of pairs and the lowest mean WER. Its pooled interval excludes 0, and so do the intervals of seeds 1 and 4.
- `iter_better` has a lower mean sum of pairs than `centroid`, and `iter_centroid` a lower mean WER. Neither difference is shown, because both intervals hold 0. The table above has the first interval, and the [table below](#the-difference-to-centroid) has the second one.
- `StarAligner` is not better than `order="given"`. Its sum of pairs is higher in all 5 seeds, and its WER is higher in 3 seeds, equal in 1 and lower in 1. All five seed intervals hold 0, and so does the pooled interval.
- The star is much less sensitive to the order than `given` (about 1 % against 33 %). It is not as insensitive as `centroid`, which has none. A permutation changes the star through the gaps and through the tie rule of the vote.
- A centre that is close to all sources does not give a tight alignment of the others to each other. With 5 sources, Theorem 5.3 allows a score up to 8/5 of the optimum.

#### The iterative aligners

- The iteration helps. `iterative` has a lower sum of pairs (58.74 against 59.32) and a lower WER than `given`. The pooled WER interval excludes 0, and so do those of seeds 0, 1 and 4. In seed 3 the WER is higher by 0.0003.
- `keep="better"` gives the lowest mean sum of pairs (58.45) and, with `iterative`, a pooled interval that excludes 0 (-0.0053). Its WER (0.0213) shows no difference from that of `centroid` (0.0214).
- The sum of pairs of `keep="better"` is lower than that of `iterative` (-0.29 [-0.34, -0.23]) because a realignment that raises it is refused.
- `iter_stable` (up to 10 rounds, stop at a cycle without change) gives the same mean sum of pairs, WER and pooled interval as `iterative` with 2 rounds.
- More rounds give no gain here, in line with the remark of Barton and Sternberg on iterations beyond two.
- The iteration lowers the order sensitivity of `given` (0.3260) to 0.2263 (`iterative`) and 0.2447 (`iter_better`). It cannot remove it, because the realignment keeps the merge order of the start network and a tie goes to the first supporter in that order.

#### `iter_centroid`

`iter_centroid` has the lowest mean WER (0.0203 against 0.0214 for `centroid`), and a lower WER in each of the 5 seeds. The paired interval of `iter_centroid` against `centroid` holds 0 (table below), so the gain over `centroid` is not shown to be more than chance. Its order sensitivity is 0.

Its sum of pairs is higher than that of `centroid` in 4 seeds (58.53 against 58.49 in the mean), but the pooled interval holds 0. It can be higher, because the realignment minimises the cost of `ZeroOne`, and this is not the sum of pairs.

#### The difference to `centroid`

The same bootstrap, with `centroid` as the base of the difference (`delta` is the WER of the row minus the WER of `centroid`):

| Aligner | `delta` vs `centroid` | Pooled interval |
| :--- | ---: | :--- |
| `given` | +0.0052 | [+0.0028, +0.0076] |
| `star` | +0.0068 | [+0.0050, +0.0088] |
| `iterative` | +0.0013 | [-0.0008, +0.0035] |
| `iter_better` | -0.0001 | [-0.0022, +0.0022] |
| `iter_stable` | +0.0013 | [-0.0008, +0.0035] |
| `iter_centroid` | -0.0011 | [-0.0023, +0.0002] |

No form of iteration is shown to beat `order="centroid"` on this benchmark: every interval holds 0.

### Substitutions only

All sources have the length of the reference, so `PositionalAligner` applies. A source is the reference with a substitution at 12 %, and no deletion or insertion.

![With substitutions only, every 95 % interval against given holds 0. The WER is 0.14 % for given and 0.11 % for centroid.](img/aligners-substitutions.png)

`docs/img/plot_results.py` makes this figure from `docs/data/aligners.json`.

| Seed | Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Interval |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0 | `given` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `centroid` | 33.62 | 0.0000 | 0.0014 | +0.0000 | [-0.0014, +0.0014] |
| 0 | `star` | 33.62 | 0.0033 | 0.0014 | +0.0000 | [-0.0010, +0.0010] |
| 0 | `positional` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `iterative` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `iter_better` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `iter_stable` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `iter_centroid` | 33.62 | 0.0000 | 0.0014 | +0.0000 | [-0.0014, +0.0014] |
| 1 | `given` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `centroid` | 34.03 | 0.0000 | 0.0010 | -0.0003 | [-0.0010, +0.0000] |
| 1 | `star` | 34.03 | 0.0000 | 0.0010 | -0.0003 | [-0.0010, +0.0000] |
| 1 | `positional` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `iterative` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `iter_better` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `iter_stable` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `iter_centroid` | 34.03 | 0.0000 | 0.0010 | -0.0003 | [-0.0010, +0.0000] |
| 2 | `given` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `centroid` | 33.26 | 0.0000 | 0.0010 | -0.0007 | [-0.0017, +0.0000] |
| 2 | `star` | 33.26 | 0.0000 | 0.0010 | -0.0007 | [-0.0017, +0.0000] |
| 2 | `positional` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `iterative` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `iter_better` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `iter_stable` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `iter_centroid` | 33.26 | 0.0000 | 0.0010 | -0.0007 | [-0.0017, +0.0000] |
| 3 | `given` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `centroid` | 34.19 | 0.0000 | 0.0013 | -0.0003 | [-0.0010, +0.0000] |
| 3 | `star` | 34.19 | 0.0000 | 0.0013 | -0.0003 | [-0.0010, +0.0000] |
| 3 | `positional` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `iterative` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `iter_better` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `iter_stable` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `iter_centroid` | 34.19 | 0.0000 | 0.0013 | -0.0003 | [-0.0010, +0.0000] |
| 4 | `given` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `centroid` | 34.01 | 0.0000 | 0.0010 | +0.0000 | [-0.0010, +0.0010] |
| 4 | `star` | 34.01 | 0.0000 | 0.0010 | +0.0000 | [-0.0010, +0.0010] |
| 4 | `positional` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `iterative` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `iter_better` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `iter_stable` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `iter_centroid` | 34.01 | 0.0000 | 0.0010 | +0.0000 | [-0.0010, +0.0010] |

The sum of pairs, the order sensitivity and the WER are means over the 5 seeds. `delta` and its interval come from one paired bootstrap over the 1,000 items of all seeds. The mean of the five seed deltas can differ from the pooled `delta` in the last digit.

| Aligner | Sum of pairs (mean) | Order sensitivity (mean) | WER (mean) | Pooled `delta` vs `given` | Pooled interval |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `given` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `centroid` | 33.82 | 0.0000 | 0.0011 | -0.0003 | [-0.0007, +0.0001] |
| `star` | 33.82 | 0.0007 | 0.0011 | -0.0003 | [-0.0007, +0.0001] |
| `positional` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `iterative` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `iter_better` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `iter_stable` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `iter_centroid` | 33.82 | 0.0000 | 0.0011 | -0.0003 | [-0.0007, +0.0001] |

- The sum of pairs is the same for all eight aligners in every seed: each finds the alignment by position.
- The WER differs only through the ties of the vote. All pooled intervals hold 0. `iterative`, `iter_better` and `iter_stable` have the same sum of pairs, WER and order sensitivity as `given` in every seed.
- `PositionalAligner` and `given` have the same order sensitivity in every seed (0.0173 in the mean). Their networks are the same here, and the permutations are the same for all aligners.
- A tie in a slot goes to the first supporter in merge order, and the merge order of both is the caller order.

## Limits

- The data are simulated, with independent errors. Sources with shared errors, or with long deletions, can give other results.
- A bound on the sum of pairs does not bound the WER of the vote.

## Source

The sum of pairs and the centre-star bound are from Shamir (1999), key `shamir_lec05`. The refinement is from Barton and Sternberg (1987), key `barton1987`, and the acceptance rule of `iter_better` and the stop rule of `iter_stable` are taken from Edgar (2004), key `edgar2004`. `TreeAligner` is his refinement. The order sensitivity and the comparison are pyrover's own. See [sources](sources.md).

---
[← Crowd answers](domains/crowd.md) · [Home](index.md) · [Alignment compared →](algorithms/alignment-compared.md)
