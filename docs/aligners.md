# Aligners

An aligner puts the sources into one network of slots. Four aligners decide the slots in different ways, and the vote on the network gives a different text when the slots differ.

| Aligner | How it builds the network |
| :--- | :--- |
| `ProgressiveAligner(order="given")` | Merges the sources one by one into the network, in caller order. The default of `ROVER`. |
| `ProgressiveAligner(order="centroid")` | The same, with the source of the lowest summed edit distance first. See [source order](order.md). |
| `StarAligner()` | The source of the lowest summed edit distance is the centre, and every other source is aligned to the centre alone. See [StarROVER](algorithms/StarROVER.md). |
| `PositionalAligner()` | Slot `j` holds token `j` of every source. The sources must have equal length. |

## Measures

- Sum of pairs (`sum_of_pairs`): for each pair of sources, the slots where the two keys differ, summed over the pairs. A lower score is a tighter alignment. The centre-star bound is about this score (Shamir 1999, Theorem 5.3; see [sources](sources.md)).
- Order sensitivity: the share of (item, permutation) pairs where the output text of `ROVER` changes when the sources are given in another order. Each item has 3 random permutations, and all aligners get the same permutations.
- WER of the vote of `ROVER` against the reference. `delta` is the WER of the aligner minus the WER of `order="given"`, with a paired bootstrap (B = 2000, 0.025 in each tail, a two-sided 95 % interval; see [confidence intervals](evaluation.md)).

## Measurement

The script is `bench/aligners.py`. The data are simulated. Each seed makes 200 reference sentences of 10 to 20 words from 50 invented words. A source is the reference with a substitution at 12 %, a deletion at 5 % and an insertion at 5 % of the words, drawn at random. Each item has 5 sources. These rates, the lengths and the number of words are choices of the script. The result depends on them.

### Substitutions, deletions and insertions

| Seed | Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Interval |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0 | `given` | 58.37 | 0.3200 | 0.0255 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `centroid` | 57.45 | 0.0000 | 0.0211 | -0.0044 | [-0.0105, +0.0017] |
| 0 | `star` | 58.79 | 0.0100 | 0.0296 | +0.0041 | [-0.0014, +0.0097] |
| 1 | `given` | 60.03 | 0.3550 | 0.0296 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `centroid` | 58.94 | 0.0000 | 0.0213 | -0.0083 | [-0.0136, -0.0033] |
| 1 | `star` | 60.07 | 0.0133 | 0.0323 | +0.0027 | [-0.0034, +0.0089] |
| 2 | `given` | 58.74 | 0.3033 | 0.0244 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `centroid` | 57.99 | 0.0000 | 0.0194 | -0.0050 | [-0.0102, +0.0000] |
| 2 | `star` | 59.05 | 0.0083 | 0.0244 | +0.0000 | [-0.0059, +0.0060] |
| 3 | `given` | 59.84 | 0.3083 | 0.0246 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `centroid` | 59.20 | 0.0000 | 0.0220 | -0.0026 | [-0.0080, +0.0029] |
| 3 | `star` | 60.15 | 0.0150 | 0.0263 | +0.0016 | [-0.0036, +0.0071] |
| 4 | `given` | 59.61 | 0.3433 | 0.0288 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `centroid` | 58.84 | 0.0000 | 0.0232 | -0.0056 | [-0.0109, -0.0007] |
| 4 | `star` | 59.98 | 0.0083 | 0.0285 | -0.0003 | [-0.0066, +0.0057] |

Mean over the 5 seeds, and a paired bootstrap over the 1,000 items of all seeds:

| Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Pooled interval |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `given` | 59.32 | 0.3260 | 0.0266 | +0.0000 | [+0.0000, +0.0000] |
| `centroid` | 58.49 | 0.0000 | 0.0214 | -0.0052 | [-0.0076, -0.0028] |
| `star` | 59.61 | 0.0110 | 0.0282 | +0.0016 | [-0.0009, +0.0041] |

- `order="centroid"` gives the lowest sum of pairs and the lowest mean WER. Its pooled interval excludes 0, and so do the intervals of seeds 1 and 4.
- `StarAligner` is not better than `order="given"`. Its sum of pairs is higher in all 5 seeds, and its WER is higher in 3 seeds, equal in 1 and lower in 1. All five seed intervals hold 0, and so does the pooled interval.
- The star is much less sensitive to the order than `given` (about 1 % against 33 %). It is not as insensitive as `centroid`, which has none. A permutation changes the star through the gaps and through the tie rule of the vote.
- A centre that is close to all sources does not give a tight alignment of the others to each other. With 5 sources, Theorem 5.3 allows a score up to 8/5 of the optimum.

### Substitutions only

All sources have the length of the reference, so `PositionalAligner` applies. A source is the reference with a substitution at 12 %, and no deletion or insertion.

| Seed | Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Interval |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0 | `given` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 0 | `centroid` | 33.62 | 0.0000 | 0.0014 | +0.0000 | [-0.0014, +0.0014] |
| 0 | `star` | 33.62 | 0.0033 | 0.0014 | +0.0000 | [-0.0010, +0.0010] |
| 0 | `positional` | 33.62 | 0.0167 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `given` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 1 | `centroid` | 34.03 | 0.0000 | 0.0010 | -0.0003 | [-0.0010, +0.0000] |
| 1 | `star` | 34.03 | 0.0000 | 0.0010 | -0.0003 | [-0.0010, +0.0000] |
| 1 | `positional` | 34.03 | 0.0150 | 0.0013 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `given` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 2 | `centroid` | 33.26 | 0.0000 | 0.0010 | -0.0007 | [-0.0017, +0.0000] |
| 2 | `star` | 33.26 | 0.0000 | 0.0010 | -0.0007 | [-0.0017, +0.0000] |
| 2 | `positional` | 33.26 | 0.0200 | 0.0017 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `given` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 3 | `centroid` | 34.19 | 0.0000 | 0.0013 | -0.0003 | [-0.0010, +0.0000] |
| 3 | `star` | 34.19 | 0.0000 | 0.0013 | -0.0003 | [-0.0010, +0.0000] |
| 3 | `positional` | 34.19 | 0.0183 | 0.0016 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `given` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |
| 4 | `centroid` | 34.01 | 0.0000 | 0.0010 | +0.0000 | [-0.0010, +0.0010] |
| 4 | `star` | 34.01 | 0.0000 | 0.0010 | +0.0000 | [-0.0010, +0.0010] |
| 4 | `positional` | 34.01 | 0.0167 | 0.0010 | +0.0000 | [+0.0000, +0.0000] |

Mean over the 5 seeds, and a paired bootstrap over the 1,000 items of all seeds:

| Aligner | Sum of pairs | Order sensitivity | WER | `delta` vs `given` | Pooled interval |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `given` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |
| `centroid` | 33.82 | 0.0000 | 0.0011 | -0.0003 | [-0.0007, +0.0001] |
| `star` | 33.82 | 0.0007 | 0.0011 | -0.0003 | [-0.0007, +0.0001] |
| `positional` | 33.82 | 0.0173 | 0.0014 | +0.0000 | [+0.0000, +0.0000] |

- The sum of pairs is the same for all four aligners in every seed: each finds the alignment by position.
- The WER differs only through the ties of the vote. All pooled intervals hold 0.
- `PositionalAligner` and `given` have the same order sensitivity in every seed (0.0173 in the mean). Their networks are the same here, and the permutations are the same for all aligners. A tie in a slot goes to the first supporter in merge order, and the merge order of both is the caller order.

## Limits

- The data are simulated, with independent errors. Sources with shared errors, or with long deletions, can give other results.
- A bound on the sum of pairs does not bound the WER of the vote.

## Source

The sum of pairs and the centre-star bound are from Shamir (1999), key `shamir_lec05`. The order sensitivity and the comparison are pyrover's own. See [sources](sources.md).
