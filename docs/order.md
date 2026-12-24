# Source order

**In short.** The order in which you give the sources can change the result, for example when the vote is a tie. Give your best source first, or ask pyrover for an order that does not depend on yours. You do not need this page to use ROVER.

## A first example

```python
from pyrover import ROVER

print(ROVER()(["cat", "hat"]), ROVER()(["hat", "cat"]))  # cat hat
fixed = ROVER(order="canonical")
print(fixed(["cat", "hat"]), fixed(["hat", "cat"]))  # cat cat
```

With one vote for each word, the first source wins. With `order="canonical"`, pyrover sorts the sources itself, so both calls give the same word.

## Common tasks

- I want to choose an order -> [Orders](#orders)
- I want to know how a tie is decided -> [Ties](#ties)
- I want to get the same output for every order -> [Example](#example)
- I want to know how much time an order takes -> [Cost](#cost)

## Why the order matters

Progressive alignment depends on the merge order. A merge order that comes from the content of the sources alone is the same for every order in which the caller gives the sources, so the output is also the same. The one exception is two sources that are equal in weight, tokens and name: they are interchangeable, so the output is the same.

## Orders

| `order` | Merge order |
| :--- | :--- |
| `"given"` | caller order. The default |
| `"weight"` | weight descending, then caller order |
| `"canonical"` | weight descending, token count descending, the tuple of `repr(value)` of the tokens ascending, source name ascending, the tuple of `repr((start, end, conf))` of the tokens ascending, the tuple of `own_times` of the tokens ascending (`False` first), then caller order |
| `"centroid"` | summed edit distance to all other sources ascending, then the `"canonical"` chain |

The edit distance of `"centroid"` is the number of substitutions, deletions and insertions of `edit_counts` on the token values. A source with a small sum is close to all other sources, so it seeds the network. `repr` gives a string order, so `10` comes before `9`.

`StarAligner` takes no `order`: the centre merges first, and the other sources merge in caller order. `TreeAligner` keeps the merge order of its base. `IterativeAligner` does too: after a cycle, `network.order` is the merge order of the start network, so each cycle leaves the tie rule of the vote as it was.

Use `ROVER(order=...)` or `CrowdKitROVER(..., order=...)`. `ROVER` raises `ValueError` when it gets both `aligner` and an `order` other than `"given"`: put the order in the aligner then.

## Cost

`"canonical"` sorts the sources, which costs less than a millisecond for 5 sources of 2,000 tokens. `"centroid"` computes K * (K - 1) / 2 edit distances, each pair once, with the linear-memory `edit_counts`.

| Case | `"canonical"` order | `"centroid"` order | Full `build` with `"canonical"` |
| :--- | :--- | :--- | :--- |
| 5 sources of 2,000 tokens (10 distances) | 0.8 ms | 4.3 s | 2.6 s |
| 9 sources of 30 tokens (36 distances) | 0.02 ms | 3.2 ms | 3.5 ms |

The sources are noisy copies of one reference (10 % disagreement) from the `bench/speed.py` generator. Times come from one run on the machine of `docs/performance.md` for the long case and the best of 50 runs for the short case. For long sources the distances cost more than the alignment, so use `"canonical"` there.

## Ties

`ROVER` ranks the candidates of a slot by score, then by weight, then by the position in merge order of the first supporter. A tie in score and weight goes to the candidate whose first supporter is earliest in merge order. Thus the order decides ties as well as the alignment. With `order="given"` and the sources in rank order, best first, a tie goes to the tied candidate that the best-ranked source among its supporters supports first. With `order="centroid"`, a tie goes to the source with the smallest summed distance, which can be a weak source. Tiny rank weights, for example `weights=[1 - 1e-6 * i for i in range(k)]`, change the scores under any order. Of two candidates with the same number of votes, the candidate whose supporters have the smaller sum of rank positions wins. This is not always the candidate of the best source. With 5 sources that give a, b, b, c and a, the candidate b (positions 1 and 2) wins against a (positions 0 and 4), and without the weights the tie goes to a. Two sums that are equal in exact arithmetic can differ after the rounding of floats, for example positions 1 and 4 against 2 and 3. The rounding then decides the slot, and the decision has no flag `tie`.

The tables come from `bench/ties.py` on the six public sets of [the benchmark](benchmark.md). The outputs of the systems are not in this repository. The sources are the `k` best systems of the development part, in rank order. `k` is 3, 5 and the value that the development part chose for `ROVER`. All numbers are on the test part. A tied slot is a slot with the flag `tie` in `Decision.flags`.

Tied slots are 2.1 % to 11.1 % of the slots with 2 or more candidates. With 3 sources, the share is 8.2 % to 11.1 %. With more sources, the share is smaller. With rank weights, at most 57 tied slots remain in one row, and with 3 sources none remain.

![The share of tied slots falls on every set when more sources vote: 8.2 to 11.1 % with 3 sources, and 2.1 % with 13 sources on Common Voice 17.](img/ties-share.png)

`docs/img/plot_results.py` makes this figure from `docs/data/ties.json`.

| Set | Sources | Slots with 2 or more candidates | Tied slots | Tied, % | Tied slots with rank weights |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | 3,763 | 393 | 10.4 | 0 |
| Common Voice 17 | 5 | 6,778 | 519 | 7.7 | 9 |
| Common Voice 17 | 13 | 15,450 | 321 | 2.1 | 5 |
| FLEURS | 3 | 385 | 34 | 8.8 | 0 |
| FLEURS | 5 | 583 | 26 | 4.5 | 7 |
| MINDS-14 | 3 | 657 | 54 | 8.2 | 0 |
| MINDS-14 | 5 | 898 | 43 | 4.8 | 5 |
| MLS | 3 | 2,320 | 234 | 10.1 | 0 |
| MLS | 5 | 4,613 | 264 | 5.7 | 57 |
| MLS | 9 | 5,910 | 179 | 3.0 | 8 |
| mTEDx | 3 | 512 | 54 | 10.5 | 0 |
| mTEDx | 5 | 776 | 41 | 5.3 | 2 |
| VoxPopuli | 3 | 2,682 | 298 | 11.1 | 0 |
| VoxPopuli | 5 | 3,772 | 132 | 3.5 | 34 |

![WER of three orders minus the WER of best first, on 14 rows of set and number of sources. The 95 % interval is above 0 in 3 rows of worst first and in 3 rows of centroid, and below 0 in 1 and 1. With rank weights every interval holds 0.](img/ties-difference.png)

`docs/img/plot_results.py` makes this figure from `docs/data/ties.json`.

The WER in %, for the four variants. Worst first is `ROVER()` with the sources in reverse rank order.

| Set | Sources | Best first | Worst first | `centroid` | `centroid` with rank weights |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | 3.88 | 3.88 | 3.88 | 3.88 |
| Common Voice 17 | 5 | 3.53 | 3.50 | 3.51 | 3.54 |
| Common Voice 17 | 13 | 3.19 | 3.23 | 3.18 | 3.19 |
| FLEURS | 3 | 1.56 | 1.60 | 1.60 | 1.56 |
| FLEURS | 5 | 1.53 | 1.53 | 1.56 | 1.55 |
| MINDS-14 | 3 | 10.15 | 10.05 | 10.06 | 10.12 |
| MINDS-14 | 5 | 10.76 | 10.71 | 10.80 | 10.74 |
| MLS | 3 | 9.75 | 9.84 | 9.84 | 9.75 |
| MLS | 5 | 9.05 | 8.94 | 9.07 | 9.11 |
| MLS | 9 | 8.97 | 8.81 | 8.98 | 8.97 |
| mTEDx | 3 | 9.05 | 9.15 | 8.98 | 9.04 |
| mTEDx | 5 | 8.84 | 8.88 | 8.81 | 8.84 |
| VoxPopuli | 3 | 15.43 | 15.86 | 15.62 | 15.40 |
| VoxPopuli | 5 | 15.48 | 15.54 | 15.62 | 15.52 |

The WER of a variant minus the WER of best first, in points, with the 95 % paired interval over the groups of the test part. Bold: the interval does not contain 0.

| Set | Sources | Worst first | `centroid` | `centroid` with rank weights |
| :--- | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | +0.00 [-0.03, +0.04] | -0.00 [-0.03, +0.02] | +0.00 [+0.00, +0.00] |
| Common Voice 17 | 5 | -0.03 [-0.08, +0.02] | -0.03 [-0.06, +0.01] | +0.01 [-0.00, +0.02] |
| Common Voice 17 | 13 | **+0.04 [+0.01, +0.08]** | -0.01 [-0.04, +0.02] | +0.00 [-0.02, +0.03] |
| FLEURS | 3 | +0.04 [-0.03, +0.11] | +0.04 [-0.02, +0.11] | +0.00 [+0.00, +0.00] |
| FLEURS | 5 | +0.00 [-0.07, +0.07] | +0.03 [-0.03, +0.09] | +0.02 [+0.00, +0.05] |
| MINDS-14 | 3 | -0.11 [-0.29, +0.07] | -0.09 [-0.21, +0.03] | -0.03 [-0.09, +0.03] |
| MINDS-14 | 5 | -0.05 [-0.20, +0.11] | +0.05 [-0.12, +0.21] | -0.02 [-0.15, +0.12] |
| MLS | 3 | **+0.09 [+0.03, +0.17]** | **+0.08 [+0.03, +0.14]** | -0.00 [-0.04, +0.02] |
| MLS | 5 | -0.11 [-0.32, +0.09] | +0.02 [-0.04, +0.10] | +0.07 [-0.00, +0.16] |
| MLS | 9 | **-0.16 [-0.29, -0.07]** | +0.00 [-0.04, +0.05] | +0.00 [-0.05, +0.06] |
| mTEDx | 3 | +0.10 [-0.06, +0.20] | **-0.07 [-0.11, -0.03]** | -0.01 [-0.03, +0.00] |
| mTEDx | 5 | +0.04 [-0.06, +0.11] | -0.03 [-0.14, +0.09] | +0.00 [-0.03, +0.03] |
| VoxPopuli | 3 | **+0.43 [+0.25, +0.67]** | **+0.19 [+0.06, +0.35]** | -0.03 [-0.09, +0.03] |
| VoxPopuli | 5 | +0.06 [-0.06, +0.19] | **+0.13 [+0.02, +0.27]** | +0.04 [-0.06, +0.15] |

Worst first is worse than best first in 3 rows and better in 1 row (MLS with 9 sources). `centroid` is worse than best first in 3 rows and better in 1 row (mTEDx with 3 sources). With rank weights, no interval excludes 0. In the other rows, the interval contains 0, so the tables show no difference there. MLS and mTEDx have 5 and 4 groups in the test part, so their intervals are weak. The rank order has no gain that holds on every set.

## Example

```python
from pyrover import ROVER

sources = ["the red door", "the door", "a red door", "the red"]
for order in ("canonical", "centroid"):
    rover = ROVER(order=order)
    assert rover(sources) == rover(sources[::-1])
    print(order, rover(sources))
# canonical the red door
# centroid the red door
```

---
[← DistanceCost](algorithms/DistanceCost.md) · [Home](index.md) · [Member gaps →](gaps.md)
