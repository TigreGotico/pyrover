# Source order

**In short.** The order in which you give the sources can change the result, for example when the vote is a tie. Give your best source first, or ask pyrover for an order that does not depend on yours. You do not need this page to use ROVER.

New to this? Read [When a vote fails](guide/limits.md) first.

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
- I want to know how a tie of the vote is decided -> [Ties](#ties)
- I want equal words to share a slot when two alignments cost the same -> [Ties of the alignment](#ties-of-the-alignment)
- I want to get the same output for every order -> [Example](#example)
- I want to know how much time an order takes -> [Cost](#cost)

## Why the order matters

Progressive alignment depends on the merge order. A merge order that comes from the content of the sources alone is the same for every order in which the caller gives the sources, so the output is also the same.

The one exception is two sources that are equal in weight, tokens and name. They are interchangeable, so the output is the same.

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

For long sources the distances cost more than the alignment, so use `"canonical"` there.

The sources are noisy copies of one reference (10 % disagreement) from the `bench/speed.py` generator. Times come from one run on the machine of `docs/performance.md` for the long case and the best of 50 runs for the short case.

## Ties of the alignment

Before the vote, pyrover puts the sources side by side. Two ways to do this can have the same cost, and the choice between them can decide the output.

**Why ties occur.** With `ZeroOne`, a pair of two different words costs 1, and so does a skipped word on either side. So two pairs of different words cost the same as a deletion and an insertion.

**The default rule.** It reads the alignment from the end, and takes the pair first, then the deletion, then the insertion. The SCTK `rover` also takes the pair at an equal cost (`src/sclite/net_dp.c`, line 256, key `sctk_net_dp` in [sources](sources.md)).

A fixed merge order makes the output the same for every caller order, but it does not make the tie go the way that you want.

### A tie that an equal word can decide

The sources are "cold wet day", "cold day again" and "again day". The second source joins the first with cost 2 in two ways:

| Alignment of "cold day again" | Cost | Equal words in one slot |
| :--- | :--- | :--- |
| "day" under "wet", "again" under "day" | 2 pairs of different words | "cold" |
| nothing under "wet", "day" under "day", "again" in its own slot | 1 deletion and 1 insertion | "cold", "day" |

The default takes the pairs, so the two "day" do not vote together, and "wet" stays in the output.

With `prefer="most_equal"`, the aligner takes the alignment with the most equal words among those of the lowest cost. The default rule decides the ties that remain. An equal word is a pair where the key of the token is a candidate of the slot.

```python
from pyrover import ROVER, ProgressiveAligner

sources = ["cold wet day", "cold day again", "again day"]
print(ROVER()(sources))                                                  # cold wet day
print(ROVER(aligner=ProgressiveAligner(prefer="most_equal"))(sources))   # cold day
```

**Why `most_equal` exists.** Two sources that wrote the same word agree, and they can only vote together in one slot. It is a rule of pyrover, not of Fiscus 1997, whose section 2.1 names no tie rule. It is the rule that [`alignment`](metrics.md) uses for two sequences. The cost of the alignment stays the lowest one.

#### Which classes take `prefer`

| Class | `prefer` |
| :--- | :--- |
| `ProgressiveAligner`, `CrowdKitROVER`, `SplitMergeROVER` | take `prefer` |
| `IterativeAligner` | uses the `prefer` of its base |
| `StarAligner` | has no `prefer`: it always uses the default rule |
| `TreeAligner` | uses the `prefer` of its base for the start network only: at an equal cost, each realignment puts two columns in one slot |

#### Costs that are not whole numbers

The costs are floats and compare with `==`. With whole-number costs such as `ZeroOne`, every tie counts.

With `CharCost`, `DistanceCost` or `TimeCost`, two alignments of equal cost can differ in the last digit after rounding, and then the rule does not see the tie. The same holds for the cost of `SplitMergeROVER(align21=True)`.

### A tie that no rule on one alignment can decide

The sources are "door open", "window" and "door". "window" has no equal word in "door open". Under "door" or under "open" it costs one pair and one deletion. The two alignments differ only in their place, so a rule has no reason to take one of them.

The default takes the last slot. With the words of the first source the other way round, the last slot is the good one:

| First source | "window" goes under | Output of `ROVER()` |
| :--- | :--- | :--- |
| "door open" | "open" | "open" |
| "open door" | "door" | "door" |

In the first row, the slot of "door" holds one null after the merge of "window". Then the third source, "door", also has two alignments of cost 1:

- It can pair with "door" and skip "open". `most_equal` takes this one, and the output is "door open", because "open", "window" and the null have one vote each.
- It can skip "door" at no cost and pair with "open". The default takes this one.

"door" is not the output in either case.

Only the third source shows that "window" belongs under "door". [IterativeROVER](algorithms/IterativeROVER.md) aligns each source again after all sources are in the network.

Then "window" under "door" costs 1, because "open" shares its slot with a null, and "window" under "open" costs 2:

```python
from pyrover import ROVER, IterativeROVER, ProgressiveAligner

for first in ("door open", "open door"):
    sources = [first, "window", "door"]
    equal = ROVER(aligner=ProgressiveAligner(prefer="most_equal"))
    print(ROVER()(sources), "|", equal(sources), "|", IterativeROVER()(sources))
# open | door open | door
# door | door | door
```

### `most_equal` on simulated sources

In this simulation, `most_equal` has the lower WER when the sources also delete and insert words, and the higher WER when they only substitute words. The sources are simulated, so the word error rates below do not show the effect on real sources: see [the next section](#most_equal-on-real-sources).

The script is `bench/tie_rule.py`. It runs `ROVER()` and `CrowdKitROVER(mbr=0.5, null_penalty=0.8)`, with the default rule and with `most_equal`:

- The rows with 50 words have the items of [the aligner measurement](aligners.md#measurement).
- The other rows have the cases of [the cost measurement](costs.md#wer-on-simulated-sources).
- The interval is the paired 95 % interval over the items.
- The counts of every item are in `docs/data/tie-rule.json`.

| Sources from | Class | Sources | Outputs that change | WER, default | WER, `"most_equal"` | Difference, 95 % interval |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 50 words, mixed errors | `ROVER` | 3 | 250 of 1000 | 0.0859 | 0.0776 | -0.0083 [-0.0100, -0.0067] |
| 50 words, mixed errors | `ROVER` | 5 | 164 of 1000 | 0.0266 | 0.0215 | -0.0051 [-0.0067, -0.0035] |
| 50 words, mixed errors | `CrowdKitROVER` | 3 | 248 of 1000 | 0.0828 | 0.0754 | -0.0074 [-0.0095, -0.0054] |
| 50 words, mixed errors | `CrowdKitROVER` | 5 | 167 of 1000 | 0.0215 | 0.0187 | -0.0029 [-0.0046, -0.0011] |
| 50 words, substitutions only | `ROVER` | 3 | 21 of 1000 | 0.0267 | 0.0278 | +0.0011 [+0.0005, +0.0017] |
| 50 words, substitutions only | `ROVER` | 5 | 8 of 1000 | 0.0014 | 0.0019 | +0.0005 [+0.0001, +0.0009] |
| 50 words, substitutions only | `CrowdKitROVER` | 3 | 22 of 1000 | 0.0271 | 0.0276 | +0.0005 [-0.0001, +0.0011] |
| 50 words, substitutions only | `CrowdKitROVER` | 5 | 10 of 1000 | 0.0011 | 0.0017 | +0.0007 [+0.0003, +0.0012] |
| 500 words, 10 % substitutions | `ROVER` | 3 | 113 of 300 | 0.0723 | 0.0656 | -0.0068 [-0.0088, -0.0050] |
| 500 words, 10 % substitutions | `ROVER` | 5 | 70 of 300 | 0.0203 | 0.0129 | -0.0074 [-0.0096, -0.0056] |
| 500 words, 10 % substitutions | `CrowdKitROVER` | 3 | 124 of 300 | 0.0688 | 0.0627 | -0.0061 [-0.0086, -0.0038] |
| 500 words, 10 % substitutions | `CrowdKitROVER` | 5 | 62 of 300 | 0.0153 | 0.0089 | -0.0064 [-0.0083, -0.0047] |
| 500 words, 25 % substitutions | `ROVER` | 3 | 136 of 300 | 0.1820 | 0.1740 | -0.0080 [-0.0109, -0.0052] |
| 500 words, 25 % substitutions | `ROVER` | 5 | 128 of 300 | 0.0611 | 0.0521 | -0.0090 [-0.0118, -0.0064] |
| 500 words, 25 % substitutions | `CrowdKitROVER` | 3 | 160 of 300 | 0.1792 | 0.1717 | -0.0076 [-0.0110, -0.0043] |
| 500 words, 25 % substitutions | `CrowdKitROVER` | 5 | 134 of 300 | 0.0538 | 0.0454 | -0.0083 [-0.0111, -0.0058] |
| one-letter changes, 10 % | `ROVER` | 3 | 115 of 300 | 0.0712 | 0.0641 | -0.0071 [-0.0092, -0.0051] |
| one-letter changes, 10 % | `ROVER` | 5 | 74 of 300 | 0.0198 | 0.0128 | -0.0070 [-0.0090, -0.0052] |
| one-letter changes, 10 % | `CrowdKitROVER` | 3 | 123 of 300 | 0.0594 | 0.0541 | -0.0053 [-0.0077, -0.0031] |
| one-letter changes, 10 % | `CrowdKitROVER` | 5 | 62 of 300 | 0.0119 | 0.0072 | -0.0047 [-0.0063, -0.0031] |
| one-letter changes, 25 % | `ROVER` | 3 | 138 of 300 | 0.1969 | 0.1891 | -0.0078 [-0.0101, -0.0056] |
| one-letter changes, 25 % | `ROVER` | 5 | 129 of 300 | 0.0676 | 0.0614 | -0.0061 [-0.0090, -0.0033] |
| one-letter changes, 25 % | `CrowdKitROVER` | 3 | 153 of 300 | 0.1381 | 0.1342 | -0.0039 [-0.0068, -0.0010] |
| one-letter changes, 25 % | `CrowdKitROVER` | 5 | 127 of 300 | 0.0362 | 0.0358 | -0.0004 [-0.0036, +0.0026] |

- In the 20 rows with deletions and insertions, `most_equal` has the lower WER, and 19 intervals are below 0.
- In the 4 rows with substitutions only, it has the higher WER, and 3 intervals are above 0.

The rows with substitutions only have a reason: word `i` of each source belongs to word `i` of the reference. A pair of different words is then the right alignment, and an equal word in the next place is an accident.

The default stays the pair, and `most_equal` is an option. In `bench/golden_weighted_crowdkit.jsonl`, `CrowdKitROVER(prefer="most_equal")` changes 1 of the 52 rows, `order-sensitive-two-words`.

### `most_equal` on real sources

Leave the default for the outputs of recognisers: no speech row shows a difference in word error rate (WER). For crowd transcripts, `most_equal` has a slightly lower WER, by 0.09 points with `ROVER()` and seven answers.

`bench/tie_rule_public.py` runs both rules on the six Italian speech sets of [the benchmark](benchmark.md) and on the two test sets of [CrowdSpeech](domains/crowd.md). The classes are `ROVER()` and `CrowdKitROVER(mbr=0.5, null_penalty=0.8)`. Those settings are not the defaults of `CrowdKitROVER`, so its rows differ from the ones on the pages of these data sets.

The two main comparisons, both with `ROVER()`, were fixed before the run, and Holm corrects their p-values:

| Sources from | Groups | Difference in points, 95 % interval | p | Holm p | Decision |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Common Voice | 1904 | -0.003 [-0.015, +0.008] | 0.81354 | 0.81354 | no difference shown |
| CrowdSpeech | 57 | -0.090 [-0.129, -0.050] | 0.00007 | 0.00014 | lower error |

These are the rows with the number of sources that `ROVER()` has in the benchmark, and with all seven answers of CrowdSpeech. All rows but the two main comparisons are exploratory:

| Sources from | Class | Sources | Groups | Outputs that change | WER %, default | WER %, `"most_equal"` | Difference in points, 95 % interval |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice, main comparison | `ROVER` | 13 | 1904 | 32 of 7564 | 3.19 | 3.18 | -0.003 [-0.015, +0.008] |
| Common Voice | `CrowdKitROVER` | 13 | 1904 | 28 of 7564 | 3.28 | 3.28 | -0.001 [-0.012, +0.011] |
| FLEURS | `ROVER` | 5 | 433 | 2 of 433 | 1.53 | 1.54 | +0.010 [+0.000, +0.029] |
| FLEURS | `CrowdKitROVER` | 5 | 433 | 2 of 433 | 1.52 | 1.53 | +0.010 [+0.000, +0.029] |
| MINDS-14 | `ROVER` | 3 | 339 | 4 of 352 | 10.15 | 10.14 | -0.015 [-0.073, +0.031] |
| MINDS-14 | `CrowdKitROVER` | 3 | 339 | 4 of 352 | 10.11 | 10.09 | -0.015 [-0.073, +0.031] |
| MLS | `ROVER` | 9 | 5 | 31 of 678 | 8.97 | 8.98 | +0.004 [-0.025, +0.043] |
| MLS | `CrowdKitROVER` | 9 | 5 | 37 of 678 | 9.00 | 9.00 | -0.004 [-0.091, +0.068] |
| mTEDx | `ROVER` | 3 | 4 | 0 of 488 | 9.05 | 9.05 | +0.000 [+0.000, +0.000] |
| mTEDx | `CrowdKitROVER` | 3 | 4 | 2 of 488 | 9.12 | 9.10 | -0.022 [-0.037, +0.000] |
| VoxPopuli | `ROVER` | 3 | 85 | 19 of 596 | 15.43 | 15.42 | -0.006 [-0.047, +0.042] |
| VoxPopuli | `CrowdKitROVER` | 3 | 85 | 21 of 596 | 15.75 | 15.77 | +0.017 [-0.056, +0.105] |
| CrowdSpeech, main comparison | `ROVER` | 7 | 57 | 417 of 5559 | 9.45 | 9.36 | -0.090 [-0.129, -0.050] |
| CrowdSpeech | `CrowdKitROVER` | 7 | 57 | 439 of 5559 | 9.21 | 9.17 | -0.037 [-0.069, -0.005] |

- The difference is from -0.03 to +0.02 points in the 28 speech rows, with 3 and 5 sources included. The interval of each one holds 0.
- The difference is from -0.14 to -0.04 points in the 6 crowd rows. The interval of each one is below 0.
- The rule changes at most 5.5 % of the outputs of a speech set, and 6.6 to 7.9 % of the outputs of CrowdSpeech.
- A group is a speaker, session, talk or call, an utterance of FLEURS, or a block of 100 consecutive recordings of CrowdSpeech. MLS and mTEDx have too few groups for a good interval.

**Why the default stays.** The default changes only when two conditions hold. They are a choice of pyrover, fixed before the run:

- Both main comparisons show a lower error after the correction. Only CrowdSpeech does, so the default stays.
- No row of `ROVER` has an interval above 0. This one holds.

**For crowd transcripts, look at the order first.** `ROVER(order="centroid")` has a larger difference to `ROVER()` there than `most_equal`: see [the crowd results](domains/crowd.md#pooled-word-error-rate). No interval between the two exists, and the two together have no measurement.

The counts of every group are in `docs/data/tie-rule-public.json`. The outputs of the recognisers are not in this repository.

### Time and memory of `most_equal`

The rule stores every cell that an alignment of the lowest cost can use. For good sources, these cells lie close to one path. For a source with no common word and another length, such as the output of a failed recogniser, they are a large part of the table.

The time is the shortest processor time of several runs on one machine, and the memory is the peak that Python allocates:

| Sources | Default | `most_equal` |
| :--- | ---: | ---: |
| 5 good sources of 30 words | 1.1 ms | 1.2 ms |
| 5 good sources of 2,000 words | 2.7 s | 2.7 s |
| 4 good sources of 30 words, 1 of 15 other words | 0.9 ms | 1.4 ms |
| 4 good sources of 1,500 words, 1 of 750 other words | 1.2 s, 21 MB | 2.8 s, 41 MB |
| 2,000 words and 1,000 words, none in common | 0.3 s, 19 MB | 3.5 s, 87 MB |

## Ties

`ROVER` ranks the candidates of a slot by these keys:

1. the score
2. the weight
3. the position in merge order of the first supporter

So a tie in score and weight goes to the candidate whose first supporter is earliest in merge order. Thus the order decides ties as well as the alignment.

- With `order="given"` and the sources in rank order, best first, a tie goes to the tied candidate that the best-ranked source among its supporters supports first.
- With `order="centroid"`, a tie goes to the source with the smallest summed distance, which can be a weak source.

### Tiny rank weights

Tiny rank weights, for example `weights=[1 - 1e-6 * i for i in range(k)]`, change the scores under any order. Of two candidates with the same number of votes, the candidate whose supporters have the smaller sum of rank positions wins.

This is not always the candidate of the best source. With 5 sources that give a, b, b, c and a, the candidate b (positions 1 and 2) wins against a (positions 0 and 4). Without the weights the tie goes to a.

Two sums that are equal in exact arithmetic can differ after the rounding of floats, for example positions 1 and 4 against 2 and 3. The rounding then decides the slot, and the decision has no flag `tie`.

### How many slots are tied

The tables come from `bench/ties.py` on the six public sets of [the benchmark](benchmark.md). The outputs of the systems are not in this repository. All numbers are on the test part. A tied slot is a slot with the flag `tie` in `Decision.flags`.

The sources are the `k` best systems of the development part, in rank order. `k` is 3, 5 and the value that the development part chose for `ROVER`.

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

### How the order changes the WER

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

The rank order has no gain that holds on every set:

- Worst first is worse than best first in 3 rows and better in 1 row (MLS with 9 sources).
- `centroid` is worse than best first in 3 rows and better in 1 row (mTEDx with 3 sources).
- With rank weights, no interval excludes 0.
- In the other rows, the interval contains 0, so the tables show no difference there.

MLS and mTEDx have 5 and 4 groups in the test part, so their intervals are weak.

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
