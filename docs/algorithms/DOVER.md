# DOVER

**In short.** Several programs say who speaks when in a recording, and each invents its own names for the speakers. The class first finds out which names mean the same speaker, then votes on each stretch of time.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import DOVER

a = [(0, 30, "Ann"), (30, 60, "Bob")]  # start and end in seconds, speaker
b = [(0, 28, "spk1"), (28, 60, "spk2")]
c = [(0, 35, "A"), (35, 60, "B")]
for i in DOVER().combine([a, b, c]).intervals:
    print(i.start, i.end, i.label)
# 0 30 0:Ann
# 30 60 0:Bob
```

Three programs say that two people speak, one after the other. They use other names, and they put the change at 28, 30 and 35 seconds. The class matches the names and takes 30. The `0:` before a name says that the name is that of the first source.

## When to use it

- Use it when each source has its own names for the same things, and one name at a time is enough.
- Do not use it when people talk at the same time (use [DOVERLap](DOVERLap.md)).
- Do not use it when all sources use the same names (use [IntervalVote](IntervalVote.md)).

**Label: recommended.** On AMI meetings with one label in each overlap, `DOVER` had fewer errors than each of three outputs (exploratory), but 3.06 points more errors than the best output as it is ([run on AMI](../algorithms/DOVER.md#run-on-ami)). The planned comparison with `MultiAnchorDOVER` shows no difference. For overlapping speech, which `DOVER` refuses, use `DOVERLap`. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). AMI is a public set of recorded meetings. The diarization error is the share of speaker time that is wrong. A bootstrap interval says how much a number can change with other data.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` | One weight for each source, in caller order. It multiplies `Labelling.weight` and the rank weight. A product of the two weights of the caller that is 0 as a float raises `ValueError`. |
| `order` | `"der"` | `"der"`: rank by the mean `interval_error` rate against all other sources. A tie keeps the caller order, with the [tie rule](DOVERLap.md#totals-and-costs-that-are-tied) on the rates. `"given"`: the caller order. |
| `rank_weights` | `True` | The source of rank i gets `1 / i ** 0.1`. |
| `speech` | `"total"` | `"total"` or `"winner"`. |

The sources vote and tie in the order of `order`.

### Names of the common labels

A common label is the string `"{source index}:{label}"`. The index is the position of the source in the caller list that introduced the label.

- The first source of the order keeps all its labels under its own index.
- A label with no partner is named with the index of its own source.
- Two labels of one source must have different strings.

## Result

`IntervalResult` as in [IntervalVote](IntervalVote.md), with these values:

- `mapping`: one dictionary for each source, in caller order, from its label to the common label.
- `order`: the indexes of the sources in voting order.
- `weights`: the final weight of each source, in caller order.

### The error measure `interval_error`

`interval_error(reference, hypothesis)` measures how far a labelling is from a reference. It gives `IntervalErrors(missed, false_alarm, confusion, reference_time, rate)`:

| Field | Meaning |
| :--- | :--- |
| `missed` | Time with a reference label and no hypothesis label |
| `false_alarm` | Time with a hypothesis label and no reference label |
| `confusion` | Time where both have a label and the labels differ under the best injective map |
| `reference_time` | The reference speaker time: with overlap, a stretch with two reference labels counts twice |
| `rate` | The sum of the first three divided by `reference_time`, or `None` when `reference_time` is 0 |

By default there is no collar. Both sides can be a `Labelling(overlap=True)`, or a plain list of intervals, which counts as one.

### The rule of `interval_error`

The rule is the diarization error of the NIST plan (key `nist_rt09_plan`, section 6.1, PDF p. 4). Segments are cut at every change point.

The error is the sum over the segments of dur * (max(N_Ref, N_Sys) - N_Correct), over the sum of dur * N_Ref. N_Correct is the number of reference labels in the segment whose mapped label is active.

The plan computes "an optimum one-to-one mapping of reference speaker IDs to system output speaker IDs", which maximises the time that is attributed to both a reference label and its mapped label.

**One label at a time.** N is then 0 or 1 in each source, and the rule equals (missed + false alarm + confusion) over the reference time.

**With overlap.** A segment adds to the three parts:

| Part | Added time |
| :--- | :--- |
| `missed` | dur * max(N_Ref - N_Sys, 0) |
| `false_alarm` | dur * max(N_Sys - N_Ref, 0) |
| `confusion` | dur * (min(N_Ref, N_Sys) - N_Correct) |

### Differences from `md-eval.pl`

`md-eval.pl` (key `nist_md_eval`, lines 2407 to 2409) computes the same sum over its evaluated time. The evaluated time is different:

- `interval_error` scores all time of the two labellings, so hypothesis time before the first or after the last reference interval counts as false alarm.
- Without a UEM file, `md-eval.pl` scores only the span from the first to the last reference interval (line 626 and `uem_from_rttm`, line 2245).

To get the result of `md-eval.pl`, cut the hypothesis to that span first. With the same evaluated time, the two give the same error, except when two maps have the same overlap and a collar is used.

Equal maps have the same error with no collar, but the collar can remove different time from them, so their errors differ. `interval_error` takes the [first of the equal maps](#label-maps-that-are-equal), and `md-eval.pl` can take another one. The map `map_speakers` is at line 2455.

### The collar

With `collar` above 0, time within the collar of each boundary of a reference interval is not scored. The default collar is 0, the default of `md-eval.pl` (line 185). The plan uses 0.25 s (option `-c` of `md-eval.pl`).

- The boundaries are those of the intervals as the caller gives them, so two touching intervals of one label keep the boundary between them, as in `md-eval.pl`.
- A `Labelling(overlap=True)` joins such intervals, so their common boundary has no zone.
- The map is computed on all time first, as `md-eval.pl` does (lines 1907 to 1913), and the zones come after.

## Algorithm

`DOVER` combines several labellings of one axis when the labels of each source are anonymous. Speaker diarization is the main case: each system names its speakers in its own way. The class knows nothing about speech. A source is a list of intervals, and each interval has a label.

DOVER first maps the labels of all sources to one common space. Then it votes in each region, as [IntervalVote](IntervalVote.md) does.

To read and write the labellings as files, see [RTTM files](../io.md#rttm-files).

The paper is Stolcke and Yoshioka (2019), key `stolcke2019`. Page numbers are PDF pages.

### The steps of the paper

**Regions** (p. 2, section 2.2): "A "region" for this purpose is a maximal segment delimited by any of the original speaker boundaries, from any of the input segmentations."

**Label mapping** (p. 2): "an injective mapping from {Ai} to {Bj} is found that minimizes the total time duration of speaker mismatches, as well as mismatches between speech and nonspeech. Any labels that have no correspondence (e.g., due to differing numbers of speakers) are retained."

For more than two sources "the third output is mapped to the first two. This is repeated until all diarization outputs are incorporated. Whenever there is a conflict arising from mapping the ith output to each of the prior i - 1 outputs, it is resolved in favor of the label pairing sharing the longest common duration (overlap in time)."

**Voting** (p. 2): the weights of the sources add up for each label, and the label with the highest tally wins. "In our experiments, we break ties by picking the first label" (section 2.3). The speech rule is the one of [IntervalVote](IntervalVote.md).

**Order** (p. 3, section 2.4): "The input diarization hypotheses are ranked by their average DER to all the other hypotheses." The weight of the source of rank i is `w_i = 1 / i^0.1`. "If the inputs came with externally supplied ranks, we multiply them with the rank-based weights."

### How the mapping is computed

The mapping of source i to an earlier source k is an injective map of labels that has the largest summed overlap duration. The speech and non-speech mismatch does not depend on the map, so the overlap is all that matters.

Raj et al. (2021, key `raj2021`, p. 3) give the same: "the edge weights Mij are computed as the overlap duration between the corresponding speaker labels i and j", and the Hungarian method solves it (p. 2). pyrover implements the Hungarian method in pure Python, for a rectangular matrix. A pair with overlap 0 is not mapped.

### Label maps that are equal

Two or more maps can have the same summed duration. The paper states no rule for this case. The rule is a choice of pyrover: it takes the first of these maps.

- The labels of the two sides are in order of first appearance.
- Each label of the first side, in that order, takes the earliest partner that a map with the largest sum allows. It has no partner only when no such map gives it one.
- In `DOVER`, the first side is the source that is mapped. In `interval_error`, it is the reference.

**When two sums are equal.** Two sums are equal when they differ by no more than 1e-12 * max(sum, s), where s is the largest absolute time of the sources of the mapping, as in the [tie rule](DOVERLap.md#totals-and-costs-that-are-tied). Therefore a change of the time origin does not change the map, unless the times are very large against the turns.

**Rare cases.** The pairs of a map share this tolerance. A map whose sum is inside the tolerance, but differs from the largest sum by more than the tolerance divided by the number of labels, can be left out.

The rounding of a sum grows with the number of turns, so two sums that are equal in exact arithmetic can also differ by more than this limit.

An example is 10 labels with 1,000 turns of 0.1 s each at 86,400 s: the first map can be missed, and a change of the time origin can then change the output.

## A longer example

Three annotators mark stretches of a rail of 100 m. Each uses its own labels.

```python
from pyrover import DOVER

a = [(0, 30, "x"), (30, 60, "y"), (70, 100, "x")]
b = [(0, 28, "p"), (28, 62, "q"), (62, 100, "p")]
c = [(5, 35, 1), (35, 60, 2), (75, 100, 1)]
result = DOVER(order="given", rank_weights=False).combine([a, b, c])
print(result.mapping)
# ({'x': '0:x', 'y': '0:y'}, {'p': '0:x', 'q': '0:y'}, {1: '0:x', 2: '0:y'})
for i in result.intervals:
    print(i.start, i.end, i.label)
# 0 30 0:x
# 30 60 0:y
# 70 100 0:x
```

The class found that "x", "p" and 1 are one name, and that "y", "q" and 2 are another. Plain `ROVER` votes on words, not on stretches of time.

## Where the source is not exact

The paper has a text and a pseudocode, Figure 1. They do not always agree, and they leave some points open. For each point, this is what pyrover does.

### Speech rule

- The text says a region has a label only if the summed weight of all sources that have a label there is at least half of the total weight. This is the default, `speech="total"`.
- Figure 1 tests only the tally of the winner. `speech="winner"` gives Figure 1.

The example of section 2.3 keeps a region where three labels have one vote each, and only the text rule allows it.

### Conflicts

A conflict is two pairs of labels, (l -> r, d) and (l' -> r', d'), that have the same l or the same r. Here d is the common duration of a pair. The text resolves every conflict "in favor of the label pairing sharing the longest common duration".

Figure 1 differs from the text in two cases:

- It removes a pair (l -> r, d) when another label l' maps to the same r with d' >= d. So two pairs with equal d remove each other.
- It keeps both pairs when one label l maps to two different labels r in two earlier sources, so the map has two values for l.

pyrover follows the text:

1. It collects all pairs (l -> r, d) from the maps to all earlier sources.
2. It keeps the pair with the largest d (ties: the earlier source, with the [tie rule](DOVERLap.md#totals-and-costs-that-are-tied) on d), and drops every other pair with the same l or the same r.
3. A label with no pair left keeps its own label.

For the example of Figure 2 both readings give the same result. The tests show the two cases where they differ.

### Same pair twice

When two earlier sources give the same pair, pyrover compares the larger d. It does not add them. The paper does not say.

### Rate of the order

The paper ranks by "average DER". pyrover uses `pyrover.intervals.interval_error(...).rate` with no collar. The rate follows the NIST rule (see [Result](#result)).

### Direction of the rate

The paper does not say which source is the reference. pyrover takes the other source as the reference and the ranked source as the hypothesis, and averages over all other sources. A source with no labelled time cannot be a reference, so pyrover skips it.

## Simulation

On simulated data, `DOVER` has a lower error rate than the best source in every seed. `bench/dover.py` writes the numbers to `docs/data/dover.json` and prints the table. The generator is in `bench/generators.py`.

The generator builds a reference of 600 units with 4 labels. Each of 5 sources makes these changes:

- It renames its labels at random.
- It moves each boundary by up to 3 units.
- It confuses the label of 12% of the intervals.
- It drops 6% of them and adds false stretches.

For each seed, 20 items. The rate is the summed errors over the summed reference time. The paired bootstrap (B = 1000, alpha = 0.025, so a 95 % interval) compares DOVER with the best source.

![The error rate of DOVER is 14.2 to 17.4 points lower than that of the best source. The 95 % interval of the difference is below 0 in every seed.](../img/dover.png)

`docs/img/plot_results.py` makes this figure from `docs/data/dover.json`.

| Seed | Mean source | Best source | DOVER | DOVER minus best, 95% interval |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 0.2801 | 0.2681 | 0.1002 | -0.1679 [-0.2007, -0.1386] |
| 1 | 0.2602 | 0.2362 | 0.0942 | -0.1419 [-0.1719, -0.1173] |
| 2 | 0.2763 | 0.2685 | 0.0940 | -0.1745 [-0.2068, -0.1434] |
| 3 | 0.2836 | 0.2607 | 0.1042 | -0.1564 [-0.1886, -0.1241] |
| 4 | 0.2703 | 0.2576 | 0.0975 | -0.1600 [-0.1887, -0.1321] |

The simulation has independent noise in each source. It does not test sources that share errors. For words, see [shared errors](../shared-errors.md).

## Run on AMI

`bench/speakers.py` compares `DOVER`, [MultiAnchorDOVER](MultiAnchorDOVER.md) and [GlobalMappingDOVER](GlobalMappingDOVER.md) on three system outputs for the 16 meetings of the AMI test set, from [dover-lap](https://github.com/desh2608/dover-lap) (MIT). The script gets the reference and the outputs (2.6 MB) into `DIR`.

```bash
uv pip install -e .
python bench/speakers.py --data DIR --work WORK --jobs 2
```

**Overlapping speakers.** The outputs have overlapping speakers, which the three classes refuse. `drop_overlap` of the script keeps one label in each overlap: the one with the longest total time in the output. The three classes get the same reduced outputs, and none of them can give two speakers at one time.

**The score.** The score is against the full reference. Intervals of one speaker that overlap in a file are joined.

**DOVERLap.** [DOVERLap](DOVERLap.md) takes the outputs as they are. Its settings differ from those of the dover-lap program, so its error need not be the published one.

**The comparisons.** The group of the intervals and of the test is the meeting. The main comparisons are `MultiAnchorDOVER` and `GlobalMappingDOVER` against `DOVER`. The best source is the one with the lowest error in the README of dover-lap, so its choice has seen the test set.

The script stops before it writes numbers if the error of a source differs from the published one by more than 0.01 points. It writes `docs/data/speakers.json`. `WORK` keeps the result of each meeting, so a second start continues the run. `--dry` runs the script on invented data.

### Result

`DOVER` had fewer errors than each output with one label in each overlap, and more errors than the best output as it is. `DOVERLap` had the lowest error rate in the table. These comparisons are exploratory.

The data are three diarization outputs (VB, SC, RPN) for the 16 meetings of the AMI test set, with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group.

The error rate is the diarization error in percent against the full reference (9.4 hours of speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README of dover-lap, so its choice has seen the test set.

The errors of the three outputs are those of the README of dover-lap: VB 21.50 % (published 21.50 %), SC 23.56 % (published 23.56 %), RPN 25.43 % (published 25.43 %). `DOVERLap` has 19.84 %, and the published value for dover-lap is 19.86 % with the greedy mapping.

The intervals are a paired bootstrap over meetings (B = 10,000, 95 %). The p value of a main comparison is from a two-sided sign-flip test, exact for 16 meetings.

| System | Kind | Error rate, 95 % interval | Difference to `DOVER`, 95 % interval | Difference to VB, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| VB | one source | 21.50 [16.33, 27.00] | -3.059 [-4.760, -1.595] | - |
| SC | one source | 23.56 [17.79, 29.76] | -1.002 [-2.931, +0.741] | +2.057 [+1.312, +2.948] |
| RPN | one source | 25.43 [19.94, 31.15] | +0.870 [-1.996, +3.909] | +3.929 [+1.629, +6.532] |
| VB one label | one source | 25.74 [20.35, 31.01] | +1.182 [+0.846, +1.511] | +4.241 [+2.774, +6.013] |
| SC one label | one source | 26.40 [20.52, 32.41] | +1.843 [+0.975, +2.939] | +4.902 [+3.363, +6.424] |
| RPN one label | one source | 28.78 [22.18, 35.49] | +4.222 [+2.358, +6.364] | +7.281 [+4.751, +9.654] |
| `DOVER` | comparator | 24.56 [19.21, 29.84] | - | +3.059 [+1.595, +4.760] |
| `MultiAnchorDOVER` | main | 24.62 [19.29, 29.90] | +0.060 [+0.005, +0.127] | +3.119 [+1.621, +4.856] |
| `GlobalMappingDOVER` | main | 24.56 [19.21, 29.84] | +0.000 [+0.000, +0.000] | +3.059 [+1.595, +4.760] |
| `DOVERLap` | exploratory | 19.84 [15.03, 25.05] | -4.713 [-6.376, -3.227] | -1.654 [-2.889, -0.568] |

![Diarization error rates on AMI: DOVERLap 19.84 %, the output VB 21.50 %, DOVER 24.56 %, MultiAnchorDOVER 24.62 % and GlobalMappingDOVER 24.56 %.](../img/speakers-ami.png)

`docs/img/plot_results.py` makes this figure from `docs/data/speakers.json`.

With one label in each overlap, the error rates are VB 25.74 % (21.50 % as it is), SC 26.40 % (23.56 % as it is), RPN 28.78 % (25.43 % as it is). For VB the difference is +4.241 [+2.774, +6.013]. For the two other outputs, no interval of this difference exists.

`DOVER` had fewer errors than each of the three reduced outputs. With one label in each overlap, VB had 1.182 points more errors than `DOVER` [+0.846, +1.511], SC had 1.843 points more errors than `DOVER` [+0.975, +2.939] and RPN had 4.222 points more errors than `DOVER` [+2.358, +6.364]. These comparisons are exploratory.

`DOVER` had 3.059 points more errors than VB [+1.595, +4.760]. This comparison is exploratory.

`DOVERLap` had 4.713 points fewer errors than `DOVER` [-6.376, -3.227]. Against VB the difference is -1.654 [-2.889, -0.568]. These comparisons are exploratory.

`MultiAnchorDOVER` had 0.060 points more errors than `DOVER()` [+0.005, +0.127], p = 0.109375. The interval does not hold 0, but the sign-flip test with the Holm correction decides. After the Holm correction over the 18 main comparisons (Holm p = 0.586794), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

`GlobalMappingDOVER` had the same error as `DOVER()`: +0.000 [+0.000, +0.000], p = 1.000000. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `IntervalVote` against the best source in the rows "intervals". All other rows and comparisons are exploratory.

In the rows "intervals", the five sources have one quality and independent errors, so a vote against the best source is favoured by construction. The labels of all sources are in one space, which is the case of `IntervalVote`.

In the rows "other label names", each source has its own label names, which is the case of the classes that map them. The five sources have one quality and independent errors, so a vote against the best source is favoured by construction.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| intervals | `DOVER` | interval error | 9.93 [9.69, 10.19] | - | -17.234 [-18.002, -16.479] |
| intervals | `IntervalVote` | interval error | 9.80 [9.55, 10.08] | -0.128 [-0.260, +0.014] to `DOVER` | -17.362 [-18.165, -16.583] |
| intervals | best source | interval error | 27.16 [26.42, 27.90] | +17.234 [+16.479, +18.002] to `DOVER` | - |
| other label names | `DOVER` | diarization error | 9.96 [9.71, 10.23] | - | -17.564 [-18.194, -16.939] |
| other label names | `MultiAnchorDOVER` | diarization error | 9.92 [9.65, 10.19] | -0.049 [-0.271, +0.196] to `DOVER` | -17.613 [-18.313, -16.948] |
| other label names | `GlobalMappingDOVER` | diarization error | 9.92 [9.66, 10.19] | -0.044 [-0.212, +0.093] to `DOVER` | -17.608 [-18.283, -16.963] |
| other label names | best source | diarization error | 27.53 [26.75, 28.33] | +17.564 [+16.939, +18.194] to `DOVER` | - |

## Limits

- `DOVER` gives one label at most in each region. Where two speakers talk at the same time, it can give only one of them, and the score counts the other as missed time.
- The intervals of one source must not overlap. `combine` raises `ValueError` for a `Labelling(overlap=True)`. [DOVERLap](DOVERLap.md) takes such sources and can give several labels in one region. It had the lower error in the [run on AMI](#run-on-ami).
- The mapping is greedy and depends on the order of the sources, as the paper says (section 2.4). [MultiAnchorDOVER](MultiAnchorDOVER.md) uses each source once as the first one, and [GlobalMappingDOVER](GlobalMappingDOVER.md) has a mapping that does not follow the order.
- The paper says that a "non-greedy, global optimization of the label mapping for all N inputs would be exponential in the number of inputs N" (section 2.4). `GlobalMappingDOVER` looks at all sources at once, but it is greedy, so it is not that optimization.
- A tie goes to the first source in the order.

## Source

Key `stolcke2019`: Stolcke and Yoshioka 2019. Key `raj2021` for the Hungarian method and the edge weights. See [sources](../sources.md).

---
[← IntervalVote](IntervalVote.md) · [Home](../index.md) · [MultiAnchorDOVER →](MultiAnchorDOVER.md)
