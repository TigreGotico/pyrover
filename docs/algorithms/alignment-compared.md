# Alignment compared
<!-- agent-hint
covers: how progressive, iterative, star and partial order alignment compare on public speech and on simulated sources
source: docs/data/alignment-public.json, bench/alignment_public.py, docs/data/alignment-compared.json, bench/alignment_compared.py
generated: the tables only
verify: .venv/bin/python bench/report_alignment_compared.py --check
see: ../aligners.md
-->

**In short.** Before a vote, the outputs must be lined up word under word, and there is more than one way to do that. This page tests those ways on real and on made-up data. Read it if you wonder whether another way is better than the plain one of `ROVER`. For the outputs of speech recognisers, keep `ROVER`.

New to this? Read [Inside ROVER](../guide/inside.md) first.

## Example

Each class lines up the sources in its own way. The call is the same for all of them.

```python
from pyrover import ROVER, IterativeROVER, StarROVER, POAROVER

texts = ["meet at", "we will meet noon", "will meet at noon"]
for cls in (ROVER, IterativeROVER, StarROVER, POAROVER):
    print(cls.__name__, "|", cls()(texts))
```

```text
ROVER | will meet noon
IterativeROVER | will meet noon
StarROVER | will meet at noon
POAROVER | we will meet at noon
```

## Which one to use

- You have the outputs of speech recognisers: use [`ROVER`](ROVER.md).
- Your sources often drop words: try [`POAROVER`](POAROVER.md), and [measure](../measure.md) it on your data. It was better only in a simulation.
- Your sources add words, or make a mix of errors: you can try [`IterativeROVER`](IterativeROVER.md). In the simulation it was better than `ROVER` on insertions and on mixed errors.
- You do not want the order of the sources to matter much: see [`StarROVER`](StarROVER.md). On one public set it was worse than `ROVER`.

## Results

The words "aligner", "slot" and "null" are in the [glossary](../concepts.md#glossary) or in [aligners](../aligners.md).

This page compares four aligners and two ways to read the partial order graph, on six public speech sets and on simulated sources.

Use `ROVER` for the outputs of speech recognisers.

**`POAROVER` is worse than `ROVER` on real speech in two of the six sets, MINDS-14 and VoxPopuli, and it is not shown to be better on any set. These two results are exploratory, and their intervals are not corrected for the 24 comparisons.**

- On MINDS-14, one call of 28 words gives 19 of the 35 extra errors.
- On a sample of 2,000 of the 7,564 test utterances of Common Voice, the main comparison, it is not shown that either is better.
- `POAROVER` has a clear gain only on simulated sources that drop many words.

![Difference in WER to progressive ROVER on six public sets, with 95 % intervals. POAROVER is 0.5 points higher on MINDS-14 and 1.1 points higher on VoxPopuli. Its intervals on the other four sets hold 0. Common Voice is a sample of 2,000 of 7,564 utterances.](../img/alignment-public.png)

## Measures

- WER is the word error rate of the combined text against the reference.
- The difference is the WER of the row minus the WER of `ROVER`, in points. Its 95 % interval is a paired bootstrap. When the interval holds 0, it is not shown that either is better.
- Sum of pairs (`pyrover.metrics.sum_of_pairs`) is the mean over the items. It counts the slots where the keys of two sources differ, over all pairs of sources. A lower score is a tighter alignment.
- Order sensitivity is the share of items where one random other order of the sources changes the output text.

## Public speech

The sets, the outputs of the recognisers, the cleaning and the test parts are those of the [benchmark](../benchmark.md). Each aligner gets the same sources, best first. The development part chose their number for `ROVER`.

The rows of Common Voice are a random sample of 2,000 of the 7,564 utterances of its test part, so their WER differs from the one of the benchmark.

<!-- table:public -->
| Set | Sources | Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Common Voice 17 | 13 | Progressive (`ROVER`) | 575 | 2.96 | | | 53.69 | 2.3 |
| Common Voice 17 | 13 | Iterative (`IterativeROVER`) | 578 | 2.97 | +0.02 | [+0.00, +0.04] | 53.74 | 2.3 |
| Common Voice 17 | 13 | Star (`StarROVER`) | 575 | 2.96 | +0.00 | [-0.07, +0.07] | 53.58 | 0.3 |
| Common Voice 17 | 13 | POA, heaviest link (`POAROVER`) | 591 | 3.04 | +0.08 | [-0.03, +0.19] | 53.92 | 0.7 |
| Common Voice 17 | 13 | POA, plain vote (`ROVER(aligner=POAligner())`) | 577 | 2.97 | +0.01 | [-0.03, +0.05] | 53.92 | 2.0 |
| FLEURS | 5 | Progressive (`ROVER`) | 160 | 1.53 | | | 6.72 | 4.0 |
| FLEURS | 5 | Iterative (`IterativeROVER`) | 160 | 1.53 | +0.00 | [+0.00, +0.00] | 6.71 | 4.0 |
| FLEURS | 5 | Star (`StarROVER`) | 164 | 1.57 | +0.04 | [-0.02, +0.10] | 6.73 | 0.0 |
| FLEURS | 5 | POA, heaviest link (`POAROVER`) | 161 | 1.54 | +0.01 | [-0.07, +0.08] | 6.74 | 2.7 |
| FLEURS | 5 | POA, plain vote (`ROVER(aligner=POAligner())`) | 163 | 1.56 | +0.03 | [+0.00, +0.07] | 6.74 | 4.3 |
| MINDS-14 | 3 | Progressive (`ROVER`) | 670 | 10.15 | | | 3.89 | 9.3 |
| MINDS-14 | 3 | Iterative (`IterativeROVER`) | 668 | 10.12 | -0.03 | [-0.09, +0.03] | 3.87 | 7.0 |
| MINDS-14 | 3 | Star (`StarROVER`) | 665 | 10.08 | -0.08 | [-0.20, +0.05] | 3.89 | 0.0 |
| MINDS-14 | 3 | POA, heaviest link (`POAROVER`) | 705 | 10.68 | +0.53 | [+0.09, +1.25] | 3.91 | 7.7 |
| MINDS-14 | 3 | POA, plain vote (`ROVER(aligner=POAligner())`) | 669 | 10.14 | -0.02 | [-0.05, +0.00] | 3.91 | 9.7 |
| MLS | 9 | Progressive (`ROVER`) | 2008 | 8.97 | | | 133.71 | 18.3 |
| MLS | 9 | Iterative (`IterativeROVER`) | 2009 | 8.98 | +0.00 | [-0.01, +0.02] | 133.61 | 17.0 |
| MLS | 9 | Star (`StarROVER`) | 2004 | 8.96 | -0.02 | [-0.06, +0.03] | 134.18 | 1.3 |
| MLS | 9 | POA, heaviest link (`POAROVER`) | 2044 | 9.13 | +0.16 | [+0.00, +0.33] | 134.67 | 6.3 |
| MLS | 9 | POA, plain vote (`ROVER(aligner=POAligner())`) | 2010 | 8.98 | +0.01 | [-0.03, +0.05] | 134.67 | 22.3 |
| mTEDx | 3 | Progressive (`ROVER`) | 814 | 9.05 | | | 2.21 | 7.3 |
| mTEDx | 3 | Iterative (`IterativeROVER`) | 815 | 9.06 | +0.01 | [+0.00, +0.03] | 2.20 | 7.0 |
| mTEDx | 3 | Star (`StarROVER`) | 809 | 9.00 | -0.06 | [-0.11, -0.02] | 2.21 | 0.0 |
| mTEDx | 3 | POA, heaviest link (`POAROVER`) | 818 | 9.10 | +0.04 | [-0.17, +0.18] | 2.22 | 5.3 |
| mTEDx | 3 | POA, plain vote (`ROVER(aligner=POAligner())`) | 813 | 9.04 | -0.01 | [-0.03, +0.00] | 2.22 | 7.3 |
| VoxPopuli | 3 | Progressive (`ROVER`) | 2770 | 15.43 | | | 9.50 | 28.0 |
| VoxPopuli | 3 | Iterative (`IterativeROVER`) | 2767 | 15.41 | -0.02 | [-0.06, +0.04] | 9.46 | 21.7 |
| VoxPopuli | 3 | Star (`StarROVER`) | 2817 | 15.69 | +0.26 | [+0.10, +0.45] | 9.49 | 0.0 |
| VoxPopuli | 3 | POA, heaviest link (`POAROVER`) | 2963 | 16.50 | +1.08 | [+0.68, +1.56] | 9.73 | 11.0 |
| VoxPopuli | 3 | POA, plain vote (`ROVER(aligner=POAligner())`) | 2769 | 15.42 | -0.01 | [-0.10, +0.09] | 9.73 | 28.0 |
<!-- end:public -->

### What the table shows

The main comparison is `POAROVER` against `ROVER` on Common Voice. It was fixed before the first score. The size of the Common Voice sample was fixed after the scores of MINDS-14 and before any score of Common Voice. The other 23 comparisons are exploratory.

- On Common Voice, it is not shown that `POAROVER` or `ROVER` is better.
- `POAROVER` is worse than `ROVER` on MINDS-14 and on VoxPopuli. On MINDS-14, one call has 9 errors with `ROVER` and 28 with `POAROVER`.
- `StarROVER` is worse than `ROVER` on VoxPopuli. On mTEDx it has 5 fewer errors in 4 talks, which is too few talks to show a difference.
- For `IterativeROVER` and for the plain vote on the POA network, no set shows that they are better or worse than `ROVER`.

### How it is measured

- The sample of Common Voice has 1,293 speakers. The other sets give the full test part.
- The intervals come from 10,000 bootstrap samples of speakers (Common Voice, MLS), sessions (VoxPopuli), talks (mTEDx), calls (MINDS-14) or utterances (FLEURS).
- MLS has 5 speakers and mTEDx has 4 talks in the test part, so their intervals are weak. The plot shows them with open circles.
- The intervals of FLEURS, MINDS-14 and VoxPopuli can be too narrow, because their units are not speakers.
- The order sensitivity comes from a random sample of 300 utterances of each set.
- `docs/data/alignment-public.json` holds the reference words, the errors, the sum of pairs and the order changes of each speaker, session, talk, call or utterance.

## Simulated sources

The next four sections use sources with one known kind of error, or with a mix.

- `POAROVER` is better than `ROVER` on sources that drop many words.
- `POAROVER` is worse on substitutions and on mixed errors.
- On insertions, it is not shown that either is better.

![Difference in WER to progressive ROVER, with 95 % intervals. POAROVER is 5.0 points lower on deletions, 0.2 points higher on substitutions and 0.8 points higher on mixed errors. Its interval on insertions holds 0.](../img/alignment-compared.png)

## Substitutions

Each source replaces 15 % of the words.

<!-- table:substitutions -->
| Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Progressive (`ROVER`) | 15 | 0.25 | | | 56.07 | 4.3 |
| Iterative (`IterativeROVER`) | 15 | 0.25 | +0.00 | [+0.00, +0.00] | 56.07 | 4.3 |
| Star (`StarROVER`) | 14 | 0.23 | -0.02 | [-0.09, +0.05] | 56.07 | 0.0 |
| POA, heaviest link (`POAROVER`) | 26 | 0.43 | +0.18 | [+0.08, +0.30] | 56.07 | 7.3 |
| POA, plain vote (`ROVER(aligner=POAligner())`) | 15 | 0.25 | +0.00 | [+0.00, +0.00] | 56.07 | 4.3 |
<!-- end:substitutions -->

## Deletions

Each source drops 15 % of the words and replaces 5 % of the others.

<!-- table:deletions -->
| Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Progressive (`ROVER`) | 592 | 9.86 | | | 67.76 | 68.0 |
| Iterative (`IterativeROVER`) | 594 | 9.90 | +0.03 | [-0.23, +0.30] | 67.79 | 57.7 |
| Star (`StarROVER`) | 597 | 9.95 | +0.08 | [-0.46, +0.60] | 66.76 | 1.3 |
| POA, heaviest link (`POAROVER`) | 291 | 4.85 | -5.01 | [-5.59, -4.46] | 69.11 | 40.0 |
| POA, plain vote (`ROVER(aligner=POAligner())`) | 665 | 11.08 | +1.22 | [+0.84, +1.62] | 69.11 | 74.3 |
<!-- end:deletions -->

## Insertions

Each source replaces 5 % of the words and adds a random word after 15 % of the positions.

<!-- table:insertions -->
| Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Progressive (`ROVER`) | 145 | 2.48 | | | 75.47 | 46.0 |
| Iterative (`IterativeROVER`) | 113 | 1.93 | -0.55 | [-0.75, -0.34] | 74.00 | 35.7 |
| Star (`StarROVER`) | 162 | 2.77 | +0.29 | [-0.05, +0.66] | 76.24 | 4.0 |
| POA, heaviest link (`POAROVER`) | 160 | 2.74 | +0.26 | [-0.05, +0.56] | 77.45 | 41.3 |
| POA, plain vote (`ROVER(aligner=POAligner())`) | 125 | 2.14 | -0.34 | [-0.59, -0.08] | 77.45 | 44.0 |
<!-- end:insertions -->

## Mixed errors

Each source drops 5 % of the words, replaces 10 % of the others, and adds a random word after 5 % of the positions.

<!-- table:mixed -->
| Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Progressive (`ROVER`) | 112 | 1.83 | | | 74.01 | 32.0 |
| Iterative (`IterativeROVER`) | 94 | 1.53 | -0.29 | [-0.52, -0.08] | 73.18 | 19.0 |
| Star (`StarROVER`) | 139 | 2.27 | +0.44 | [+0.07, +0.83] | 74.63 | 0.7 |
| POA, heaviest link (`POAROVER`) | 161 | 2.63 | +0.80 | [+0.34, +1.24] | 75.86 | 23.0 |
| POA, plain vote (`ROVER(aligner=POAligner())`) | 155 | 2.53 | +0.70 | [+0.40, +1.03] | 75.86 | 40.0 |
<!-- end:mixed -->

## Reading of the simulation

- The two POA rows share one network, so the difference between them is the difference between the two ways to choose the output.
- With deletions, the heaviest link has 291 errors and the plain vote has 665. The difference is -6.23 points [-6.87, -5.56].
- The plain vote has fewer errors with substitutions and with insertions: the heaviest link adds +0.18 [+0.08, +0.30] and +0.60 [+0.32, +0.85] points. With mixed errors, the interval holds 0: +0.10 [-0.39, +0.54].
- The gain of `POAROVER` on deletions thus comes from the heaviest-link path, not from the network. With the plain vote, the POA network is worse than the progressive network on deletions and on mixed errors, and better on insertions.
- The sums of pairs are comparable, because aligned tokens share one slot in each network. The sum of POA is higher than that of `ROVER` for every kind of error but substitutions, where all rows are equal.
- `IterativeROVER` is better than `ROVER` on insertions and on mixed errors.

## Measurement of the simulation

Each kind of error has 300 items. A reference has 10 to 30 random words from a vocabulary of 200, and `pyrover.sim.corrupt` makes 5 sources from it with a fixed seed. The error rates are choices of the script.

All aligners get the same sources and the same other order. The intervals come from 2,000 bootstrap samples of the items.

`docs/data/alignment-compared.json` holds the reference length, the errors, the sum of pairs and the order change of every item.

## Limits

- The public sets are Italian speech, with 3 to 13 recognisers. Another language or another kind of source can behave differently.
- The development part chose the number of sources for `ROVER`, not for each aligner. This can favour `ROVER`.
- The errors of the simulated sources are independent of each other, and real recognisers share errors. The simulated words are random, so a wrong word seldom looks like a right one. All simulated sources have the same quality.
- The intervals are not corrected for the number of comparisons.

## Reproduce

```bash
python bench/alignment_public.py --refs REFS --outputs OUTPUTS --work WORK
python bench/alignment_compared.py
python bench/report_alignment_compared.py
python docs/img/plot_alignment_compared.py
```

| Script | What it needs |
| :--- | :--- |
| `bench/alignment_public.py` | The references and the outputs of the recognisers, which are not in this repository, and the library text2spoken. `--work` is a folder for its cache. |
| `bench/alignment_compared.py` | Only pyrover. It takes about 80 s of processor time. |
| `bench/report_alignment_compared.py` | Only pyrover. |
| `docs/img/plot_alignment_compared.py` | matplotlib in the environment that runs it. |

## Source

The sources of the algorithms are:

- `fiscus1997` for progressive alignment and the frequency vote;
- `barton1987` for iterative refinement;
- `shamir_lec05` for centre-star alignment;
- `lee2002` for partial order alignment;
- `lee2003` for the heaviest-bundle consensus.

The bootstrap is from `bisani2004`. The [benchmark](../benchmark.md#sources) names the sources of the sets. The comparison is pyrover's own. See [sources](../sources.md).

---
[← Aligners](../aligners.md) · [Home](../index.md) · [TreeAligner →](TreeAligner.md)
