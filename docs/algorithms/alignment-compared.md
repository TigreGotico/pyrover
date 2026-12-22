# Alignment compared
<!-- agent-hint
covers: how progressive, iterative, star and partial order alignment compare on simulated sources
source: docs/data/alignment-compared.json, bench/alignment_compared.py
generated: the tables only
verify: .venv/bin/python bench/report_alignment_compared.py --check
see: ../aligners.md
-->

This page compares four aligners and two ways to read the partial order graph, on simulated sources with four kinds of errors.

`POAROVER` is better than `ROVER` on sources that drop many words. It is worse on substitutions and on mixed errors. On insertions, no difference is shown. Use `ROVER` or `IterativeROVER` unless the sources mostly drop words, and measure on your own data.

![Difference in WER to progressive ROVER, with 95 % intervals. POAROVER is 5.0 points lower on deletions, 0.2 points higher on substitutions and 0.8 points higher on mixed errors. Its interval on insertions holds 0.](../img/alignment-compared.png)

## Measures

- WER is the word error rate of the combined text against the reference.
- The difference is the WER of the row minus the WER of `ROVER`, in points. Its 95 % interval is a paired bootstrap over the items with 2,000 samples. When the interval holds 0, no difference is shown.
- Sum of pairs (`sum_of_pairs`) is the mean over the items. It counts the slots where the keys of two sources differ, over all pairs of sources. A lower score is a tighter alignment.
- Order sensitivity is the share of items where one random other order of the sources changes the output text.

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

## Reading

- The two POA rows share one network, so the difference between them is the difference between the two ways to choose the output. With deletions, the heaviest link has 291 errors and the plain vote has 665. With substitutions and insertions, the plain vote has fewer errors.
- The gain of `POAROVER` on deletions thus comes from the heaviest-link path, not from the network. With the plain vote, the POA network is worse than the progressive network on deletions and on mixed errors, and better on insertions.
- The sums of pairs are comparable, because aligned tokens share one slot in each network. The sum of POA is higher than that of `ROVER` for every kind of error but substitutions, where all rows are equal.
- `IterativeROVER` is better than `ROVER` on insertions and on mixed errors.

## Measurement

Each kind of error has 300 items. A reference has 10 to 30 random words from a vocabulary of 200, and `pyrover.sim.corrupt` makes 5 sources from it with a fixed seed. All aligners get the same sources and the same other order. The error rates are choices of the script.

`docs/data/alignment-compared.json` holds the reference length, the errors, the sum of pairs and the order change of every item.

## Limits

- The sources are simulated, and their errors are independent of each other. Real recognisers share errors. No speech output is measured here.
- The words are random, so a wrong word seldom looks like a right one. All sources have the same quality.
- The intervals are not corrected for the number of comparisons.

## Reproduce

```bash
python bench/alignment_compared.py
python bench/report_alignment_compared.py
python docs/img/plot_alignment_compared.py
```

The first script takes about 80 s of processor time. The plot needs matplotlib in the environment that runs it. The other scripts need only pyrover.

## Source

The algorithm sources are `fiscus1997` for progressive alignment and the frequency vote, `barton1987` for iterative refinement, `shamir_lec05` for centre-star alignment, `lee2002` for partial order alignment and `lee2003` for the heaviest-bundle consensus. The bootstrap is from `bisani2004`. The comparison is pyrover's own. See [sources](../sources.md).

---
[← Aligners](../aligners.md) · [Home](../index.md) · [POAROVER →](POAROVER.md)
