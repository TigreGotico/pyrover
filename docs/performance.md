# Performance

**In short.** This page says how fast pyrover is and how much memory it needs. Read it if your inputs are long or many. You do not need this page to use ROVER.

The main facts, on the [machine](#machine) below:

- `ROVER` combines 5 sources of 30 words 476 times each second.
- Very long inputs take longer. `ROVER(aligner=ProgressiveAligner(anchor="auto"))` combines 5 sources of 10,000 words in less than a second, but the result is then not always the best one ([limits of anchors](#limits-of-anchors)).
- Counting the errors between 2 texts of 20,000 words takes about a minute, with little memory.

## The measurement script

These numbers come from `bench/speed.py`. The script takes no arguments and runs in about 85 seconds.

## Measurements

| Case | Time | Peak memory |
| :--- | :--- | :--- |
| `ROVER`, 5 sources of 30 tokens | 476 combines per second | |
| `align`, 2 sources of 2,000 tokens, `ZeroOne`, exact DP | 0.71 s | 36.3 MB |
| `ROVER(aligner=ProgressiveAligner(anchor="auto"))`, 5 sources of 10,000 tokens, 500 words, uniform (n = 4) | 0.68 s | 25.6 MB |
| The same, 5,000 words, Zipf with exponent 1.1 (n = 3) | 0.79 s | 25.9 MB |
| `edit_counts`, 2 sequences of 20,000 tokens | 55.7 s | 2.4 MB |

In the two anchored cases, kept anchor pairs hold 56 % (uniform) and 55 % (Zipf) of the tokens of the second source. An anchor is a run of tokens that pins the two texts together, see [how the speed is reached](#how-the-speed-is-reached).

The sources of the alignment cases differ from a reference by 10 % random substitutions, deletions and insertions.

### How the memory is measured

Peak memory comes from `tracemalloc`. The memory of `edit_counts` depends on the length of one row, not on the number of rows. The script measures it with 200 rows of 20,000 cells.

The time of `edit_counts` comes from the full 20,000 by 20,000 run, which has 400 million cells.

## Anchor size against alphabet

Use `anchor="auto"` unless the alphabet is known. A short n-gram (a run of n tokens) is unique by chance when the alphabet is small, and the alignment can then be worse.

The input is 400 tokens over 4 letters with a repeated phrase, 20 % substitutions, 10 % deletions and 10 % insertions. Each row has 100 inputs. `exact_cells=1`. The script of both tables of anchors is `bench/anchor_tables.py`, and its results are in `docs/data/anchors.json`.

![On 4 letters, 81 % of the alignments are optimal with anchors of 4 tokens, and 100 % with anchor="auto".](img/anchors-size.png)

`docs/img/plot_results.py` makes this figure from `docs/data/anchors.json`.

| `anchor` | Optimal alignments of 100 |
| :--- | :--- |
| 4 | 81 |
| 6 | 86 |
| 8 | 97 |
| 10 | 98 |
| 11 | 100 |
| `"auto"` (n = 11) | 100 |

With 26 letters and the same noise, `anchor="auto"` (n = 5) gives 99 of 100.

## Limits of anchors

An anchored alignment can cost more than the exact DP. DP is dynamic programming, the method that finds an alignment with the lowest cost. Use the exact DP when a result must be optimal.

The exact DP (`anchor=0`) is the reference. Each row is `anchor="auto"` with `exact_cells=1`, on 26 letters. An input of the second row is at the exact cost when each of its 3 merges is at the exact cost of that merge. The excess is that of one merge.

![With a gap of 300 tokens, 41 % of the inputs are at the exact cost. With 4 noisy sources and no such gap, 97 % are.](img/anchors-limits.png)

`docs/img/plot_results.py` makes this figure from `docs/data/anchors.json`.

| Case | Alignments at the exact cost | Largest excess |
| :--- | :--- | :--- |
| 600 tokens, 300 tokens deleted in the middle, 10 % substitutions, 200 inputs | 82 of 200 | 4 edits |
| 4 sources of 250 tokens, 25 % noise, all 3 merges, 150 inputs | 145 of 150 | 1 edit |

With 300 words instead of 26 letters, the second row is 139 of 150.

## Long synthetic pairs

On long synthetic pairs, the anchored cost is optimal on 1,000 of 1,000 pairs (100 %). `anchor="auto"` chooses n = 3 on each of these pairs, so it is the same measurement.

`bench/anchors.py` uses a 2,000-token reference and a second source with 5 to 30 % random substitutions, deletions and insertions. It runs 1,000 pairs with `anchor=3` and `exact_cells=1`.

For each pair, it compares the anchored cost with the Levenshtein distance from an independent Myers implementation. This distance is the optimal cost under `ZeroOne`. The script does not run the exact DP on these pairs.

```bash
python bench/anchors.py
```

The regression test runs 100 of these pairs and 100 pairs with Zipf words. On each pair, the cost must be optimal, and at least 30 % of the tokens of the second source must be on anchors.

A separate test compares the exact DP with the Myers distance on 20 pairs of 300 tokens.

## Machine

- CPU: 11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz
- Python: 3.14.6

## How the speed is reached

- A cost with `span == 1` fills the table in plain loops. It reads the one-sided costs and `pair_row` once for each token.
- With `anchor=n`, a long input is cut at n-grams that occur once in the tokens and at one slot position. The exact DP runs on the gaps. The result can differ from the exact DP, so the network is marked `approximate`.
- `edit_counts` keeps two rows and packs the cost and the hits into one integer.

## Run

```bash
python bench/speed.py
```

---
[← Shared errors](shared-errors.md) · [Home](index.md) · [Robustness →](robustness.md)
