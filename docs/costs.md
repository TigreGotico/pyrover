# Alignment costs

**In short.** Before the vote, pyrover puts the versions side by side and decides which word goes with which. An alignment cost is the rule that gives a price to each way to do this, and the lowest price wins. The default rule needs no setting. You do not need this page to use ROVER.

New to this? Read [Inside ROVER](guide/inside.md) first.

## A first example

```python
from pyrover import CharCost, ROVER

sources = ["strada bella destra", "strada destra lunga"]
print(ROVER().align(sources).pretty())
print(ROVER(cost=CharCost()).align(sources).pretty())
```

```text
strada bella  destra
strada destra lunga
strada bella destra *
strada *     destra lunga
```

Each pair of lines shows the two sources side by side, and `*` means no word. The default rule puts "bella" against "destra". `CharCost` also compares the letters, so it puts "destra" under "destra".

## Common tasks

- I want to see how the default rule works -> [ZeroOne, step by step](#zeroone-step-by-step)
- I want to handle words that are spelled in several ways -> [CharCost](#charcost)
- I want to know when `CharCost` does harm -> [When it helps and when it hurts](#when-it-helps-and-when-it-hurts)
- I want to use the times of the words -> [TimeCost](#timecost)
- I want to see the measurements -> [Measurements](#measurements)

## What a cost is

An alignment cost sets what each move costs when a source joins the network. The contract is in [the architecture contract](contract.md). `ZeroOne` is the default cost. `CharCost`, `DistanceCost` and `TimeCost` are options. `DistanceCost` takes a distance from the caller, and `CharCost` is `DistanceCost` with the spelling distance. See [DistanceCost](algorithms/DistanceCost.md).

## ZeroOne, step by step

The sources are "turn on the light please", "turn on a light" and "turn the light". The third source joins the network of the first two:

1. "turn" goes to slot 0, which has "turn": cost 0.
2. The source skips slot 1, "on", which has no null cell: cost 1.
3. "the" goes to slot 2, which has "the": cost 0.
4. "light" goes to slot 3, which has "light": cost 0.
5. The source skips slot 4, which has the null cell of the second source: cost 0.

The sum is 1:

```python
from pyrover import ROVER

print(ROVER().align(["turn on the light please", "turn on a light", "turn the light"]).pretty())
```

```text
turn on the light please
turn on a   light *
turn *  the light *
```

## CharCost

```python
from pyrover import CharCost, CrowdKitROVER, ROVER

rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, cost=CharCost())
rover = ROVER(cost=CharCost(scale=2.0))
```

`CharCost(scale=2.0)` has `span = 1`. `scale` must be a finite number, 0 or more. Other values raise `ValueError`.

| Move | Cost |
| :--- | :--- |
| `match`, the key of the token is a candidate of the slot | 0 |
| `match`, other | `scale` times the smallest `d` between the token and a word of the slot |
| `match`, the slot holds only the null candidate | `scale` |
| `insert` | 1 |
| `delete` | 0 when the slot holds the null candidate, else 1 |

`d(a, b)` is the character edit distance of `str(a)` and `str(b)` divided by the longer length:

- An insertion, a deletion and a substitution each count 1. A swap of two letters counts 2.
- The value is 0 for equal words and 1 or less for any two words. Two empty words have `d = 0`.
- The word of the token is `str` of its key, the same key that the zero test uses. So a case-folding key gives the same cost for "CASA" and "casa".
- The null candidate is not a word.

A token whose key is a candidate of the slot costs 0, so the anchors, which need equal keys, stay valid.

`d` works on `str()` of the keys, so `CharCost` is for string tokens. Other token types get distances from their text form, and these can be meaningless.

### Why

With 0/1 costs, two substitutions of unlike words cost the same as a deletion and an insertion, and the tie goes to the substitutions. So unlike words share a slot.

With `CharCost`, an unlike pair costs nearly `scale`. The deletion and the insertion win, and the words stay apart. A close spelling of one or two letters still pairs.

Take "strada bella destra" and "strada destra lunga" as an example:

- With `ZeroOne`, both paths cost 2 (two substitutions, or a deletion and an insertion), and the substitutions win. "bella" shares a slot with "destra", and "destra" with "lunga".
- With `CharCost`, the substitutions cost 4/6 * 2 + 5/6 * 2 = 3, and the path with the gaps costs 2 and wins.

With `ZeroOne`, `prefer="most_equal"` also takes the path with the gaps, because it has one more equal word. It changes no cost, only the choice between paths of equal cost: see [ties of the alignment](order.md#ties-of-the-alignment).

### When it helps and when it hurts

It helps when the sources can write one word in several spellings: a name with two spellings, a typing slip, or an ASR error of one or two letters. The close spellings share a slot and vote against each other.

It can hurt in two ways:

- It can pair two different short words that differ by one letter, such as "casa" and "cosa". That is wanted when they are spellings of one word. It is not wanted when they are two words.
- When the sources make substitution errors that bear no resemblance to the reference, the wrong words no longer share the slot of the right word.

In the second case, a wrong word is an insertion in its own slot, and its source votes for the null candidate in the slot of the right word. A second source that deletes the word adds to that null vote, and the null candidate can win. The [measurements](#wer-on-simulated-sources) show the effect.

Use it only when the errors are spelling variants. The default stays `ZeroOne`.

### Speed

In `bench/costs.py`, `CharCost` takes about 1.4 times the time of `ZeroOne` for 5 sources of 30 tokens (20 different words). It takes about 3.4 times for 5 sources of 2,000 tokens (300 different words). The [table of times](#measured-times) has the values. With more different words, the factor can be larger.

`pair_row` computes the row of one token with a loop that has no call of `match`. The distance of a pair of words comes from a cache (`functools.lru_cache`, 65,536 pairs).

## Measurements

The script is `bench/costs.py`. Run it from the `bench` directory:

```bash
PYTHONPATH=. python costs.py
```

It takes about 55 seconds. The rover is `CrowdKitROVER(mbr=0.5, null_penalty=0.8)` with the given cost.

### Anchored alignment

`ProgressiveAligner(anchor="auto")` can give a higher cost than the exact alignment. The table gives the inputs where the anchored cost equals the exact cost, with 60 inputs per row:

- Source 1 has 600 words. The words come from the 26 letters, or from 300 random words of 3 to 8 letters.
- Source 2 is the same words without words 150 to 449, with 10 % of its words replaced at random.

The script of this table is `bench/anchor_tables.py`, and its results are in `docs/data/anchors.json`.

![With 26 letters, the anchored cost equals the exact cost in 37 to 38 % of the inputs. With 300 words, it does in 93 to 100 %.](img/anchors-costs.png)

`docs/img/plot_results.py` makes this figure from `docs/data/anchors.json`.

| Words | `ZeroOne` | `CharCost` |
| :--- | :--- | :--- |
| 26 letters | 22 of 60 | 23 of 60 |
| 300 words | 60 of 60 | 56 of 60 |

The largest excess over the exact cost is 5.0 for `ZeroOne` and 8.0 for `CharCost` with letters, and 0.0 and 0.5 with words.

### Golden rows

`bench/golden_weighted_crowdkit.jsonl` has 52 rows. With `cost=CharCost()` and the parameters of each row, 3 rows change their output: `order-sensitive-two-words`, `long-400` and `date-forms`. With the default cost, no row changes.

- `order-sensitive-two-words` gives "strada destra" instead of "strada bella destra".
- `date-forms` gives "festa trentuno" and "duemilatrentuno" with two empty slots between them, where the default has "aprile". "aprile" and "quattro" are unlike words. With `CharCost` each has its own slot with one vote against two null votes, so both lose.
- `long-400` gives the same words and two more empty slots, because the text has two more slots (421 and 419, with `keep_empty=True`).

### WER on simulated sources

With unlike substitutions, `CharCost` is worse. With one-letter substitutions, it is better. All four intervals exclude 0.

Each row has 300 cases, and the table gives the mean over the cases:

- A case has 5 sources of a 30-word reference.
- The reference words come from a vocabulary of 500 random words of 3 to 8 letters, so the words are unlike each other.
- The substitution rate is in the column "Error rate". Deletion and insertion: 5 % each.
- The seed of case k comes from its row and k.
- The WER of a case is the edit errors of the output divided by 30.

![With random substitutions, CharCost has a higher WER than ZeroOne, and with one-letter substitutions a lower one. No 95 % interval holds 0.](img/costs-wer.png)

`docs/img/plot_results.py` makes this figure from `docs/data/costs.json`.

| Variant | Error rate | Mean WER `ZeroOne` | Mean WER `CharCost` | `CharCost` better | `ZeroOne` better | `CharCost` minus `ZeroOne`, mean WER, 95 % interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pyrover.sim`, random substitutions | 10 % | 0.0153 | 0.0200 | 45 | 87 | +0.0047 [+0.0018, +0.0076] |
| `pyrover.sim`, random substitutions | 25 % | 0.0538 | 0.0952 | 24 | 207 | +0.0414 [+0.0362, +0.0469] |
| One-letter substitutions | 10 % | 0.0119 | 0.0037 | 69 | 7 | -0.0082 [-0.0104, -0.0061] |
| One-letter substitutions | 25 % | 0.0362 | 0.0062 | 168 | 3 | -0.0300 [-0.0340, -0.0261] |

`pyrover.sim` replaces a word by another word of the vocabulary, chosen at random. It cannot make a close spelling. The one-letter rows use a generator in `bench/costs.py` that changes one letter of the word. The rest of the setup is the same.

The intervals come from `paired_bootstrap` over the 300 cases (1000 samples, alpha 0.025, seed 0). The errors of each case are in `docs/data/costs.json`, which `bench/costs.py` writes.

### Measured times

Sources are noisy copies of one reference (10 % disagreement) from `bench/speed.py`. The machine is the one of [performance](performance.md).

| Case | `ZeroOne` | `CharCost` |
| :--- | :--- | :--- |
| 5 sources of 30 tokens | 503 combines per second | 369 combines per second |
| 5 sources of 2,000 tokens | 2.74 s | 9.27 s |

## TimeCost

```python
from pyrover import ROVER, TimeCost, TimeROVER

rover = TimeROVER(mismatch=0.001, untimed=None)
rover = ROVER(cost=TimeCost())
```

`TimeCost(mismatch=0.001, untimed=None)` has `span = 1` and reads `Token.start` and `Token.end`, in seconds. It is the word-to-word distance of the NIST SCTK programs `rover -T` and `sclite -T`. Key `sctk_time_distance` in [sources](sources.md).

### The SCTK distance

The SCTK function `wwd_time_WORD` (`src/sclite/word.c`, lines 111-128, commit 9688a26) returns this value for two words:

```c
return (fabs(w1->T1 - w2->T1) + fabs(w1->T2 - w2->T2) +
        ((cmp(p1,p2) == 0) ? 0.000 : 0.001));
```

Lines 126-127. `T1` is the begin time and `T2` the end time. A word against no word returns the duration of that word, `w2->T_dur` or `w1->T_dur` (lines 123-124).

The manual (`doc/sclite.htm`, "Time-Mediated Alignment", lines 238-244) gives the same formulas:

| Move | SCTK manual |
| :--- | :--- |
| Correct | `D(correct) = \| T1(ref) - T1(hyp) \| + \| T2(ref) - T2(hyp) \|` |
| Substitution | `D(substitution) = \| T1(ref) - T1(hyp) \| + \| T2(ref) - T2(hyp) \| + 0.001` |
| Insertion | `D(insertion) = T2(hyp) - T1(hyp)` |
| Deletion | `D(deletion) = T2(ref) - T1(ref)` |

The call that picks this distance for `rover -T` is in `src/sclite/rover.c`: `Network_dpalign_n_networks(nets, nctm, (!time_align) ? wwd_WORD_rover : wwd_time_WORD, ...)` (lines 558-559).

Three special cases:

- **The null token.** In SCTK, the null token `@` costs 0.001 against no word (`word.c`, lines 119-122). pyrover has no `@` token, so it has no such rule.
- **Words without times.** SCTK has no rule for a word without times.
- **Files.** In SCTK, the two words of the formula come from two ctm files.

### pyrover rules

A slot of the network can hold more than two words, and a slot can hold a null cell. The rules for a slot are pyrover rules. With one source in the network, they give the SCTK value.

| Move | Cost |
| :--- | :--- |
| `match` | The smallest value over the non-null cells of the slot that have times, of `\|token.start - cell start\| + \|token.end - cell end\|`, plus `mismatch` when the key of the cell differs from the key of the token |
| `insert` | `token.end - token.start` |
| `delete` | 0 when the slot holds the null candidate, else the smallest duration of the non-null cells of the slot that have times |

- A cell of two or more tokens has the start of its first token and the end of its last token.
- The token pairs with the closest cell of the slot, and the other cells do not add to the cost. See the next section for SCTK.
- A deletion costs 0 when the slot holds the null candidate, as for `ZeroOne`: the new null joins the null that is already there.
- A token that ends before it starts raises `ValueError`.

### Relation to the SCTK network alignment

SCTK and pyrover compute the cost in different ways, and the total is the same under [two conditions](#why-the-total-cost-is-the-same). This section is for readers of the SCTK source.

#### How SCTK fills its table

In SCTK, a cell of the table is one arc of network A and one arc of network B (`src/sclite/net_dp.c`, `calculate_internal_cells`, lines 221-270, commit 9688a26). So each arc of a position has its own cell:

1. `calc_minimum_substi`, `calc_minimum_delete` and `calc_minimum_insert` (lines 57-175) take the smallest stored cell value over the arcs that enter the from node of the arc. So SCTK takes the minimum over the arcs of the previous position.
2. The cell adds `wwd` of its own pair of arcs (lines 244-251).
3. `create_alinged_NETWORK` (line 602) starts the back trace at the smallest end cell over the arcs that enter the stop node (lines 622-645).

The file has no minimum over the arcs of one slot inside `wwd`.

#### Why the total cost is the same

The recurrence of SCTK gives the same total cost as the minimum of pyrover over the cells of a slot under two conditions:

- Each slot of network A is the set of parallel arcs between two nodes.
- Network B has one arc for each slot.

Let `S(i, j)` be the smallest cell value over the arcs of slot `i` against arc `j` of B, and let the minimum of `wwd` be over the arcs of slot `i`. The recurrence gives `S(i, j) = min(S(i-1, j-1) + min wwd(arc, b_j), S(i-1, j) + min wwd(arc, no word), S(i, j-1) + wwd(no word, b_j))`.

This is the recurrence of `TimeCost`.

#### What the proof does not cover

The proof covers the total cost only:

- It does not cover the choice between two moves of equal cost.
- It does not cover the null arc `@`. SCTK costs 0.001 for `@` against no word (`word.c`, lines 119-122), and `TimeCost` deletes a slot with the null candidate at cost 0.

### Boundary

`CrowdKitROVER` and `SplitMergeROVER` align with `boundary="unit"`. Then the first row and the first column of the table cost 1 for each move, and not the duration of the token or the smallest duration of the slot. `bench/costs.py` times `CrowdKitROVER(mbr=0.5, null_penalty=0.8)`, so its `TimeCost` rows run with `boundary="unit"`.

### Tokens and slots without times

| `untimed` | A token or slot with no times |
| :--- | :--- |
| `None` (default) | `ValueError` that names the source, the token index and the value, for example `source 1, token 1 ('zeta') has no times` |
| a number `s` of 0 or more | The cost is `s` times the `ZeroOne` cost of the move: 0 or 1 for a match, 1 for an insertion, 0 or 1 for a deletion |

- A slot has no times when none of its non-null cells has times.
- A source without times raises in the first alignment that has it.
- The text that `ROVER` splits into words has no times. So `TimeROVER` needs `Token` objects with times, in a list or in a `Hypothesis`, or `untimed`.
- A character that `CharROVER` or `ISRIVote` makes from a word has only [the times of the word](algorithms/CharROVER.md#times), so it counts as a token without times.

### Anchors are off

With `TimeCost`, `align` runs the exact DP whatever `anchor` and `exact_cells` are, and `TimeCost.anchors` is `False`. The memory is then `len(tokens) * len(slots)` cells, with no band.

The reason is the meaning of an anchor: a pair of equal keys that the alignment keeps at cost 0 ([contract](contract.md), section 4.2). With `TimeCost`, two equal words at different times cost more than 0.

### Example

A = a(0 to 1) b(1 to 2) and B = b(0 to 1).

| Path of B | `ZeroOne` | `TimeCost` |
| :--- | :--- | :--- |
| b with b, delete slot a | 0 + 1 = 1 | \|1 - 0\| + \|2 - 1\| + 0 = 2, plus 1 for the duration of a = 3 |
| b with a, delete slot b | 1 + 1 = 2 | 0 + 0 + 0.001, plus 1 for the duration of b = 1.001 |

- `ZeroOne` aligns the b of B with the b of A. The network of `ROVER()` has the slots `a / *` and `b / b`.
- `TimeCost` aligns it with a, because both stand at 0 to 1. The network of `TimeROVER()` has the slots `a / b` and `b / *`.

### When it helps and when it hurts

It helps when the sources have good word times and make many substitution errors. A wrong word at the right time shares the slot of the right word, and the right word at a time far from the others tends to stay in a slot of its own.

It hurts when one source has shifted or bad times, such as a constant offset between two systems, or times that come from a spread over a segment. The words of that source pair with the wrong neighbours, or stay in slots of their own, and the vote sees the same word in two slots.

Check the offsets between the systems first. Use the default cost when the times are not measured.

### Speed

`TimeCost` is slower than `ZeroOne`. `pair_row` computes the row of one token in one loop. The cells of a slot (start, end and key of each non-null cell) come from a memo that stays valid until the next merge.

The sources are noisy copies of one timed reference: word `i` lasts 0.4 s from 0.5 * i. A copy drops 5 %, replaces 5 % and adds 5 % of the words, with a jitter of 0.05 s in each start. The function `timed_sources` of `bench/costs.py` makes them.

The rover is `CrowdKitROVER(mbr=0.5, null_penalty=0.8)`. The machine is the one of [performance](performance.md).

| Case | `ZeroOne` | `TimeCost` |
| :--- | :--- | :--- |
| 5 sources of 30 tokens | 504 combines per second | 242 combines per second |
| 5 sources of 2,000 tokens | 2.78 s | 9.29 s |

---
[← TreeAligner](algorithms/TreeAligner.md) · [Home](index.md) · [DistanceCost →](algorithms/DistanceCost.md)
