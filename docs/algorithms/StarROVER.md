# StarROVER

**In short.** `ROVER` lines up the outputs one after another. This class first picks the output that is most like all the others, and lines every other output up against that one only. Then it votes as `ROVER` does.

New to this? Read [Inside ROVER](../guide/inside.md) first.

## Example

```python
from pyrover import ROVER, StarROVER

texts = ["meet at", "we will meet noon", "will meet at noon"]
print(ROVER()(texts))      # will meet noon
print(StarROVER()(texts))  # will meet at noon
```

The third output is the closest to the others, so the others are lined up against it. Both "at" then stand in one place and win. `ROVER` starts with the first output and puts them in two places.

## When to use it

- Use it when you want the output to depend less on the order of your sources.
- Do not use it as your first choice (use [`ROVER`](ROVER.md)): it is not shown to be better on public speech sets, and on one of the six (VoxPopuli) it was worse.
- Do not use it with a cost that joins or splits words: it raises `ValueError`.

**Label: alternative.** No difference shown: `StarROVER` had an interval above 0 against `ROVER` on one of six public speech sets, VoxPopuli, and one below 0 on one, mTEDx, which has too few talks (exploratory) ([alignment compared](../algorithms/alignment-compared.md#public-speech)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `cost` | `None` | The alignment cost, `ZeroOne()` when `None`. It must have `span` 1: a cost that merges or splits tokens raises `ValueError`, because a merge has no place in the translation of the steps. |
| `anchor`, `exact_cells` | 0, 4,000,000 | As in `ProgressiveAligner`. A long alignment can go through anchors and is then approximate. |
| `weights`, `voter`, `policies`, `tokenizer`, `detokenizer`, `normalizer`, `gaps` | | As in [ROVER](ROVER.md). |

### Arguments that it does not take

`StarROVER` takes no `order` and no `aligner`: the centre and the caller order decide the merge. Giving one raises `TypeError`.

### The aligner alone

`StarAligner(cost, key, anchor, exact_cells)` is the aligner. Use it with `ROVER(aligner=StarAligner())` for the other `ROVER` arguments, or call `StarAligner().build(hypotheses)` for the network.

### The score of the lecture

`sum_of_pairs(network)` gives the sum-of-pairs score of the lecture under unit cost: for each pair of sources, the [slots](../concepts.md#glossary) where their keys differ. A [null](../concepts.md#glossary) is a key, and a slot where both sources are null does not count.

## Algorithm

`StarROVER` is `ROVER` on a centre-star alignment. One source is the centre. Every other source is aligned to the centre alone, so the network holds an optimal pairwise alignment of each source with the centre. The vote is the frequency vote of [ROVER](ROVER.md).

### What the source says

Shamir (1999, lecture 5, printed pp. 2 and 3) defines the centre and the algorithm. The lecture is based in part on a scribe by Sariel Har-Peled and on Gusfield (1997, pp. 347 to 363), and it points to Gusfield pp. 348 to 350 for the algorithm:

- "Given S = (S1, ..., Sk), let Sc ∈ S denote the element of S, for which sum_{i≠c} D(Si, Sc) is minimal. We refer to Sc as the center of Mc."
- "The Center Star Algorithm: 1. Find St ∈ S minimizing sum_{i≠t} D(Si, St) and let M = {St}. 2. Add the sequences in S \ {St} to M one by one so that the alignment of every newly added sequence with St is optimal. Add spaces, when needed, to all pre-aligned sequences."
- Definition 5.3: the multiple alignment "induces an optimal pairwise alignment between Sc and Sv" for each v.
- Theorem 5.3: with a score that obeys the triangle inequality, the sum-of-pairs score of the centre-star alignment is at most 2(k-1)/k times the score of the optimal alignment. That is 4/3 for 3 sources and 3/2 for 4 sources.

### The steps in pyrover

pyrover follows these steps:

1. **Find the centre.** The centre is the source with the lowest summed distance to the others. `D` is the edit distance of `edit_counts` on the token values, with unit costs. The network starts with the centre.
2. **Align the others.** The other sources are merged in caller order. For each source, `align` runs against a network of the centre alone, with the same `cost`. This is an optimal pairwise alignment.
3. **Join the alignments.** The steps move onto the shared network. A centre token has one slot, and a pair or a deletion goes to that slot. A run of source tokens that the centre lacks lies in a gap between two centre slots.

### Two sources with the same distance

Equal sums go to the tie chain of `order="centroid"` (see [source order](../order.md)): source weight, token count, token values, name, token marks, then caller order.

### When the bound does not hold

The bound of Theorem 5.3 holds for the unit cost and the default key. With another `key` or `cost`, the centre can differ from the minimal one, and the bound is not proven.

The reason is that Theorem 5.3 needs a centre that is minimal under the score in use. The centre minimises the unit edit distance of the raw token values, not the score under `key` or `cost`. This is pyrover's choice, and `order="centroid"` does the same.

## The gap choice

When two sources insert the same word at the same place, they share a slot and vote together. Without the choice below, each source would open a slot of its own, and an insertion that two sources share would have one vote in each of two slots.

Every slot in a gap is null for the centre. So any placement of the run in the gap keeps the alignment with the centre the same, and Definition 5.3 does not choose one. The choice is pyrover's:

- The run is aligned with `cost` and the exact DP (dynamic programming) against the slots that already exist in the gap.
- A new slot opens only when the DP inserts.

## A longer example

Four sources. The distances are 1 between the first source and each other source. The sums are 3, 5, 5 and 5, so the first source is the centre. The fourth source pairs `x` with `b`, because one substitution costs less than a deletion and an insertion.

```python
from pyrover import Hypothesis, StarAligner, StarROVER
from pyrover.metrics import sum_of_pairs

sources = ["a b c", "a b c d", "x a b c", "a x c"]
network = StarAligner().build([Hypothesis.of(s) for s in sources])
print(network.pretty())
print(sum_of_pairs(network))
print(StarROVER()(sources))
```

```text
* a b c *
* a b c d
x a b c *
* a x c *
9
a b c
```

Each line is one source, and `*` is no token. Slots 0, 2 and 4 differ, with 3 differing pairs in each.

## Limits

- The cost of the centre is quadratic in the number of sources: K * (K - 1) / 2 edit distances, as for `order="centroid"`.
- The bound of Theorem 5.3 holds for the sum-of-pairs score. It says nothing about the vote. On the simulated sources of [aligners](../aligners.md), the star is not shown to have a lower word error rate than `order="given"`: the interval holds 0.
- Gusfield (1997) has no open copy. Only the lecture was read.

### The order of the other sources still counts

The merge order of the sources that are not the centre is the caller order. The output depends on it in two ways:

- through the gaps
- through the tie rule of the vote, which prefers the first supporter in merge order.

On 398 random cases of 3 to 6 sources, a permutation changed the text in 8 (2 %). In 4 of them the network stays the same and only the tie rule changes the text. `order="centroid"` of `ProgressiveAligner` changed none. See [aligners](../aligners.md).

## Source

Key `shamir_lec05`: the centre, the algorithm, Definition 5.3 and Theorem 5.3. The gap choice and the vote on the star are pyrover's own. See [sources](../sources.md).

---
[← LVROVER](LVROVER.md) · [Home](../index.md) · [IterativeROVER →](IterativeROVER.md)
