# TreeAligner

**In short.** Before a vote, the words of all sources must stand under each other in the right columns. This part looks for columns that fit better. It moves whole groups of sources at once, and it keeps a move only when fewer words in the columns differ.

## Example

```python
from pyrover import ROVER, TreeAligner

sources = ["the cat sat", "the cat sat down", "a cat sat down"]
print(ROVER(aligner=TreeAligner())(sources))  # the cat sat down
```

The aligner decides the columns, and `ROVER` votes in them. Here the columns are simple, so plain `ROVER` gives the same text. [A longer example](#a-longer-example) shows sources where only a move of a group helps.

## When to use it

- Use it with any class that takes `aligner=`, when the sources add or leave out many words and the default columns look wrong. Print them with `ROVER().align(sources).pretty()`.
- Do not use it when the times of the words must decide the columns (use [`TimeROVER`](TimeROVER.md)): it does not read times.
- Do not use it for very long texts when speed matters (use the default aligner of [`ROVER`](ROVER.md)).

It is not measured: no run compares it with another aligner.

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `base` | `None` | The aligner of the start network. `None` gives `ProgressiveAligner()`. `PositionalAligner` raises `ValueError`, because a realignment ends its rule. |
| `rounds` | `None` | The largest number of cycles: an integer of 0 or more. `None` has no limit. The sum of pairs falls in each cycle but the last, so the run ends. 0 gives the network of the base. |

After `build`, `cycles_run` is the number of cycles that ran. The cost of the base, such as `TimeCost`, decides the start network only: the refinement reads the keys and no times. `Network.order` and `approximate` are those of the start network. The weights of the sources do not change the slots.

## Algorithm

`TreeAligner` refines a network by moving groups of sources. It cuts the sources into two groups, aligns the [slots](../concepts.md#glossary) of the two groups again, and keeps the result only when it is better. [IterativeROVER](IterativeROVER.md) moves one source at a time. A group can be in the wrong place although no source of it can move alone.

The source is Edgar (2004), key `edgar2004`. His program MUSCLE has three stages, and the third is a refinement:

- "3.1 An edge is chosen from TREE2 (edges are visited in order of decreasing distance from the root)."
- "3.2 TREE2 is divided into two subtrees by deleting the edge. The profile of the multiple alignment in each subtree is computed."
- "3.3 A new multiple alignment is produced by re-aligning the two profiles."
- "3.4 If the SP score is improved, the new alignment is kept, otherwise it is discarded."
- "Steps 3.1–3.4 are repeated until convergence or until a user-defined limit is reached."

TREE2 is a tree of the sequences: a distance for each pair is computed from an alignment (step 2.1), and "Matrix D2 is clustered by UPGMA, producing binary tree TREE2" (step 2.2). UPGMA joins the two nearest groups again and again. The distance of two groups is the mean over their pairs of sources.

A profile is the list of the slots of a group. A slot where the whole group is silent is not in it.

## Steps in pyrover

1. `base` builds the start network. It takes the place of the first two stages of MUSCLE.
2. The distance of two sources is the share of slots where their keys differ. A slot where both are silent does not count. UPGMA makes the tree. The tree stays the same in all cycles.
3. One cycle visits each edge. An edge splits the sources into the group below it and the others. The [order of the edges](#the-order-of-the-edges) is below.
4. The slots of the two groups are aligned. The new network stays when its sum of pairs is lower.
5. The run stops after a cycle that changes nothing, or after `rounds` cycles.

### The order of the edges

The edges above the single sources come first, then the edges above the groups, in the order in which UPGMA made them. This is the order of step 3.1, because in a UPGMA tree a group that is made later is nearer to the root. The two edges at the root make the same split, so one visit is enough.

### The cost of two slots

The cost of two slots is the number of pairs of sources, one from each group, whose keys differ. A slot against a gap counts the same way, with the [null](../concepts.md#glossary) candidate for each source of the other group.

So the alignment of the two groups is the one with the lowest [sum of pairs](../metrics.md) of all alignments that keep the slots of each group together. With equal costs, the order is: pair, slot of the lower group alone, slot of the others alone.

### Differences from the paper

These points differ from the paper, because its rules are for proteins:

- **The cost.** MUSCLE aligns two profiles with its log-expectation score (Eq. 1) and with gap penalties for each position. The score needs the probability that one amino acid replaces another. Words have no such table. pyrover uses the score of step 3.4 for the alignment too.
- **The distance.** MUSCLE corrects the share of differences with the formula of Kimura, for changes that occur two times at one place of a protein. pyrover uses the share.
- **Gaps in the distance.** The paper does not state a rule. In pyrover, a slot where only one of the two sources has a word is a difference.
- **The direction.** The score of MUSCLE is a similarity, so more is better. `sum_of_pairs` counts differences, so less is better.
- **Ties.** Equal distances go to the pair that comes first, in the merge order of the base.

## A longer example

The start network has two slots. The first three sources are in the second slot, and "a" of the fourth source is alone. To improve this, all three must move together:

```python
from pyrover import Hypothesis, IterativeAligner, ProgressiveAligner, TreeAligner
from pyrover.metrics import sum_of_pairs

hyps = [Hypothesis.of(s) for s in ["a", "a", "c", "a c"]]
single = IterativeAligner(rounds=9, until="stable", keep="better")
for aligner in (ProgressiveAligner(), single, TreeAligner()):
    network = aligner.build(hyps)
    print(network.pretty())
    print("sum of pairs", sum_of_pairs(network))
```

```text
* a
* a
* c
a c
sum of pairs 7
* a
* a
* c
a c
sum of pairs 7
a *
a *
c *
a c
sum of pairs 6
```

## Limits

- A lower sum of pairs is not a lower word error rate. See [aligners](../aligners.md#limits).
- The refinement never raises the sum of pairs, but it can stop at a network that is not the best one. Only the splits of one tree are tried.
- A cycle aligns the slots up to 2N - 3 times for N sources. The time of one alignment grows with the square of the number of slots, and less when the start network is good. There is no `anchor` for long sources.

## Source

Key `edgar2004`: Stage 2, steps 2.1 and 2.2, for the tree, and Stage 3, steps 3.1 to 3.4, for the refinement. The cost, the distance and the use on a vote are pyrover's own. See [sources](../sources.md).

---
[← Alignment compared](alignment-compared.md) · [Home](../index.md) · [Alignment costs →](../costs.md)
