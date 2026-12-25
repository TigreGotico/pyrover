# IterativeROVER

**In short.** `ROVER` lines up the outputs one after another, and an early bad choice stays. This class takes each output out again and lines it up again against all the others, two times by default. Then it votes as `ROVER` does.

New to this? Read [Inside ROVER](../guide/inside.md) first.

## Example

```python
from pyrover import ROVER, IterativeROVER

print(ROVER()(["b", "c a", "c"]))           # b
print(IterativeROVER()(["b", "c a", "c"]))  # c
```

Two of the three sources wrote "c". `ROVER` lined the words up so that "c" did not get both votes in one place. The second pass puts that right.

## When to use it

- Use it when your sources often add words: in a simulation it had fewer errors than `ROVER` there.
- Do not use it when you have no reason to (use [`ROVER`](ROVER.md)): no public speech set shows a difference.
- Do not use it for a very large number of sources when speed matters: the cost grows with the square of their number.

**Label: special case.** For sources that insert words, `IterativeROVER` had fewer errors than `ROVER` in a simulation, and no public speech set shows a difference ([alignment compared](../algorithms/alignment-compared.md#insertions)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `base` | `None` | A `ProgressiveAligner` or a `StarAligner`. `None` gives `ProgressiveAligner(cost=cost, order=order)`. The cost, `key`, `prefer`, `boundary`, `anchor` and `exact_cells` of the realignment come from the base. |
| `rounds` | 2 | The number of cycles: an integer of 0 or more. 0 gives the network of the base. A bool or a float raises `ValueError`. |
| `until` | `"rounds"` | The stop rule. `"rounds"` runs all cycles. `"stable"` also stops after a cycle that changes no cell. |
| `keep` | `"always"` | The acceptance rule. `"always"` accepts each realignment. `"better"` accepts it only when the sum of pairs falls. |
| `order`, `cost` | `"given"`, `None` | For the default base only. With a `base`, giving one raises `ValueError`. |
| `weights`, `voter`, `policies`, `tokenizer`, `detokenizer`, `normalizer`, `gaps` | | As in [ROVER](ROVER.md). |

`IterativeROVER` takes no `aligner`: giving one raises `TypeError`. `IterativeAligner(base, rounds, until, keep)` is the aligner. You can use it in two ways:

- `ROVER(aligner=IterativeAligner())` for the other `ROVER` arguments.
- `IterativeAligner().build(hypotheses)` for the network. After `build`, `cycles_run` is the number of cycles that ran.

The flag `approximate` of the start network stays True. A realignment that goes through anchors (see the contract) can set it to True when the start network was exact. It never goes from True to False.

## Algorithm

`IterativeROVER` is `ROVER` on a refined network:

1. A base aligner builds the network.
2. Each source in turn is removed, aligned again with the network of the other sources, and merged back.
3. The vote is the frequency vote of [ROVER](ROVER.md).

### What the paper says

Barton and Sternberg (1987, p. 328) describe the refinement of a multiple alignment:

> The multiple alignment obtained in (4) may be refined by realigning each sequence with the completed alignment less that sequence. Accordingly, sequence A1 is aligned with the alignment of sequences A2 ... AN (having first removed any gaps that are common to A2 ... AN). A2 is then realigned with the alignment of A1, A3 ... AN. This process is repeated until AN has been realigned with A1 ... A(N-1). The complete cycle may then be repeated.

On the number of cycles, they say (p. 333): "The multiple alignments described above are therefore the result of adding the sequences in order of similarity, then performing two iterations." Also: "With the exception of alignment (3) there is little change in alignment accuracy for iterations beyond two."

### The steps

pyrover follows these steps:

1. `base` builds the start network. The default base is `ProgressiveAligner()`. `StarAligner` is the other base.
2. One cycle visits each source in the merge order of the start network. For a source `s`:
   - `Network.remove` drops the cells of `s` and every [slot](../concepts.md#glossary) that has no token left (the gaps common to the other sources), and weighs the slots again.
   - `align` puts the tokens of `s` against the remaining slots with the settings of the base.
   - `Network.merge` puts `s` back.
3. `rounds` cycles run. The default is 2, the count of Barton and Sternberg.

### Choices of pyrover

The choices below are pyrover's, not those of the paper.

**The cost.** Barton and Sternberg score a position against a column as the mean of the residue scores over the other sequences (Eq. 1, p. 328).

pyrover aligns with the cost of the base: `ZeroOne` by default, which gives 0 when the token is a candidate of the slot and 1 otherwise. The realignment does not minimise the sum of pairs.

**The order.** After a merge, `network.order` is the merge order of the start network, not the order of the reinsertions. Otherwise each cycle would change the [first-supporter tie rule](../contract.md#53-tie-chain) of the vote.

**The base.** `PositionalAligner` has no cost, and a realignment would end the rule "slot `j` holds token `j`". It raises `ValueError`. The settings `prefer` and `boundary` come from a `ProgressiveAligner` base; a `StarAligner` base uses the defaults of `align`.

**The stop rule `until`:**

- `"rounds"` stops after a fixed count, as the paper does.
- `"stable"` also stops after a cycle that leaves every cell as it was. This value is taken from Edgar (2004, Stage 3), who repeats his refinement "until convergence or until a user-defined limit is reached".

**The acceptance rule `keep`:**

- `"always"` accepts each realignment, as the paper does.
- With `"better"`, a realignment stays only when the sum of pairs is strictly lower than before it.

The value `"better"` is taken from Edgar (2004, Stage 3): "If the SP score is improved, the new alignment is kept, otherwise it is discarded." MUSCLE scores by similarity, so a higher score is better there. `sum_of_pairs` counts differences, so a lower score is better here.

All values of `keep` and `until` are settings of one method: the realignment of each source against the others. The refinement of Edgar is [TreeAligner](TreeAligner.md): it deletes an edge of a tree of the sequences, and makes a new alignment "by re-aligning the two profiles" of the two subtrees (steps 3.1 to 3.3).

## A longer example

Three sources. The base aligns `a` of the second source with `b` of the first, and puts `c` of the third source into the slot of `b` and `a`. The cycle moves `b` and `c` into one slot, and the sum of pairs falls from 5 to 4. The vote changes from `b` to `c`.

```python
from pyrover import Hypothesis, IterativeAligner, IterativeROVER, ProgressiveAligner, ROVER
from pyrover.metrics import sum_of_pairs

sources = ["b", "c a", "c"]
hyps = [Hypothesis.of(s) for s in sources]
start = ProgressiveAligner().build(hyps)
refined = IterativeAligner().build(hyps)
print(start.pretty())
print(sum_of_pairs(start))
print(refined.pretty())
print(sum_of_pairs(refined))
print(ROVER()(sources))
print(IterativeROVER()(sources))
```

```text
* b
c a
* c
5
b *
c a
c *
4
b
c
```

Each line of a network is one source, and `*` is no token.

## Limits

- The cost is quadratic in the number of sources: each cycle runs one alignment for each source against the network of the others.
- `keep="always"` can raise the sum of pairs. The realignment minimises the cost of the base, and `ZeroOne` is not the sum of pairs. `keep="better"` never raises it, because each realignment is checked.
- The sum of pairs is not the WER. A lower score of a network does not give a lower WER of the vote.
- Barton and Sternberg worked on protein sequences. No claim about speech comes from the paper.

## Measured result

In a simulation, the iteration is shown to beat the default order, but not `order="centroid"`.

### The sum of pairs

The script `bench/iterative.py` counts the networks whose sum of pairs after two rounds is lower, equal or higher than that of the start network. It uses 500 random cases and the 1,000 simulated items of `bench/aligners.py`.

![With keep="always", the refinement raises the sum of pairs in 16.6 % of the random cases and in 11.9 % of the simulated ones. With keep="better", it never raises the sum.](../img/iterative.png)

`docs/img/plot_results.py` makes this figure from `docs/data/iterative.json`.

| Cases | Setting | Lower | Equal | Higher |
| :--- | :--- | ---: | ---: | ---: |
| 500 random | `keep="always"`, 2 rounds | 41 | 376 | 83 |
| 500 random | `keep="better"`, 2 rounds | 48 | 452 | 0 |
| 500 random | `keep="always"`, 10 rounds, `until="stable"` | 40 | 378 | 82 |
| 1,000 simulated | `keep="always"`, 2 rounds | 273 | 608 | 119 |
| 1,000 simulated | `keep="better"`, 2 rounds | 283 | 717 | 0 |
| 1,000 simulated | `keep="always"`, 10 rounds, `until="stable"` | 273 | 608 | 119 |

`keep="always"` raises the sum of pairs in 83 of 500 random cases and in 119 of 1,000 simulated items. `keep="better"` never does.

- On the simulated items, `keep="always"` lowers the score more often (273 cases) than it raises it (119).
- On the random sources, it raises the score more often (83 cases) than it lowers it (41).

### The WER

`bench/aligners.py` measures the WER. See [aligners](../aligners.md) for the table. The `delta` of this page is the pooled delta of that page. The data are simulated with independent errors.

With `ProgressiveAligner` as the base, the pooled WER is 0.0266 for `given`, 0.0227 for the default iteration (delta -0.0039, interval [-0.0054, -0.0024]) and 0.0213 for `keep="better"` (delta -0.0053, interval [-0.0066, -0.0041]). With a `centroid` base the WER is 0.0203. Against plain `order="centroid"` (WER 0.0214), no form of iteration is shown to be better.

The paired intervals of `delta` against `centroid` hold 0 (`iterative` +0.0013 [-0.0008, +0.0035], `keep="better"` -0.0001 [-0.0022, +0.0022], centroid base -0.0011 [-0.0023, +0.0002]). The iteration is shown to beat `given`, not `centroid`.

Two other results:

- More rounds, with `until="stable"`, give the same pooled WER as 2 rounds.
- On sources of equal length with substitutions only, the iteration changes nothing.

## Source

Key `barton1987`: the method, which is the refinement by realignment of each sequence, and the count of two iterations. Key `edgar2004`: the values `keep="better"` and `until="stable"` are taken from it, and its refinement is [TreeAligner](TreeAligner.md). The cost, the merge order after a cycle and the use on a vote are pyrover's own. See [sources](../sources.md).

---
[← StarROVER](StarROVER.md) · [Home](../index.md) · [POAROVER →](POAROVER.md)
