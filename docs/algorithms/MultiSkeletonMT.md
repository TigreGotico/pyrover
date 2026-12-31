# MultiSkeletonMT

**In short.** `MultiSkeletonMT` combines translations like `ConsensusMT`, but it tries the word order of every translation in turn. Then it keeps the result that is closest to all the translations.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import ConsensusMT, MultiSkeletonMT

hyps = ["the man old went home", "the home old man left", "now old man went home"]
print(ConsensusMT()(hyps))
result = MultiSkeletonMT().combine(hyps)
print(result.text, result.network.skeleton)
```

```text
the man old went home
the old man went home 2
```

`ConsensusMT` chooses one translation for the word order, here the first, and keeps its mistake "man old". `MultiSkeletonMT` tries all three orders. The order of the third translation (2, counted from 0) gives the result that is closest to all of them. No source wrote it.

## When to use it

- Use it when you combine translations and do not want one of them to fix the word order alone, and more computing time is acceptable.
- Do not use it when speed matters (use [ConsensusMT](ConsensusMT.md)).
- Do not use it when the sources keep the same word order (use [ROVER](ROVER.md)).

**Label: special case.** In a simulation, `MultiSkeletonMT` had a lower mean [TER](../ter.md) (the number of changes to reach the correct text, where a moved phrase is one change) than `ConsensusMT` (no interval), with a part of the lead from the TER that it chooses by ([simulation](../algorithms/ConsensusMT.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

The skeleton is the translation whose word order the others follow. A network, also a confusion network, holds the words of all sources position by position. TER counts the edits between two sentences, and a moved block is one edit. Other words are in the [glossary](../concepts.md#glossary).

`MultiSkeletonMT` combines machine translation outputs. Each hypothesis takes the role of the skeleton once. The class builds and votes one network for each, and returns the consensus that is closest to the sources. [ConsensusMT](ConsensusMT.md) chooses one skeleton before it builds one network.

The idea follows Matusov et al. (2006, `matusov2006`, section 2): "we let every hypothesis play the role of the primary translation once, and thus align all pairs of hypotheses".

## A longer example

```python
from pyrover import ConsensusMT, MultiSkeletonMT

hyps = ["x y a b", "a b x y", "a b x y"]
print(ConsensusMT(skeleton="given")(hyps))
result = MultiSkeletonMT().combine(hyps)
print(result.text, result.network.skeleton)
```

```text
x y a b
a b x y 1
```

Two of the three translations start with `a b`. With the word order of the first one, the result keeps `x y a b`. `MultiSkeletonMT` tries all the orders and returns the majority order, `a b x y`. With its default settings, `ConsensusMT` also gives `a b x y` here.

The first source moves the block "a b". With the first source as skeleton, the output keeps its order. Summed edits against the sources are 2 for "x y a b" and 1 for "a b x y".

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `primary_bonus` | `0.0` | A finite number of at least 0. |
| `max_shift`, `max_distance` | 10, 50 | The limits of [TER](../ter.md). |

The other keyword arguments go to `ROVER`, with the refusals of [ConsensusMT](ConsensusMT.md#parameters). All parameters are keyword-only. A wrong value raises `ValueError`.

## What follows the paper

| Part | Matusov et al. | pyrover |
| :--- | :--- | :--- |
| Primary translation | Every hypothesis, once | The same |
| Bonus for the primary | "We assign a higher probability to each arc of the primary (unreordered) translation in each of the M confusion networks." | `primary_bonus` multiplies the weight of the skeleton |
| Alignment and reordering | Word alignments from GIZA++, trained on the test corpus | [TER](../ter.md) shifts |
| The M networks | "For each sentence, we obtain a total of M confusion networks and unite them in a single lattice." | Each network is voted alone. The networks are not united |
| The consensus | The best path of the united lattice | A rule of pyrover chooses one of the M outputs: the lowest summed edits of the sources against it |

## Algorithm

1. For each source `k`, build the network with `k` as skeleton, as steps 2 and 3 of [ConsensusMT](ConsensusMT.md#steps) do, and vote it. The weight of `k` in its own network is multiplied by `1 + primary_bonus`.
2. The output of each vote is a consensus `c_k`. Choose the consensus with the lowest `sum_j TER(E_j, c_k)` over the original, unreordered sources `E_j`. `TER` counts edits here.
3. A tie goes to the consensus with the lower `sum_j TER(c_k, E_j)`, then to the skeleton earliest in caller order.

These parts are choices of pyrover:

- **The bonus.** The multiplication is the reading of pyrover, and it changes the votes inside the network of `k`.
- **The rule of step 2.** It is in the spirit of Eq. 8 of Rosti et al. (2007, `rosti2007`) and in the same direction: the edits of `E_j` against the reference `c_k`.
- **The tie rules of step 3.**

### Why the original order decides

The original word order is the evidence that the reordering cannot hide: every network agrees with its own skeleton order after the reordering, so only the original sources can tell which order the majority wrote.

### The network of the result

`Result.network` is the network of the chosen consensus. Its attributes are those of [ConsensusMT](ConsensusMT.md#steps). The weight of the chosen skeleton in `network.sources` includes the bonus.

## N-best lists

`combine_nbest(lists, weights=None)` takes the lists as [ConsensusMT](ConsensusMT.md#n-best-lists) does. Only the rank-1 entries can be a skeleton, and the sums run over the rank-1 entries.

## Limits

- The class is slower than `ConsensusMT`: with M sources, it builds and votes M networks. See [Cost](#cost).
- Each policy runs once for each skeleton, and the choice uses the output after the policies. `Abstain` can change which consensus wins.
- The limits of [ConsensusMT](ConsensusMT.md#limits) on reordered times apply.

### Cost

| Class | TER calls with M sources |
| :--- | :--- |
| `MultiSkeletonMT` | At most `M(M-1) + 2M^2` (`3M - 1` for each skeleton) |
| `ConsensusMT` | `M(M-1)` |

The M calls from the consensus to the sources decide only a tie, so a consensus with a higher first sum than the best one does not need them.

**A measured case.** `ConsensusMT` took 0.04 s and `MultiSkeletonMT` took 0.13 s for one sentence with 5 systems (the best of 5, Python 3.11, AMD Ryzen 5 7600). Each system is a copy of one sentence of 60 distinct words (`random.Random(2).sample` of `w0` to `w299`) with one moved block of 1 to 8 words.

**Few different words.** TER tries more shifts when the words are few. The time grows sharply for long sources over a very small vocabulary, such as two words. Six sources of 44 to 52 tokens over two words took 3.9 s on the same machine.

### Comparison with other classes

A comparison with `ROVER` and `ConsensusMT` on simulated systems is in [ConsensusMT](ConsensusMT.md#simulation).

## Source

Key `matusov2006` in [sources](../sources.md): section 2. The primary translation is on p. 34 (PDF p. 2), the lattice on p. 35 (PDF p. 3) and the arcs of the primary translation on p. 36 (PDF p. 4).

---
[← ConsensusMT](ConsensusMT.md) · [Home](../index.md) · [MajoritySelect →](MajoritySelect.md)
