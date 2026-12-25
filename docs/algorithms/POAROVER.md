# POAROVER
<!-- agent-hint
covers: how partial order alignment builds the network and how the heaviest-link path chooses the output
source: pyrover/poa.py:POAligner, pyrover/poa.py:POAROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_poa.py -q
see: alignment-compared.md
-->

**In short.** This class joins all outputs into one map that records which word follows which. Then it takes the route through the map that the most systems used. It can keep words that several outputs dropped, but on real speech recognisers it did not do better than plain `ROVER`.

New to this? Read [Inside ROVER](../guide/inside.md) first.

## Example

```python
from pyrover import ROVER, POAROVER

texts = ["meet at", "we will meet noon", "will meet at noon"]
print(ROVER()(texts))     # will meet noon
print(POAROVER()(texts))  # we will meet at noon
```

Each output dropped some words. Two of the three outputs have "at", but `ROVER` lines them up in two different places, so "at" loses in both. `POAROVER` puts them in one place. Then it follows the links between neighbouring words, so it also keeps "we", which only one output wrote.

## When to use it

- Use it when your sources drop many words, and you can test it on your own data: it had fewer errors than `ROVER` on such sources in a simulation.
- Do not use it for the outputs of speech recognisers (use [`ROVER`](ROVER.md)): it was worse on two of six public speech sets and not shown to be better on any.
- **Do not use it when one source can add a long text that nobody said** (use [`ROVER`](ROVER.md)): that one source can win against all the others. [Limits](#limits) shows it.

**Label: special case.** For sources that drop many words, `POAROVER` had fewer errors than `ROVER` in a simulation, but it was worse on two public speech sets (exploratory) ([alignment compared](../algorithms/alignment-compared.md#deletions)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `cost` | `None` | The alignment cost, `ZeroOne()` when `None`. Its `span` must be 1, because a node holds one token. |
| `key` | `None` | The key function of the network, `pyrover.network.default_key` when `None`. |
| `weights`, `voter`, `policies`, `tokenizer`, `detokenizer`, `normalizer`, `segment_bounds` | | As in [ROVER](ROVER.md). |

### Arguments that raise `TypeError`

- `order` and `aligner`, because `POAROVER` builds its own aligner.
- `gaps`. [Member gaps](../gaps.md) take the [null](../concepts.md#glossary) vote of a silent source out of a [slot](../concepts.md#glossary). The path has no votes in slots, and its links can still skip that slot, so the rules of member gaps name no winner for it.

`ROVER(aligner=POAligner(cost, key))` gives the plain vote on the same network. It takes `gaps`.

### What a cost sees

A cost sees a node as a `Slot` with only the sources that pass through the node. Thus the slot never holds a null, and `ZeroOne` always charges 1 for its deletion. A skip that an earlier source made is a link of the graph and costs nothing.

## The graph

`POAROVER` aligns the sources to a partial order graph, and its output is a path through that graph. `ROVER` votes in each slot alone. `POAROVER` follows the links between neighbouring tokens, so it never joins two tokens that no source has side by side.

Lee, Grasso and Sharlow (2002) describe the graph and the alignment. A node holds a token, and a link joins two tokens that are neighbours in a source.

### How the graph is built

pyrover follows these steps:

1. The first source is a path with one node for each token.
2. Each later source, in caller order, is aligned to the graph with the lowest cost.
3. Each token of that source joins a node or gets a node of its own.
4. Each group of aligned nodes becomes one slot of the `Network`, in topological order.

In step 2, the moves are a pair, a deletion of a node and an insertion of a token, with the costs of `cost`. A node can have several predecessors, and the dynamic program looks at all of them.

In step 3, the key of a paired token decides:

- The paired node has the same key: the token joins that node.
- The keys differ: the token joins the node of its key among the nodes that are aligned to the paired node. When there is none, the token gets a node of its own, aligned to the paired node.

### Example of a join

In this example, the `y` of the third source is paired with `b`. It joins the `y` of the second source, which is aligned to `b`:

```python
from pyrover import Hypothesis, POAligner

print(POAligner().build([Hypothesis.of(s) for s in ("a b c", "d y e", "a y c")]).pretty())
```

```text
a b c
d y e
a y c
```

## The path

The consensus is the heaviest bundle of Lee (2003). The weight of a link is the summed weight of the sources that use it.

1. Each node keeps its heaviest incoming link. On a tie, it keeps the link with the heavier path behind it, then the link of the earliest source.
2. The path follows the kept links back from the end.

### Why not the path with the largest sum

The rule is the one of the author's own description of the program: "at each node the heaviest link is chosen". A path with the largest sum of all links is another rule. That rule prefers long paths, so one source with a long insertion would win even against sources that all agree.

### What the output holds

`POAROVER` takes the token of the path in each slot, and the null candidate in a slot that the path skips. When the voter removed the token of the path from the candidates, as `StackedVoter` can, the slot takes the vote winner.

- The frequency vote still ranks the candidates and sets their scores.
- A decision whose winner is not the vote winner has the flag `poa_choice`. A policy that replaces the winner removes the flag.
- The path is computed from the network in each `vote`, so it follows a network that `Network.remove` or `Network.merge` changed.

```python
from pyrover import POAROVER

print(POAROVER()(["a c", "a c", "a x y c"]))
result = POAROVER().combine(["a b c", "d y e", "a y c"])
print(result.text, result.decisions[1].flags)
```

```text
a c
a b c {'poa_choice'}
```

In the second case, `y` has two votes and `b` has one. The links from `b` to `c` and from `y` to `c` have one source each, and the two paths weigh the same, so the first source decides.

## Differences from the paper

- The paper uses local alignment, which does not charge the unaligned ends. pyrover aligns the whole source.
- The paper maximises a score. pyrover minimises a cost.
- Heaviest bundling can give several consensus sequences. `POAROVER` gives one.
- The path of pyrover runs from the start to the end of the sources. The links from the start and into the end have weights like the others.

An extra start or end of one source thus loses to other sources that share a link with a higher weight. It can win a tie, as in the example of [Limits](#limits).

## Measurement

**On real speech, `POAROVER` is worse than `ROVER` in two of six public sets, and it is not shown to be better in any of them. These two results are exploratory, and their intervals are not corrected for the 24 comparisons.** Use `ROVER` for the outputs of speech recognisers.

The word error rate is 0.5 points higher on MINDS-14 and 1.1 points higher on VoxPopuli. See [Alignment compared](alignment-compared.md#public-speech).

On simulated sources, `POAROVER` has a lower word error rate than `ROVER` when the sources drop many words, and a higher one on substitutions and on mixed errors. See [Alignment compared](alignment-compared.md).

## Limits

### One source can win against all the others

**Risk.** When the sources differ a lot from each other, one source with a long extra part can win against all the others. Do not use `POAROVER` for such sources, for example when one recogniser can add text that nobody said. `ROVER` gives `go home` here:

```python
from pyrover import POAROVER

print(POAROVER()(["go home", "go hom", "go hone", "go houm", "go houme thanks for watching bye"]))
```

```text
go houme thanks for watching bye
```

Each source has another second word, so each link after `go` has the weight of one source. All these links tie, and the heavier path wins the tie. That is the longest path. The extra part loses when two or more sources of the same weight share the link that competes with it.

### Other limits

- Each alignment is exact, but the graph depends on the source order. See the order sensitivity in [Alignment compared](alignment-compared.md).
- The votes for one token can be split over several links, as in the example of [the path](#the-path). The path can then miss a token that has the most votes.
- On a tie of links, the heavier path wins, and this is often the longest one.
- Such a tie can be between two sources, as `a c` and `a x c` give `a x c`. It can also be between many sources that all differ, as in the example above.

### Time and memory

Time and memory grow with the number of tokens times the number of nodes. There is no anchor option. The table shows 5 sources with about 10 % errors on one core under Python 3.11. The memory is the peak of the whole process, and the interpreter alone is part of it.

| Tokens | `ROVER` | `POAROVER` |
| ---: | :--- | :--- |
| 500 | 0.5 s, 24 MB | 1.1 s, 23 MB |
| 1,000 | 1.8 s, 31 MB | 4.6 s, 28 MB |
| 2,000 | 7.1 s, 60 MB | 18.9 s, 51 MB |

## Source

Keys `lee2002` and `lee2003`. The graph, the fusion and the dynamic program come from the authors' draft of Lee, Grasso and Sharlow (2002), dated September 24, 2001. The published article was not read, and it can differ from the draft.

The draft only names the heaviest bundle and leaves its method to another paper. Of that paper, Lee (2003), only the abstract was read. It does not state the rule.

The rule of the heaviest link comes from a quoted sentence of the POA program of Lee. No code of that program is used. The tie rule after the path weight, the weighted start and end, the slots and the flag are pyrover's own. See [sources](../sources.md).

---
[← IterativeROVER](IterativeROVER.md) · [Home](../index.md) · [TimeROVER →](TimeROVER.md)
