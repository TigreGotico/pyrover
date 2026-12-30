# TimeROVER

**In short.** This is `ROVER` for outputs that also say when each word was spoken. It uses those times to decide which words of different systems belong together, and then it votes.

New to this? Read [Inside ROVER](../guide/inside.md) first.

## Example

```python
from pyrover import ROVER, Hypothesis, TimeROVER, Token

a = Hypothesis((Token("a", 0, 1), Token("b", 1, 2)))
b = Hypothesis((Token("b", 0, 1),))

print(ROVER().combine([a, b]).network.pretty())
print(TimeROVER().combine([a, b]).network.pretty())
```

Output:

```text
a b
* b
a b
b *
```

Each line is one source, and `*` is no word. `ROVER` puts the `b` of the second source under the `b` of the first. `TimeROVER` puts it under `a`, because both stand at 0 to 1 and the `b` of the first source stands at 1 to 2.

## When to use it

- Use it when the output needs its word times in order (this is not measured, and there is no guarantee), or a source leaves out or repeats whole parts.
- Use it when the sources have measured word times from the same audio, such as the CTM files of several recognisers (`pyrover.io.read_ctm`).
- Use it when the sources often write a wrong word in place of the right one. A wrong word at the right time shares the slot of the right word.
- Do not use it when a source has shifted or bad times, such as a constant offset, or times that come from a spread over a segment. Its words pair with the wrong neighbours (use [`ROVER`](ROVER.md)).
- Do not use it when the sources have no word times (use [`ROVER`](ROVER.md)). `TimeROVER` raises `ValueError`, or with `untimed=1` it aligns like `ROVER`.
- Do not use it for very long sources: the alignment is exact and takes no shortcut, so the memory grows with the product of the lengths.

**Label: recommended.** Not measured on real data: in a simulation with three sources, `TimeROVER` had fewer errors than `ROVER` with a boundary noise of 10 ms or less (95 % interval below 0 in 5 of 6 rows), and more errors with 50 ms (above 0 in 3 of 3 rows) ([simulation](../algorithms/FrameROVER.md#simulation)). Try it first when the word times must be in order, or a source leaves out or repeats whole parts. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

No public set of the [benchmark](../benchmark.md) has word times, so the class is measured in a simulation only.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `mismatch` | 0.001 | Cost added when two words differ. The value of SCTK. |
| `untimed` | `None` | For a token or slot without times: `None` raises `ValueError`, a number `s` makes each such move cost `s` times its `ZeroOne` cost. |

Other keyword arguments go to `ROVER`: `voter` for another voter (see [the contract](../contract.md), section 5.5), `weights`, `order`, `policies`, `tokenizer`, `detokenizer` and `normalizer`.

Do not give `cost` or `aligner`: `TimeROVER` sets the cost, and the exact DP always runs, because `TimeCost` does not use anchors.

## Formula

`TimeROVER` is `ROVER` with the time distance of the SCTK `rover -T` option. It aligns each source with the words that stand at the same times, and then picks the most frequent candidate in each [slot](../concepts.md#glossary).

The vote is the same as for `ROVER`. The alignment uses `TimeCost` instead of `ZeroOne`. For a token and a word of a slot:

```
cost = |start - start'| + |end - end'| + (mismatch when the words differ)
```

A slot holds more than one word, so the match takes the smallest value over the timed cells of the slot.

| Move | Cost |
| :--- | :--- |
| match | the formula above |
| insertion | the duration of the token |
| deletion | the smallest duration in the slot, or 0 when the slot holds the [null](../concepts.md#glossary) candidate |

The rules, the quotes of the SCTK code and the cases without times are in [costs](../costs.md).

## Source

Keys `sctk_time_distance` and `sctk_net_dp`: the function `wwd_time_WORD` of the SCTK file `src/sclite/word.c` and the section "Time-Mediated Alignment" of `doc/sclite.htm`. See [sources](../sources.md).

The file `src/sclite/net_dp.c` of the same commit holds the network alignment. Its cells are pairs of arcs, and it takes the minimum over the arcs that enter the from node of an arc.

The minimum over the cells of a slot in `TimeCost` gives the same total cost for a slot of parallel arcs. The proof and its limits are in [costs](../costs.md), section "Relation to the SCTK network alignment".

---
[← POAROVER](POAROVER.md) · [Home](../index.md) · [AvgConfidenceROVER →](AvgConfidenceROVER.md)
