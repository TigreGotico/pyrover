# ROVER

**Label: recommended.** `ROVER()` had a lower word error rate than the best single source on all six public speech sets (exploratory on five of them) ([benchmark](../benchmark.md#result)). [The three labels](../labels.md).

`ROVER` aligns the sources into a network of slots and picks the most frequent candidate in each slot. Fiscus 1997 calls this voting by frequency of occurrence.

## Formula

For a candidate `k`, `W(k)` is the summed weight of the sources that support `k`. `W` is the summed weight of all sources. A null cell (the source has no token in the slot) is the candidate `None`.

```
score(k) = W(k) / W
```

With unit weights, `W(k) / W` is the share of sources that vote for `k`. The tie chain ranks equal scores: summed weight, then the first supporter in merge order, then text.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `voter` | `pyrover.voting.FrequencyVoter()` | The voter; see [a custom voter](../contract.md). `FrequencyVoter(null_penalty=1.0)` multiplies the score of `None` by `null_penalty`. |
| `aligner` | `ProgressiveAligner()` | `ZeroOne` cost, merge order `"given"`. For the other aligners, see [aligners](../aligners.md). |
| `order`, `cost` | `"given"`, `None` | Merge order and alignment cost, passed to the default aligner. Giving `aligner` together with `order` other than `"given"` or with `cost` raises `ValueError`. |
| `policies` | `()` | Callables that change the `Result` in place. |
| `weights` | `None` | One weight for each source. `combine(weights=...)` wins over this value. |
| `tokenizer`, `detokenizer`, `normalizer` | `str.split`, `" ".join`, `None` | Text in, text out, and a hook that maps each token before alignment. |
| `gaps` | `None` | A `MemberGaps`: a source that is silent over a long run does not vote there; see [member gaps](../gaps.md). |
| `segment_bounds` | `False` | Use the segment span for untimed words at the edges; see [output times](../times.md). |

## Example

```python
from pyrover import ROVER

print(ROVER()(["the cat sat", "the cat sad", "a cat sat"]))  # the cat sat
```

## Source

Key `fiscus1997`: progressive alignment into a word transition network (section 2.1) and the frequency vote, which is `Score(w) = α·N(w,i)/Ns + (1−α)·C(w,i)` with `α = 1` (section 2.2). See [sources](../sources.md).

---
[← Classes](../index.md#classes-by-family) · [Home](../index.md) · [SCTKROVER →](SCTKROVER.md)
