# ROVER

**In short.** You give `ROVER` several versions of the same text, each made by a different system. It puts them side by side, word by word, and at each place keeps what most of them wrote. It is like asking several people what they heard and going with the majority.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

```python
from pyrover import ROVER

print(ROVER()(["the cat sad", "a cat sat", "the bat sat"]))  # the cat sat
```

Each of the three versions has one wrong word, at a different place. At each place the other two versions agree, so the output has none of the three mistakes. [Line up the words](../guide/alignment.md) and [Count the votes](../guide/voting.md) show the steps one by one.

## When to use it

- Use it when you have the output of three or more systems for the same input and you want one text. Start with it: it needs no setting.
- Use it when you do not know which system is the best one.
- Do not use it when you have only two sources (get a third one). With two sources of equal weight, each difference is a tie, and the first source wins.
- Do not use it when most systems make the same mistake: the vote keeps that mistake (see [shared errors](../shared-errors.md)).
- Do not use it when the output must be one whole answer of one system (use [`MajoritySelect`](MajoritySelect.md)).
- For other kinds of input, such as confidences, word times or lists of guesses, see [Choose a class](../choose.md).

**Label: recommended.** `ROVER()` had a lower word error rate than the best single source on all six public speech sets (exploratory on five of them) ([benchmark](../benchmark.md#result)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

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

The weights can come from models that score each text: see [cross-scoring](../cross-scoring.md). In [its simulation](../cross-scoring.md#effect-in-a-simulation), such weights lowered or raised the word error rate of `ROVER`:

- With scores that were strongly linked to the errors, the 95 % interval of the change was below 0 (fewer errors) in 3 of 8 cells and above 0 (more errors) in 2.
- With a weak link, it was below 0 in no cell and above 0 in 4 of 8.
- With scores that were noise, it was below 0 in no cell and above 0 in 7 of 8.

## Formula

A [slot](../concepts.md#glossary) is one position of the aligned sources. A [candidate](../concepts.md#glossary) is one option of a slot: a word, or no word.

`ROVER` aligns the sources into a network of slots and picks the most frequent candidate in each slot. Fiscus 1997 calls this voting by frequency of occurrence.

For a candidate `k`, `W(k)` is the summed weight of the sources that support `k`. `W` is the summed weight of all sources. A [null](../concepts.md#glossary) cell (the source has no token in the slot) is the candidate `None`.

```
score(k) = W(k) / W
```

With unit weights, `W(k) / W` is the share of sources that vote for `k`. The tie chain ranks equal scores: summed weight, then the first supporter in merge order, then text.

## Source

Key `fiscus1997`: progressive alignment into a word transition network (section 2.1) and the frequency vote, which is `Score(w) = α·N(w,i)/Ns + (1−α)·C(w,i)` with `α = 1` (section 2.2). See [sources](../sources.md).

---
[Home](../index.md) · [SCTKROVER →](SCTKROVER.md)
