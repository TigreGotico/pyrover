# WeightedSumSelect

**In short.** You give it several answers and a number for each that says how much to trust it. It adds the numbers of equal answers, and gives back a source with the largest total.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WeightedSumSelect

selection = WeightedSumSelect().combine(["7", "7", "7", "3"], weights=[0.5, 0.5, 0.5, 0.9])
print(selection.text, [round(s, 3) for s in selection.scores])
# 7 [0.625, 0.625, 0.625, 0.375]
```

The answer 7 has 1.5 of 2.4, and 3 has 0.9 of 2.4.

Three answers of 7 have 1.5 in total, and the one answer of 3 has 0.9, so 7 wins.

## When to use it

- Use it when you have a trust number for each answer, and many weak answers together must be able to beat one strong answer.
- Do not use it when you have no numbers for the answers (use [MajoritySelect](MajoritySelect.md)).
- Do not use it when the numbers are the raw probability of each whole text from a language model, because long answers then get small numbers (normalise them by length, see [language model samples](../domains/llm.md#weights-from-token-log-probabilities)).

**Label: special case.** In a simulation, for `WeightedSumSelect` with normalized weights, the 95 % interval of its accuracy against the majority vote was above 0 in 28 of 30 runs of the two settings with informative weights and in 1 of 15 runs without information, and with unnormalized weights it was below 0 in all 15 runs of each of two settings (exploratory) ([measurement](../domains/llm.md#measurement)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | As in [MajoritySelect](MajoritySelect.md#parameters). |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | With no weights, the choice is that of `MajoritySelect`. |

`pyrover.llm.sample_weights` gives the weights of the paper from token log probabilities. See the [recipe for language model samples](../domains/llm.md).

## Algorithm

`WeightedSumSelect` returns a source with the answer that has the largest summed weight. It is [MajoritySelect](MajoritySelect.md) with one weight for each source.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)).

Wang et al. (2022, p. 3): "one can also weight each (r_i, a_i) by P(r_i, a_i | prompt, question) when aggregating the answers". Table 1 names this method "Weighted sum".

In plain text:

```
key(W)   = the answer of source W
score(W) = sum of weight(W') over the sources W' with key(W') = key(W), divided by the sum of all weights
```

The divisor is a choice of pyrover. It changes no choice.

- **Ties** go to the higher weight, then to the first source in the order of the caller.
- **A source whose key is `None`** takes no part: its score is `None`, and its weight stays in the divisor.
- **When every key is `None`**, the class raises `ValueError`.

## Limits

- With the default key, two sources count together only when all tokens are equal.
- The output is a source of the winning answer: the one with the highest weight, then the first.

## Source

Key `wang2022`: Wang et al. 2022, p. 3 and Table 1. See [sources](../sources.md).

---
[← MajoritySelect](MajoritySelect.md) · [Home](../index.md) · [WeightedAverageSelect →](WeightedAverageSelect.md)
