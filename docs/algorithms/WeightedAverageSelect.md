# WeightedAverageSelect

**In short.** You give it several answers and a number for each that says how much to trust it. For each different answer, it takes the average of the numbers of the sources that gave it. The answer with the highest average wins. How many sources give an answer does not count.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WeightedAverageSelect

selection = WeightedAverageSelect().combine(["7", "7", "7", "3"], weights=[0.5, 0.5, 0.5, 0.9])
print(selection.text, selection.scores)
# 3 (0.5, 0.5, 0.5, 0.9)
```

[WeightedSumSelect](WeightedSumSelect.md) gives 7 for the same input.

The one answer of 3 has the number 0.9, and each of the three answers of 7 has 0.5, so 3 wins. A vote by the count, or by the total of the numbers, gives 7.

## When to use it

- Use it when you repeat one of the two published methods that use this rule.
- Do not use it when you only want the most accurate answer: in tests with made-up data it was usually less accurate than a plain majority (use [MajoritySelect](MajoritySelect.md) or [WeightedSumSelect](WeightedSumSelect.md)).
- Do not use it when many sources that agree must count for more than one sure source.

**Label: alternative.** Higher error (simulation): In a simulation, `WeightedAverageSelect` had lower accuracy than the majority vote, with the interval below 0 in 31 of 45 runs with normalized weights and in 41 of 45 with unnormalized weights, and above 0 in 2 runs ([measurement](../domains/llm.md#measurement)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | As in [MajoritySelect](MajoritySelect.md#parameters). |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | Give one weight for each source: a probability or a confidence, greater than 0. With no weights, all answers tie and the first source is the output. |

The class does not read `Token.conf`. For AvgProb, give the confidence of each prediction as its weight.

## Algorithm

`WeightedAverageSelect` returns a source with the answer that has the largest mean weight. The number of sources with an answer does not count for it.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)).

Two papers give the same rule:

- Wang et al. (2022, p. 3), "Weighted avg" in Table 1: "each a gets a score of its weighted sum divided by sum_{i=1}^{m} 1(a_i = a)". The weight is the probability of a sample.
- Preiß (2022, printed p. 16), AvgProb: "From all identical base learner predictions the average of the confidence scores is calculated. Just like in the MaxProb procedure, the prediction with the highest confidence score is then returned." The weight is the confidence of a prediction.

In plain text:

```
key(W)   = the answer of source W
score(W) = sum of weight(W') over the sources W' with key(W') = key(W), divided by the number of those sources
```

A source whose key is `None` takes no part, and its score is `None`. When every key is `None`, `ValueError`.

### Ties

Ties go to the higher weight, then to the first source in the order of the caller, as in every `pyrover.selection.Select` class.

The papers do not settle this. Wang et al. give no tie rule. Preiß (p. 15) takes "the first found maximum" and does not name the order of the search. A search in the order of the caller can give another answer when two answers have the same mean and different weights.

## Limits

- Wang et al. (p. 3) report that this score "results in a much worse performance".
- The thesis compares its methods on two sets of handwriting, and concludes (printed p. 36): "it became clear that Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".
- The score has the scale of the weights, and scores within 1e-12 of the highest are tied. Weights below about 1e-12 can tie answers that differ.

## Source

Key `wang2022`: Wang et al. 2022, p. 3 and Table 1. Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 16 (PDF p. 30), and section 6.2.4, printed p. 36 (PDF p. 50). See [sources](../sources.md).

---
[← WeightedSumSelect](WeightedSumSelect.md) · [Home](../index.md) · [MBRSelect →](MBRSelect.md)
