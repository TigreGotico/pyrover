# MajoritySelect

`MajoritySelect` returns a source with the answer that most sources give. Each source has one vote. The sources can differ in their words: the vote counts only the answer.

## Algorithm

Wang et al. (2022, p. 3) describe self-consistency, which "applies a marginalization over r_i by taking a majority vote over a_i, i.e., arg max_a sum_{i=1}^{m} 1(a_i = a)". Table 1 names it "Unweighted sum (majority vote)".

In plain text:

```
key(W)   = the answer of source W
score(W) = number of sources W' with key(W') = key(W), divided by the number of sources
```

A source whose key is `None` takes no part: its score is `None`, and it stays in the divisor. The source with the highest score is the output. A tie goes to the first source in the order of the caller. When every key is `None`, `ValueError`.

With the default `key`, this is also the WordVote of Preiß (2022, printed p. 15): "The prediction that occurred most often is then used as the final result", and on a tie "the first found maximum is then chosen as the output".

Table 1 of Wang et al. has two more methods, which use one weight for each source: [WeightedSumSelect](WeightedSumSelect.md) and [WeightedAverageSelect](WeightedAverageSelect.md).

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | `key(hypothesis)` gives a hashable answer, or `None` when the source has no answer that can be read. `None` uses the tuple of the token values. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

The class takes no `weights`: "each source has one vote". The weight of a `Hypothesis` has no effect.

## Example

```python
from pyrover import MajoritySelect

texts = ["so it is 42", "I think 42", "maybe 17", "42"]
selection = MajoritySelect(key=lambda h: h.tokens[-1].value).combine(texts)
print(selection.text, selection.index, selection.scores)
# so it is 42 0 (0.75, 0.75, 0.25, 0.75)
```

## Limits

- With the default key, two sources count together only when all tokens are equal.
- The output is the first source of the winning answer, not a rewrite of the answer.

## Source

Key `wang2022`: Wang et al. 2022, p. 3. Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 15 (WordVote). See [sources](../sources.md).
