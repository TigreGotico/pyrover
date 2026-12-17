# MajoritySelect

`MajoritySelect` returns a source with the answer that has the most summed weight. It is the majority vote over final answers: the sources can differ in their words, and the vote counts only the answer.

## Algorithm

The paper (p. 3) "applies a marginalization over r_i by taking a majority vote over a_i, i.e., arg max_a sum_{i=1}^{m} 1(a_i = a)".

In plain text:

```
key(W)   = the answer of source W
score(W) = sum of weight(W') over the sources W' with key(W') = key(W), divided by the sum of all weights
```

A source whose key is `None` takes no part: its score is `None`, and its weight stays in the divisor. The source with the highest score is the output. Ties go to the higher weight, then to the first source in the order of the caller. When every key is `None`, `ValueError`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | `key(hypothesis)` gives a hashable answer, or `None` when the source has no answer that can be read. `None` uses the tuple of the token values. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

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

Key `wang2022`: Wang et al. 2022, p. 3. See [sources](../sources.md).
