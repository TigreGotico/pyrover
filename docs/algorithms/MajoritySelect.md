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

### The weighted average

The paper (p. 3) also reports "a 'weighted average', i.e., each a gets a score of its weighted sum divided by sum_{i=1}^{m} 1(a_i = a), which results in a much worse performance". `aggregate="mean"` is this score:

```
score(W) = sum of weight(W') over the sources W' with key(W') = key(W), divided by the number of those sources
```

A source with a key of `None` takes no part, as with `"sum"`. The scores can be above 1. The tie chain is the same. With the weights 0.5, 0.5, 0.5 and 0.9 for the answers 7, 7, 7 and 3, `"sum"` gives 7 the score 1.5 / 2.4 = 0.625 and 3 the score 0.375, so the output is 7. `"mean"` gives 7 the score 1.5 / 3 = 0.5 and 3 the score 0.9, so the output is 3. The weights come from `sample_weights` in the [recipe for language model samples](../domains/llm.md).

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | `key(hypothesis)` gives a hashable answer, or `None` when the source has no answer that can be read. `None` uses the tuple of the token values. |
| `aggregate` | `"sum"` | `"sum"`: the summed weight of the answer divided by the summed weight of all sources. `"mean"`: the summed weight of the answer divided by the number of sources with that answer. Another value raises `ValueError`. |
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
- The output is a source of the winning answer, not a rewrite of the answer. Among the sources of that answer, it is the one with the highest weight, then the first.
- With `aggregate="mean"` the score carries the scale of the weights, and scores within 1e-12 of the highest are tied. Weights below about 1e-12 can tie answers that differ.

## Source

Key `wang2022`: Wang et al. 2022, p. 3. See [sources](../sources.md).
