# EmbeddingSelect

`EmbeddingSelect` returns the source whose embedding is the most typical of all sources. The caller gives the embedding function. The class has two methods, both from Li and Fukumoto (2019).

## Algorithm

`method="mean"` is Sequence Majority Voting (section 3.1, PDF p. 3): "it first estimates the embeddings of the true answers by ê_i = mean(e(L_i)); after that it extracts the worker answer ẑ_i = arg max_{a_i^k} sim(e(a_i^k), ê_i) as the true answer."

`method="sum"` is Sequence Maximum Similarity (section 3.2): "it extracts the worker answer which has largest sum of similarity with other answers of this question."

Section 3: "We use cosine similarity for sim computation."

In plain text:

```
mean:  e_mean   = sum of weight(W) * e(W) over all sources / sum of all weights
       score(W) = cos(e(W), e_mean)
sum:   score(W) = sum of weight(W') * cos(e(W), e(W')) over the other sources W' (W' is not W)
```

The paper has no weights. The weighted mean and the weighted sum are the choice of pyrover. With all weights 1.0 they are the mean and the sum of the paper. A zero vector has the cosine 0.0 with every vector. The source with the highest score is the output. Scores within 1e-12 of the highest are tied, so with `"sum"` weights below about 1e-12 can tie sources that differ. Ties go to the higher weight, then to the first source in the order of the caller.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `embed` | required | `embed(hypothesis)` gives a sequence of finite numbers. All vectors must have the same length, else `ValueError`. |
| `method` | `"mean"` | `"mean"` or `"sum"`. Another value raises `ValueError`. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

## Example

```python
from pyrover import EmbeddingSelect

vectors = {"yes": (1.0, 0.0), "yeah": (0.9, 0.1), "no": (0.0, 1.0)}
embed = lambda h: vectors[h.tokens[0].value]
for method in ("mean", "sum"):
    selection = EmbeddingSelect(embed, method=method).combine(["yes", "yeah", "no"])
    print(method, selection.text, selection.index)
# mean yeah 1
# sum yeah 1
```

The two methods can choose different sources. With the vectors (1, 0), (0, 1), (2, 1) and (-1, 1), `"mean"` chooses (2, 1) and `"sum"` chooses (0, 1).

## Limits

- RASA (reliability-aware sequence aggregation, section 3.3 of the paper) is not implemented.
- The quality of the choice depends on the embedding function. The class has none.

## Source

Key `li2019`: Li and Fukumoto 2019, sections 3 and 3.1 to 3.2. See [sources](../sources.md).
