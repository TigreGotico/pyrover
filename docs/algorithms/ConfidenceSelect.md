# ConfidenceSelect

`ConfidenceSelect` returns the source with the highest mean token confidence times its weight. It reads the confidences that the recognizers give and does not compare the sources with each other.

## Algorithm

Preiß (2022), section 4.3.3, printed p. 16, MaxProb: "the base learner prediction with the highest confidence score is simply returned at the end." A prediction of the thesis has one confidence score. pyrover has one confidence for each token, so it takes their mean. The mean and the weight are additions of pyrover. With one token in each source and no weights, the score is that of the thesis.

```
score(W) = (sum of conf(t) over the tokens t of W / number of tokens of W) * weight(W)
```

A token without `conf` takes `default_conf`. A source with no tokens has the score 0.0. The source with the highest score is the output. Scores within 1e-12 of the highest are tied, so weights below about 1e-12 can tie sources that differ. Ties go to the higher weight, then to the first source in the order of the caller.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `default_conf` | `None` | The confidence of a token without `conf`. With `None`, such a token raises `ValueError` that names the source. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

## Example

```python
from pyrover import ConfidenceSelect, Hypothesis, Token

a = Hypothesis.of([Token("turn", conf=0.9), Token("on", conf=0.5)])
b = Hypothesis.of([Token("turn", conf=0.8), Token("off", conf=0.8)])
selection = ConfidenceSelect().combine([a, b])
print(selection.text, selection.index, selection.scores)
# turn off 1 (0.7, 0.8)
```

## Limits

- A short source with one sure word beats a long source with some doubtful words. The score does not use the length.
- The confidences of different recognizers can have different scales. Use the weights to correct for it.
- No measurement of this class exists.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 16 (PDF p. 30). The mean over the tokens and the weight are original to pyrover. The AvgProb of the thesis is [WeightedAverageSelect](WeightedAverageSelect.md). See [sources](../sources.md).
