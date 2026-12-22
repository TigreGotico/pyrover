# AvgConfidenceROVER

`AvgConfidenceROVER` mixes the share of votes with the average confidence of the supporters. A null cell takes a fixed confidence.

## Formula

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

`C(k)` is the weight-weighted mean of the cell confidences of the supporters of `k`. With unit weights it is the plain mean. The confidence of a cell is the mean `conf` of its tokens. For `None`, `C` is `null_conf`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `alpha` | 0.2 | Weight of the vote share, from 0 to 1. |
| `null_conf` | 0.8 | Confidence of a null cell, a finite number. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `None`, a missing confidence raises `ValueError`. |

Other keyword arguments go to `ROVER`.

## Example

```python
from pyrover import Hypothesis, Token, AvgConfidenceROVER

def source(words, confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words.split(), confs)])

sources = [
    source("a b c", [0.9, 0.9, 0.9]),
    source("a x c", [0.9, 0.4, 0.9]),
    source("a b c", [0.9, 0.5, 0.9]),
    source("a c", [0.9, 0.9]),
]
print(AvgConfidenceROVER().combine(sources).text)  # a c
```

In the middle slot, `b` scores 0.66, `x` scores 0.37 and the null cell scores 0.69, so the null cell wins.

The vote reads `conf` as a probability. To calibrate the confidences of each source first, see [calibration](../calibration.md).

## Source

Key `fiscus1997`, section 2.2.2: the trained values are `alpha = 0.2` and `null_conf = 0.8`. See [sources](../sources.md).
