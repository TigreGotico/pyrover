# MaxConfidenceROVER

`MaxConfidenceROVER` mixes the share of votes with the highest confidence among the supporters.

## Formula

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

`C(k)` is the largest cell confidence among the supporters of `k`. For `None`, `C` is `null_conf`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `alpha` | 0.7 | Weight of the vote share, from 0 to 1. |
| `null_conf` | 0.6 | Confidence of a null cell, a finite number. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `None`, a missing confidence raises `ValueError`. |

Other keyword arguments go to `ROVER`.

## Example

```python
from pyrover import Hypothesis, Token, MaxConfidenceROVER

def source(words, confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words.split(), confs)])

sources = [
    source("a b c", [0.9, 0.9, 0.9]),
    source("a x c", [0.9, 0.4, 0.9]),
    source("a b c", [0.9, 0.5, 0.9]),
    source("a c", [0.9, 0.9]),
]
print(MaxConfidenceROVER().combine(sources).text)  # a b c
```

In the middle slot, `b` scores 0.62, `x` scores 0.295 and the null cell scores 0.355.

## Source

Key `fiscus1997`, section 2.2.3: the trained values are `alpha = 0.7` and `null_conf = 0.6`. See [sources](../sources.md).
