# SCTKROVER

`SCTKROVER` follows the scoring methods of the SCTK `rover` program. It is the Fiscus score with the SCTK defaults.

## Formula

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

| `method` | `C(k)` | Null confidence |
| :--- | :--- | :--- |
| `"meth1"`, `"avgconf"` | weight-weighted mean of the supporter confidences | `null_conf` |
| `"maxconf"` | largest supporter confidence | `null_conf` |
| `"maxconfa"` | largest supporter confidence | `W(None) / W` |

With `"maxconfa"`, the null confidence is the summed weight of the null cells divided by the summed weight of all sources. With unit weights, that is the number of null arcs divided by the number of input systems, as in the SCTK manual. Any other method raises `ValueError` and names the allowed ones.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `method` | `"avgconf"` | One of the four methods above. |
| `alpha` | 1.0 | Weight of the vote share. With 1.0 the score ignores confidences. |
| `null_conf` | 0.0 | Confidence of a null cell for the fixed methods. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `alpha = 1.0` no confidence is read, so sources without confidences work. |
| `time_align` | `False` | `True` aligns with `TimeCost()`, as `rover -T` does (key `sctk_time_distance`). The sources need word times. Giving `cost` as well raises `ValueError`. See [costs](../costs.md). |

Other keyword arguments go to `ROVER`.

## Example

```python
from pyrover import Hypothesis, Token, SCTKROVER

def source(words, confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words.split(), confs)])

sources = [
    source("a b c", [0.9, 0.9, 0.9]),
    source("a x c", [0.9, 0.4, 0.9]),
    source("a b c", [0.9, 0.5, 0.9]),
    source("a c", [0.9, 0.9]),
]
print(SCTKROVER(method="maxconfa", alpha=0.7).combine(sources).text)  # a b c
```

## Source

Key `sctk_rover`: the options `-m` (methods), `-a` (alpha, default 1.0) and `-c` (null confidence, default 0.0). See [sources](../sources.md).
