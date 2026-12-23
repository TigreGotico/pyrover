# SCTKROVER

`SCTKROVER` follows the scoring methods of the SCTK `rover` program, with the SCTK defaults. The formulas are those of the function `print_linear` in `src/sclite/rover.c`.

## Formula

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

| `method` | `C(k)` | Null confidence |
| :--- | :--- | :--- |
| `"meth1"` | weight-weighted mean of the supporter confidences | `null_conf` |
| `"avgconf"` | weighted confidence sum of the supporters, divided by the weighted confidence sum of all cells of the slot, null cells included | `null_conf` |
| `"maxconf"` | largest supporter confidence | `null_conf` |
| `"maxconfa"` | largest supporter confidence | `W(None) / W` |

With `"maxconfa"`, the null confidence is the summed weight of the null cells divided by the summed weight of all sources. With unit weights, that is the number of null arcs divided by the number of input systems, as in the SCTK manual. Any other method raises `ValueError` and names the allowed ones.

With unit weights, `"meth1"`, `"avgconf"` and `"maxconf"` are the formulas of the program. The tests compare them with a separate copy of those formulas, not with the output of the program. Source weights, cells of more than one token and `gaps` are extensions of pyrover.

## Differences from the manual and the program

- `"avgconf"`: the SCTK manual and Fiscus 1997 describe the average confidence of each word. The program computes the share of the confidence of the slot (`word_conf_sum / total_conf`). pyrover follows the program. For the average of the paper, use `"meth1"` or [AvgConfidenceROVER](AvgConfidenceROVER.md).
- `"maxconfa"`: the manual sets the null confidence to the fraction of null arcs. A normal build of the program uses the value of `-c`, as `"maxconf"` does. The source has a third rule, `-c` times that fraction, but only inside `#ifdef mmm`, and no file of the source tree defines `mmm`. pyrover follows the manual, because `"maxconf"` gives the behaviour of the program.
- A slot in which all confidences are 0 has no share. With `avgconf`, the program divides 0 by 0 there and stops with "No best word found", also with alpha 1.0. pyrover uses 0 for the confidence part, so the vote share decides.
- `meth1a`, `oracle` and `putat` are not methods of this class. For `oracle`, see [OracleROVER](OracleROVER.md).

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `method` | `"avgconf"` | One of the four methods above. |
| `alpha` | 1.0 | Weight of the vote share, from 0 to 1. With 1.0 the score ignores confidences. |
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

The methods that use confidences read `conf` as a probability. To calibrate the confidences of each source first, see [calibration](../calibration.md).

## Limits

- No measurement of this class exists.

## Source

Key `sctk_rover`: the options `-m` (methods), `-a` (alpha, default 1.0) and `-c` (null confidence, default 0.0). See [sources](../sources.md).
