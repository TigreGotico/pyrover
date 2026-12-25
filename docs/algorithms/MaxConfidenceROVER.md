# MaxConfidenceROVER

**In short.** Some systems say how sure they are of each word. This class uses the number of systems that wrote a word and the sureness of the surest one of them.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import Hypothesis, Token, ROVER, MaxConfidenceROVER

sources = [Hypothesis.of([Token("ship", conf=0.1)]), Hypothesis.of([Token("ship", conf=0.1)]),
           Hypothesis.of([Token("sheep", conf=0.95)])]
print(ROVER().combine(sources).text)  # ship
print(MaxConfidenceROVER().combine(sources).text)  # sheep
```

`conf` says how sure a system is, from 0 to 1. Two systems wrote "ship" but were very unsure. `ROVER` only counts them. This class also weighs the sureness, so "sheep" wins.

## When to use it

- Use it when every system gives a confidence that is close to the chance that the word is right.
- Use it when you have data with correct answers to choose two settings: `alpha`, how much the number of votes counts, and `null_conf`, how sure a source is when it has no word at a place ([`tune.select`](../tune.md)).
- Do not use it when your systems give no confidences (use [`ROVER`](ROVER.md)).
- Do not use it with confidences on another scale before you [calibrate](../calibration.md) them.

**Label: recommended.** Not measured on real data: in a simulation with informative confidences and chosen settings, `MaxConfidenceROVER` had a lower word error rate than `ROVER` in all 15 cases ([shared errors](../shared-errors.md#all-classes)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `alpha` | 0.7 | Weight of the vote share, from 0 to 1. |
| `null_conf` | 0.6 | Confidence of a null cell, a finite number. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `None`, a missing confidence raises `ValueError`. |

Other keyword arguments go to `ROVER`.

## Formula

`MaxConfidenceROVER` mixes the share of votes with the highest confidence among the supporters.

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

`C(k)` is the largest cell confidence among the supporters of `k`. For `None`, `C` is `null_conf`.

## A longer example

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

In the middle [slot](../concepts.md#glossary), `b` scores 0.62, `x` scores 0.295 and the [null](../concepts.md#glossary) cell scores 0.355.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the data favours the classes that read confidences over `ROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates | `MaxConfidenceROVER` | word error rate | 2.43 [2.34, 2.52] | -0.109 [-0.125, -0.091] to `ROVER` | -9.414 [-9.560, -9.265] |
| equal error rates | `ROVER` | word error rate | 2.54 [2.44, 2.63] | - | -9.305 [-9.456, -9.154] |
| equal error rates | best source | word error rate | 11.84 [11.68, 11.98] | +9.305 [+9.154, +9.456] to `ROVER` | - |
| one good source | `MaxConfidenceROVER` | word error rate | 3.43 [3.32, 3.54] | -0.390 [-0.472, -0.309] to `ROVER` | -4.238 [-4.423, -4.064] |
| one good source | `ROVER` | word error rate | 3.82 [3.71, 3.94] | - | -3.848 [-4.003, -3.691] |
| one good source | best source | word error rate | 7.67 [7.47, 7.87] | +3.848 [+3.691, +4.003] to `ROVER` | - |
| two noise sources | `MaxConfidenceROVER` | word error rate | 3.34 [3.22, 3.47] | -0.159 [-0.189, -0.130] to `ROVER` | -12.395 [-12.613, -12.185] |
| two noise sources | `ROVER` | word error rate | 3.50 [3.38, 3.63] | - | -12.236 [-12.442, -12.035] |
| two noise sources | best source | word error rate | 15.74 [15.51, 15.97] | +12.236 [+12.035, +12.442] to `ROVER` | - |

The grid of `alpha` is 0.2, 0.5 and 0.8, and that of `null_conf` is 0, 0.3 and 0.5. The development seed of each of the 20 seeds chooses both. Where most seeds are at an edge, a wider grid can give another setting.

| Data | Class | Seeds with `alpha` at an edge | Seeds with `null_conf` at an edge |
| :--- | ---: | ---: | ---: |
| equal error rates | `MaxConfidenceROVER` | 12 | 15 |
| one good source | `MaxConfidenceROVER` | 11 | 18 |
| two noise sources | `MaxConfidenceROVER` | 20 | 18 |

## Source

Key `fiscus1997`, section 2.2.3: the trained values are `alpha = 0.7` and `null_conf = 0.6`. See [sources](../sources.md).

---
[← AvgConfidenceROVER](AvgConfidenceROVER.md) · [Home](../index.md) · [SystemWeightedConfidenceROVER →](SystemWeightedConfidenceROVER.md)
