# AvgConfidenceROVER

**In short.** Some systems say how sure they are of each word. This class uses the number of systems that wrote a word and the average of how sure they were. With its default settings, the sureness counts for much more than the number.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import Hypothesis, Token, ROVER, AvgConfidenceROVER

sources = [Hypothesis.of([Token("ship", conf=0.1)]), Hypothesis.of([Token("ship", conf=0.1)]),
           Hypothesis.of([Token("sheep", conf=0.95)])]
print(ROVER().combine(sources).text)  # ship
print(AvgConfidenceROVER().combine(sources).text)  # sheep
```

`conf` says how sure a system is, from 0 to 1. Two systems wrote "ship" but were very unsure. `ROVER` only counts them. This class also weighs the sureness, so "sheep" wins.

## When to use it

- Use it when every system gives a confidence that is close to the chance that the word is right.
- Use it when you have data with correct answers to choose two settings: `alpha`, how much the number of votes counts, and `null_conf`, how sure a source is when it has no word at a place.
- Do not use it when your systems give no confidences (use [`ROVER`](ROVER.md)).
- Do not use it as the first confidence class (use [`MaxConfidenceROVER`](MaxConfidenceROVER.md), which is the recommended one). In a simulation, `SCTKROVER` also had lower error than this class.

**Label: special case.** In a simulation with informative confidences, `AvgConfidenceROVER` had fewer errors than `ROVER` (exploratory), and `SCTKROVER` had lower error than it in the planned comparison ([planned comparisons](../benchmark.md#planned-comparisons)) ([simulated data](../algorithms/AvgConfidenceROVER.md#run-on-simulated-data)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `alpha` | 0.2 | Weight of the vote share, from 0 to 1. |
| `null_conf` | 0.8 | Confidence of a null cell, a finite number. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `None`, a missing confidence raises `ValueError`. |

Other keyword arguments go to `ROVER`.

## Formula

`AvgConfidenceROVER` mixes the share of votes with the average confidence of the supporters. A [null](../concepts.md#glossary) cell takes a fixed confidence.

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

`C(k)` is the weight-weighted mean of the cell confidences of the supporters of `k`. With unit weights it is the plain mean. The confidence of a cell is the mean `conf` of its tokens. For `None`, `C` is `null_conf`.

## A longer example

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

In the middle [slot](../concepts.md#glossary), `b` scores 0.66, `x` scores 0.37 and the null cell scores 0.69, so the null cell wins.

The vote reads `conf` as a probability. To calibrate the confidences of each source first, see [calibration](../calibration.md).

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the data favours the classes that read confidences over `ROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates | `AvgConfidenceROVER` | word error rate | 2.44 [2.34, 2.54] | -0.097 [-0.115, -0.078] to `ROVER` | -9.402 [-9.552, -9.250] |
| equal error rates | `ROVER` | word error rate | 2.54 [2.44, 2.63] | - | -9.305 [-9.456, -9.154] |
| equal error rates | best source | word error rate | 11.84 [11.68, 11.98] | +9.305 [+9.154, +9.456] to `ROVER` | - |
| one good source | `AvgConfidenceROVER` | word error rate | 3.50 [3.39, 3.61] | -0.323 [-0.371, -0.275] to `ROVER` | -4.171 [-4.344, -4.002] |
| one good source | `ROVER` | word error rate | 3.82 [3.71, 3.94] | - | -3.848 [-4.003, -3.691] |
| one good source | best source | word error rate | 7.67 [7.47, 7.87] | +3.848 [+3.691, +4.003] to `ROVER` | - |
| two noise sources | `AvgConfidenceROVER` | word error rate | 3.35 [3.23, 3.48] | -0.149 [-0.177, -0.123] to `ROVER` | -12.385 [-12.599, -12.179] |
| two noise sources | `ROVER` | word error rate | 3.50 [3.38, 3.63] | - | -12.236 [-12.442, -12.035] |
| two noise sources | best source | word error rate | 15.74 [15.51, 15.97] | +12.236 [+12.035, +12.442] to `ROVER` | - |

The grid of `alpha` is 0.2, 0.5 and 0.8, and that of `null_conf` is 0, 0.3 and 0.5. The development seed of each of the 20 seeds chooses both. Where most seeds are at an edge, a wider grid can give another setting.

| Data | Class | Seeds with `alpha` at an edge | Seeds with `null_conf` at an edge |
| :--- | ---: | ---: | ---: |
| equal error rates | `AvgConfidenceROVER` | 15 | 15 |
| one good source | `AvgConfidenceROVER` | 0 | 10 |
| two noise sources | `AvgConfidenceROVER` | 20 | 18 |

## Source

Key `fiscus1997`, section 2.2.2: the trained values are `alpha = 0.2` and `null_conf = 0.8`. See [sources](../sources.md).

---
[← TimeROVER](TimeROVER.md) · [Home](../index.md) · [MaxConfidenceROVER →](MaxConfidenceROVER.md)
