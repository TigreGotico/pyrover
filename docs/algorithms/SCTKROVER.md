# SCTKROVER

**In short.** This is `ROVER` with the voting rules of `rover`, a program of the US standards institute NIST (in its SCTK tool set). Besides counting votes, it can use how sure each system was of each word. It does so only when you set it to.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import Hypothesis, Token, ROVER, SCTKROVER

sources = [Hypothesis.of([Token("ship", conf=0.1)]), Hypothesis.of([Token("ship", conf=0.1)]),
           Hypothesis.of([Token("sheep", conf=0.95)])]
print(ROVER().combine(sources).text)                               # ship
print(SCTKROVER(method="maxconf", alpha=0.5).combine(sources).text)  # sheep
```

`conf` says how sure a system is, from 0 to 1. Two systems wrote "ship" but were very unsure. `ROVER` only counts them. `SCTKROVER`, set this way, also weighs the sureness, so "sheep" wins.

## When to use it

- Use it when you want the scoring methods of the SCTK `rover` program in Python.
- Use it when your systems give a confidence for each word, and you have data with correct answers to choose `alpha`. `alpha` sets the mix: 1 only counts votes, and 0 only uses the confidences.
- Do not use it when your systems give no confidences and you have no need to match SCTK (use [`ROVER`](ROVER.md)). With the default `alpha` of 1.0 it reads no confidence.
- Do not use it as a proven gain on your data: its measurements are on simulated data only.

**Label: special case.** In a simulation with confidences, `SCTKROVER` had lower error than `AvgConfidenceROVER()` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `method` | `"avgconf"` | One of the four methods in [Formula](#formula). |
| `alpha` | 1.0 | Weight of the vote share, from 0 to 1. With 1.0 the score ignores confidences. |
| `null_conf` | 0.0 | Confidence of a null cell for the fixed methods. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `alpha = 1.0` no confidence is read, so sources without confidences work. |
| `time_align` | `False` | `True` aligns with `TimeCost()`, as `rover -T` does (key `sctk_time_distance`). The sources need word times. Giving `cost` as well raises `ValueError`. See [costs](../costs.md). |

Other keyword arguments go to `ROVER`.

## Formula

`SCTKROVER` follows the scoring methods of the SCTK `rover` program, with the SCTK defaults. The formulas are those of the function `print_linear` in `src/sclite/rover.c`.

```
score(k) = alpha * W(k) / W + (1 - alpha) * C(k)
```

| `method` | `C(k)` | Null confidence |
| :--- | :--- | :--- |
| `"meth1"` | weight-weighted mean of the supporter confidences | `null_conf` |
| `"avgconf"` | weighted confidence sum of the supporters, divided by the weighted confidence sum of all cells of the slot, null cells included | `null_conf` |
| `"maxconf"` | largest supporter confidence | `null_conf` |
| `"maxconfa"` | largest supporter confidence | `W(None) / W` |

With `"maxconfa"`, the [null](../concepts.md#glossary) confidence is the summed weight of the null cells divided by the summed weight of all sources. With unit weights, that is the number of null arcs divided by the number of input systems, as in the SCTK manual.

Any other method raises `ValueError` and names the allowed ones.

With unit weights, `"meth1"`, `"avgconf"` and `"maxconf"` are the formulas of the program. The tests compare them with a separate copy of those formulas, not with the output of the program. Source weights, cells of more than one token and `gaps` are extensions of pyrover.

## A longer example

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

## Differences from the manual and the program

- `"avgconf"`: the SCTK manual and Fiscus 1997 describe the average confidence of each word. The program computes the share of the confidence of the [slot](../concepts.md#glossary) (`word_conf_sum / total_conf`). pyrover follows the program.
- For the average of the paper, use `"meth1"` or [AvgConfidenceROVER](AvgConfidenceROVER.md).
- `"maxconfa"`: the manual sets the null confidence to the fraction of null arcs. A normal build of the program uses the value of `-c`, as `"maxconf"` does. pyrover follows the manual, because `"maxconf"` gives the behaviour of the program.
- The source has a third rule for `"maxconfa"`, `-c` times that fraction, but only inside `#ifdef mmm`, and no file of the source tree defines `mmm`.
- A slot in which all confidences are 0 has no share. pyrover uses 0 for the confidence part, so the vote share decides. With `avgconf`, the program divides 0 by 0 there and stops with "No best word found", also with alpha 1.0.
- `meth1a`, `oracle` and `putat` are not methods of this class. For `oracle`, see [OracleROVER](OracleROVER.md).

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `SCTKROVER` against `AvgConfidenceROVER` in the rows "equal error rates". All other rows and comparisons are exploratory.

The generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the data favours the classes that read confidences over `ROVER`.

The row `SCTKROVER` is the method `avgconf`. Its default `alpha` of 1 reads no confidence, so this result needs a chosen `alpha`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates | `SCTKROVER` | word error rate | 2.42 [2.33, 2.51] | -0.121 [-0.136, -0.106] to `ROVER` | -9.426 [-9.578, -9.273] |
| equal error rates | `SCTKROVER` meth1 | word error rate | 2.44 [2.34, 2.54] | -0.097 [-0.115, -0.078] to `ROVER` | -9.402 [-9.552, -9.250] |
| equal error rates | `SCTKROVER` maxconf | word error rate | 2.43 [2.34, 2.52] | -0.109 [-0.125, -0.091] to `ROVER` | -9.414 [-9.560, -9.265] |
| equal error rates | `SCTKROVER` maxconfa | word error rate | 2.43 [2.34, 2.52] | -0.107 [-0.124, -0.091] to `ROVER` | -9.412 [-9.558, -9.264] |
| equal error rates | `AvgConfidenceROVER` | word error rate | 2.44 [2.34, 2.54] | -0.097 [-0.115, -0.078] to `ROVER` | -9.402 [-9.552, -9.250] |
| equal error rates | `ROVER` | word error rate | 2.54 [2.44, 2.63] | - | -9.305 [-9.456, -9.154] |
| equal error rates | best source | word error rate | 11.84 [11.68, 11.98] | +9.305 [+9.154, +9.456] to `ROVER` | - |
| one good source | `SCTKROVER` | word error rate | 3.34 [3.24, 3.44] | -0.481 [-0.520, -0.441] to `ROVER` | -4.329 [-4.503, -4.158] |
| one good source | `SCTKROVER` meth1 | word error rate | 3.50 [3.39, 3.61] | -0.323 [-0.371, -0.275] to `ROVER` | -4.171 [-4.344, -4.002] |
| one good source | `SCTKROVER` maxconf | word error rate | 3.43 [3.32, 3.54] | -0.390 [-0.472, -0.309] to `ROVER` | -4.238 [-4.423, -4.064] |
| one good source | `SCTKROVER` maxconfa | word error rate | 2.78 [2.69, 2.88] | -1.039 [-1.120, -0.953] to `ROVER` | -4.887 [-5.067, -4.725] |
| one good source | `AvgConfidenceROVER` | word error rate | 3.50 [3.39, 3.61] | -0.323 [-0.371, -0.275] to `ROVER` | -4.171 [-4.344, -4.002] |
| one good source | `ROVER` | word error rate | 3.82 [3.71, 3.94] | - | -3.848 [-4.003, -3.691] |
| one good source | best source | word error rate | 7.67 [7.47, 7.87] | +3.848 [+3.691, +4.003] to `ROVER` | - |
| two noise sources | `SCTKROVER` | word error rate | 3.35 [3.23, 3.47] | -0.156 [-0.184, -0.129] to `ROVER` | -12.392 [-12.605, -12.184] |
| two noise sources | `SCTKROVER` meth1 | word error rate | 3.35 [3.23, 3.48] | -0.149 [-0.177, -0.123] to `ROVER` | -12.385 [-12.599, -12.179] |
| two noise sources | `SCTKROVER` maxconf | word error rate | 3.34 [3.22, 3.47] | -0.159 [-0.189, -0.130] to `ROVER` | -12.395 [-12.613, -12.185] |
| two noise sources | `SCTKROVER` maxconfa | word error rate | 3.36 [3.24, 3.48] | -0.142 [-0.163, -0.121] to `ROVER` | -12.378 [-12.586, -12.175] |
| two noise sources | `AvgConfidenceROVER` | word error rate | 3.35 [3.23, 3.48] | -0.149 [-0.177, -0.123] to `ROVER` | -12.385 [-12.599, -12.179] |
| two noise sources | `ROVER` | word error rate | 3.50 [3.38, 3.63] | - | -12.236 [-12.442, -12.035] |
| two noise sources | best source | word error rate | 15.74 [15.51, 15.97] | +12.236 [+12.035, +12.442] to `ROVER` | - |

On simulated data, `SCTKROVER` had 0.024 points fewer errors than `AvgConfidenceROVER()` [-0.036, -0.012], p = 0.003296. After the Holm correction over the 18 main comparisons (Holm p = 0.029663), the error of `SCTKROVER` is lower. This is a main comparison of the planned runs.

The grid of `alpha` is 0.2, 0.5 and 0.8, and that of `null_conf` is 0, 0.3 and 0.5. The development seed of each of the 20 seeds chooses both. Where most seeds are at an edge, a wider grid can give another setting.

| Data | Class | Seeds with `alpha` at an edge | Seeds with `null_conf` at an edge |
| :--- | ---: | ---: | ---: |
| equal error rates | `AvgConfidenceROVER` | 15 | 15 |
| equal error rates | `SCTKROVER` meth1 | 15 | 15 |
| equal error rates | `SCTKROVER` | 16 | 6 |
| equal error rates | `SCTKROVER` maxconf | 12 | 15 |
| equal error rates | `SCTKROVER` maxconfa | 9 | 20 |
| one good source | `AvgConfidenceROVER` | 0 | 10 |
| one good source | `SCTKROVER` meth1 | 0 | 10 |
| one good source | `SCTKROVER` | 20 | 0 |
| one good source | `SCTKROVER` maxconf | 11 | 18 |
| one good source | `SCTKROVER` maxconfa | 20 | 20 |
| two noise sources | `AvgConfidenceROVER` | 20 | 18 |
| two noise sources | `SCTKROVER` meth1 | 20 | 18 |
| two noise sources | `SCTKROVER` | 18 | 17 |
| two noise sources | `SCTKROVER` maxconf | 20 | 18 |
| two noise sources | `SCTKROVER` maxconfa | 20 | 20 |

![Lowest word error rate by point value of the confidence classes on simulated data: SCTKROVER on equal, SCTKROVER maxconfa on one good and MaxConfidenceROVER on two noise.](../img/sim-confidence.png)

`docs/img/plot_results.py` makes this figure from `docs/data/simulations.json`.

## Limits

- The measurements of this class are on simulated data only.

## Source

Key `sctk_rover`: the options `-m` (methods), `-a` (alpha, default 1.0) and `-c` (null confidence, default 0.0). See [sources](../sources.md).

---
[← ROVER](ROVER.md) · [Home](../index.md) · [WeightedROVER →](WeightedROVER.md)
