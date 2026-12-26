# SystemWeightedConfidenceROVER

**In short.** Some systems say how sure they are of each word, and some say it more truthfully than others. Here you give each system a number for how much to trust its sureness. It changes only the sureness, not the count of systems.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import Hypothesis, Token, ROVER, SystemWeightedConfidenceROVER

sources = [Hypothesis.of([Token("ship", conf=0.9)]), Hypothesis.of([Token("sheep", conf=0.6)]),
           Hypothesis.of([Token("sheep", conf=0.1)])]
print(ROVER().combine(sources).text)                                                        # sheep
print(SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5).combine(sources).text)  # ship
```

`conf` says how sure a system is, from 0 to 1. `alpha` mixes the vote count (1) and the sureness (0), and `null_conf` is the sureness of "no word here". `ROVER` counts two systems for "sheep". This class trusts the sureness of the first system more, and that system is very sure of "ship".

## When to use it

- Use it when you know that some systems give better confidences than others, and you have data with correct answers to choose the weights.
- Use it when one source is clearly the best: in a simulation with one good source, the weights lowered the error against equal weights when the sources shared errors.
- Do not use it when your systems give no confidences (use [`WeightedROVER`](WeightedROVER.md)).
- Do not use it when you cannot choose the weights on data (use [`MaxConfidenceROVER`](MaxConfidenceROVER.md)): with two noisy sources the two show no difference.

**Label: special case.** In a simulation with one good source, the system weights lowered the error against unit weights at correlations 0.2 and 0.5, and the main comparison of that run, against `MaxConfidenceROVER` with two noisy sources, shows no difference ([measurement](../algorithms/SystemWeightedConfidenceROVER.md#measurement)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `system_weights` | required | `lambda_l`, one for each source, in the order of the sources. |
| `alpha` | required | Weight of the vote share, from 0 to 1. At 1, the system weights have no effect. |
| `null_conf` | required | Confidence of a null cell, a finite number. |
| `default_conf` | `None` | Confidence for a token without `conf`. With `None`, a missing confidence raises `ValueError`. |

Other keyword arguments go to `ROVER`. The voter is `pyrover.voting.SystemWeightedConfidenceVoter`, with the same parameters.

## Algorithm

`SystemWeightedConfidenceROVER` is the weighted ROVER of Hoffmeister et al. 2006. Each system has one weight, and the weight multiplies the confidence scores of that system. The vote count is not weighted by it.

## Choices of pyrover

The formula is Eq. 2, in [Source](#source). The paper does not say these points:

### The confidence of a word

- `conf_l(w, i)` is 0 when system `l` does not have `w` in the [slot](../concepts.md#glossary). So a word that few systems have gets a small confidence term.
- The [null](../concepts.md#glossary) word is a word of the vote. A system with a null cell has `delta = 1` for it and the confidence `null_conf`, which its weight multiplies too.
- The confidence of a cell is the mean `conf` of its tokens.

### The weights

- The weights are not normalised. Only their size against 1 and against each other counts, and a larger scale gives the confidence term more effect.
- A weight is finite and 0 or greater. A score is not a probability, and it can be greater than 1.
- A source weight of `ROVER` (`weights`) is not a system weight. A source with the source weight 2 counts as two equal systems: `L` is the sum of the source weights.

### The other settings

- `alpha` and `null_conf` have no default, because the paper gives no value for them.
- Equal scores are decided by the tie chain `score`, `weight`, `order`.

### The order of the sources

The paper says on page 537 that its experiments gave the best results when the systems are ordered by increasing word error rate. pyrover merges in the given order, so give the sources in that order to do the same.

[`tune.select`](../tune.md) ranks the sources and gives them to the class in rank order, best first. So the `system_weights` of a `grid` belong to the ranks and not to the files. Their count must also be the only value of `ks`.

## A longer example

```python
from pyrover import Hypothesis, Token, MaxConfidenceROVER, SystemWeightedConfidenceROVER, WeightedROVER

def source(words, confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words.split(), confs)])

sources = [
    source("the ship sails", [0.9, 0.9, 0.9]),
    source("the sheep sails", [0.9, 0.6, 0.9]),
    source("the sheep sails", [0.9, 0.1, 0.9]),
]
print(SystemWeightedConfidenceROVER([3, 2, 2], alpha=0.5, null_conf=0.5).combine(sources).text)  # the ship sails
print(MaxConfidenceROVER(alpha=0.5, null_conf=0.5).combine(sources).text)  # the sheep sails
print(WeightedROVER([3, 2, 2]).combine(sources).text)  # the sheep sails
```

In the middle slot:

| Class | `ship` | `sheep` |
| :--- | :--- | :--- |
| `SystemWeightedConfidenceROVER` | (0.5 + 0.5 * 3 * 0.9) / 3 = 0.617 | (1.0 + 0.5 * (2 * 0.6 + 2 * 0.1)) / 3 = 0.567 |
| `MaxConfidenceROVER` | 0.5 / 3 + 0.5 * 0.9 = 0.617 | 1.0 / 3 + 0.5 * 0.6 = 0.633 |
| `WeightedROVER` | 3 / 7 = 0.429 | 4 / 7 = 0.571 |

## Comparison with other classes

- [`MaxConfidenceROVER`](MaxConfidenceROVER.md) and [`AvgConfidenceROVER`](AvgConfidenceROVER.md) take the largest or the mean confidence of the systems that have the word. Eq. 2 takes the sum over all systems, divided by `L`. So the two classes are not the case of equal system weights.
- [`WeightedROVER`](WeightedROVER.md) weights the votes and reads no confidence.

## Measurement

`python bench/shared.py --system-weights` writes `docs/data/system-weights.json`.

In the main comparison, with two noisy sources, the class shows no difference against `MaxConfidenceROVER`. With one good source and shared errors, the system weights lower the error against unit weights.

### The simulated data

The simulated data are those of [shared errors](../shared-errors.md#method): references of 25 words, five sources, a development part and a test part of 200 references each, and the 20 seeds 100 to 119. A right word gets a confidence from 0.3 to 1.0, and a wrong word from 0.0 to 0.7. There are three scenarios:

- "equal": each source substitutes a word with 0.08.
- "one good": the first source substitutes with 0.04, and the other four with 0.14.
- "two noise": each source substitutes with 0.12. The confidence of the last two sources is a number from 0.0 to 1.0 that does not depend on the word.

### How the weights are chosen

The development part chooses all parameters. `alpha` is one of 0.2, 0.5, 0.8 and `null_conf` is one of 0.0, 0.3, 0.5.

1. `alpha` and `null_conf` are chosen with all system weights at 1.
2. One weight at a time takes the values 0, 0.5, 1, 2, 4, 8 and 16, for at most two passes. A value stays when it gives fewer errors.
3. `alpha` and `null_conf` are chosen again with these weights. A pair replaces the first one when it gives fewer errors.

The column "Unit weights" is the class with all system weights 1.

### The numbers

The main comparison is the class against `MaxConfidenceROVER` in "two noise" at a correlation of 0.2. It was fixed before the run. The other comparisons are exploratory. The table compares nine cells, and its intervals have no correction for several comparisons.

WER in percent on the test part, pooled over the 20 seeds. A difference is the class minus the other method, in points of WER, with the 95 % interval of the paired bootstrap (B = 2000, 0.025 cut from each tail). Below 0 is better for the class.

| Scenario | Correlation | `ROVER` | `AvgConfidenceROVER` | `MaxConfidenceROVER` | Unit weights | `SystemWeightedConfidenceROVER` | Minus `MaxConfidenceROVER` | Minus unit weights |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| equal | 0.0 | 0.26 | 0.15 | 0.13 | 0.10 | 0.12 | -0.013 [-0.027, +0.001] | +0.014 [+0.003, +0.025] |
| equal | 0.2 | 2.50 | 2.43 | 2.43 | 2.40 | 2.41 | -0.018 [-0.032, -0.004] | +0.009 [+0.000, +0.019] |
| equal | 0.5 | 5.97 | 5.94 | 5.94 | 5.92 | 5.93 | -0.010 [-0.022, +0.001] | +0.008 [+0.002, +0.015] |
| one good | 0.0 | 0.45 | 0.24 | 0.25 | 0.23 | 0.24 | -0.009 [-0.029, +0.010] | +0.010 [-0.005, +0.024] |
| one good | 0.2 | 3.87 | 3.49 | 3.49 | 3.68 | 3.44 | -0.056 [-0.127, +0.012] | -0.245 [-0.308, -0.183] |
| one good | 0.5 | 9.08 | 7.00 | 6.42 | 8.93 | 6.31 | -0.105 [-0.204, -0.006] | -2.619 [-2.771, -2.476] |
| two noise | 0.0 | 0.55 | 0.32 | 0.32 | 0.32 | 0.33 | +0.010 [-0.009, +0.030] | +0.013 [-0.003, +0.030] |
| two noise | 0.2 | 3.53 | 3.37 | 3.38 | 3.38 | 3.38 | +0.006 [-0.010, +0.022] | +0.006 [-0.007, +0.020] |
| two noise | 0.5 | 8.08 | 8.01 | 8.02 | 8.01 | 8.02 | +0.003 [-0.008, +0.014] | +0.009 [-0.001, +0.019] |

![The main comparison with MaxConfidenceROVER shows no difference: +0.006 points of WER, and the interval holds 0. With one good source at a correlation of 0.5, the weights change the WER by -2.619 points against unit weights, and the class is -0.105 points from MaxConfidenceROVER.](../img/system-weights.png)

### What the numbers show

- The main comparison shows no difference: +0.006 points against `MaxConfidenceROVER`, interval [-0.010, +0.022].
- The sign of a difference this small depends on the sample. In the main cell, 9 of the 20 seeds give a difference below 0, 4 give 0 and 7 give a difference above 0.
- The differences of one seed range from -0.06 to +0.10 in the main cell.
- The largest weight that a seed chooses is 8, so no chosen weight reaches the end of the grid, 16. In "one good" at a correlation of 0.5, 16 seeds give the good source 8 and 4 seeds give it 4.
- With one good source, the system weights help against unit weights: -0.245 points at a correlation of 0.2 and -2.619 points at 0.5. Both intervals exclude 0.
- Against `MaxConfidenceROVER`, two other intervals exclude 0, both in favour of the class: "equal" at a correlation of 0.2 (-0.018 points, [-0.032, -0.004]) and "one good" at 0.5 (-0.105 points, [-0.204, -0.006]).
- In "equal", the chosen weights are worse than unit weights: +0.014 points at a correlation of 0, interval [+0.003, +0.025], and +0.008 points at 0.5, interval [+0.002, +0.015].
- In "two noise", the search rarely lowers both weights of the two sources with random confidence. It does so in at most 1 of 20 seeds in each cell.

### With a correction for nine cells

A correction for the nine cells uses the errors of each seed: an exact two-sided sign-flip test on the 20 differences, at the Bonferroni level 0.05/9.

- No difference against `MaxConfidenceROVER` passes it, and the smallest p is 0.027.
- Against unit weights, the two gains in "one good" at correlations of 0.2 and 0.5 pass it, with p below 0.00001, and no other cell passes.
- Two cells against unit weights cannot pass. In "equal", only 6 seeds differ from 0 at a correlation of 0.2 and 7 at 0.5. So the smallest p that this test can give there is 0.0312 and 0.0156.

## Limits

No public data set with confidences from several systems is part of these measurements.

The paper reports word error rates on parliament speeches. On its evaluation sets, the weights lower the word error rate of ROVER with confidence scores by 0.1 to 0.4 points (all on p. 540):

| Table of the paper | Without weights | With weights |
| :--- | ---: | ---: |
| Table 3 | 12.0 % | 11.9 % |
| Table 4, with one external system | 11.2 % | 10.8 % |
| Table 5 | 10.5 % | 10.4 % |

pyrover does not reproduce these numbers.

## Source

Key `hoffmeister2006` in [sources](../sources.md). Page 537:

> We modified the voting function by weighting the confidence scores provided by each system with additional system dependent weights λ1, . . . , λL:

```
score(w, i) = 1/L * sum over l = 1..L of [ alpha * delta(w, w_l,i) + (1 - alpha) * lambda_l * conf_l(w, i) ]     (Eq. 2)
```

> The δ is the Kronecker-δ, i denotes the position in the alignment and L is the number of systems. Majority vote and averaged confidence score are smoothly interpolated via α. Basic ROVER is derived by setting λ1 = · · · = λL = 1.

The paper chooses the weights and the parameters of ROVER on development sets (p. 539).

---
[← MaxConfidenceROVER](MaxConfidenceROVER.md) · [Home](../index.md) · [PriorityROVER →](PriorityROVER.md)
