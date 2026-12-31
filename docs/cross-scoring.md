# Cross-scoring

**In short.** You have several models and several possible texts, and each model gives a score to each text. pyrover turns these scores into one weight for each text. This page is for people who have such models. You do not need this page to use ROVER.

New to this? Read [Trust some sources more](guide/weights.md) first.

## A first example

```python
from pyrover.cross import cross_posteriors

weights = cross_posteriors([[-3.0, -6.0]], [3, 3])
print([round(w, 2) for w in weights])
```

```text
[0.73, 0.27]
```

One model scored two texts of three words. The first text has the higher score, so it gets the larger weight. Scores that hold no information can make a result worse: see [the simulation](#effect-in-a-simulation).

## Common tasks

- I want to see the weights used in a vote -> [Example](#example)
- I want to know the settings -> [Parameters](#parameters)
- I want to know what happens with a missing score -> [Rules](#rules)
- I want to know if it helps -> [Effect in a simulation](#effect-in-a-simulation)
- I want to see the formulas -> [Formulas](#formulas)

## What cross-scoring is

Cross-scoring lets several models judge the hypotheses of each other. Each of M models gives a score to each of H hypotheses. `cross_posteriors` changes this matrix into one posterior for each hypothesis. The posteriors are the `weights=` argument of a `pyrover.selection.Select` class or of a `ROVER` class.

A score is a log score, and a higher score is better. Two examples:

- a teacher-forced log-likelihood
- a reverse score, such as the negative loss of a model that predicts the input from the hypothesis

pyrover calls no model. The caller computes the matrix.

## Example

```python
from pyrover import ROVER, MBRSelect
from pyrover.cross import cross_posteriors

hypotheses = ["the cat sat", "the cat sat down", "a cat sat"]
scores = [  # one row for each model, one column for each hypothesis
    [-3.0, -6.0, -4.5],
    [-2.4, -2.8, None],
]
lengths = [len(h.split()) for h in hypotheses]
weights = cross_posteriors(scores, lengths)
print([round(w, 3) for w in weights])
print(MBRSelect()(hypotheses, weights=weights))
print(ROVER()(hypotheses, weights=weights))
```

Output:

```text
[0.387, 0.315, 0.298]
the cat sat
the cat sat
```

## Formulas

`s[m][h]` is the score of hypothesis `h` under model `m`, and `n[h]` is the length of `h`.

```
c[m][h] = s[m][h] / max(n[h], 1) ** length_power
p[m][h] = exp(c[m][h] / T) / sum over h' of exp(c[m][h'] / T)
u[m]    = model_weights[m] / sum of model_weights

pool="mean"     P[h] = sum over m of u[m] * p[m][h]
pool="product"  P[h] = product over m of p[m][h] ** u[m], divided by the sum of this product over h
```

`T` is `temperature`. The `mean` pool is the arithmetic mean of the model posteriors. The `product` pool is the log-linear mean. It is equal to the softmax of `sum over m of u[m] * c[m][h]`, divided by `T`.

By hand, with `length_power=0` and the scores `[[ln 3, 0], [0, 0]]`:

- Model 0 gives 3/4 and 1/4, and model 1 gives 1/2 and 1/2.
- The `mean` pool gives 0.625 and 0.375.
- The `product` pool gives a ratio of the square root of 3 to 1: 0.634 and 0.366.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `scores` | | M rows of H scores. A score is a finite number, `-inf` or `None`. |
| `lengths` | | H integers of 0 or more, in the unit of the score, for example tokens. |
| `length_power` | 1.0 | 0 keeps the sum of the log-likelihood. 1 gives the mean for each unit. 0 or more. |
| `temperature` | 1.0 | Greater than 0. A lower value makes the posteriors sharper. |
| `model_weights` | `None` (all 1.0) | A list of M numbers greater than 0. |
| `pool` | `"mean"` | `"mean"` or `"product"`. |

The result is a list of H numbers. Its sum is 1, within rounding and the floor below.

## Rules

### Missing scores and scores of `-inf`

`None` means that the model did not score the hypothesis:

- The hypothesis gets the lowest calibrated score of that model, `-inf` included. So an unscored hypothesis is never above a hypothesis that the model scored.
- The mean over the other models alone would raise an unscored hypothesis when the missing score is low.

`-inf` means that the model gives the hypothesis the probability 0:

- In the `mean` pool, the other models can still support it.
- In the `product` pool, one such model is enough to give it the probability 0.
- A `None` in a row with `-inf` also becomes `-inf`. So in the `product` pool it can remove a hypothesis that another model scored high.

### Models with no score or one score

- **A model that scores nothing.** A row with only `None` and `-inf` takes no part. Its model weight does not count.
- **A model with one score.** A row with one finite score and `None` elsewhere gives every hypothesis the same value. It adds no preference. Its model weight still moves the result toward equal posteriors, in both pools.

### Rare cases

- **Empty hypothesis.** The length 0 counts as 1. The log-likelihood of an empty output is the score of one step, the end of the output. If the scores include that end step, count it in every length.
- **Floor.** A posterior is never below the smallest normal float (about 2.2e-308). A source weight must be greater than 0, and a product with a smaller float loses its digits.
- **One hypothesis.** The result is `[1.0]`, if a model gives it a finite score.
- **Ties.** Hypotheses with the same calibrated scores in every model get the same posterior. So do hypotheses that are all raised to the floor above. `MBRSelect` and the vote then use their own tie rules.
- **A constant.** With `length_power=0`, a constant that is added to one row changes nothing. With another value, the invariant constant is for each unit: add `c * max(n[h], 1) ** length_power` to each score of the row.

### Errors

Each of these raises `ValueError`:

| Input | Case |
| :--- | :--- |
| models and hypotheses | no model, or no hypothesis |
| a row | a wrong length, NaN or `+inf` |
| a parameter | out of range |
| `lengths`, `length_power` | too large for a float |
| scores | too large for the `product` pool |
| all scores | no model with a finite score |
| `product` pool | every hypothesis has the probability 0 |

## The score of a model for its own hypothesis

A model usually scores its own output higher than the output of another model. `cross_posteriors` has no option that removes this score. Do not set it to `None` for that purpose: `None` gives the hypothesis the lowest score of the model. The simulation below measures this use.

## Effect in a simulation

In this simulation, the posteriors can help when the link between score and errors is strong. They make the result worse when the scores hold no information. These numbers come from a simulation, not from models.

### How the simulation works

`bench/cross.py` makes 1,500 references of 5 to 20 words and 5 simulated sources with substitution rates from 0.08 to 0.22. Model `m` is the model of source `m`. Its score for a hypothesis is `-0.5 * length - link * errors + noise + bias`:

| Term | Meaning |
| :--- | :--- |
| `errors` | the true edit distance to the reference |
| `noise` | Gaussian, with a standard deviation of 2 |
| `bias` | applies to the own hypothesis of the model |
| `link` | 2 (strong), 0.5 (weak) or 0 (none: the scores hold no information) |

A real model has no access to the true errors, so the link of a real model is unknown.

### The numbers

Each row gives the word error rate without weights, then the change of the word error rate with the posteriors, in points. A negative change is better. The interval is the paired bootstrap of 95 % ([evaluation](evaluation.md)). Bold marks an interval without 0.

The table holds 48 comparisons. The intervals have no correction for this number, so a bold cell near 0 can be chance. The noise is independent between the models. Real models can share errors, and this simulation does not show that case.

![With a strong link between score and errors, the posteriors change the WER of MBRSelect by -0.56 to -1.55 points. With no link, 15 of 16 intervals are above 0, up to +4.08 points.](img/cross-scoring.png)

`docs/img/plot_results.py` makes this figure from `docs/data/cross.json`.

| Link | Bias | Method | No weights | mean, T=1 | mean, T=0.1 | product, T=0.1 | mean, T=0.1, own score None |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| strong | 0 | `MBRSelect` | 10.06 | **-0.56 [-0.73, -0.42]** | **-1.54 [-1.79, -1.31]** | **-1.55 [-1.80, -1.31]** | **-1.46 [-1.70, -1.22]** |
| strong | 0 | `ROVER` | 7.25 | **-0.62 [-0.75, -0.49]** | +0.04 [-0.25, +0.34] | **+0.45 [+0.14, +0.76]** | -0.04 [-0.33, +0.25] |
| strong | 4 | `MBRSelect` | 10.06 | **-0.56 [-0.72, -0.41]** | **-1.42 [-1.66, -1.19]** | **-1.55 [-1.80, -1.31]** | **-1.46 [-1.70, -1.22]** |
| strong | 4 | `ROVER` | 7.25 | **-0.61 [-0.74, -0.49]** | **-0.33 [-0.61, -0.05]** | **+0.46 [+0.15, +0.77]** | -0.04 [-0.33, +0.25] |
| weak | 0 | `MBRSelect` | 10.06 | +0.00 [-0.10, +0.10] | -0.06 [-0.30, +0.18] | +0.19 [-0.11, +0.49] | +0.11 [-0.14, +0.36] |
| weak | 0 | `ROVER` | 7.25 | -0.06 [-0.13, +0.01] | +0.10 [-0.12, +0.34] | **+0.80 [+0.50, +1.08]** | **+0.23 [+0.01, +0.46]** |
| weak | 4 | `MBRSelect` | 10.06 | -0.01 [-0.10, +0.09] | -0.11 [-0.33, +0.10] | +0.26 [-0.04, +0.56] | +0.11 [-0.14, +0.36] |
| weak | 4 | `ROVER` | 7.25 | -0.07 [-0.14, +0.00] | -0.18 [-0.38, +0.02] | **+0.80 [+0.50, +1.09]** | **+0.23 [+0.01, +0.46]** |
| none | 0 | `MBRSelect` | 10.06 | **+0.25 [+0.14, +0.37]** | **+2.27 [+1.92, +2.64]** | **+3.94 [+3.49, +4.42]** | **+2.23 [+1.85, +2.62]** |
| none | 0 | `ROVER` | 7.25 | +0.08 [+0.00, +0.17] | **+1.73 [+1.46, +1.99]** | **+3.42 [+3.05, +3.82]** | **+1.83 [+1.56, +2.12]** |
| none | 4 | `MBRSelect` | 10.06 | **+0.28 [+0.16, +0.40]** | **+1.41 [+1.12, +1.70]** | **+4.08 [+3.62, +4.56]** | **+2.23 [+1.85, +2.62]** |
| none | 4 | `ROVER` | 7.25 | **+0.10 [+0.02, +0.18]** | **+0.94 [+0.74, +1.13]** | **+3.65 [+3.27, +4.05]** | **+1.83 [+1.56, +2.12]** |

The data are in [cross.json](data/cross.json). Run `python bench/cross.py` to make them again.

### What the numbers show

The best of the 5 sources alone has a word error rate of 11.76 %. Without weights, `MBRSelect` has 10.06 % and `ROVER` has 7.25 %.

**Strong link.** `MBRSelect` gains 0.56 to 1.55 points. `ROVER` gains 0.61 to 0.62 points with `T=1`. With `T=0.1`, `ROVER` shows no clear gain without bias, and the `product` pool makes it worse by 0.45 to 0.46 points.

**Weak link.** No arm gives `MBRSelect` a change that the interval separates from 0. No arm shows a gain for `ROVER`, and two arms make it worse.

**No link.** The scores are noise. The posteriors make the result worse: by at most 0.28 points with `T=1`, and by 0.94 to 4.08 points with `T=0.1`. One cell with `T=1`, `ROVER` without bias (+0.08), has an interval that touches 0. So it is not separated from 0.

Use the weights only when they lower the error on data with references.

**Own score.** The bias of this simulation is the same for every model, so each hypothesis gets one bonus. A bias that differs between models is not tested.

- With a strong link and this bias, `None` on the own score changes `MBRSelect` by -1.46 points, against -1.42 for the biased scores. It changes `ROVER` by -0.04 points, against -0.33.
- With a weak link, `None` on the own score makes `ROVER` worse.

**Temperature.** Choose `T` on data with references. A score for each unit differs little between hypotheses, so `T=1` gives flat posteriors.

- For `MBRSelect`, and for both methods with a weak link or no link, `T=0.1` moves the result further than `T=1`, up or down.
- With a strong link, `ROVER` has the lower word error rate with `T=1`. No interval between the two temperatures exists.

## Source

Original to pyrover. `NBestList.posteriors` ([NBestROVER](algorithms/NBestROVER.md)) is the related case of one system that scores its own list.

---
[← Calibration](calibration.md) · [Home](index.md) · [Metrics →](metrics.md)
