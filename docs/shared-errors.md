# Shared errors on simulated sources

**In short.** A vote cannot fix a mistake that most systems make. This page measures with invented data how much of that a vote can stand. You do not need this page to use ROVER.

New to this? Read [When a vote fails](guide/limits.md) first.

```python
from pyrover import ROVER

print(ROVER()(["the bat sat", "the bat sat", "the cat sat"]))  # the bat sat
```

The correct word is "cat", but two of the three texts have "bat", so the mistake wins.

The main facts of the study, on five simulated systems:

- While the systems shared few mistakes, `ROVER` was better than the best single system.
- When they shared many and one system was clearly the best, `ROVER` was worse than that system.
- The confidence classes held up better, but the simulation gives right words a higher confidence than wrong words on average. That says nothing about real systems.

## Common tasks

- I want the main numbers: [result](#result).
- I want to see whether another class does better: [all classes](#all-classes).
- I want to compare with real systems: [scale against real systems](#scale-against-real-systems).
- I want to know whether the order of my systems matters: [order of the sources](#order-of-the-sources).
- I want to know what the study does not cover: [limits](#limits).
- I want to run it again: [reproduce](#reproduce).

## The question of the study

Real recognisers make the same errors far more often than chance. See [shared errors](benchmark.md#shared-errors) in the benchmark. The question: when does a vote lose to the best single source because of this, and which class holds up best?

On five simulated sources with one good source:

- `ROVER` is better than the best single source when the correlation is 0.3 or less. At a correlation of 0.5 it is worse.
- No other class holds up better against shared errors, except the confidence classes. They win because the simulator makes the confidence informative.

![In the scenario one good/weak, the WER of ROVER is below the 7.48 % of the best single source up to a correlation of 0.3, and above it at 0.5, with 8.82 %. MaxConfidenceROVER is below ROVER in every cell. No 95 % interval of these differences holds 0.](img/shared-errors.png)

The figure gives the WER in percent on the test part, pooled over 5 seeds. The learned classes (`WeightedROVER`, `BayesROVER`, `OneCoinROVER`) lie on the line of `ROVER`. The largest difference between one of them and `ROVER` is 0.064 points of WER, over all 15 cells.

## Result

The main comparison is `ROVER` against the best single source in the scenario "one good / weak". It was fixed before the first score. All other comparisons on this page are exploratory.

| Correlation | Best single source | `ROVER` | Difference, 95 % interval | Joint errors against chance | Same wrong output, % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 7.48 | 0.48 | -7.00 [-7.33, -6.70] | 1.0 | 2 |
| 0.1 | 7.48 | 2.11 | -5.37 [-5.72, -5.01] | 1.5 | 38 |
| 0.2 | 7.48 | 3.82 | -3.66 [-4.07, -3.28] | 2.0 | 57 |
| 0.3 | 7.48 | 5.40 | -2.08 [-2.51, -1.67] | 2.5 | 68 |
| 0.5 | 7.48 | 8.82 | +1.34 [+0.88, +1.82] | 3.7 | 83 |

WER in percent, on the test part, pooled over 5 seeds. The difference is the WER of `ROVER` minus the WER of the best single source, in points. Below 0 is better. The interval is the 95 % interval of the paired bootstrap.

- `ROVER` is better than the best single source from a correlation of 0 to 0.3. The interval excludes 0 in all four cells.
- At a correlation of 0.5, `ROVER` is worse: +1.34 points, interval [+0.88, +1.82].
- The best single source is the same at all correlations, because the first source shares no error with the others in this scenario. Its WER is 7.48 %.

## Method

### The texts

1. A reference is 25 words, drawn uniformly from a vocabulary of 500 words, `w0` to `w499`.
2. A seed gives 400 references. The first 200 are the development part, and the last 200 are the test part.
3. Five sources corrupt each reference with `pyrover.sim.simulate`. Each source deletes a word with 0.02 and inserts a word with 0.02. A substituted word is another word of the vocabulary, drawn at random.
4. The confidence is "overlap": a right word gets a number from 0.3 to 1.0, and a wrong word gets a number from 0.0 to 0.7.

### The scenarios

There are two source sets and two sharing models:

| Name | Meaning |
| :--- | :--- |
| "equal" | substitution 0.08 for all five sources |
| "one good" | substitution 0.04 for the first source and 0.14 for the other four |
| "all" | the correlation c is the same for all five sources |
| "weak" | the first source has correlation 0 and the other four have c |

At a position, one number u is drawn. Source k takes the shared stream of the position when u is less than its correlation. Sources that take the shared stream make the same draws.

The study has three scenarios: "equal / all", "one good / all" and "one good / weak". The correlations are 0, 0.1, 0.2, 0.3 and 0.5. Each cell has 5 seeds. The WER pools the seeds: the sum of the errors over the sum of the reference words.

### The classes and their settings

The development part chooses the setting for each seed. A tie goes to the first value of each list.

| Class | Setting |
| :--- | :--- |
| `ROVER` | none |
| `WeightedROVER` | weights 1 minus the development WER |
| `AvgConfidenceROVER`, `MaxConfidenceROVER` | alpha is one of 0.2, 0.5, 0.8 and null_conf is one of 0.0, 0.3, 0.5 |
| `BayesROVER` | the number of labels is one of 3, 10, 100, 500. Fitted on the development part with its reference |
| `OneCoinROVER` | the number of labels is one of 3, 10, 100, 500. Fitted on the development part without a reference |

### The comparison

- The best single source is the source with the fewest errors on the development part, for each seed.
- The intervals come from the paired bootstrap of `pyrover.paired_bootstrap`, with 2000 samples, alpha 0.025 and seed 0. One group is one reference. See [confidence intervals](evaluation.md).

## All scenarios

![Both measures of shared errors rise with the correlation. The joint errors go from 1.0 to 5.7 times the value for independent errors, and the same wrong output from 2 to 89 %.](img/shared-errors-overlap.png)

`docs/img/plot_results.py` makes this figure from `docs/data/shared.json`.

| Scenario | Correlation | Best single source | `ROVER` | `BayesROVER` | `OneCoinROVER` | Joint errors against chance | Same wrong output, % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equal/all | 0.0 | 11.30 | 0.33 | 0.28 | 0.26 | 1.0 | 4 |
| equal/all | 0.1 | 11.20 | 1.38 | 1.35 | 1.35 | 1.9 | 51 |
| equal/all | 0.2 | 11.15 | 2.52 | 2.50 | 2.50 | 2.9 | 70 |
| equal/all | 0.3 | 11.11 | 3.55 | 3.55 | 3.54 | 3.8 | 77 |
| equal/all | 0.5 | 11.24 | 5.79 | 5.77 | 5.77 | 5.7 | 89 |
| one good/all | 0.0 | 7.48 | 0.48 | 0.48 | 0.48 | 1.0 | 2 |
| one good/all | 0.1 | 7.40 | 2.12 | 2.12 | 2.12 | 1.5 | 39 |
| one good/all | 0.2 | 7.46 | 3.86 | 3.86 | 3.86 | 2.1 | 58 |
| one good/all | 0.3 | 7.55 | 5.45 | 5.45 | 5.45 | 2.6 | 69 |
| one good/all | 0.5 | 7.61 | 8.83 | 8.83 | 8.83 | 3.7 | 83 |
| one good/weak | 0.0 | 7.48 | 0.48 | 0.48 | 0.48 | 1.0 | 2 |
| one good/weak | 0.1 | 7.48 | 2.11 | 2.12 | 2.12 | 1.5 | 38 |
| one good/weak | 0.2 | 7.48 | 3.82 | 3.81 | 3.81 | 2.0 | 57 |
| one good/weak | 0.3 | 7.48 | 5.40 | 5.40 | 5.39 | 2.5 | 68 |
| one good/weak | 0.5 | 7.48 | 8.82 | 8.82 | 8.82 | 3.7 | 83 |

The last two columns come from `shared_errors` of `bench/public.py`, on the test parts of the 5 seeds:

- "Joint errors against chance" is the median over the 10 pairs of sources of P(both wrong) / (P(A wrong) P(B wrong)).
- "Same wrong output" is the median share of the reference words that both sources get wrong with the same output.

What the table shows:

- In "equal / all", `ROVER` is better than the best single source in all five cells.
- In "one good / all", `ROVER` is better up to 0.3 and worse at 0.5: +1.22 points, interval [+0.86, +1.57].
- In "one good / weak", the result is that of the main comparison.

## All classes

![The learned classes stay within 0.064 points of ROVER in every cell. At a correlation of 0.5 in the scenario one good/weak, MaxConfidenceROVER is -4.28 points from ROVER and AvgConfidenceROVER -3.64.](img/shared-errors-classes.png)

`docs/img/plot_results.py` makes this figure from `docs/data/shared.json`.

Difference to the best single source, in points. Below 0 is better. A star marks an interval that excludes 0.

| Scenario | Correlation | `ROVER` | `WeightedROVER` | `AvgConfidenceROVER` | `MaxConfidenceROVER` | `BayesROVER` | `OneCoinROVER` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equal/all | 0.0 | -10.98* | -11.03* | -11.14* | -11.13* | -11.03* | -11.04* |
| equal/all | 0.1 | -9.82* | -9.85* | -9.96* | -9.96* | -9.85* | -9.85* |
| equal/all | 0.2 | -8.62* | -8.66* | -8.74* | -8.75* | -8.65* | -8.65* |
| equal/all | 0.3 | -7.56* | -7.58* | -7.66* | -7.65* | -7.56* | -7.58* |
| equal/all | 0.5 | -5.45* | -5.47* | -5.50* | -5.51* | -5.46* | -5.47* |
| one good/all | 0.0 | -7.00* | -7.01* | -7.20* | -7.22* | -7.00* | -7.00* |
| one good/all | 0.1 | -5.28* | -5.28* | -5.47* | -5.52* | -5.28* | -5.28* |
| one good/all | 0.2 | -3.60* | -3.60* | -3.88* | -3.93* | -3.60* | -3.60* |
| one good/all | 0.3 | -2.10* | -2.10* | -2.55* | -3.32* | -2.10* | -2.10* |
| one good/all | 0.5 | +1.22* | +1.22* | -0.92* | -1.56* | +1.22* | +1.22* |
| one good/weak | 0.0 | -7.00* | -7.01* | -7.20* | -7.22* | -7.00* | -7.00* |
| one good/weak | 0.1 | -5.37* | -5.36* | -5.60* | -5.68* | -5.36* | -5.36* |
| one good/weak | 0.2 | -3.66* | -3.67* | -4.05* | -4.67* | -3.67* | -3.67* |
| one good/weak | 0.3 | -2.08* | -2.08* | -3.23* | -4.21* | -2.08* | -2.09* |
| one good/weak | 0.5 | +1.34* | +1.34* | -2.29* | -2.94* | +1.34* | +1.34* |

Difference to `ROVER`, in points. A star marks an interval that excludes 0.

| Scenario | Correlation | `WeightedROVER` | `AvgConfidenceROVER` | `MaxConfidenceROVER` | `BayesROVER` | `OneCoinROVER` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| equal/all | 0.0 | -0.06* | -0.16* | -0.16* | -0.05* | -0.06* |
| equal/all | 0.1 | -0.04 | -0.15* | -0.15* | -0.03 | -0.04 |
| equal/all | 0.2 | -0.03 | -0.12* | -0.13* | -0.02 | -0.02 |
| equal/all | 0.3 | -0.02 | -0.10* | -0.09* | -0.00 | -0.02 |
| equal/all | 0.5 | -0.02 | -0.05* | -0.06* | -0.02 | -0.02 |
| one good/all | 0.0 | -0.00 | -0.19* | -0.21* | +0.00 | +0.00 |
| one good/all | 0.1 | +0.00 | -0.19* | -0.24* | +0.00 | +0.00 |
| one good/all | 0.2 | +0.00 | -0.28* | -0.32* | +0.00 | +0.00 |
| one good/all | 0.3 | -0.00 | -0.46* | -1.23* | +0.00 | +0.00 |
| one good/all | 0.5 | +0.00 | -2.14* | -2.78* | +0.00 | +0.00 |
| one good/weak | 0.0 | -0.00 | -0.19* | -0.21* | +0.00 | +0.00 |
| one good/weak | 0.1 | +0.00 | -0.23* | -0.31* | +0.00 | +0.00 |
| one good/weak | 0.2 | -0.01 | -0.39* | -1.01* | -0.01 | -0.01 |
| one good/weak | 0.3 | -0.00 | -1.15* | -2.13* | +0.00 | -0.01 |
| one good/weak | 0.5 | -0.00 | -3.64* | -4.28* | -0.00 | +0.00 |

### Weights that are learned

`WeightedROVER`, `BayesROVER` and `OneCoinROVER` differ from `ROVER` by at most 0.064 points of WER, in each of the 15 cells. The largest difference is in "equal / all" at a correlation of 0.

The development part chose 3 labels in all 75 seeds of `BayesROVER`, and in 73 of 75 seeds of `OneCoinROVER`. The other two seeds chose 100 and 500. The number of labels hardly changes the vote, so the first value of the list wins the ties.

#### Why a good source loses against two that agree

A good source cannot outvote several sources that agree. `BayesROVER` scores a word with Eq. 14 of Zhang et al. (2016). See [BayesROVER](algorithms/BayesROVER.md). Each source that gave the word adds the factor p, and each source that gave another word adds the factor (1 - p) / (k - 1).

Take one slot in "one good / weak" at a correlation of 0.5, with the accuracies that `fit` found on the development part of seed 0:

| Source | 0 | 1 | 2 | 3 | 4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Accuracy p | 0.933 | 0.831 | 0.834 | 0.834 | 0.834 |
| Log odds, log(p / (1 - p)) | 2.634 | 1.593 | 1.612 | 1.615 | 1.616 |

The sources give these words:

- Source 0 gives the word A.
- Sources 1 and 2 give the word B.
- Sources 3 and 4 give two other words.

The scores of A and B differ only in the factors of the first three sources. The labels are k = 10, the default.

```
score(A) = p0 (1-p1)/(k-1) (1-p2)/(k-1)  x common
score(B) = (1-p0)/(k-1) p1 p2            x common

score(B) / score(A) = (k-1) p1 p2 (1-p0) / (p0 (1-p1) (1-p2))
                    = 9 x 0.831 x 0.834 x 0.067 / (0.933 x 0.169 x 0.166)
                    = 9 x 1.770 = 15.9
```

The products use the accuracies of `fit` before rounding. The rounded values of the table give 9 x 1.774 = 16.0.

The word B wins. Without the factor k - 1, the ratio is still 1.77.

In log odds, 1.593 + 1.612 = 3.205 is more than 2.634. One source of 0.831 against source 0 gives 1.593 against 2.634, so the good source wins. Two sources of 0.83 that agree are enough to outvote it.

### Confidence classes

`AvgConfidenceROVER` and `MaxConfidenceROVER` win at a correlation of 0.5, where `ROVER` loses. Against the best single source, `MaxConfidenceROVER` is -2.94 points in "one good / weak", interval [-3.32, -2.56]. In this cell, both classes choose alpha 0.2 and null_conf 0.5 in all 5 seeds, so the confidence decides.

#### Why this says nothing about real systems

This is a property of the simulator. The confidence of a right word is in 0.3 to 1.0 and the confidence of a wrong word is in 0.0 to 0.7, so a high confidence is evidence for a right word. It is no evidence about real recognisers. Their confidences can be high on wrong words.

#### Shared errors with equal confidences

A shared position also shares the confidence numbers. Sources that take the shared stream of a position make the same draws. When they take the same branch, they output the same word with the same confidence. Thus most equal errors have equal confidences.

The confidence still helps, because a wrong word has a lower confidence than a right word.

## Scale against real systems

This study shows a direction. It does not show the size of the effect on real systems.

The benchmark on public speech measures two numbers for pairs of real systems (see [shared errors](benchmark.md#shared-errors)). No cell of this study has both:

| Number | Real systems | Cells of this study in that range |
| :--- | :--- | :--- |
| Joint errors against chance | 5.3 to 14.0 times the value for independent errors | one cell of "equal / all", at a correlation of 0.5, with a share of 89 % |
| Share of equal wrong outputs | 52 % to 75 % | cells with a ratio of 2.9 at most |

### Why the ratio has a limit

The ratio depends on the error rate. P(both wrong) cannot be more than the smaller of the two error rates, so the ratio cannot be more than 1 / (the larger error rate). Per reference word:

- A source of "equal" is wrong with 0.098, so its ratio is at most 10.2.
- A source with substitution 0.14 is wrong with 0.157, so a pair of them has a ratio of at most 6.4.

Real systems with a low error rate can reach a higher ratio.

## Order of the sources

`ROVER` aligns the sources one by one. The table gives the WER for the given order and the lowest and the highest WER for 10 random orders. Each reference has its own random order.

![A random order of the sources changes the WER of ROVER by at most 0.17 points in the 15 cells.](img/shared-errors-order.png)

`docs/img/plot_results.py` makes this figure from `docs/data/shared.json`.

| Scenario | Correlation | Given order | 10 random orders |
| :--- | ---: | ---: | ---: |
| equal/all | 0.0 | 0.33 | 0.27 to 0.34 |
| equal/all | 0.1 | 1.38 | 1.32 to 1.39 |
| equal/all | 0.2 | 2.52 | 2.48 to 2.53 |
| equal/all | 0.3 | 3.55 | 3.51 to 3.56 |
| equal/all | 0.5 | 5.79 | 5.75 to 5.78 |
| one good/all | 0.0 | 0.48 | 0.50 to 0.65 |
| one good/all | 0.1 | 2.12 | 2.14 to 2.27 |
| one good/all | 0.2 | 3.86 | 3.88 to 4.01 |
| one good/all | 0.3 | 5.45 | 5.44 to 5.51 |
| one good/all | 0.5 | 8.83 | 8.84 to 8.90 |
| one good/weak | 0.0 | 0.48 | 0.50 to 0.65 |
| one good/weak | 0.1 | 2.11 | 2.13 to 2.25 |
| one good/weak | 0.2 | 3.82 | 3.86 to 3.98 |
| one good/weak | 0.3 | 5.40 | 5.42 to 5.48 |
| one good/weak | 0.5 | 8.82 | 8.84 to 8.90 |

The largest difference between the lowest and the highest WER is 0.15 points, in "one good / all" at a correlation of 0 (0.50 to 0.65). See [source order](order.md).

## Limits

- The simulated errors are random words of the vocabulary. They are not words that sound alike, and they do not follow the errors of a speech model.
- There is one vocabulary of 500 words, and one length of 25 words.
- A shared position is fully shared. Two sources that take the shared stream make the same errors, with the same confidence. Real systems share some of the error, and not all of it.
- The scenarios are the only ones tested. Another number of sources, other error rates or other confidences can give another result.
- Only the main comparison was fixed before the first score. The other comparisons are exploratory. A star in a table is not corrected for the number of comparisons.
- The intervals use one group for each reference. The 5 seeds are pooled, so the references of different seeds are different groups.

## Reproduce

`python bench/shared.py` writes `docs/data/shared.json`. The run takes about 15 minutes on one core. `bench/report_shared.py` prints the tables of this page, and `docs/img/plot_results.py` draws the figures. The plots need matplotlib.

---
[← Benchmark](benchmark.md) · [Home](index.md) · [Performance →](performance.md)
