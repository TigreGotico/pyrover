# WeightedCharVote

**In short.** `WeightedCharVote` is `CharVote` with a ranking: the best source gets the most points and the worst gets one. At each place, the letter with most points wins, and a tie goes to the letter of the best source. `CharVote` votes letter by letter and lines nothing up.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import CharVote, WeightedCharVote

texts = ["ax", "by", "by", "ay"]
print(WeightedCharVote([0, 1, 2, 3])(texts))    # ay
print(WeightedCharVote([1, 0, 2, 3])(texts))    # by
```

The list is the ranking: the positions of the sources, the best one first (`0` is the first text). The same four texts give two results, because the ranking decides which letter wins the first place. Plain `ROVER` votes on whole words and gives `by`.

## When to use it

- Use it when you study or reproduce the method of the paper, with texts of equal length and at least four ranked sources.
- Do not use it when you have three sources: the result is always the text of the best one.
- Do not use it when you want few errors on text: a letter that is missing moves all later ones (use [CharROVER](CharROVER.md)).

**Label: alternative.** Higher error (simulation): In a simulation, `WeightedCharVote` had higher error than `CharVote()` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A ranking is the order of the sources from best to worst. Other words are in the [glossary](../concepts.md#glossary).

`WeightedCharVote` is the vote of [CharVote](CharVote.md) with the points of [WeightedWordVote](WeightedWordVote.md). The best of k sources gives k points to each of its characters, the second gives k - 1, and the last gives 1.

## About the example

- **First ranking, position 1.** `a` has 4 + 1 = 5 points and `b` has 3 + 2 = 5. The tie goes to the best source, which has `a`.
- **First ranking, position 2.** `y` has 6 points and `x` has 4.
- **Second ranking.** `b` has 4 + 2 = 6 points.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `ranking` | `None` | The indexes of the sources in the list of the caller, the best source first. Each index from 0 to k - 1 occurs once, else `ValueError`. With `None`, call `fit` before `combine`. |
| `normalizer` | `None` | As in `CharVote`. It also applies to the references of `fit`. |

- Every item must have k sources in the same order, else `ValueError`.
- The class takes no `weights`: "the points of the ranking are the weights".
- The result is a `Selection`, as in [CharVote](CharVote.md#result), and the `weight` of each source is its points.

## Algorithm

Preiß (2022), section 4.3.3, printed p. 16: "First the predicitons of the base learner are brought to the same length like in the Charvoting with the appending of blanks. Then, for each position of the character level, the weighted voting just described takes place. At the end, any exceeding blanks are shortened." ("predicitons" is printed so.)

In plain text, with `text'` and the last step of [CharVote](CharVote.md#algorithm):

```
points(W) = k - (place of source W in the ranking, from 0)
out[i]    = the character with the largest sum of points(W) over the sources W that have it at position i of text'
```

A tie goes to the character of the best source among the tied ones, as in [WeightedWordVote](WeightedWordVote.md#ties).

`fit(hyps_list, references)` makes the ranking with the rule of [WeightedWordVote](WeightedWordVote.md#the-ranking): the number of items where the whole text equals the reference. The comparison is without the blanks at the end, because the vote cuts them.

## Measurement

On the six Italian speech sets of the [benchmark](../benchmark.md), the development part chooses the number of sources. WER in percent on the test part, differences in points. The development part also makes the ranking.

| Set | Sources | WER | Difference to the best single system, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | 4.01 | +0.00 [+0.00, +0.00] | +0.82 [+0.70, +0.94] |
| FLEURS | 3 | 2.12 | +0.00 [+0.00, +0.00] | +0.59 [+0.34, +0.85] |
| MINDS-14 | 3 | 11.06 | +0.00 [+0.00, +0.00] | +0.91 [+0.52, +1.31] |
| MLS | 3 | 10.26 | +0.00 [+0.00, +0.00] | +1.29 [+0.75, +1.95] |
| mTEDx | 3 | 9.39 | +0.00 [+0.00, +0.00] | +0.33 [+0.11, +0.48] |
| VoxPopuli | 3 | 16.30 | +0.00 [+0.00, +0.00] | +0.87 [+0.24, +1.51] |

The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks.

The development part chose 3 sources on every set. With 3 sources the class gives the text of the best one, so the vote gains nothing. Its error against `ROVER()` is higher on every set. These comparisons are exploratory.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparisons of this section are `WeightedCharVote` against `CharVote` in the rows "single words, independent errors", and `CharVote` against `CharROVER` in the rows "single words, independent errors". All other rows and comparisons are exploratory.

The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data favours the classes that align, such as `CharROVER`.

In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does.

The engines are in the order of their nominal error rates, the best one first. `CharVote` gives a tie to the first source, so it gives ties to the best engine without a development choice.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `WeightedCharVote` | character error rate | 1.43 [1.36, 1.50] | +0.687 [+0.641, +0.733] to `ROVER` | -3.451 [-3.619, -3.312] |
| single words, independent errors | `CharVote` | character error rate | 0.91 [0.85, 0.98] | +0.171 [+0.134, +0.213] to `ROVER` | -3.966 [-4.141, -3.817] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `WeightedCharVote` | character error rate | 2.08 [2.00, 2.16] | +0.586 [+0.539, +0.631] to `ROVER` | -2.691 [-2.771, -2.609] |
| single words, shared confusion | `CharVote` | character error rate | 1.59 [1.52, 1.67] | +0.100 [+0.070, +0.127] to `ROVER` | -3.177 [-3.247, -3.103] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |
| lines, independent errors | `WeightedCharVote` | character error rate | 3.41 [3.29, 3.54] | +2.786 [+2.665, +2.911] to `ROVER` | -0.894 [-1.007, -0.783] |
| lines, independent errors | `CharVote` | character error rate | 2.94 [2.84, 3.04] | +2.316 [+2.216, +2.420] to `ROVER` | -1.364 [-1.475, -1.252] |
| lines, independent errors | best source | character error rate | 4.31 [4.23, 4.38] | +3.680 [+3.606, +3.756] to `ROVER` | - |
| lines, shared confusion | `WeightedCharVote` | character error rate | 3.86 [3.72, 4.00] | +2.607 [+2.490, +2.728] to `ROVER` | -0.412 [-0.494, -0.329] |
| lines, shared confusion | `CharVote` | character error rate | 3.24 [3.10, 3.37] | +1.984 [+1.870, +2.112] to `ROVER` | -1.035 [-1.139, -0.942] |
| lines, shared confusion | best source | character error rate | 4.27 [4.14, 4.41] | +3.019 [+2.902, +3.149] to `ROVER` | - |

On simulated data, `WeightedCharVote` had 0.516 points more errors than `CharVote()` [+0.477, +0.551], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `WeightedCharVote` is higher. This is a main comparison of the planned runs.

## Limits

- The thesis compares its methods on two sets of handwriting, and concludes (printed p. 36): "it became clear that Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".
- With three sources, the output is always the text of the best source, without the blanks at its end. The other two have 2 + 1 = 3 points at most, which is a tie with the 3 points of the best source.
- Use at least four sources.
- The limits of [CharVote](CharVote.md#limits) apply: there is no alignment.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 16 (PDF p. 30), and section 6.2.4, printed p. 36 (PDF p. 50). See [sources](../sources.md).

---
[← CharVote](CharVote.md) · [Home](../index.md) · [TwoLevelROVER →](TwoLevelROVER.md)
