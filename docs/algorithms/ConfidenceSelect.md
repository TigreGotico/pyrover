# ConfidenceSelect

**In short.** Each source gives a text and says how sure it is of each word. The class gives back the text that its own source is most sure of, on average. It does not compare the texts with each other.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import ConfidenceSelect, Hypothesis, Token

a = Hypothesis.of([Token("turn", conf=0.9), Token("on", conf=0.5)])
b = Hypothesis.of([Token("turn", conf=0.8), Token("off", conf=0.8)])
selection = ConfidenceSelect().combine([a, b])
print(selection.text, selection.index, selection.scores)
# turn off 1 (0.7, 0.8)
```

The second text is surer on average (0.8 against 0.7), so it wins. Plain `ROVER()` does not read the confidence by default, and gives "turn on" here, because a tie goes to the first source.

## When to use it

- Use it when your sources give confidences that you can trust, on one scale.
- Do not use it when your sources give no confidence (use [MBRSelect](MBRSelect.md)).
- Do not use it when you want the sources to correct each other word by word (use [ROVER](ROVER.md)).

**Label: special case.** In a simulation with equal sources and informative confidences, `ConfidenceSelect` had lower error than the best source, but it had 6.9 to 9.8 points more errors than `ROVER` in all three scenarios, and 3.2 points more than the best source with one good source (exploratory) ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). A confidence is a number that says how sure the source is of a token.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `default_conf` | `None` | The confidence of a token without `conf`. With `None`, such a token raises `ValueError` that names the source. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

## Algorithm

`ConfidenceSelect` returns the source with the highest mean token confidence times its weight. It reads the confidences that the recognisers give and does not compare the sources with each other.

### What the source says

Preiß (2022), section 4.3.3, printed p. 16, MaxProb: "the base learner prediction with the highest confidence score is simply returned at the end."

A prediction of the thesis has one confidence score. pyrover has one confidence for each token, so it takes their mean. The mean and the weight are additions of pyrover. With one token in each source and no weights, the score is that of the thesis.

### The score

```
score(W) = (sum of conf(t) over the tokens t of W / number of tokens of W) * weight(W)
```

The source with the highest score is the output.

- A token without `conf` takes `default_conf`.
- A source with no tokens has the score 0.0.
- Scores within 1e-12 of the highest are tied, so weights below about 1e-12 can tie sources that differ.
- Ties go to the higher weight, then to the first source in the order of the caller.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `ConfidenceSelect` against the best source in the rows "equal error rates". All other rows and comparisons are exploratory.

### What the data favours

- The generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the data favours the classes that read confidences over `ROVER`.
- In the table of equal error rates the sources are equal, so `ConfidenceSelect` against the best source is favoured by construction.

### The numbers

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| equal error rates | `ConfidenceSelect` | word error rate | 9.48 [9.34, 9.63] | +6.944 [+6.827, +7.076] to `ROVER` | -2.361 [-2.526, -2.194] |
| equal error rates | `ROVER` | word error rate | 2.54 [2.44, 2.63] | - | -9.305 [-9.456, -9.154] |
| equal error rates | best source | word error rate | 11.84 [11.68, 11.98] | +9.305 [+9.154, +9.456] to `ROVER` | - |
| one good source | `ConfidenceSelect` | word error rate | 10.90 [10.68, 11.09] | +7.075 [+6.902, +7.237] to `ROVER` | +3.227 [+3.026, +3.418] |
| one good source | `ROVER` | word error rate | 3.82 [3.71, 3.94] | - | -3.848 [-4.003, -3.691] |
| one good source | best source | word error rate | 7.67 [7.47, 7.87] | +3.848 [+3.691, +4.003] to `ROVER` | - |
| two noise sources | `ConfidenceSelect` | word error rate | 13.29 [13.06, 13.50] | +9.786 [+9.630, +9.943] to `ROVER` | -2.450 [-2.681, -2.218] |
| two noise sources | `ROVER` | word error rate | 3.50 [3.38, 3.63] | - | -12.236 [-12.442, -12.035] |
| two noise sources | best source | word error rate | 15.74 [15.51, 15.97] | +12.236 [+12.035, +12.442] to `ROVER` | - |

On simulated data, `ConfidenceSelect` had 2.361 points fewer errors than the best source [-2.526, -2.194], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `ConfidenceSelect` is lower. This is a main comparison of the planned runs.

With one good source, on simulated data, `ConfidenceSelect` had 3.227 points more errors than the best source [+3.026, +3.418]. This comparison is exploratory.

## Limits

- A short source with one sure word beats a long source with some doubtful words. The score does not use the length.
- The confidences of different recognisers can have different scales. Use the weights to correct for it.
- The measurements of this class are on simulated data only.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 16 (PDF p. 30). The mean over the tokens and the weight are original to pyrover. The AvgProb of the thesis is [WeightedAverageSelect](WeightedAverageSelect.md). See [sources](../sources.md).

---
[← MBRSelect](MBRSelect.md) · [Home](../index.md) · [WeightedWordVote →](WeightedWordVote.md)
