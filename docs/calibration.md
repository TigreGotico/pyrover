# Calibration of word confidences

**In short.** Some recognisers say how sure they are of each word, but that number is often wrong. pyrover can learn from texts with known correct answers how to correct the number. You need this only for the classes that read this number. You do not need this page to use ROVER.

New to this? Read [Use confidences](guide/confidence.md) first.

## A first example

```python
from pyrover import Calibrate, Hypothesis, Token
from pyrover.calibrate import HistogramBinning

said = Hypothesis((Token("red", conf=0.9), Token("cap", conf=0.9)))
fitted = Calibrate(HistogramBinning(1)).fit([[said]], ["red cup"])
print([token.conf for token in fitted.apply([said])[0].tokens])  # [0.5, 0.5]
```

The source was 90 % sure of each word, but one word of the two is right. After the fit, its number is 0.5.

## Common tasks

- I want to correct the confidences of my sources -> [Calibrate](#calibrate)
- I want to see a longer example -> [Example](#example)
- I want to copy confidences to the output of another decoder -> [Carry](#carry)
- I want to measure how good the confidences are -> [Measures](#measures)
- I want to choose a method -> [Methods](#methods)
- I want to know the limits -> [Limits](#limits)

## Why calibrate

`AvgConfidenceROVER`, `MaxConfidenceROVER` and `SCTKROVER` read `conf` as the probability that a word is right. A recogniser seldom gives that: its scores can be too high, too low or only a rank. `Calibrate` maps the confidences of each source to probabilities, with a development set that has references. Two measures, `pyrover.calibrate.nce` and `pyrover.calibrate.ece`, show how good the confidences are.

## Labels

A label says if a word is right. `pyrover.calibrate.word_labels(reference, hypothesis)` gives one label for each word of the hypothesis:

| Word | Label |
| :--- | :--- |
| The alignment of `pyrover.metrics.alignment` pairs it with an equal reference word | 1 |
| A substitution or an insertion | 0 |
| A deletion | No label, because it has no hypothesis word |

The comparison is on token values. The arguments can be strings (cut by `tokenizer`), a `Hypothesis`, or a sequence of tokens or values.

## Measures

### NCE

`nce(confidences, labels)` is the normalised cross entropy of the NIST sclite program (function `compute_SCORE_nce`), in bits:

```
NCE  = (H(C) + sum over hits of log2(c) + sum over errors of log2(1 - c)) / H(C)
H(C) = -(n log2(p) + (N - n) log2(1 - p))
```

`N` is the number of hypothesis words, `n` the number of hits and `p = n / N`. A hit is a label of 1. An error is a substitution or an insertion. NCE is 1 for a perfect confidence, 0 for the constant `p`, and below 0 for a confidence that is worse than that constant.

- The sclite program divides the whole sum by `H(C)`, and pyrover follows the program. The program and Eq. 1 to 3 of Siu et al. agree with each other: `(H(C) - H(C|X)) / H(C)`.
- The equation in the sclite manual closes its brace before `/H_max`, so that, as printed, only the sum is divided.
- A confidence is clamped to 0.0000001 to 0.9999999 before the logarithm, as in the program.
- When `n = 0` or `n = N`, `H(C)` is 0 and the program divides by 0. pyrover returns `None`.
- The program only counts a confidence outside 0 to 1 and prints a warning. pyrover raises `ValueError`.

### ECE

`ece(confidences, labels, bins=15)` is the expected calibration error of Guo et al. (Eq. 3):

```
ECE = sum over m of |B_m| / n * |acc(B_m) - conf(B_m)|
```

The bin `B_m` holds the words with a confidence in `((m - 1) / M, m / M]`. For a word confidence, `acc(B_m)` is the share of hits in the bin and `conf(B_m)` is the mean confidence. Naeini et al. give the same measure with the share of positive words.

- The default `M = 15` is the value of Table 1 of Guo et al. Naeini et al. use `K = 10`.
- The edge of a bin is the float `m / M`, so `0.1` is in the first of ten bins.
- A confidence of exactly 0 is in no interval of Guo et al.; pyrover puts it in the first bin.

## Methods

Each method is a class. An object of it is a calibrator: `fit(confidences, labels)` fits it and returns it, and a call with one confidence gives the calibrated confidence.

### Histogram binning

Histogram binning puts words with similar confidences in one group, and gives each of them the share of hits of the group. `pyrover.calibrate.HistogramBinning(bins=10)` follows section 2.5 of Zadrozny and Elkan, who use `b = 10`.

**The fit.** The words are sorted by confidence and cut into `bins` groups of nearly equal size: the sizes differ by at most 1, and the first groups take the extra words. With fewer words than bins, each bin holds one word. The calibrator stores the largest confidence of each group (`boundaries`) and its share of hits (`shares`).

**A call.** A confidence goes to the first group whose boundary is at least the confidence, and a larger one goes to the last group. The result is the share of hits of that group.

**Equal confidences.** They are always in one group, because a bin is a range of scores. A cut inside a run of equal confidences moves to the end of the run, and a group that is then empty is dropped. So there can be fewer groups than `bins`, and the result does not depend on the order of the words.

### Platt scaling

Platt scaling fits a smooth curve from the confidence to the probability of a hit. `pyrover.calibrate.PlattScaling(on="logit")` fits `P(1) = 1 / (1 + exp(A f + B))`.

- The fit is the regularised maximum likelihood problem of Lin, Lin and Weng (Eq. 1 and 2), with the targets `(N+ + 1) / (N+ + 2)` for a hit and `1 / (N- + 2)` for an error.
- The solver is their Algorithm 1: Newton's method with a backtracking line search, as in their pseudo code. pyrover stops when both gradient components are below 1e-10, and the paper stops at 1e-5.
- `history` holds the objective after each accepted step.

The feature `f` is the choice of pyrover:

- With `on="logit"`, `f = log(c / (1 - c))` with `c` clamped as in sclite, so `A = -1` and `B = 0` leave a calibrated confidence as it is.
- With `on="conf"`, `f = c`.

The primary paper of Platt was not read. The form of the sigmoid and the targets come from the note of Lin, Lin and Weng.

Isotonic regression is not built.

## Calibrate

`Calibrate(calibrator=None)` fits one calibrator for each source. `calibrator` is one of these objects:

- `HistogramBinning(bins)`. `None` stands for `HistogramBinning()`, with 10 bins.
- `PlattScaling(on)`.
- An object of the caller with `fit(confidences, labels)` that returns the fitted calibrator, and a call that takes one confidence.

A name such as `"platt"` or a class raises `TypeError`. Each source gets a deep copy of `calibrator`, and `fit` leaves the given object as it is. `calibrators` holds the fitted copies in the order of the sources.

### `fit(hyps_list, references, *, tokenizer=str.split)`

`hyps_list[j]` holds the sources of item `j`, `references[j]` is its reference. Every item must have the same number of sources.

The calibrator of source `i` is fitted on the tokens of the sources at index `i` that have `conf`. A source with no confidence gets no calibrator (`None`).

### `apply(hyps)`

Returns new hypotheses with the calibrated `conf`. A token without `conf` and a source without calibrator stay as they are. The number of sources must equal the number at fit, else `ValueError`.

### `report`

Holds, for each source, `n`, `nce_before`, `nce_after`, `ece_before` and `ece_after`, or `None`. The numbers come from the data of `fit`, so they are in-sample.

## Carry

A decoder with a language model often gives no word confidences, while the plain output of the same model has them. `carry(source, target, *, default=0.0)` copies the confidences of `source` onto `target`.

- `source` and `target` are anything that `Hypothesis.of` takes. `source` gives the confidences. A plain value has no confidence, so a carried token gets `None`.
- A token of `target` that aligns to a token of `source` with an equal value takes its `conf`. `pyrover.metrics.alignment` aligns the token values, with `source` as the reference.
- Every other token of `target` gets `default`, a number in 0 to 1 or `None`. Any other `default` raises `ValueError`.
- The tokens keep their value, start, end and meta. Only `conf` changes. The result has the source name and weight of `target` when `target` is a `Hypothesis`, else those of `source`.

```python
from pyrover import Hypothesis, Token
from pyrover.calibrate import carry

plain = Hypothesis((Token("red", conf=0.9), Token("fox", conf=0.6), Token("runs", conf=0.8)))
lm = carry(plain, "red box runs far")
print([(t.value, t.conf) for t in lm.tokens])
# [('red', 0.9), ('box', 0.0), ('runs', 0.8), ('far', 0.0)]
```

`Calibrate` can then learn from the result: with histogram binning, equal values stay in one bin, so the words that the language model changed get one hit rate.

### Which words are paired

`alignment` takes the path with the lowest cost, then the path with the most hits. Remaining ties go back from the end of both sequences, and prefer a pair, then a deletion, then an insertion. Three cases:

| `source` | `target` | Result |
| :--- | :--- | :--- |
| "a b" | "b a" | The path with one hit matches "a", so the "b" of `target` gets `default` |
| "a a" | "a" | The word of `target` aligns to the last "a" of `source` |
| "a" | "a a" | The last "a" of `target` aligns to it, and the first gets `default` |

### Limits of `carry`

- The default value is one shared bin. All changed words get the same calibrated value.
- Only equal words carry. A changed word never takes the confidence of the word that it replaced.
- A word that is in both outputs can still get `default` when the alignment does not pair it: for `source` "a a b" and `target` "a b a", the "b" of `target` gets `default`.
- The times of `target` are not changed.

## Example

```python
from pyrover import Calibrate, Hypothesis, Token
from pyrover.calibrate import HistogramBinning

def source(words, confs):
    return Hypothesis(tuple(Token(w, conf=c) for w, c in zip(words.split(), confs)))

# One source that is too sure: it gives 0.9 to every word, and 15 of its 20 words are right.
references = ["a b c d e"] * 4
hyps = [
    [source("a b c d e", [0.9] * 5)],
    [source("a b x d y", [0.9] * 5)],
    [source("a x c d e", [0.9] * 5)],
    [source("z b x d e", [0.9] * 5)],
]
calibrate = Calibrate(HistogramBinning(1)).fit(hyps, references)
print(calibrate.report[0])
# {'n': 20, 'nce_before': -0.164..., 'nce_after': 0.0, 'ece_before': 0.15, 'ece_after': 0.0}
print([t.conf for t in calibrate.apply(hyps[1])[0].tokens])  # [0.75, 0.75, 0.75, 0.75, 0.75]
```

## Simulation

Both methods give the simulated sources a lower ECE and a higher NCE. These two measures have no intervals. The simulation has two parts: the measures of the confidences, then the vote.

### Measures of the confidences

The numbers come from `pyrover.sim`: 30 words in the vocabulary, references of 20 words, three sources.

- The first source has the `informative` confidence cubed, so it is too low.
- The second and third source have the `informative` and `overlap` confidence of `Channel`.

The calibrators are fitted on 150 items and applied to 150 other items (about 3000 words for each source). `bench/calibration.py` writes the numbers to `docs/data/calibration.json` and prints the tables. The generator is in `bench/calibration.py`.

![Both methods give each source a lower ECE and a higher NCE on held-out items. The ECE of the cubed source goes from 0.379 to 0.007 with the histogram. The values have no intervals.](img/calibration-scores.png)

`docs/img/plot_results.py` makes this figure from `docs/data/calibration.json`.

| Source | Method | ECE raw | ECE calibrated | NCE raw | NCE calibrated |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 0 (cubed) | histogram | 0.3794 | 0.0071 | -0.3044 | 0.8091 |
| 0 (cubed) | Platt, logit | 0.3794 | 0.0268 | -0.3044 | 0.8352 |
| 1 (informative) | histogram | 0.2151 | 0.0037 | 0.4693 | 0.8079 |
| 1 (informative) | Platt, logit | 0.2151 | 0.0274 | 0.4693 | 0.7937 |
| 2 (overlap) | histogram | 0.1863 | 0.0107 | 0.1429 | 0.3409 |
| 2 (overlap) | Platt, logit | 0.1863 | 0.0696 | 0.1429 | 0.2943 |

### The vote

`AvgConfidenceROVER(alpha=0.2, null_conf=0.8)` then combines the three sources of 100 held-out items, with the raw and with the histogram-calibrated confidences. For each of five seeds, the calibrators are fitted on 150 items.

`delta` is the WER of the raw run minus the WER of the calibrated run, with the 95 % paired bootstrap interval of `paired_bootstrap` (B = 500, alpha = 0.025).

![The raw confidences give a WER that is 5.15 to 6.30 points higher than the calibrated ones. Every 95 % interval is above 0.](img/calibration-vote.png)

`docs/img/plot_results.py` makes this figure from `docs/data/calibration.json`.

| Seed | WER raw | WER calibrated | delta | Interval |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 0.1060 | 0.0430 | +0.0630 | [+0.0515, +0.0750] |
| 2 | 0.1045 | 0.0475 | +0.0570 | [+0.0440, +0.0715] |
| 3 | 0.0940 | 0.0425 | +0.0515 | [+0.0400, +0.0620] |
| 4 | 0.1060 | 0.0490 | +0.0570 | [+0.0460, +0.0665] |
| 5 | 0.1070 | 0.0475 | +0.0595 | [+0.0490, +0.0720] |

The calibrated vote wins in all five seeds. The gain is large because the simulated source 0 is miscalibrated by design. The table shows that the method works when a source is miscalibrated. It gives no gain to expect on real recognisers.

## Limits

- Each source needs references. `Calibrate` does not learn without them.
- `report` is in-sample. For a fair measure, fit on one set and call `nce` and `ece` on another.
- A calibrator maps the confidence of one source and does not see the word. A source that is wrong on a kind of word with a high confidence stays wrong there.
- Histogram binning gives a step function, so two confidences in the same bin become equal.
- Platt scaling keeps the order of the confidences when `A` is below 0 and reverses it when `A` is above 0. It gives one value to all confidences when `A` is 0 (for example when all training words are hits).
- Isotonic regression is not built.

See [sources](sources.md) for `siu1997`, `sctk_sclite_nce`, `guo2017`, `naeini2015`, `zadrozny2001` and `lin2007`.

---
[← Chunks](chunks.md) · [Home](index.md) · [Cross-scoring →](cross-scoring.md)
