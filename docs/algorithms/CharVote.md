# CharVote

**In short.** `CharVote` compares several texts place by place: first letter with first letter, second with second. At each place the most common letter wins. It does not line the texts up first.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import CharVote

print(CharVote()(["118", "116", "716"]))           # 116
print(CharVote()(["cot", "cap", "bat"]))           # cat
print(CharVote()(["the road", "he road", "th road"]))
```

```text
116
cat
th road
```

In the first line, `116` wins, while plain `ROVER` sees three different words and takes the first, `118`. In the third line, a missing letter moves the later letters, and the result is `th road`.

## When to use it

- Use it when the texts are very short and have the same length, such as numbers or single words.
- Do not use it when you have sentences: one missing letter spoils the rest (use [CharROVER](CharROVER.md), or [ROVER](ROVER.md) for words).

**Label: alternative.** Higher error (simulation): In a simulation, `CharVote` had higher error than `CharROVER()` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A code point is one character as the computer stores it. Other words are in the [glossary](../concepts.md#glossary).

`CharVote` votes on each character position of the texts. There is no alignment: position i of one text votes with position i of every other text. Each source has one vote.

## About the example

In the second line, no source has the output. In the third line, a missing character moves all the later ones to another position.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `normalizer` | `None` | A function from a `Token` to a `Token`. It gets one character at a time. |

The class sets its own tokenizer and detokenizer: giving one raises `TypeError`. It takes no `weights`: "each source has one vote". The weight of a `Hypothesis` has no effect. For votes with points, use [WeightedCharVote](WeightedCharVote.md).

A `Hypothesis` of words gives the characters of its words, with one blank between two words. The output has no confidences and no times.

## Algorithm

The rule is that of Preiß (2022), section 4.3.3, printed p. 15:

- "In the implementation, all predictions are first brought to the same length by appending spaces."
- "Now for each position i it is checked which letter was predicted the most. This letter is then at position i of the output. Therefore a voting takes place for each position of the character level."
- "Finally, the excess blanks are truncated."

In plain text:

```
n        = the length of the longest text
text'(W) = text(W), with blanks at the end up to length n
out[i]   = the character that most sources have at position i of text'
output   = out without the blanks at its end
```

A blank that fills a short text and a space of a text are the same character. A character is one Unicode code point.

### Ties

The thesis (p. 15) says of a tie: "the first found maximum is then chosen as the output. This is also the case for the other methods." pyrover searches in the order of the caller, so a tie goes to the character of the first source among the tied ones.

## Result

A `Selection` with `index` `None` and `scores` `()`, because the vote makes the output. `score` is the share of the votes that the winners have, over all positions. It is 1.0 when all texts are equal.

## Measurement

`CharVote` had more errors than `ROVER()` on every set of sentences (exploratory). Do not use it for sentences.

### Italian speech

On the six Italian speech sets of the [benchmark](../benchmark.md), the development part chooses the number of sources. WER in percent on the test part, differences in points.

| Set | Sources | WER | Sources of `ROVER()` | `ROVER()` WER | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | 4.23 | 13 | 3.19 | +1.05 [+0.91, +1.19] |
| FLEURS | 3 | 2.81 | 5 | 1.53 | +1.28 [+0.77, +1.84] |
| MINDS-14 | 3 | 17.24 | 3 | 10.15 | +7.09 [+5.46, +8.76] |
| MLS | 3 | 13.65 | 9 | 8.97 | +4.68 [+2.60, +7.10] |
| mTEDx | 3 | 11.62 | 3 | 9.05 | +2.57 [+0.94, +3.83] |
| VoxPopuli | 3 | 27.91 | 3 | 15.43 | +12.48 [+10.39, +14.73] |

The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks.

### Crowd transcripts

On CrowdSpeech, each recording has the answers of seven workers. The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other. The group of an interval is a block of 100 consecutive recording numbers, not a speaker. The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `CharVote` | exploratory | default | 42.35 | 51.85 | 47.09 [44.73, 49.40] | +37.64 [+35.97, +39.25] |

The class has more errors than `ROVER()` on every set, with every interval above 0: from +1.05 points on Common Voice to +12.48 on VoxPopuli, and +37.64 on crowd transcripts. These comparisons are exploratory.

## Run on simulated data

`bench/simulations.py` compares six classes on simulated data:

| Classes | Data |
| :--- | :--- |
| `CharVote` and `WeightedCharVote` | The OCR engines of `bench/ocr.py` |
| [SCTKROVER](SCTKROVER.md), [ConfidenceSelect](ConfidenceSelect.md) and [MaxPosteriorCombination](MaxPosteriorCombination.md) | The sources of `bench/shared.py --system-weights` at correlation 0.2 |
| [IntervalVote](IntervalVote.md) | The intervals of the tests |

No public data was found for these six inputs. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

```bash
uv pip install -e .
python bench/simulations.py --work WORK --jobs 2
```

### Seeds and choices

Each table has 20 seeds. A seed is the group of the intervals and of the test. Each test seed has its own development seed, and every choice sees the development seed only:

- the rank of the sources,
- the best source,
- `alpha` and `null_conf` of the confidence classes.

The result file holds the chosen values of each seed and, for each parameter, the number of seeds with a value at an edge of its grid.

### Main comparisons

The main comparisons are:

| Class | Against | Table |
| :--- | :--- | :--- |
| `CharVote` | `CharROVER` | single words, independent errors, character error rate |
| `WeightedCharVote` | `CharVote` | the same |
| `IntervalVote` | the best source of the development seed | intervals, interval error |
| `SCTKROVER(method="avgconf")` | `AvgConfidenceROVER` | sources with equal error rates, word error rate |
| `ConfidenceSelect` | the best source of the development seed | the same |
| `MaxPosteriorCombination` | `ConfusionNetworkCombination` | the same sources with posteriors, word error rate |

### The posteriors

Each bin has two words: the word of the source with 0.5 + c / 2, where c is its confidence, and one other word with 0.5 - c / 2.

The form is a choice of this study. The best word of each bin is the word of the source, and the size of the difference depends on the form.

In a bin with a wrong word, the other word is the right one in half of the cases, and in separate tables in none or all of them. The right word of a token is the reference word that the minimum-edit alignment gives it. An inserted token has none.

### Which class the data favours

The simulations are not equally fair to each class:

- `CharVote` against `CharROVER` favours `CharROVER`. The engines delete and insert characters, and `CharVote` has no alignment. Single words are the mildest case for `CharVote`, and the thesis of the class uses them.
- The engines are in the order of their nominal error rates, the best one first. `CharVote` gives a tie to the first source, so it gives ties to the best engine without a development choice.
- `IntervalVote` against the best source is favoured by construction. The five sources have one quality and independent errors, so the best source is a draw between equals.
- `ConfidenceSelect` against the best source is favoured by construction. The sources are equal, and the generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the class cannot lose on average.

### Other rows and the script

The rows `SCTKROVER meth1` and `AvgConfidenceROVER` are equal by definition, and so are `SCTKROVER maxconf` and `MaxConfidenceROVER`.

The script also adds `MultiAnchorDOVER` and `GlobalMappingDOVER` to the labellings of `bench/generators.py` with other label names, and `MemoryBasedROVER` to its taggers. These rows are exploratory.

The script first checks that the generators give the numbers that `docs/data` holds for them. It writes `docs/data/simulations.json`. `WORK` keeps the result of each seed, so a second start continues the run. `--dry` runs the script with 2 seeds, which no run uses, and few items.

### Result

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

The main comparison of this section is `CharVote` against `CharROVER` in the rows "single words, independent errors". All other rows and comparisons are exploratory.

The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data favours the classes that align, such as `CharROVER`.

In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `CharVote` | character error rate | 0.91 [0.85, 0.98] | +0.171 [+0.134, +0.213] to `ROVER` | -3.966 [-4.141, -3.817] |
| single words, independent errors | `CharROVER` | character error rate | 0.74 [0.70, 0.79] | +0.000 [+0.000, +0.000] to `ROVER` | -4.138 [-4.331, -3.977] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `CharVote` | character error rate | 1.59 [1.52, 1.67] | +0.100 [+0.070, +0.127] to `ROVER` | -3.177 [-3.247, -3.103] |
| single words, shared confusion | `CharROVER` | character error rate | 1.49 [1.43, 1.56] | +0.000 [+0.000, +0.000] to `ROVER` | -3.277 [-3.341, -3.211] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |
| lines, independent errors | `CharVote` | character error rate | 2.94 [2.84, 3.04] | +2.316 [+2.216, +2.420] to `ROVER` | -1.364 [-1.475, -1.252] |
| lines, independent errors | `CharROVER` | character error rate | 0.63 [0.59, 0.66] | +0.000 [+0.000, +0.000] to `ROVER` | -3.680 [-3.756, -3.606] |
| lines, independent errors | best source | character error rate | 4.31 [4.23, 4.38] | +3.680 [+3.606, +3.756] to `ROVER` | - |
| lines, shared confusion | `CharVote` | character error rate | 3.24 [3.10, 3.37] | +1.984 [+1.870, +2.112] to `ROVER` | -1.035 [-1.139, -0.942] |
| lines, shared confusion | `CharROVER` | character error rate | 1.25 [1.19, 1.31] | +0.000 [+0.000, +0.000] to `ROVER` | -3.019 [-3.149, -2.902] |
| lines, shared confusion | best source | character error rate | 4.27 [4.14, 4.41] | +3.019 [+2.902, +3.149] to `ROVER` | - |

On simulated data, `CharVote` had 0.171 points more errors than `CharROVER()` [+0.134, +0.213], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `CharVote` is higher. This is a main comparison of the planned runs.

![Lowest character error rate by point value on simulated data: CharROVER on single words, independent, CharROVER on single words, shared, CharROVER on lines, independent and CharROVER on lines, shared.](../img/sim-characters.png)

`docs/img/plot_results.py` makes this figure from `docs/data/simulations.json`.

## Limits

- The thesis compares its methods on two sets of handwriting, and concludes (printed p. 36): "it became clear that Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".
- One missing or added character moves the rest of a text. [CharROVER](CharROVER.md) aligns the characters first, and gives "the road" in the last line of the example.
- A letter with a combining mark can be one code point (NFC) or two (NFD). Texts in the two forms do not have the same positions. Bring all texts to one form first, for example with `unicodedata.normalize("NFC", text)`.
- A `normalizer` cannot bring the texts to one form, because it gets one character at a time.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 15 (PDF p. 29), and section 6.2.4, printed p. 36 (PDF p. 50). See [sources](../sources.md).

---
[← ISRIVote](ISRIVote.md) · [Home](../index.md) · [WeightedCharVote →](WeightedCharVote.md)
