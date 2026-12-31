# OCR

**In short.** OCR is software that reads text from a picture of a page. If you have three or more such programs, pyrover can combine what they read, so that one program's mistake is outvoted by the others. With two programs, the first one wins each difference. This page is for people who digitise documents.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import CharROVER

lines = ["the 1ong road", "the long r0ad", "the long road"]
print(CharROVER()(lines))     # the long road
```

Three programs read the same line. Each letter is voted on, so the wrong `1` and `0` lose.

## Common tasks

- Words that differ in a few letters: [CharROVER and ISRIVote](#charrover-and-isrivote) or [TwoLevelROVER](#twolevelrover).
- You know which program is best: [Rank weights](#rank-weights).
- You have lines with the correct text: [NaiveBayesROVER](#naivebayesrover).
- Your program writes hOCR or ALTO files: [Reading OCR files](#reading-ocr-files).

## How it works

Several engines make different errors on the same line. This page shows how to combine their strings with pyrover. The page has one recipe for each case, and a simulation with invented data.

`read_hocr` and `pyrover.io.read_alto` read the files of an engine (see [Reading OCR files](#reading-ocr-files)). The caller can also give each engine output as a string or as a list of tokens.

## Characters as tokens

A character vote needs one token for each character. Two settings make that for any class:

```python
from pyrover import ROVER

rover = ROVER(tokenizer=list, detokenizer="".join)
```

The engine aligns the strings character by character, then votes in each slot (one position of the aligned texts, see the [glossary](../concepts.md#glossary)). The space is a character like any other. A source that is a list of tokens needs no tokenizer.

The winner of a slot can be a character that is not in the word of any engine, so the output word can be a word that no engine wrote.

A word with a confidence gives that confidence to each of its characters in `CharROVER`. See [CharROVER](../algorithms/CharROVER.md).

## CharROVER and ISRIVote

Both classes set the tokenizer and the detokenizer themselves.

- `CharROVER` is `ROVER` on characters. Any voter works.
- `ISRIVote` is the region vote of the ISRI `vote` program. Inside a region of disagreement, the sources vote round by round from the left. See [ISRIVote](../algorithms/ISRIVote.md).

```python
from pyrover import CharROVER, ISRIVote

lines = ["the 1ong road", "the long r0ad", "the long road"]
print(CharROVER()(lines))     # the long road
print(ISRIVote()(lines))      # the long road
```

## TwoLevelROVER

`TwoLevelROVER` votes on words first. In each slot where the word vote ends in a tie (the default `contested`), the characters of the words vote. Use it when the engines mostly agree on the words and err in a few characters, as for the numbers in a table. See [TwoLevelROVER](../algorithms/TwoLevelROVER.md).

```python
from pyrover import TwoLevelROVER

print(TwoLevelROVER()(["the 1ong road", "the long r0ad", "the long road"]))   # the long road
```

## Rank weights

Preiß (2022) ranks the engines on a validation set. The best of k engines gives k points, the second k - 1 and the last 1 (section 4.3.3, printed pp. 15 and 16). The thesis has two votes with these points, and a third vote with no points.

### Whole predictions

`WeightedWordVote` adds the points of all equal predictions, and the prediction with the most points wins. The output is always the text of one engine.

For whole predictions, start with `MajoritySelect`. On sentences of speech, `WeightedWordVote` has more errors than `ROVER()`, with an interval above 0, on three of six sets, and on Common Voice 17 it has more errors than `MajoritySelect`. See [WeightedWordVote](../algorithms/WeightedWordVote.md#measurement).

```python
from pyrover import WeightedWordVote

engines = ["x", "y", "x", "y", "y"]                  # engine 0 is the best on the validation lines
print(WeightedWordVote([0, 1, 2, 3, 4])(engines))    # x
```

### Characters by position

`WeightedCharVote` gives the same points to each character position. `CharVote` gives each engine one vote. Both append blanks to bring the texts to one length, and neither aligns them. See [CharVote](../algorithms/CharVote.md) and [WeightedCharVote](../algorithms/WeightedCharVote.md).

```python
from pyrover import CharVote, WeightedCharVote

numbers = ["176", "116", "118", "118", "118"]          # engine 0 is the best on the validation lines
print(CharVote()(numbers))                             # 118
print(WeightedCharVote([0, 1, 2, 3, 4])(numbers))      # 116
```

The thesis (printed p. 36) concludes that "Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".

### Characters that are aligned first

One missing character moves all the later ones to another position. A `ROVER` on characters with the points as `weights` aligns the strings first:

```python
from pyrover import ROVER

lines = ["the 1ong road", "th long road", "the long r0ad", "the long road"]  # the best engine first
k = len(lines)
ranked = ROVER(tokenizer=list, detokenizer="".join, weights=[k - i for i in range(k)])
print(ranked(lines))   # the long road
```

### What was measured

`bench/simulations.py` measures `CharVote` and `WeightedCharVote` on the engines of `bench/ocr.py`, on single words and on lines. It measures `WeightedWordVote` on single words. The two results below are for single words. The [simulation below](#simulation) measures none of the votes of this section.

- On simulated data, `CharVote` had 0.171 points more errors than `CharROVER()` [+0.134, +0.213], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `CharVote` is higher.
- On simulated data, `WeightedCharVote` had 0.516 points more errors than `CharVote()` [+0.477, +0.551], p = 0.000002. After the Holm correction over the 18 main comparisons (Holm p = 0.000034), the error of `WeightedCharVote` is higher.

The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data favours the classes that align, such as `CharROVER`. The engines are in the order of their nominal error rates, the best one first.

`CharVote` gives a tie to the first source, so it gives ties to the best engine without a development choice. The method is in [Run on simulated data](../algorithms/CharVote.md#run-on-simulated-data).

## NaiveBayesROVER

With lines that have a ground truth, `NaiveBayesROVER` counts how each engine confuses each character, and votes with these counts. The class is the method of Boschetti et al. (2009), for single characters. It needs training lines with a ground truth, from the same engines in the same order as the lines to combine.

```python no-run: train_lines and train_truth are the reader's data
from pyrover import NaiveBayesROVER

rover = NaiveBayesROVER(tokenizer=list, detokenizer="".join)
rover.fit(train_lines, train_truth)        # train_lines[j] holds the outputs of all engines for line j
print(rover(["the 1ong road", "the long r0ad", "the long road"]))
```

The default `smoothing=1` is a choice of pyrover, for the reason in the simulation below. With `smoothing=0`, the rule of the paper, a pair of characters that the training never held gives its candidate the score `-inf`. When every candidate has `-inf`, the best engine decides by default.

See [NaiveBayesROVER](../algorithms/NaiveBayesROVER.md) for the model, its unseen-event rules and its limits.

## Reading OCR files

`read_hocr` and `read_alto` turn the text of an hOCR or an ALTO file into `Hypothesis` objects, one for each line or for each page. See [Readers and joins](../io.md). Each word keeps its confidence and its box.

```python no-run: the reader supplies the hOCR text
from pyrover import CharROVER
from pyrover.io import read_hocr

a, b = read_hocr(text_of_engine_a), read_hocr(text_of_engine_b)
if len(a) == len(b):
    lines = [CharROVER()([" ".join(t.value for t in x.tokens), " ".join(t.value for t in y.tokens)]) for x, y in zip(a, b)]
```

- Pair the lines of two engines by index only when both give the same number of lines. Engines cut lines in different places, and one extra or missing line moves every pair after it.
- When the numbers differ, read both with `unit="page"` and combine the pages with a character or word vote. The alignment then finds the words that the engines share, and no line cut is assumed.
- The engines can give the confidence of a word on different scales. Calibrate the confidences, or use a vote that ignores them.

## Simulation

The simulation shows which vote does well when the engines confuse characters in a fixed way. The [result](#result) comes after the setup.

`bench/ocr.py` builds invented lines and four invented engines, in two settings, `independent` and `shared`. Every rate below is a choice of the script. The script does not use OCR data, and it does not tune a rate to a result.

### The data

There are 400 lines for each seed. The first 200 lines are the training part, and the last 200 lines are the test part. Each line has 5 to 8 words of 3 to 7 characters. A character is a digit (0 or 1) with the chance 0.05, else a letter.

### The engines

Each of the four engines has a map of confusions, for example l to 1. Two engines share each of the confusions l to 1, e to c, u to v and o to 0, so two engines can agree on a wrong character.

| Engine | Confusions | Deletion rate | Insertion rate | Substitution rate |
| :--- | :--- | ---: | ---: | ---: |
| 0 | l to 1, 1 to l, e to c | 0.005 | 0.005 | 0.010 |
| 1 | o to 0, 0 to o, u to v | 0.005 | 0.005 | 0.020 |
| 2 | e to c, n to h, l to 1 | 0.010 | 0.010 | 0.020 |
| 3 | u to v, m to n, o to 0 | 0.010 | 0.010 | 0.030 |

An engine reads each character in this order:

1. It deletes the character with its deletion rate.
2. Otherwise, a confusion of its map fires with the chance 0.30 on a character that is in its map.
3. Or else it replaces the character by a random character of the alphabet with its substitution rate.
4. After each character, it inserts a random character with its insertion rate, which equals its deletion rate.

A space is never confused or replaced, but it can be deleted.

### The two settings

| Setting | How the errors of the engines relate |
| :--- | :--- |
| `independent` | The engines err independently of each other, given the true character. |
| `shared` | The same lines and engines, but engines 0 and 2 make the confusion l to 1 on the same characters. |

In `independent`, the engines have the same confusion in their maps (see above), but each draws its own random number. This is the model of `NaiveBayesROVER`, so the setting favours it.

In `shared`, one random number for each character of the line decides the confusion l to 1 for both engines, at the same chance 0.30. The other confusions and the random errors stay independent. This breaks the independence of the class.

A separate random stream draws the shared numbers, so the setting `independent` is the same with or without the setting `shared`.

### The methods

- The best single engine on the training lines (always engine 0).
- `ROVER` on characters. It is the baseline of the paired bootstrap.
- `CharROVER` and `ISRIVote`.
- `TwoLevelROVER` on words.
- `BayesROVER` on characters.
- `NaiveBayesROVER` on characters with `smoothing` 0 and 1 (in the tables, `NaiveBayesROVER 0` and `NaiveBayesROVER 1`).

`BayesROVER` and `NaiveBayesROVER` are fitted on the 200 training lines.

### The measure

The measure is the character error rate (CER) on the 200 test lines: the edit distance on characters, summed over the lines, divided by the number of reference characters.

- **Delta** is the rate of the method minus the rate of `ROVER`, so a negative delta is better.
- **The interval** comes from the paired bootstrap against `ROVER` with B = 2,000 and a two-sided 95 % interval (`pyrover.bootstrap`), with the seed of the run as bootstrap seed.
- **`poi`** is the share of bootstrap samples with a negative delta.

Run `python bench/ocr.py`. The run takes about 20 seconds. It writes `docs/data/ocr.json` and prints the tables. The output is the same for any `PYTHONHASHSEED`.

### Result

Mean over the 5 seeds (0 to 4). Each cell is the mean CER, the mean delta against `ROVER` in brackets, then the number of seeds where the interval is below 0 and where it is above 0.

![NaiveBayesROVER with smoothing=1 has the lowest mean character error rate: 0.07 % against 0.66 % for ROVER with independent errors, and 0.06 % against 1.25 % with the shared confusion.](../img/ocr-mean.png)

`docs/img/plot_results.py` makes this figure from `docs/data/ocr.json`.

| Method | CER independent (delta vs ROVER; seeds below / above 0) | CER shared (same) |
| :--- | :--- | :--- |
| best engine | 0.0412 (+0.0346); 0 / 5 | 0.0423 (+0.0298); 0 / 5 |
| ROVER | 0.0066 (+0.0000); 0 / 0 | 0.0125 (+0.0000); 0 / 0 |
| CharROVER | 0.0066 (+0.0000); 0 / 0 | 0.0125 (+0.0000); 0 / 0 |
| ISRIVote | 0.0068 (+0.0001); 0 / 0 | 0.0124 (-0.0001); 0 / 0 |
| TwoLevelROVER | 0.0080 (+0.0014); 0 / 1 | 0.0136 (+0.0011); 0 / 0 |
| BayesROVER | 0.0067 (+0.0000); 0 / 0 | 0.0124 (-0.0001); 0 / 0 |
| NaiveBayesROVER 0 | 0.0142 (+0.0075); 0 / 5 | 0.0159 (+0.0034); 0 / 1 |
| NaiveBayesROVER 1 | 0.0007 (-0.0060); 5 / 0 | 0.0006 (-0.0119); 5 / 0 |

Per seed:

![Against ROVER, NaiveBayesROVER with smoothing=1 is the only method with a 95 % interval below 0 in all 10 runs, at -0.50 to -1.31 points.](../img/ocr-seeds.png)

`docs/img/plot_results.py` makes this figure from `docs/data/ocr.json`.

| Setting | Seed | Method | CER | Delta vs ROVER | 95 % interval | poi |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| independent | 0 | best engine (E0) | 0.0426 | +0.0361 | [+0.0317, +0.0404] | 0.000 |
| independent | 0 | ROVER | 0.0065 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 0 | CharROVER | 0.0065 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 0 | ISRIVote | 0.0061 | -0.0004 | [-0.0011, +0.0001] | 0.881 |
| independent | 0 | TwoLevelROVER | 0.0060 | -0.0005 | [-0.0025, +0.0022] | 0.690 |
| independent | 0 | BayesROVER | 0.0064 | -0.0001 | [-0.0004, +0.0000] | 0.652 |
| independent | 0 | NaiveBayesROVER 0 | 0.0148 | +0.0083 | [+0.0051, +0.0112] | 0.000 |
| independent | 0 | NaiveBayesROVER 1 | 0.0005 | -0.0060 | [-0.0078, -0.0042] | 1.000 |
| independent | 1 | best engine (E0) | 0.0403 | +0.0348 | [+0.0310, +0.0387] | 0.000 |
| independent | 1 | ROVER | 0.0054 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 1 | CharROVER | 0.0054 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 1 | ISRIVote | 0.0061 | +0.0007 | [-0.0001, +0.0016] | 0.043 |
| independent | 1 | TwoLevelROVER | 0.0061 | +0.0007 | [-0.0010, +0.0025] | 0.200 |
| independent | 1 | BayesROVER | 0.0057 | +0.0003 | [+0.0000, +0.0007] | 0.000 |
| independent | 1 | NaiveBayesROVER 0 | 0.0154 | +0.0100 | [+0.0071, +0.0129] | 0.000 |
| independent | 1 | NaiveBayesROVER 1 | 0.0004 | -0.0050 | [-0.0067, -0.0035] | 1.000 |
| independent | 2 | best engine (E0) | 0.0413 | +0.0346 | [+0.0304, +0.0388] | 0.000 |
| independent | 2 | ROVER | 0.0066 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 2 | CharROVER | 0.0066 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 2 | ISRIVote | 0.0073 | +0.0007 | [-0.0001, +0.0015] | 0.036 |
| independent | 2 | TwoLevelROVER | 0.0113 | +0.0047 | [+0.0013, +0.0087] | 0.002 |
| independent | 2 | BayesROVER | 0.0066 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 2 | NaiveBayesROVER 0 | 0.0128 | +0.0061 | [+0.0032, +0.0091] | 0.000 |
| independent | 2 | NaiveBayesROVER 1 | 0.0012 | -0.0055 | [-0.0071, -0.0039] | 1.000 |
| independent | 3 | best engine (E0) | 0.0420 | +0.0346 | [+0.0307, +0.0385] | 0.000 |
| independent | 3 | ROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 3 | CharROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 3 | ISRIVote | 0.0072 | -0.0001 | [-0.0008, +0.0005] | 0.574 |
| independent | 3 | TwoLevelROVER | 0.0077 | +0.0004 | [-0.0017, +0.0028] | 0.342 |
| independent | 3 | BayesROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 3 | NaiveBayesROVER 0 | 0.0117 | +0.0043 | [+0.0014, +0.0073] | 0.002 |
| independent | 3 | NaiveBayesROVER 1 | 0.0009 | -0.0064 | [-0.0084, -0.0045] | 1.000 |
| independent | 4 | best engine (E0) | 0.0400 | +0.0327 | [+0.0289, +0.0367] | 0.000 |
| independent | 4 | ROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 4 | CharROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 4 | ISRIVote | 0.0072 | -0.0001 | [-0.0007, +0.0004] | 0.587 |
| independent | 4 | TwoLevelROVER | 0.0090 | +0.0017 | [-0.0009, +0.0051] | 0.113 |
| independent | 4 | BayesROVER | 0.0073 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| independent | 4 | NaiveBayesROVER 0 | 0.0162 | +0.0089 | [+0.0057, +0.0123] | 0.000 |
| independent | 4 | NaiveBayesROVER 1 | 0.0004 | -0.0069 | [-0.0089, -0.0052] | 1.000 |
| shared | 0 | best engine (E0) | 0.0410 | +0.0288 | [+0.0251, +0.0323] | 0.000 |
| shared | 0 | ROVER | 0.0123 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 0 | CharROVER | 0.0123 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 0 | ISRIVote | 0.0121 | -0.0001 | [-0.0007, +0.0004] | 0.578 |
| shared | 0 | TwoLevelROVER | 0.0144 | +0.0021 | [-0.0012, +0.0063] | 0.119 |
| shared | 0 | BayesROVER | 0.0123 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 0 | NaiveBayesROVER 0 | 0.0160 | +0.0037 | [+0.0000, +0.0075] | 0.024 |
| shared | 0 | NaiveBayesROVER 1 | 0.0003 | -0.0120 | [-0.0146, -0.0095] | 1.000 |
| shared | 1 | best engine (E0) | 0.0429 | +0.0294 | [+0.0257, +0.0331] | 0.000 |
| shared | 1 | ROVER | 0.0135 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 1 | CharROVER | 0.0135 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 1 | ISRIVote | 0.0135 | +0.0000 | [-0.0010, +0.0011] | 0.428 |
| shared | 1 | TwoLevelROVER | 0.0145 | +0.0011 | [-0.0011, +0.0037] | 0.172 |
| shared | 1 | BayesROVER | 0.0135 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 1 | NaiveBayesROVER 0 | 0.0165 | +0.0030 | [-0.0008, +0.0068] | 0.050 |
| shared | 1 | NaiveBayesROVER 1 | 0.0004 | -0.0131 | [-0.0156, -0.0106] | 1.000 |
| shared | 2 | best engine (E0) | 0.0423 | +0.0302 | [+0.0264, +0.0342] | 0.000 |
| shared | 2 | ROVER | 0.0121 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 2 | CharROVER | 0.0121 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 2 | ISRIVote | 0.0124 | +0.0003 | [-0.0005, +0.0011] | 0.221 |
| shared | 2 | TwoLevelROVER | 0.0139 | +0.0018 | [-0.0009, +0.0053] | 0.110 |
| shared | 2 | BayesROVER | 0.0121 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 2 | NaiveBayesROVER 0 | 0.0154 | +0.0033 | [-0.0006, +0.0068] | 0.042 |
| shared | 2 | NaiveBayesROVER 1 | 0.0008 | -0.0113 | [-0.0139, -0.0089] | 1.000 |
| shared | 3 | best engine (E0) | 0.0424 | +0.0290 | [+0.0252, +0.0326] | 0.000 |
| shared | 3 | ROVER | 0.0134 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 3 | CharROVER | 0.0134 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 3 | ISRIVote | 0.0132 | -0.0001 | [-0.0007, +0.0004] | 0.594 |
| shared | 3 | TwoLevelROVER | 0.0127 | -0.0007 | [-0.0027, +0.0016] | 0.721 |
| shared | 3 | BayesROVER | 0.0131 | -0.0003 | [-0.0008, +0.0003] | 0.770 |
| shared | 3 | NaiveBayesROVER 0 | 0.0142 | +0.0008 | [-0.0027, +0.0040] | 0.315 |
| shared | 3 | NaiveBayesROVER 1 | 0.0009 | -0.0125 | [-0.0148, -0.0100] | 1.000 |
| shared | 4 | best engine (E0) | 0.0429 | +0.0318 | [+0.0280, +0.0355] | 0.000 |
| shared | 4 | ROVER | 0.0111 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 4 | CharROVER | 0.0111 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 4 | ISRIVote | 0.0107 | -0.0004 | [-0.0012, +0.0003] | 0.839 |
| shared | 4 | TwoLevelROVER | 0.0124 | +0.0013 | [-0.0009, +0.0041] | 0.135 |
| shared | 4 | BayesROVER | 0.0111 | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| shared | 4 | NaiveBayesROVER 0 | 0.0175 | +0.0064 | [+0.0029, +0.0102] | 0.000 |
| shared | 4 | NaiveBayesROVER 1 | 0.0007 | -0.0105 | [-0.0127, -0.0084] | 1.000 |

### Reading the table

`NaiveBayesROVER` with `smoothing=1` has the lowest rate in all 5 seeds of both settings, and the interval of its delta is below 0 in all 10 runs.

- Independent: mean 0.0007 against 0.0066 for `ROVER`.
- Shared: mean 0.0006 against 0.0125.

Every combination has a lower rate than the best single engine (mean 0.0412 and 0.0423) in each of the 10 runs, with every paired 95 % interval below 0.

#### What does the shared confusion do?

The shared confusion raises the rate of `ROVER` from 0.0066 to 0.0125, because two engines agree on a wrong character more often. `NaiveBayesROVER` with `smoothing=1` does not lose from it: its table counts how often engines 0 and 2 write 1 where the truth is l, so it learns the shared confusion from the training lines.

The class still counts the two engines as two pieces of evidence. When more engines share an error, or when the training lines do not show it, the vote can follow the wrong character. An example is a new font that several engines misread in the same way. This simulation does not test these cases.

#### Why is the default `smoothing=1`?

`NaiveBayesROVER` with `smoothing=0` does worse than `ROVER`:

- In the setting `independent`, in all 5 seeds (interval above 0 in all 5, mean 0.0142).
- In the setting `shared`, in 5 seeds by the mean (0.0159 against 0.0125), and the interval is above 0 in seed 4 only.

The random substitutions give pairs that the 200 training lines never held. Such a pair can rule out the right character. When it rules out every candidate, the best engine decides. This is why the default is `smoothing=1`.

#### Do the other classes differ from `ROVER`?

`CharROVER` gives the same output as `ROVER` on characters, because it is the same pipeline.

`ISRIVote`, `TwoLevelROVER` and `BayesROVER` do not differ from `ROVER` in a reliable way. Their means differ from `ROVER` by at most 0.0014 in both settings. The only interval of these three that excludes 0 is that of `TwoLevelROVER` in seed 2 of the setting `independent`, above 0 (worse than `ROVER`).

## Limits

- The simulation has four engines (two settings), one alphabet, one mix of confusions and one error model. It shows that a table of confusions can help when the engines have stable confusions. It does not show how much a real engine set gains.
- A table of confusions needs training lines with a ground truth, from the same engines and the same kind of text. A new font or a new engine needs a new fit.
- No method here counts groups of characters. The method of Boschetti et al. also counts n-grams of 2 to 4 characters, and `NaiveBayesROVER` does not.
- A line that the engines cut in different places, or a layout error, is outside these classes.

## Sources

Key `boschetti2009`: Boschetti et al. (2009), the naive Bayes vote. Key `preiss2022`: Preiß (2022), the rank weights. Key `wemhoener2013`, `rice1996`, `isri_vote` and `correia2022`: the character vote, the region vote and the two-level vote, in [CharROVER](../algorithms/CharROVER.md), [ISRIVote](../algorithms/ISRIVote.md) and [TwoLevelROVER](../algorithms/TwoLevelROVER.md). See [sources](../sources.md).

---
[← Readers and joins](../io.md) · [Home](../index.md) · [Grapheme-to-phoneme →](g2p.md)
