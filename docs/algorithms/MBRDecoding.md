# MBRDecoding

**In short.** This class looks for a text that needs few word changes to match all the outputs, taken together. It starts from one output and changes it step by step while that helps, so it does not always find the best text. The result can be a text that no system wrote.

New to this? Read [Line up the words](../guide/alignment.md) first.

## Example

```python
from pyrover import ROVER, MBRDecoding

texts = ["so we met at noon", "we met noon today", "we met at noon today"]
print(ROVER()(texts))        # we met noon today
print(MBRDecoding()(texts))  # we met at noon today
```

The class starts from the first text, drops "so" and adds "today". Its output is 3 word changes away from the three texts in total. The output of `ROVER` is 4 away, because `ROVER` loses "at".

## When to use it

- Use it when you want the word sequence with a low number of expected word errors, and it can mix the words of several sources.
- Use it when each system gives a list of guesses with scores: each guess then counts by its score.
- Do not use it when the output must be a sentence that one system wrote (use [`MBRSelect`](MBRSelect.md)).
- Do not use it for the answers of crowd workers (use [`ROVER`](ROVER.md)): on such transcripts it has more errors than `ROVER()`. See [Measurement](#measurement).

**Label: alternative.** No difference shown: the planned comparison with `ROVER()` on Common Voice shows none, and exploratory runs had more errors on crowd transcripts and fewer on mTEDx and VoxPopuli ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` (all 1.0) | One weight for each system, the λ of the paper. `combine(weights=...)` wins over this value. |

The other keyword arguments go to `ROVER`. The loop aligns and votes, so `aligner`, `order`, `cost`, `gaps` and `voter` raise `TypeError`.

The sources are all word sequences or all `NBestList` objects. A mix raises `TypeError`. The posteriors of a list are those of [NBestROVER](NBestROVER.md).

`MBRAligner` is the loop alone. `ROVER(aligner=MBRAligner(), voter=...)` votes with another voter on its network.

## Algorithm

`MBRDecoding` builds a word sequence with a low expected edit distance to all sources. It repeats an alignment and a vote until the vote changes nothing. The output need not be one of the sources.

The method is the minimum Bayes risk decoding for system combination of Xu et al. (2011), section 7.4. [MBRSelect](MBRSelect.md) has the same aim, but it only chooses one of the sources.

### The risk

The risk of a word sequence W is its expected edit distance to the sources (Eq. 14, p. 16). λ_i is the weight of system i, and the weights have the sum 1. P_i is the probability that system i gives to W':

```
R(W) = sum_i λ_i sum_W' P_i(W' | X) L(W, W')
```

### The loop

The loop is Fig. 6 (p. 15). R is the current word sequence:

1. **Start.** R starts as the output of one system.
2. **Add null positions.** A [null](../concepts.md#glossary) goes before, between and after the words of R, "(ε w1 ε w2 . . . wn ε)" (p. 14). A null position can take a word that R lacks.
3. **Align.** Each source is aligned with R. γ(q, s) is the weight share of the sources that have the symbol s at position q (Eq. 15, p. 16).
4. **Vote.** Each position takes the symbol with the largest γ: "picking the most likely symbol at each word position on each iteration" (p. 11). The symbols that are not null are the next R.
5. **Stop.** The loop stops when no position gains.

The paper says about the start: "In system combination mode, at the beginning of the algorithm we initialize R to the one-best (MAP) output of one of the systems, e.g. the best single system as measured on a development set." (p. 16).

### What the loop promises

Each round that changes R lowers the risk. The end is not always the lowest risk of all word sequences: "we do not prove that our algorithm reaches a local optimum in any sense, only that it will never make things worse" (pp. 14 and 15).

## What follows the paper, and what does not

The loop, the null positions, the order of the choices in the alignment and the start are those of the paper. These points are choices of pyrover:

- **Sources, not lattices.** The paper reads a lattice for each system. The class reads word sequences or N-best lists.
- **An exact edit distance.** Each hypothesis is one path, so the edit distance of the paper, which is an approximation on a lattice, is exact here.
- **The start.** R starts as the source of the highest weight, and the first one in a tie. Give the best system the highest weight, or put it first.
- **The weight in an N-best list.** The weight of a hypothesis is the weight of its list times its posterior.
- **Ties.** A tie between two symbols goes to the one with the first source in the order of the caller. The paper gives no rule for it.

### The small constant

The paper adds a small cost δ to a word that takes no position. Here, the alignment takes the lowest number of edits, then the lowest number of such words. That is the result of the paper for each δ that is small enough.

### The output

The last alignment is a network. A word that takes no position gets a [slot](../concepts.md#glossary) of its own, which the null wins. Thus the times, the policies and the flags are those of `ROVER`. `Decision.score` is γ.

## A longer example

The example of the paper (Fig. 1, p. 4) has the risks 1.2, 1.1 and 1.1 for its three sources. "a d c" is in no source and has the risk 1.0.

```python
from pyrover import ROVER, MBRDecoding, MBRSelect

texts = ["a b c", "a d x", "a d y"]
print(MBRSelect()(texts, weights=[4, 3, 3]))    # a d x
print(MBRDecoding()(texts, weights=[4, 3, 3]))  # a d c
```

### A second example

R starts as "so we met at noon". The first round drops "so" and adds "today", and the second round changes nothing. The output has 3 edits to the three sources. The output of `ROVER` has 4.

```python
texts = ["so we met at noon", "we met noon today", "we met at noon today"]
result = MBRDecoding().combine(texts)
print(result.text)             # we met at noon today
print(result.network.pretty())
# so we met at noon *
# *  we met *  noon today
# *  we met at noon today
print(ROVER()(texts))          # we met noon today
```

## Measurement

### Public speech

On the six Italian speech sets of the [benchmark](../benchmark.md), the development part chooses the number of sources. WER in percent on the test part, differences in points.

| Set | Sources | WER | Sources of `ROVER()` | `ROVER()` WER | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 13 | 3.18 | 13 | 3.19 | -0.01 [-0.04, +0.02] |
| FLEURS | 5 | 1.53 | 5 | 1.53 | +0.00 [-0.03, +0.03] |
| MINDS-14 | 3 | 10.15 | 3 | 10.15 | +0.00 [-0.14, +0.14] |
| MLS | 9 | 8.96 | 9 | 8.97 | -0.01 [-0.10, +0.08] |
| mTEDx | 7 | 8.77 | 3 | 9.05 | -0.28 [-0.39, -0.17] |
| VoxPopuli | 5 | 15.13 | 3 | 15.43 | -0.30 [-0.62, -0.01] |

Common Voice, the largest set, shows no difference from `ROVER()`: -0.01 points [-0.04, +0.02].

This is a main comparison of the planned runs. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality.

The other sets are exploratory. The interval is below 0 on mTEDx and VoxPopuli, and holds 0 on the other three. The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks.

### Crowd transcripts

On crowd transcripts, the class has 0.87 points more errors than `ROVER()`. This comparison is exploratory.

On CrowdSpeech, each recording has the answers of seven workers. The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other. The group of an interval is a block of 100 consecutive recording numbers, not a speaker. The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `MBRDecoding` | exploratory | default | 7.39 | 13.27 | 10.32 [9.22, 11.48] | +0.87 [+0.67, +1.08] |

## Run on N-best lists

The data is the WSJ test file of HyPoradise, with 5 hypotheses of one recogniser for each item, and `bench/nbest_lists.py` makes these numbers. The method is in [Run on N-best lists](NBestROVER.md#run-on-n-best-lists).

| System | Kind | Word error rate, 95 % interval | Difference to the first hypothesis, 95 % interval |
| :--- | ---: | ---: | ---: |
| the first hypothesis | comparator | 6.03 [5.22, 6.89] | - |
| `MBRDecoding` | exploratory | 6.10 [5.29, 6.96] | +0.071 [+0.000, +0.148] |
| best hypothesis of the list | bound, needs the reference | 4.56 [3.83, 5.36] | -1.469 [-1.752, -1.196] |

`MBRDecoding` had 0.071 points more errors than the first hypothesis [+0.000, +0.148]. No difference is shown. This is not proof of equality. This comparison is exploratory.

`NBestROVER`, `MBRDecoding` and `MBRSelect` have the same word error rate, interval and difference. The file holds no outputs, so it does not show that they give the same output on each list.

The factor of the score is 50, the largest value of the grid. A wider grid can give another factor.

## Limits

- The output depends on the start. Another order or other weights can give another output with another risk.
- The loop can stop at a higher risk than that of the best source. With `["a b", "b", "a", "b"]`, `MBRDecoding` gives "a b" with the risk 3/4, and `MBRSelect` gives "b" with the risk 1/2.
- With two sources of equal weight, no word has more than half of the weight, so the output is the first source.
- A null position takes one word in each round. Two words that R lacks in one gap need two rounds.
- The class counts all words alike and reads no confidence of a word.
- The cost of a round is the number of sources times the length of a source times the length of R.

## Source

Key `xu2011`: Xu et al. (2011), Fig. 1 (p. 4), Fig. 4 and 5 (pp. 12 and 13), Fig. 6 (p. 15), Eq. 14 and 15 (p. 16). The page numbers are those of the preprint. See [sources](../sources.md).

---
[← NBestROVER](NBestROVER.md) · [Home](../index.md) · [LMROVER →](LMROVER.md)
