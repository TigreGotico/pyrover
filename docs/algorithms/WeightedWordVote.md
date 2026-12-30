# WeightedWordVote

**In short.** You tell it which source is best, second best, and so on. A better source gets more points, and equal answers add their points. The answer with the most points wins, and it is always the whole answer of one source.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WeightedWordVote

vote = WeightedWordVote([0, 1, 2, 3, 4])           # source 0 is the best
selection = vote.combine(["x", "y", "x", "y", "y"])
print(selection.text, selection.scores)            # x (8, 7, 8, 7, 7)
```

x has 5 + 3 = 8 points, and y has 4 + 2 + 1 = 7. A plain majority gives y.

The vote counts points and not heads, so plain `ROVER()`, which gives "y" here, differs.

## When to use it

- Use it when the answers are very short, such as one word or one number, and you know which sources are better. Try [`MajoritySelect`](MajoritySelect.md) first, which needs no ranking.
- Do not use it when you have only three sources, because the best one then always wins (use at least four).
- Do not use it when the answers are sentences (use [ROVER](ROVER.md); on speech sentences this class often had more errors).

In a [simulation](#run-on-simulated-data) with single words, the class beat the best source. It lost to a vote on characters and to [`MajoritySelect`](MajoritySelect.md#run-on-simulated-data).

With independent errors, the character error rate was 2.66 % for `WeightedWordVote` and 1.52 % for `MajoritySelect`. With shared errors, it was 3.05 % and 2.03 %. In both cases, the 95 % intervals of the two rates do not overlap.

**Label: alternative.** Higher error: On Common Voice 17, `WeightedWordVote` had higher error than `MajoritySelect` ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `ranking` | `None` | The indexes of the sources in the list of the caller, the best source first. Each index from 0 to k - 1 occurs once, else `ValueError`. With `None`, call `fit` before `combine`. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | They also apply to the references of `fit`. |

- Every item must have k sources in the same order, else `ValueError`.
- The class takes no `weights`: "the points of the ranking are the weights".
- In the `Selection`, the `weight` of each source is its points.

## Algorithm

`WeightedWordVote` ranks the k sources and lets each one vote for its whole prediction. The best source gives k points, the second gives k - 1, and the last gives 1. The prediction with the most points is the output. There is no alignment, and the output is always the prediction of a source.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)).

Preiß (2022), section 4.3.3, printed pp. 15 and 16, says:

- Before the vote, "a ranking of the base learners is determined based on their performance on the validation dataset."
- "The predictions of the best performing base learner are then weighted with k points, those of the second best performing base learner with k-1 and so on until the prediction of the worst base learner is weighted with only 1."
- "The weights of all equal predicitons are then added and the prediction with the highest weight is returned as the output." ("predicitons" is printed so.)

In plain text:

```
points(W) = k - (place of source W in the ranking, from 0)
score(W)  = sum of points(W') over the sources W' with the same prediction as W
```

Two predictions are equal when their token values are equal. An empty prediction votes like any other.

In the thesis, each prediction is the text of one image of a word or of a table cell. For a sentence, one different word makes a different prediction.

### Ties

A tie goes to the prediction of the best source among the tied ones, because pyrover searches in the order of the ranking. The order of the caller has no effect on a tie. `Selection.index` is the best source with the winning prediction.

The thesis (p. 15) says of a tie: "the first found maximum is then chosen as the output. This is also the case for the other methods." It does not name the order of the search.

### The ranking

The caller gives the ranking, or `fit(hyps_list, references)` makes it from items with a reference. The thesis names no measure for "performance" and no rule for equal sources. These two rules are choices of pyrover:

- The measure is the number of items where the whole prediction equals the reference.
- Sources with the same number keep the order of the caller.

For another measure, for example the character error rate, sort the indexes of the sources and give them as `ranking`.

## A longer example

Three readers of the numbers in a table, ranked on three cells with a known text:

```python
from pyrover import WeightedWordVote

cells = [["116", "116", "176"], ["4O", "40", "40"], ["9", "9", "9"]]
vote = WeightedWordVote().fit(cells, ["116", "40", "9"])
print(vote.ranking)                     # (1, 0, 2)
print(vote(["118", "116", "118"]))      # 116
```

Reader 1 is right in three cells, and readers 0 and 2 in two. Reader 0 stands before reader 2, because it is first in the list. In the last line, "116" has 3 points and "118" has 2 + 1 = 3, so the tie goes to reader 1.

## Measurement

On the six Italian speech sets of the [benchmark](../benchmark.md), the development part chooses the number of sources. WER in percent on the test part, differences in points. The development part also makes the ranking. The number of sources starts at 5.

| Set | Sources | WER | Difference to `ROVER()`, 95 % interval | Difference to `MajoritySelect` |
| :--- | ---: | ---: | ---: | ---: |
| Common Voice 17 | 13 | 3.36 | +0.18 [+0.10, +0.25] | +0.08 |
| FLEURS | 9 | 1.65 | +0.12 [-0.01, +0.26] | +0.03 |
| MINDS-14 | 5 | 10.64 | +0.48 [+0.11, +0.88] | -0.06 |
| MLS | 9 | 10.04 | +1.06 [+0.53, +1.69] | -0.12 |
| mTEDx | 7 | 8.97 | -0.08 [-0.12, -0.02] | -0.08 |
| VoxPopuli | 5 | 16.02 | +0.59 [-0.09, +1.27] | -0.16 |

The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks.

- On Common Voice, the class has 0.08 points more errors than `MajoritySelect` [+0.03, +0.14]. This is a main comparison of the planned runs. After the Holm correction over the 18 main comparisons (Holm p = 0.029663), the error of `WeightedWordVote` is higher.
- The other differences to `MajoritySelect` have no interval.
- Against `ROVER()`, the interval is above 0 on Common Voice, MINDS-14 and MLS, below 0 on mTEDx, and holds 0 on FLEURS and VoxPopuli. These comparisons are exploratory.

Most texts of these sets are sentences. This run does not measure short texts, such as one word or one number, on their own.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The items are single words, and the engines draw their errors for each character.

The data favours the votes on characters over the votes on whole texts, because a character vote can build the right word when no engine wrote it. The engines are in the order of their nominal error rates, the best one first.

In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `WeightedWordVote` | character error rate | 2.66 [2.57, 2.75] | +1.916 [+1.845, +1.994] to `ROVER` | -2.221 [-2.389, -2.086] |
| single words, independent errors | `ROVER` | character error rate | 0.74 [0.70, 0.79] | - | -4.138 [-4.331, -3.977] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `WeightedWordVote` | character error rate | 3.05 [2.96, 3.12] | +1.551 [+1.500, +1.602] to `ROVER` | -1.726 [-1.782, -1.668] |
| single words, shared confusion | `ROVER` | character error rate | 1.49 [1.43, 1.56] | - | -3.277 [-3.341, -3.211] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |

## Limits

- With three sources, the output is always the prediction of the best source. When the other two agree, they have 2 + 1 = 3 points, which is a tie with the 3 points of the best source. Use at least four sources.
- The points depend on the places only. A source that is much better than the next one gives one point more.
- The vote is on whole predictions. [WeightedCharVote](WeightedCharVote.md) gives the same points to each character.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed pp. 15 and 16 (PDF pp. 29 and 30). See [sources](../sources.md).

---
[← ConfidenceSelect](ConfidenceSelect.md) · [Home](../index.md) · [BAYCOM →](BAYCOM.md)
