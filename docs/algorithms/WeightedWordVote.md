# WeightedWordVote

`WeightedWordVote` ranks the k sources and lets each one vote for its whole prediction. The best source gives k points, the second gives k - 1, and the last gives 1. The prediction with the most points is the output. There is no alignment, and the output is always the prediction of a source.

## Algorithm

Preiß (2022), section 4.3.3, printed pp. 15 and 16: before the vote, "a ranking of the base learners is determined based on their performance on the validation dataset. The predictions of the best performing base learner are then weighted with k points, those of the second best performing base learner with k-1 and so on until the prediction of the worst base learner is weighted with only 1. The weights of all equal predicitons are then added and the prediction with the highest weight is returned as the output." ("predicitons" is printed so.)

In plain text:

```
points(W) = k - (place of source W in the ranking, from 0)
score(W)  = sum of points(W') over the sources W' with the same prediction as W
```

Two predictions are equal when their token values are equal. An empty prediction votes like any other. In the thesis, each prediction is the text of one image of a word or of a table cell. For a sentence, one different word makes a different prediction.

### Ties

The thesis (p. 15) says of a tie: "the first found maximum is then chosen as the output. This is also the case for the other methods." It does not name the order of the search. pyrover searches in the order of the ranking, so a tie goes to the prediction of the best source among the tied ones. The order of the caller has no effect on a tie. `Selection.index` is the best source with the winning prediction.

### The ranking

The caller gives the ranking, or `fit(hyps_list, references)` makes it from items with a reference. The thesis names no measure for "performance" and no rule for equal sources. These two rules are choices of pyrover:

- The measure is the number of items where the whole prediction equals the reference.
- Sources with the same number keep the order of the caller.

For another measure, for example the character error rate, sort the indexes of the sources and give them as `ranking`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `ranking` | `None` | The indexes of the sources in the list of the caller, the best source first. Each index from 0 to k - 1 occurs once, else `ValueError`. With `None`, call `fit` before `combine`. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | They also apply to the references of `fit`. |

Every item must have k sources in the same order, else `ValueError`. The class takes no `weights`: "the points of the ranking are the weights". In the `Selection`, the `weight` of each source is its points.

## Example

```python
from pyrover import WeightedWordVote

vote = WeightedWordVote([0, 1, 2, 3, 4])           # source 0 is the best
selection = vote.combine(["x", "y", "x", "y", "y"])
print(selection.text, selection.scores)            # x (8, 7, 8, 7, 7)
```

x has 5 + 3 = 8 points, and y has 4 + 2 + 1 = 7. A plain majority gives y.

Three readers of the numbers in a table, ranked on three cells with a known text:

```python
from pyrover import WeightedWordVote

cells = [["116", "116", "176"], ["4O", "40", "40"], ["9", "9", "9"]]
vote = WeightedWordVote().fit(cells, ["116", "40", "9"])
print(vote.ranking)                     # (1, 0, 2)
print(vote(["118", "116", "118"]))      # 116
```

Reader 1 is right in three cells, and readers 0 and 2 in two. Reader 0 stands before reader 2, because it is first in the list. In the last line, "116" has 3 points and "118" has 2 + 1 = 3, so the tie goes to reader 1.

## Limits

- With three sources, the output is always the prediction of the best source. When the other two agree, they have 2 + 1 = 3 points, which is a tie with the 3 points of the best source. Use at least four sources.
- The points depend on the places only. A source that is much better than the next one gives one point more.
- The class is not measured on real data. The simulation of [OCR](../domains/ocr.md) does not have it.
- `WeightedCharVote` of the thesis votes on each character. [Rank weights](../domains/ocr.md#rank-weights) shows a near relative.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed pp. 15 and 16 (PDF pp. 29 and 30). See [sources](../sources.md).
