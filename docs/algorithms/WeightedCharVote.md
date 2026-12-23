# WeightedCharVote

`WeightedCharVote` is the vote of [CharVote](CharVote.md) with the points of [WeightedWordVote](WeightedWordVote.md). The best of k sources gives k points to each of its characters, the second gives k - 1, and the last gives 1.

## Algorithm

Preiß (2022), section 4.3.3, printed p. 16: "First the predicitons of the base learner are brought to the same length like in the Charvoting with the appending of blanks. Then, for each position of the character level, the weighted voting just described takes place. At the end, any exceeding blanks are shortened." ("predicitons" is printed so.)

In plain text, with `text'` and the last step of [CharVote](CharVote.md#algorithm):

```
points(W) = k - (place of source W in the ranking, from 0)
out[i]    = the character with the largest sum of points(W) over the sources W that have it at position i of text'
```

A tie goes to the character of the best source among the tied ones, as in [WeightedWordVote](WeightedWordVote.md#ties).

`fit(hyps_list, references)` makes the ranking with the rule of [WeightedWordVote](WeightedWordVote.md#the-ranking): the number of items where the whole text equals the reference. The comparison is without the blanks at the end, because the vote cuts them.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `ranking` | `None` | The indexes of the sources in the list of the caller, the best source first. Each index from 0 to k - 1 occurs once, else `ValueError`. With `None`, call `fit` before `combine`. |
| `normalizer` | `None` | As in `CharVote`. It also applies to the references of `fit`. |

Every item must have k sources in the same order, else `ValueError`. The class takes no `weights`: "the points of the ranking are the weights". The result is a `Selection`, as in [CharVote](CharVote.md#result), and the `weight` of each source is its points.

## Example

```python
from pyrover import CharVote, WeightedCharVote

texts = ["ax", "by", "by", "ay"]
print(WeightedCharVote([0, 1, 2, 3])(texts))    # ay
print(WeightedCharVote([1, 0, 2, 3])(texts))    # by
```

With the first ranking, position 1 has 4 + 1 = 5 points for `a` and 3 + 2 = 5 for `b`. The tie goes to the best source, which has `a`. In position 2, `y` has 6 points and `x` has 4. With the second ranking, `b` has 4 + 2 = 6 points.

## Limits

- The thesis compares its methods on two sets of handwriting, and concludes (printed p. 36): "it became clear that Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".
- With three sources, the output is always the text of the best source, without the blanks at its end. The other two have 2 + 1 = 3 points at most, which is a tie with the 3 points of the best source. Use at least four sources.
- The limits of [CharVote](CharVote.md#limits) apply: there is no alignment.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 16 (PDF p. 30), and section 6.2.4, printed p. 36 (PDF p. 50). See [sources](../sources.md).
