# Policies

A policy is a callable `policy(result) -> None`. It changes the decisions of a `Result` in place. A `ROVER` runs its policies in order, after the vote and after the time interpolation. See the [contract](contract.md), section 1.

## Abstain

`pyrover.Abstain` replaces the vote of a contested slot. The code is in `pyrover/policies.py`.

```python
Abstain(min_margin=0.0, min_agreement=None, outcome="mask", mask="<?>", anchor=0)
```

### Contested slot

Let `w1` and `w2` be the two largest `vote_weight` values of the candidates of the slot, with `w1 >= w2`. Let `T` be the summed weight of all sources. A slot is contested when one of these holds:

- `(w1 - w2) / T <= min_margin`
- `min_agreement` is not `None` and `w1 / T < min_agreement`

The two values do not depend on the tie chain, and the margin is never negative. A slot is contested when its two strongest candidates are close in support, whichever one the vote picked. A slot with one candidate is never contested. The policy changes no other decision. It never changes `candidates`, `score`, `margin` or `cells`.

### Weight, not score

The rule compares `vote_weight`, not `score`. A voter such as `MinRiskVoter` can give two candidates of equal weight different scores, because the risk depends on the other candidates. The slot is still a tie in votes, so it is contested.

`vote_weight` is the summed source weight of the candidate. `FrequencyVoter` and `MinRiskVoter` multiply it by their `null_penalty` for the null candidate. Other voters leave it as the summed weight.

### Outcomes

| Outcome | The decision gets | `key` | Flags |
| :--- | :--- | :--- | :--- |
| `"mask"` | One token `Token(mask, start, end)` | The mask value | `abstained` |
| `"null"` | No tokens | `None` | `abstained` |
| `"keep_anchor"` | The words of the anchor source | The key of the anchor cell | `kept_anchor` |

A mask also replaces a winning null candidate.

The times of a mask are the first start and the last end of the timed cells of the slot, over all sources. A null cell has no times and is skipped. When no cell has times, the mask has `None` times. The policy runs after the interpolation, and the mask takes the span of its own cells only. A mask never gets interpolated times.

### keep_anchor

`anchor` is a source index in caller order, or a source name (`Hypothesis.source`). A name must match exactly one source.

The decision keeps the cell of the anchor. It gets `weight = 0.0` and `key` set to the key of that cell (`None` for a null cell).

The anchor keeps its own words. Under `SplitMergeROVER`, a token that the join made from several tokens of the anchor becomes those tokens again. A cell of the anchor is timed when all its tokens, parts included, have times. The parts keep their own times. Without times, the parts count as one cell for rule 2.

1. The anchor cell has times: the tokens stay as they are.
2. The anchor cell has tokens without times: the words take the span of the timed cell with the largest source weight (merge order breaks a tie), split in equal parts. The decision has the flag `time_borrowed`. When no cell has times, the tokens stay as they are.
3. The anchor cell is null: the decision has no tokens.

The flags `time_borrowed`, `time_interpolated` and `split_merge` of the vote do not stay on a changed decision. They describe tokens that the policy replaced.

## Examples

Three sources disagree on one word. The slot has no majority, so it becomes a mask.

```python
from pyrover import ROVER, Abstain

rover = ROVER(policies=[Abstain()])
rover(["the cat sat", "the hat sat", "the mat sat"])
# 'the <?> sat'
```

The anchor keeps its own word and borrows the times of the source that has them.

```python
from pyrover import ROVER, Abstain, Token as T

rover = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)])
result = rover.combine([[T("x")], [T("y", 1.0, 2.0)]])
# x: start 1.0, end 2.0
# flags: tie, kept_anchor, time_borrowed
# weight: 0.0
```
