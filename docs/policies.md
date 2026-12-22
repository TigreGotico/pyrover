# Policies

A policy is a callable `policy(result) -> None`. It changes the decisions of a `Result` in place. A `ROVER` runs its policies in order, after the vote and after the time interpolation. See the [contract](contract.md), section 1.

## Abstain

`pyrover.Abstain` replaces the vote of a contested slot. The code is in `pyrover/policies.py`.

```python no-run: a signature, not a program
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

`anchor` is an index of `network.sources`, or a source name (`Hypothesis.source`). A name must match exactly one source, among the kept and the dropped sources together. With `LVROVER`, `network.sources` holds only the kept sources, so name the sources. A named source that the count vote dropped (`Result.dropped`) counts as silent in every slot. On a result with no decisions, `Abstain` does nothing and does not check the anchor. An `anchor` that is not exactly one source raises `ValueError`. An index outside `0 .. len(network.sources) - 1` gives `anchor 5 is not a source index`. A name that matches no source or more than one source gives `anchor 'x' names 0 sources, need exactly 1`, with the count of the matches.

The decision keeps the cell of the anchor. It gets `weight = 0.0` and `key` set to the key of that cell (`None` for a null cell).

The anchor keeps its own words. Under `SplitMergeROVER`, a token that the join made from several tokens of the anchor becomes those tokens again. A token that the `convention` table produced gives the words of its canonical form, and the decision gets the flag `convention`. A cell of the anchor is timed when all its tokens, parts included, have times. The parts keep their own times. Without times, the parts count as one cell for rule 2.

1. The anchor cell has times: the tokens stay as they are.
2. The anchor cell has tokens without times: the words take the span of the timed cell with the largest source weight (merge order breaks a tie), split in equal parts. The decision has the flag `time_borrowed`. When no cell has times, the tokens stay as they are.
3. The anchor cell is null: the decision has no tokens.

A slot where the anchor is silent (a member gap, see [Member gaps](gaps.md)) keeps the vote. So does every slot when the anchor is a source that `LVROVER` dropped. The decision does not change and gets no flag, because the anchor did not vote there.

The flags `time_borrowed`, `time_interpolated`, `split_merge`, `convention`, `joined`, `lm_choice`, `classifier_choice`, `unproposed` and `char_vote` of the vote do not stay on a changed decision. They describe tokens that the policy replaced.

## Protect

`pyrover.Protect` guards the words of protected classes, such as negations, sides and numbers. The code is in `pyrover/policies.py`.

```python no-run: a signature, not a program
Protect(classes, action="flag", anchor="heaviest", mask="<?>")
```

`classes` maps a class name to a collection of values or to a predicate `value -> bool`. A candidate is protected when one of its values is in a class. A cell with several tokens has several values. The null candidate has none.

### Rules

- A decision with two or more candidates, of which at least one is protected, has a critical disagreement. It gets the flag `critical_disagreement`.
- The reference cell is the cell of the one source with the largest weight. When two or more sources share the largest weight, there is no reference cell. With `anchor` set to a source index (of `network.sources`) or a source name, the reference cell is the cell of that source. A source named `"heaviest"` cannot be selected by name. An `anchor` that is not exactly one source raises `ValueError` with the two messages of [keep_anchor](#keep_anchor). `Protect` checks the anchor on every call, with every action.
- On a critical disagreement, when the reference cell exists and its key differs from the key of the decision, the decision gets the flag `critical_override`.
- A reference cell whose key is not one of the candidates has the same effect. `LVROVER` counts only the tokens on its path, so the reference token can be off the path. The same holds for a named reference source that `LVROVER` dropped: it is silent in every slot.
- A reference source that is silent in the slot (a member gap, see [Member gaps](gaps.md)) did not vote there. The slot has no reference cell: no `critical_override`, and `"keep_anchor"` does not switch. The action `"abstain"` still masks.

The flags describe the vote. The policy sets them before the action changes the decision.

### Actions

| Action | On a critical disagreement |
| :--- | :--- |
| `"flag"` | Only the flags. |
| `"keep_anchor"` | When a reference cell exists, the decision gets `kept_anchor` and no `critical_override`. When the reference cell differs from the vote, the decision also switches to the candidate of the reference cell. |
| `"abstain"` | The decision becomes the mask token `mask`, as with `Abstain(outcome="mask")`. It gets `abstained`. |

### Output times after a switch

A switch uses rules 1 and 2 of the output times, as the vote does. The tokens of the new candidate come from its output form, and keep their own times when a supporter of that form has times. Otherwise they take the span of the timed cell with the largest source weight, and the decision gets `time_borrowed`. The flags `time_borrowed`, `time_interpolated`, `split_merge`, `convention`, `joined` and `unproposed` of the old winner do not stay. A switch to a candidate with no source (see [contract](contract.md)) sets `unproposed`. Under `SplitMergeROVER`, a candidate that is a joined word gives the words that its supporter wrote, not the respelled form of the vote. When the token of the supporter came from the `convention` table, the switch gives the words of the canonical form and sets the flag `convention`. See [times](times.md).

## Blend

`pyrover.Blend` lets an external scorer, such as a language model, change the vote under rules.

```python no-run: a signature, not a program
Blend(scorer, threshold=5.0, protect=None)
```

`scorer(decision, network)` returns a mapping from candidate key to a score. A higher score is better, for example a log probability. A key that is not a candidate is ignored, because the output takes only candidate words. A candidate that the scorer leaves out has no score, and the scorer cannot choose it. `protect` is `None` or a `classes` mapping as in `Protect`.

### Rules

Let `v` be the key of the decision, after earlier policies. Let `s` be the scored candidate with the highest score. The earlier candidate in the ranking wins an equal score.

1. When no candidate has a score, or `s` equals `v`, nothing changes.
2. When `protect` is given and `v` or `s` is protected, nothing changes. The decision gets `scorer_blocked`.
3. When the two largest `vote_weight` values of the slot are equal, and `s` has that `vote_weight`, the decision switches to `s`. The rule uses the two largest values, not the first two ranked candidates, as `Abstain` does. It gets `scorer_tiebreak`. Any score margin is enough.
4. When `score(s) - score(v)` is at least `threshold`, the decision switches to `s`. It gets `scorer_override`. A missing score of `v` counts as minus infinity. The null candidate can win this way, and the word is removed.
5. Otherwise nothing changes.

A switch sets the times and the time flags as `Protect` does.

### Policy order

A `ROVER` runs its policies in the order of the `policies` list. Put `Protect` before `Blend`. Then the word that `Protect` keeps is final, and `protect` guards the same words in the slots that `Protect` only flags. A decision with the flag `abstained` (a mask or a null) or `kept_anchor` (the word of an anchor) from an earlier policy is final: `Abstain`, `Protect` and `Blend` do not change it. `Protect` still adds `critical_disagreement` to a final decision. A switch by `Protect` or `Blend` does not change `weight`.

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
decision = result.decisions[0]
print(result.text, result.tokens[0].start, result.tokens[0].end)  # x 1.0 2.0
print(sorted(decision.flags), decision.weight)  # ['kept_anchor', 'tie', 'time_borrowed'] 0.0
```

A side word is in dispute. The source with the largest weight wrote `destra`, but the other two sources outvote it. `Protect` flags the override.

```python
from pyrover import ROVER, Protect

rover = ROVER(policies=[Protect({"side": {"destra", "sinistra"}})])
result = rover.combine(["la porta destra", "la porta sinistra", "la porta sinistra"], weights=[2.0, 1.5, 1.5])
print(result.text)  # la porta sinistra
print(sorted(result.decisions[2].flags))  # ['critical_disagreement', 'critical_override']
```

A scorer overrules a vote of two against one, because its margin of 12 is above the threshold of 5.

```python
from pyrover import ROVER, Blend

scores = {"margherita": 0.0, "margarita": -12.0}
rover = ROVER(policies=[Blend(lambda decision, network: scores)])
result = rover.combine(["torta margherita", "torta margarita", "torta margarita"])
print(result.text)  # torta margherita
print(sorted(result.decisions[1].flags))  # ['scorer_override']
```
