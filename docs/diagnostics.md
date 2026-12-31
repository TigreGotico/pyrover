# Diagnostics

**In short.** These functions count how alike your systems are, how many mistakes they share and how often they differ. Use them when a combination does not help. You do not need this page to use ROVER.

New to this? Read [When a vote fails](guide/limits.md) first.

## Quick example

```python
from pyrover.diagnostics import agreement

for pair in agreement([["the cat sat", "the cat sat", "a cat sat"]]):
    print(pair.a, pair.b, round(pair.agreement, 2))
```

```text
0 1 1.0
0 2 0.67
1 2 0.67
```

Systems 0 and 1 wrote the same words (1.0), and system 2 differs from both in one word of three.

## Common tasks

- I want to see the words where the systems differ: [print the slots](#print-the-slots-where-the-sources-disagree).
- I want to know how alike two systems are, with no correct text: [agreement](#agreement).
- I want to know how many mistakes two systems share: [error_overlap](#error_overlap).
- I want to know which system the vote follows: [contested](#contested).
- I want to know what the numbers leave out: [limits](#limits).

## The functions

The functions of `pyrover.diagnostics` tell you why a combination helps or does not help. They are original to pyrover.

- `agreement` and `error_overlap` look at the sources before the vote.
- `contested` looks at the results after the vote.

They are not algorithms, so they are not in `pyrover.catalogue()`. Import them from `pyrover.diagnostics`.

## Input

`agreement` and `error_overlap` take `items`: a list with one entry for each utterance.

- An entry is a list of the hypotheses of the sources, in the same source order for all entries.
- A hypothesis is a string, a list of tokens or a `Hypothesis`.
- A source is its position in the entry. Its name is the `source` of the first entry when that is a `Hypothesis` with a source, else the position as a string.
- `tokenizer` and `lower` work as in [edit_counts](metrics.md).

All counts add over the items. The functions return one record for each pair of sources `(a, b)` with `a < b`, in lexicographic order.

## agreement

`agreement(items)` says how alike two sources are, and it needs no reference. It returns `PairAgreement(a, b, names, hits, tokens_a, tokens_b, agreement)`.

- `hits`: the hits of `edit_counts(a, b)`, added over the items. The count is the same with `a` and `b` swapped.
- `tokens_a`, `tokens_b`: the tokens of each source.
- `agreement` = 2 * `hits` / (`tokens_a` + `tokens_b`). It is `None` when both sources have no token. It is 1 for equal sources.

Sources with a high agreement make the same words, so a vote between them adds little.

## error_overlap

`error_overlap(references, items)` counts the mistakes that two sources share. It aligns each source to the reference with `pyrover.metrics.alignment`.

- A reference word is wrong when the alignment deletes it or pairs it with another token.
- The wrong output of a word is that token, or a marker for a deleted word. Two deleted words have the same wrong output.

It returns `PairErrors(a, b, names, words, wrong_a, wrong_b, both, same, a_only, b_only, same_share, joint_ratio)`:

| Field | Meaning |
| :--- | :--- |
| `words` | reference words |
| `wrong_a`, `wrong_b` | reference words that the source gets wrong |
| `both` | words that both sources get wrong |
| `same` | of `both`, the words with the same wrong output |
| `a_only` | `wrong_a` - `both`: the words that `b` gets right and `a` gets wrong, so what `b` can repair |
| `b_only` | `wrong_b` - `both` |
| `same_share` | `same` / `both`; `None` when `both` is 0 |
| `joint_ratio` | `both` * `words` / (`wrong_a` * `wrong_b`); `None` when `wrong_a` or `wrong_b` is 0 |

A `joint_ratio` of 1 means that the errors are independent. Above 1, the sources share errors.

In a slot of `ROVER`, a shared wrong output wins when it has more weight than each other candidate, or when it ties and comes first in the merge order. So two of five equal sources can be enough, when the other three differ from one another.

See [shared errors](shared-errors.md). [Benchmark](benchmark.md#shared-errors) gives the numbers for 13 real systems.

## contested

`contested(results)` says which source the vote follows when the sources differ. It takes the `Result` list of a vote and returns `Contest(slots, contested, ties, wins, sole_wins, names, unmatched)`.

- `slots`: all decisions. `contested`: decisions with 2 or more candidates. `ties`: decisions with the flag `tie`.
- `wins[i]`: contested decisions where source `i` supports the winning candidate, the candidate whose key is the key of the decision.
- `sole_wins[i]`: of those, the decisions where source `i` is the only supporter.
- `unmatched`: contested decisions with no winner among the sources. They give no win to any source.

A source with many `wins` is the source that the vote follows when the sources differ. A source with no `sole_wins` never decides a slot alone.

### When a decision is unmatched

- The key of the decision is no candidate key, as after `Abstain(outcome="mask")`.
- The decision has the flag `abstained`, as after `Abstain(outcome="null")`.
- The winner has no source, as in `TagPairROVER` when no source proposed the winning tag.

A decision with the flag `kept_anchor` gives the win to the sources of the anchor word.

### What a source index means

A source index is the index in `Result.network.sources`. For most classes, that is the position in the list that the caller gave to `combine`, and it does not depend on `order`. The exceptions:

- With N-best lists (`NBestROVER`, `MBRDecoding`, and `combine_nbest` of `ConsensusMT` and `MultiSkeletonMT`), an index counts hypotheses and not lists.
- `NBestROVER`, `MBRDecoding` and `LVROVER` can leave sources out of the network. Then the index counts the sources that stay, and it can point to another source in another result.
- `ISRIVote(nearest=n)` keeps the `n` [most typical texts](algorithms/ISRIVote.md#the-nearest-texts) and puts the most typical one first. So index 0 can be any text of the caller, also when no text is left out.

So every result needs the same sources in the same order. `contested` raises `ValueError` in these cases:

- The number of the sources, their names (`Hypothesis.source`) or the order of the names differ between two results.
- A result left a source out (`Result.dropped` is not empty), and a source that stays has no name.
- The engine changed the order of the sources (`Result.network.reordered` is `True`), and a source has no name.

Give each source its own name. `names[i]` is the source of `wins[i]` and `sole_wins[i]`.

**With `NBestROVER` and `MBRDecoding`, give each `NBestList` its own `source`.** The hypotheses of lists with no name are `#1`, `#2` and so on, the same in each list. So `contested` can add the wins of different lists together with no error ([issue 28](https://github.com/TigreGotico/pyrover/issues/28)).

**With `combine_nbest` of `ConsensusMT` and `MultiSkeletonMT`, give each hypothesis its own `source`**, for example `Hypothesis.of(text, source="asr1#1")`. The method takes no `NBestList`, and it gives no names. When the lists of two results differ in length, one index can be a hypothesis of different lists. Without names, `contested` can then add the wins of these lists together with no error.

### Results with different sources or orders

With `LVROVER` and `ISRIVote(nearest=n)`, the sources that stay or their order can change from one item to the next. Then `contested` refuses the list of results, also with names. Call it once for each result, and add the wins by name:

```python
from collections import Counter

from pyrover import Hypothesis, ISRIVote
from pyrover.diagnostics import contested

pages = [
    ["the cat sat", "the cat sat", "the cot sat", "zzz qqq"],
    ["zzz qqq", "a big dog", "a big dog", "a bog dog"],
]
wins = Counter()
for texts in pages:
    sources = [Hypothesis.of(text, source=f"scan{i}") for i, text in enumerate(texts, 1)]
    c = contested([ISRIVote(nearest=3).combine(sources)])
    wins.update(dict(zip(c.names, c.wins)))
print(dict(wins))
```

```text
{'scan1': 1, 'scan2': 2, 'scan3': 1, 'scan4': 0}
```

`ISRIVote` votes on characters, so these counts are characters and not words.

A source that is left out of a result gets no win there, and `names` does not have it. So its sum can be lower only because it voted in fewer results.

## Example

```python
from pyrover import ROVER
from pyrover.diagnostics import agreement, contested, error_overlap

refs = ["the cat sat on the mat", "turn the light on"]
items = [
    ["the cat sat on the mat", "the cat sat on a mat", "a cat sat on the mat"],
    ["turn the light on", "turn a light on", "turn a light off"],
]
for p in agreement(items):
    print("agreement", p.a, p.b, p.hits, p.agreement)
for p in error_overlap(refs, items):
    print("errors", p.a, p.b, p.wrong_a, p.wrong_b, p.both, p.same, p.joint_ratio)
c = contested([ROVER().combine(item) for item in items])
print("contest", c.slots, c.contested, c.ties, c.wins, c.sole_wins)
```

```text
agreement 0 1 8 0.8
agreement 0 2 7 0.7
agreement 1 2 7 0.7
errors 0 1 0 2 0 0 None
errors 0 2 0 3 0 0 None
errors 1 2 2 3 1 1 1.6666666666666667
contest 10 4 0 (3, 3, 2) (0, 0, 0)
```

Source 1 and source 2 both write "a" for "the" in the second item (`both` 1, `same` 1). `wrong_a` is 0 for source 0, so its `joint_ratio` is `None`.

## Print the slots where the sources disagree

`contested` gives counts. To see the words, read the decisions of a result. A slot with two or more candidates is a slot where the sources disagree:

```python
sources = ["turn the light on", "turn a light on", "turn a light"]
result = ROVER().combine(sources)
for decision in result.decisions:
    if len(decision.candidates) > 1:
        votes = {c.key: c.sources for c in decision.candidates}
        print(decision.index, "winner:", decision.key, "votes:", votes, sorted(decision.flags))
```

```text
1 winner: a votes: {'a': (1, 2), 'the': (0,)} []
3 winner: on votes: {'on': (0, 1), None: (2,)} []
```

- `decision.key` is the winner. The key `None` is the null: the source has no word there.
- `candidates` holds each word of the slot, best first, and `sources` are the positions of the sources that gave it.
- The flag `tie` marks a slot where the two best candidates have the same score. [Flags](contract.md#6-result-pyroverresultpy) gives the exact rule.

For files, `pyrover inspect` prints all slots of one item: see [inspect](cli.md#inspect). The fields are in the [contract](contract.md#6-result-pyroverresultpy).

## Limits

- The error map has the reference words only. A token that a source inserts is in no map, so `error_overlap` does not count insertions.
- The pair numbers do not tell how many sources share an error. Three sources that share one error look like three pairs.
- `agreement` counts hits of one optimal alignment per pair, not of the network. It is not the agreement of the slots of a vote.
- `contested` counts decisions, not words. A decision with a joined span is one decision.
- A word error counts the same for every word. The numbers do not weigh rare or long words.

---
[← Confidence intervals](evaluation.md) · [Home](index.md) · [Benchmark →](benchmark.md)
