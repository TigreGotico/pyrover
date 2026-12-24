# Metrics

**In short.** These functions count the errors of a text against the correct text. Use them to see how good a system or a combination is. You do not need this page to use ROVER.

New to this? Read [Did it help?](guide/measuring.md) first.

## Quick example

```python
from pyrover import wer

print(round(wer(["the cat sat"], ["the cat sad"]), 2))  # 0.33
```

One word of the three is wrong, so the word error rate (WER) is 0.33.

## Common tasks

- I want the error rate of a text: [edit_counts and wer](#edit_counts-and-wer).
- I want to see which words do not match: [alignment](#alignment).
- I want errors for one kind of word, such as numbers: [class_counts](#class_counts).
- I want the fewest errors possible when each place takes what one source has there: [oracle_wer](#oracle_wer).
- My counts differ from jiwer: [ties against jiwer](#ties-against-jiwer).
- I want to count how much the sources differ: [sum_of_pairs](#sum_of_pairs).

## How the functions read text

All functions are in `pyrover.metrics`. `wer` and `edit_counts` are also in the top level of `pyrover`. A text argument is split with `str.split`. A list is used as it is. The `tokenizer` option changes the split. With `lower=True`, each string token is lowercased before the comparison.

A `Token` counts by its value, so `result.tokens` and the tokens of a [CTM file](io.md) go in as they are. A `Hypothesis` counts by the values of its tokens. A `Result` raises `TypeError`, because its tokens are not always its words: `CharROVER` votes on characters. Pass `result.text` for the words or `result.tokens` for the tokens.

Every edit costs 1. The lowest cost wins, then the most hits. For an edit rate that also counts shifts of blocks of words, see [Translation edit rate](ter.md). For the overlap of the errors of two sources and the agreement of sources, see [diagnostics](diagnostics.md).

## edit_counts and wer

`edit_counts(reference, hypothesis)` returns `EditCounts(hits, substitutions, deletions, insertions)`. The properties `errors`, `reference_length` and `wer` follow from them. `wer(references, hypotheses)` adds the counts of all pairs, then divides. `references` and `hypotheses` are lists with one entry for each utterance. A bare string raises `TypeError`, because each character would be one utterance: pass `[text]`. `pyrover.bootstrap.segment_counts` in [Evaluation](evaluation.md) has the same rule.

```python
from pyrover import ROVER, edit_counts, wer

c = edit_counts("the cat sat", "the hat sat down")
print(c.hits, c.substitutions, c.deletions, c.insertions)  # 2 1 0 1
print(wer(["a b", "c"], ["a x", "c"]))  # 0.3333333333333333

result = ROVER().combine(["a b", "a b", "a x"])
print(wer(["a b"], [result.tokens]), wer(["a b"], [result.text]))  # 0.0 0.0
```

Tie rule: none is needed. The counts of all best alignments are equal.

### Ties against jiwer

Several alignments can have the lowest cost. pyrover takes one with the most hits. jiwer can take another, so its `hits`, `substitutions`, `deletions` and `insertions` can differ. The number of errors is the same, so the WER is the same.

```python
c = edit_counts("a b", "b c")
print(c.hits, c.substitutions, c.deletions, c.insertions, c.errors)  # 1 0 1 1 2
```

For this pair, jiwer 4.0.0 gives 0 hits and 2 substitutions.

## alignment

`alignment(reference, hypothesis)` returns an optimal alignment as `(reference index, hypothesis index)` pairs in order. `(i, j)` is a hit or a substitution. `(i, None)` is a deletion. `(None, j)` is an insertion.

```python
from pyrover.metrics import alignment

print(alignment("a b c", "a x c d"))  # [(0, 0), (1, 1), (2, 2), (None, 3)]
```

Tie rule: the backtrace starts at the end of both sequences. Among the alignments with the lowest cost and the most hits, each step prefers the pair, then the deletion, then the insertion.

Memory: up to 4 million table cells, the function keeps every row and backtraces from them. A pair of 1,990 by 1,990 tokens takes about 0.5 seconds and 159 MB of Python memory. Above 4 million cells, the function keeps one row in about sqrt(n) rows. The backtrace rebuilds one block of rows at a time. It reads the same cells as the full table, so the alignment and the tie rule do not change. The same pair of 1,990 tokens in this mode takes about 0.8 seconds and 7.5 MB. A pair of 3,000 by 3,000 tokens takes about 1.9 seconds and 14 MB.

## sum_of_pairs

`sum_of_pairs(network)` is the sum-of-pairs score of a network under unit cost. For each pair of sources, it counts the slots where the keys of the two cells differ, and it sums over all pairs. A null cell is a key, so a slot where both sources are null does not count. The keys come from the key function of the network.

```python
from pyrover import ROVER
from pyrover.metrics import sum_of_pairs

network = ROVER().align(["a b c", "a x c", "a b"])
print(network.pretty())
print(sum_of_pairs(network))  # 4
```

```text
a b c
a x c
a b *
```

The slot with `b`, `x` and `b` has 2 differing pairs. The last slot holds `c`, `c` and a null, and has 2 differing pairs. The first slot has none. The total is 4.

## class_counts

`class_counts(reference, hypothesis, classes)` counts the errors of each class of tokens. `classes` maps a name to a collection of values or to a predicate. A `str` in the place of the collection raises `TypeError`: give a list. A predicate is tested by truthiness, so `re.compile(r"\d").fullmatch` works. A token counts in each class that holds it. The result maps each name to a `ClassCounts`.

| Field | Meaning |
| :--- | :--- |
| `ref` | Reference tokens of the class |
| `hits` | Reference tokens of the class that match |
| `substitutions` | Reference tokens of the class replaced by another value |
| `deletions` | Reference tokens of the class that are deleted |
| `insertions` | Hypothesis tokens of the class that are inserted |
| `confusions` | Substitutions into the class from a value outside the class |
| `errors` | `substitutions + deletions + insertions` |
| `rate` | `errors / ref`, or `None` when `ref` is 0 |

```python
from pyrover.metrics import class_counts

got = class_counts("the cat sat", "the hat sat down", {"animals": {"cat", "hat"}, "all": lambda w: True})
print(got["animals"].substitutions, got["animals"].rate)  # 1 1.0
print(got["all"].insertions, got["all"].rate)  # 1 0.6666666666666666
```

With `lower=True`, the tokens are lowercased and the class members are not. Give lowercase members, or a predicate.

Tie rule: the counts come from `alignment`, with the rule of that function.

## oracle_wer

`oracle_wer(network, reference)` returns an `OracleResult(errors, ref, path)`. It takes a `Network` or a `Result`. `errors` is the lowest edit count of any path that takes one output form from each slot. The form of a cell is the tuple of its token values. A joined token of `SplitMergeROVER` counts as the words of its source. A token that the `convention` table produced counts as the words of its canonical form, so the bound holds for the output of a table. A null cell gives the empty form. `rate` is `errors / ref`, or `None` when `ref` is 0. `path` holds the chosen form of each slot: the value for a form of one token, a tuple for a form of more tokens, and `None` for the empty form. When a token value is itself a tuple, a path entry of one token and of several tokens can look the same. `OracleROVER` gives the chosen tokens themselves.

```python
from pyrover import Hypothesis, ROVER
from pyrover.metrics import oracle_wer

result = ROVER().combine([Hypothesis.of(t) for t in ["red car runs", "red cat runs", "tan car jumps"]])
got = oracle_wer(result, "red cat jumps")
print(got.errors, got.path)  # 0 ('red', 'cat', 'jumps')
```

The oracle is a lower bound for every output that takes one cell form per slot. That includes every voter that picks a cell form, and the policy switches (`Protect`, `Blend`, and `Abstain` with `keep_anchor`). Other outputs can go below it: `Abstain` with `outcome="null"`, which can delete a word in a slot that has no null cell; the mask token of `Abstain` and `Protect`; a word of `TwoLevelROVER` that no source wrote; a free form of `Arbitrate`; and a tag that `TagPairROVER` learned and no source gave.

[OracleROVER](algorithms/OracleROVER.md) returns the path as a `Result`, with the words and the times of the chosen cells.

Tie rule: from the last slot backwards, the form that comes first in the [first-support order](contract.md#25-slot-pyrovernetworkpy) of its slot wins. Inside one form, equal costs prefer the pair, then the insertion of a form token, then the deletion of a reference token. The choice inside a form also fixes the reference position where the earlier slot ends, before that slot is chosen. For example, if the last slot can either replace the one reference word or insert after it, the pair wins, so the earlier slots end with no reference word consumed and choose the empty form.

Cost: the work grows with the reference length times the number of form tokens in the network. The memory grows with slots times forms times reference length. A reference of 500 words on 543 slots takes 0.1 seconds and 28 MB. A reference of 1,500 words takes 0.9 seconds and 127 MB. A reference of 3,000 words on 3,300 slots takes 3.8 seconds and 464 MB (peak process memory, three sources with 20% errors).

---
[← Cross-scoring](cross-scoring.md) · [Home](index.md) · [Translation edit rate →](ter.md)
