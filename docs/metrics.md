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

All functions are in `pyrover.metrics`. `wer` and `edit_counts` are also in the top level of `pyrover`.

| You give | The function reads |
| :--- | :--- |
| a text | its words, split with `str.split`. The `tokenizer` option changes the split |
| a list | the list as it is |
| a `Token` in a list | its value, so `result.tokens` and the tokens of a [CTM file](io.md) go in as they are |
| a `Hypothesis` | the values of its tokens |
| a `Result` | nothing: it raises `TypeError` |

With `lower=True`, each string token is lowercased before the comparison.

A `Result` raises `TypeError` because its tokens are not always its words: `CharROVER` votes on characters. Pass `result.text` for the words or `result.tokens` for the tokens.

Every edit costs 1. The lowest cost wins, then the most hits.

Two pages have other measures:

- [Translation edit rate](ter.md): an edit rate that also counts shifts of blocks of words.
- [Diagnostics](diagnostics.md): the overlap of the errors of two sources, and the agreement of sources.

## edit_counts and wer

`edit_counts(reference, hypothesis)` counts the errors of one text. It returns `EditCounts(hits, substitutions, deletions, insertions)`. The properties `errors`, `reference_length` and `wer` follow from them.

`wer(references, hypotheses)` gives the error rate of many texts: it adds the counts of all pairs, then divides. `references` and `hypotheses` are lists with one entry for each utterance.

A bare string raises `TypeError`, because each character would be one utterance: pass `[text]`. `pyrover.bootstrap.segment_counts` in [Evaluation](evaluation.md) has the same rule.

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

## gleu

`gleu(a, b)` tells how much two texts resemble each other, from 0 (nothing shared) to 1 (equal). It takes two lists of words. It is the GLEU score of Wu et al. (2016, key `wu2016`, p. 8), and `HRRASA` uses it to compare two answers.

It counts the runs of 1, 2, 3 and 4 words of each text. The score is the number of shared runs, divided by the number of runs of the longer text. So the order of the two texts does not matter.

```python
from pyrover.metrics import gleu

print(gleu("the red cup".split(), "the red cap".split()))  # 0.5
```

Each text has 6 runs: 3 of one word, 2 of two words and 1 of three words. They share "the", "red" and "the red", so the score is 3 / 6. Two empty lists have the score 1.

## alignment

`alignment(reference, hypothesis)` shows which words belong together. It returns an optimal alignment as `(reference index, hypothesis index)` pairs in order:

| Pair | Meaning |
| :--- | :--- |
| `(i, j)` | a hit or a substitution |
| `(i, None)` | a deletion |
| `(None, j)` | an insertion |

```python
from pyrover.metrics import alignment

print(alignment("a b c", "a x c d"))  # [(0, 0), (1, 1), (2, 2), (None, 3)]
```

Tie rule: the backtrace starts at the end of both sequences. Among the alignments with the lowest cost and the most hits, each step prefers the pair, then the deletion, then the insertion.

### Memory and time of alignment

Up to 4 million table cells, the function keeps every row and backtraces from them. Above 4 million cells, it keeps one row in about sqrt(n) rows, and the backtrace rebuilds one block of rows at a time. It reads the same cells as the full table, so the alignment and the tie rule do not change.

| Pair of token lists | Mode | Time | Python memory |
| :--- | :--- | ---: | ---: |
| 1,990 by 1,990 | every row | about 0.5 seconds | 159 MB |
| 1,990 by 1,990 | one row in about sqrt(n) | about 0.8 seconds | 7.5 MB |
| 3,000 by 3,000 | one row in about sqrt(n) | about 1.9 seconds | 14 MB |

## sum_of_pairs

`sum_of_pairs(network)` counts how much the sources differ. It is the sum-of-pairs score of a network under unit cost. For each pair of sources, it counts the slots where the keys of the two cells differ, and it sums over all pairs.

A null cell is a key, so a slot where both sources are null does not count. The keys come from the key function of the network.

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

The total is 4:

- The first slot has no differing pairs.
- The slot with `b`, `x` and `b` has 2.
- The last slot holds `c`, `c` and a null, and has 2.

## class_counts

`class_counts(reference, hypothesis, classes)` counts the errors of each class of tokens, for example of the numbers. `classes` maps a name to one of these:

- a collection of values. A `str` in the place of the collection raises `TypeError`: give a list.
- a predicate. It is tested by truthiness, so `re.compile(r"\d").fullmatch` works.

A token counts in each class that holds it. The result maps each name to a `ClassCounts`:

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

`oracle_wer(network, reference)` gives the fewest errors that a choice among the sources can reach. It takes a `Network` or a `Result`, and returns an `OracleResult(errors, ref, path)`:

| Field | Meaning |
| :--- | :--- |
| `errors` | The lowest edit count of any path that takes one output form from each slot |
| `ref` | The number of reference tokens |
| `rate` | `errors / ref`, or `None` when `ref` is 0 |
| `path` | The chosen form of each slot: the value for a form of one token, a tuple for a form of more tokens, and `None` for the empty form |

```python
from pyrover import Hypothesis, ROVER
from pyrover.metrics import oracle_wer

result = ROVER().combine([Hypothesis.of(t) for t in ["red car runs", "red cat runs", "tan car jumps"]])
got = oracle_wer(result, "red cat jumps")
print(got.errors, got.path)  # 0 ('red', 'cat', 'jumps')
```

[OracleROVER](algorithms/OracleROVER.md) returns the path as a `Result`, with the words and the times of the chosen cells.

### What a form is

The form of a cell is the tuple of its token values. A null cell gives the empty form.

- A joined token of `SplitMergeROVER` counts as the words of its source.
- A token that the `convention` table produced counts as the words of its canonical form, so the bound holds for the output of a table.

When a token value is itself a tuple, a path entry of one token and of several tokens can look the same. `OracleROVER` gives the chosen tokens themselves.

### What can go below the oracle

The oracle is a lower bound for every output that takes one cell form per slot. That includes every voter that picks a cell form, and the policy switches (`Protect`, `Blend`, and `Abstain` with `keep_anchor`).

Other outputs can go below it:

- `Abstain` with `outcome="null"`, which can delete a word in a slot that has no null cell;
- the mask token of `Abstain` and `Protect`;
- a word of `TwoLevelROVER` that no source wrote;
- a free form of `Arbitrate`;
- a tag that `TagPairROVER` learned and no source gave.

### Ties of the oracle

Tie rule: from the last slot backwards, the form that comes first in the [first-support order](contract.md#25-slot-pyrovernetworkpy) of its slot wins. Inside one form, equal costs prefer the pair, then the insertion of a form token, then the deletion of a reference token.

The choice inside a form also fixes the reference position where the earlier slot ends, before that slot is chosen. For example, when the last slot can either replace the one reference word or insert after it, the pair wins. So the earlier slots end with no reference word consumed and choose the empty form.

### Cost of the oracle

The work grows with the reference length times the number of form tokens in the network. The memory grows with slots times forms times reference length. The figures are for three sources with 20% errors, with the peak process memory:

| Reference | Time | Memory |
| :--- | ---: | ---: |
| 500 words on 543 slots | 0.1 seconds | 28 MB |
| 1,500 words | 0.9 seconds | 127 MB |
| 3,000 words on 3,300 slots | 3.8 seconds | 464 MB |

---
[← Cross-scoring](cross-scoring.md) · [Home](index.md) · [Translation edit rate →](ter.md)
