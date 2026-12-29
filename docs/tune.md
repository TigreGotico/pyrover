# Tune: choose sources by cross-validation
<!-- agent-hint
covers: how to fit a vote to your data: the sources, their number and the parameters
source: pyrover/tune.py:select
generated: no
verify: .venv/bin/python -m pytest "tests/test_entry_pages.py::test_the_commands_of_a_page_run_as_written" "tests/test_examples.py::test_docs_examples[docs/tune.md]" -q
see: measure.md
-->

**In short.** When you have the correct text for some items, pyrover can try which of your systems to use in the vote, and report how well that choice does on items it did not see. You do not need this page to use ROVER.

New to this? Read [Choose sources and settings](guide/choosing.md) first.

## Smallest example

```python
from pyrover import ROVER, tune

items = [
    tune.Item(["the cat sad", "a cat sat", "the bat sat"], "the cat sat", "monday"),
    tune.Item(["a red fox", "the red box", "the led fox"], "the red fox", "tuesday"),
]
result = tune.select(ROVER, items)
print(result.final.sources, result.held_out_wer, round(result.best_single_held_out_wer, 2))  # (0, 1, 2) 0.0 0.33
```

Each item has three outputs, the correct text and a group name. The result says: use all three systems (numbers 0, 1 and 2). On the groups held back from the choice, the vote had no errors, and the best single system had one wrong word in three.

With three systems, three is the only size that it tries by default. Give `ks=[2, 3]` to try pairs too.

## Common tasks

- I want to run it on text files: [command line](cli.md#tune).
- I want to use the choice on new items: [use the choice](#use-the-choice).
- I want to keep one setting of a class at a value that I give: [from files](#from-files).
- I want to know how the choice is made: [procedure](#procedure).
- I want every argument and field: [API](#api).

## What tune.select does

`tune.select` fits a vote to your data when you have references for some items. It chooses three things:

- which sources vote
- how many of them vote
- the parameters of the vote.

It scores each choice on groups of items that the choice did not see. The score counts word errors, and the tables give the word error rate (WER).

### Why the score uses other items

The gain of a vote often comes from this choice and not from learned weights, and an in-sample choice looks better than it is. An in-sample score uses the same items for the choice and for the score.

The groups are split into parts, the folds. Each fold in turn is held out: its items do not take part in the choice, and they score it.

### With files

`pyrover tune --ref ref.txt a.txt b.txt c.txt` does the same and prints the `pyrover combine` command of the choice. See [command line](cli.md#tune). [From files](#from-files) shows how to fix a parameter.

## Example

```python
from pyrover import ROVER, tune

words = ["a b c d", "e f g h", "i j k l", "m n o p", "q r s t", "u v w x"]
wrong = {0: {1: "X"}, 1: {1: "X", 2: "Y"}, 2: {2: "Y"}, 3: {3: "Z"}, 4: {1: "X", 2: "Y", 3: "Z"}}
items = []
for reference, group in zip(words, "AABBCC"):
    sources = []
    for source in range(5):
        tokens = reference.split()
        for position, token in wrong[source].items():
            tokens[position] = token
        sources.append(" ".join(tokens))
    items.append(tune.Item(sources, reference, group))

result = tune.select(lambda: ROVER(), items, ks=(3, 5), subsets="all")
print(sorted(result.final.sources), result.held_out_wer, result.best_single_held_out_wer)  # [0, 2, 3] 0.0 0.25
assert sorted(result.final.sources) == [0, 2, 3]  # the vote of sources 0, 2 and 3 is exact
assert result.held_out_wer == 0.0
assert result.best_single_held_out_wer == 0.25  # the best single source has 1 error in 4 words
```

## Use the choice

`final.sources` holds the indices of the sources, best first, and `final.params` the parameters. Give the sources of each item to the class in that order, because the order decides ties:

```python
engine = ROVER(**result.final.params)
item = items[0]
print(engine.combine([item.sources[i] for i in result.final.sources]).text)  # a b c d
```

On the [command line](cli.md#tune), `pyrover tune` prints the `pyrover combine` command of the choice.

## From files

To fix a parameter of a class, give it with `--param`. Here three systems heard three recordings, in [CTM files](io.md#ctm). The third system gives no confidence, so `MaxConfidenceROVER` needs `default_conf`:

```bash
printf 'r1 1 0.00 0.40 light 0.30\nr2 1 0.00 0.40 door 0.90\nr3 1 0.00 0.40 cold 0.80\n' > a.ctm
printf 'r1 1 0.00 0.40 night 0.95\nr2 1 0.00 0.40 floor 0.40\nr3 1 0.00 0.40 cold 0.70\n' > b.ctm
printf 'r1 1 0.00 0.40 night\nr2 1 0.00 0.40 door\nr3 1 0.00 0.40 gold\n' > c.ctm
printf 'r1 1 0.00 0.40 night\nr2 1 0.00 0.40 door\nr3 1 0.00 0.40 cold\n' > ref.ctm
pyrover tune --format ctm --ref ref.ctm a.ctm b.ctm c.ctm --class MaxConfidenceROVER --param default_conf=0.8
```

```text
held-out groups  sources  parameters  train WER (%)  held-out WER (%)
r3                 c,a,b           -           0.00              0.00
r1                 a,b,c           -           0.00              0.00
r2                 b,a,c           -           0.00              0.00

held-out WER (%)                           0.00
in-sample WER (%)                          0.00
best single, held-out WER (%)            100.00
best single system                            a
final sources                             a,b,c
final parameters               default_conf=0.8

pyrover combine --class MaxConfidenceROVER --param default_conf=0.8 --format ctm -- a.ctm b.ctm c.ctm
```

The column `parameters` has the parameters of `--grid` only, so it is `-` here. The last line is the `pyrover combine` command of the choice. It keeps `default_conf=0.8`.

## Procedure

1. **Folds.** The groups (speakers, recordings, sets) form the folds. By default each group is one fold.
2. **Rank.** For each fold, the other items are the training part. The sources rank by their summed errors on the training part. A tie goes to the lower source index.
3. **Candidates.** Each candidate is a subset of sources and one combination of parameters. `subsets="prefix"` has one subset for each size in `ks`: the best sources of the ranking. `subsets="all"` has every subset of each size.
4. **Choice.** Each candidate gets its errors on the training part. The choice is the smallest by (errors, subset size, position of the parameters in the grid, subset as a sorted tuple of indices).
5. **Score.** The chosen subset votes with its sources in rank order, best first. The held-out part scores this vote.
6. **Final.** The same procedure on all items gives `final`.

With `folds=n` the groups sort by the SHA-256 hex digest of `repr(group)`, and fold `i` holds the groups at positions `i`, `i + n`, ...

### How the errors are counted

The errors are `edit_counts(reference, output).errors`. The type of the reference decides what is compared:

| Reference | What is compared |
| :--- | :--- |
| a string | The reference is split on white space and compared with the `text` of the output, also split on white space. |
| a sequence | It is compared with the `values` of the output and of each source, so tokens of any type work, for example integers. The `detokenizer` has no effect. |
| a `Token` in a reference | It counts by its value. |
| a `Hypothesis` | It counts by the values of its tokens, so an item of `pyrover.io.read_ctm` can be the reference. |
| a `Result` | It raises `TypeError`: pass its `text` or its `tokens`. |

For a string reference:

- A class that votes on characters, such as `CharROVER`, is scored in words.
- A `detokenizer` that puts no white space between the words gives one long word, and so gives errors.

The denominator of the WER is the number of reference tokens. Errors on references with no tokens give a WER of `inf`, as `EditCounts.wer` does.

### How a single source is compared

A single source is compared in the same unit: for a string reference, its values are written as text, with one space between two values, and split on white space. The `detokenizer` has no effect on a single source.

The `normalizer` of the class also applies to the vote only, because `make` can give another normalizer for each combination of parameters. To compare both on normalised text, normalise the sources and the references before `select`.

## API

```python no-run: a signature, not a program
tune.select(make, items, *, ks=None, grid=None, subsets="prefix", folds=None, fit=False)
```

| Argument | Meaning |
| :--- | :--- |
| `make` | `make(**params)` returns an object with `combine(hypotheses)`. The result is a string, split on white space, or has `values` and `text`. |
| `items` | `tune.Item(sources, reference, group)`. `sources` has one entry per source, in the same order for all items. |
| `ks` | The sizes to try. `None`: every size from 3 to the number of sources. An even size can win, because the best source wins the ties. |
| `grid` | `{name: [values]}`. Every combination is tried, in the order of `itertools.product`. `None`: no parameters. |
| `subsets` | `"prefix"` or `"all"`. |
| `folds` | `None`: leave one group out. An integer of 2 or more: that number of folds. |
| `fit` | `True`: call `obj.fit(train_sources, train_references)` on the training part before scoring. |

With `fit=True`, `train_sources[j]` holds the chosen sources of training item `j`, in vote order. A class whose `fit` takes no references, such as `OneCoinROVER`, needs a [wrapper](#a-fit-without-references).

### Errors

`TypeError` is raised for `sources` of an item in these forms:

- a generator, because `select` reads the sources more than once. Give a list or a tuple.
- a bare string. Pass `[text]`.

`ValueError` is raised in these cases:

| Argument | Case |
| :--- | :--- |
| `items` | no items, items with different numbers of sources, or fewer than 2 groups |
| `folds` | fewer groups than folds |
| `ks` | a size below 2 or above the number of sources, or `ks=None` with fewer than 3 sources |
| `grid` | a parameter with no values |
| `subsets` | an unknown value, or `subsets="all"` with more than 12 sources |

### Groups that keep their fold

The fold of a group comes from `repr(group)`. Use groups whose `repr` is the same in each process, such as strings, numbers and tuples of them. The default `repr` of an object holds its memory address, so its fold can change from one run to the next.

### The result

`select` returns a frozen `tune.Selection`:

| Field | Meaning |
| :--- | :--- |
| `folds` | One `tune.Fold` for each fold: `held_out_groups`, `sources` (indices, best first), `params`, `train_errors`, `train_words`, `held_out_errors`, `held_out_words`. |
| `held_out_wer` | Pooled held-out errors divided by pooled held-out words. |
| `in_sample_wer` | The chosen configuration of each fold on its own training part, pooled. |
| `best_single_held_out_wer` | The best source of each training part, scored on the held-out part, pooled. |
| `best_single` | The index of the source with the fewest errors over all items. The first of equal sources. |
| `final` | `tune.Final(sources, params, errors, words)`, chosen on all items. |

The difference between `in_sample_wer` and `held_out_wer` is the optimism of the choice. `best_single_held_out_wer` is the baseline that the vote must beat.

## A fit without references

`OneCoinROVER.fit` takes only the sources. Give `select` a subclass that drops the references:

```python
from pyrover import OneCoinROVER


class OneCoinTune(OneCoinROVER):
    def fit(self, sources, references):
        return super().fit(sources)


tune.select(OneCoinTune, items, fit=True)
```

## Prefix or all

Use `"prefix"` first.

| | `"prefix"` | `"all"` |
| :--- | :--- | :--- |
| What it tries | one subset for each size | every subset of each size |
| Cost | At least `len(ks)` votes for each parameter combination and item. A fold that ranks the sources in another order adds votes | The same, with every subset in place of `len(ks)`. The number grows with the binomial coefficient: 5 sources give 10 subsets of size 3, 12 sources give 220 |
| What to know | It assumes that a good vote uses the good sources. | It finds subsets that the ranking hides, for example sources that make different errors. |
| Limit | none | It refuses more than 12 sources. |

### What is computed again

With `fit=True` the engine is built and fitted again for each candidate and fold, so nothing is reused between folds. Without `fit`, a vote is computed once for each item, parameter combination and ordered list of sources. Folds that rank the sources in the same order share it.

## Parameters with one value for each source

`tune.select` changes the order of the sources. A parameter that counts the sources by position, such as `weights` of `ROVER`, then gives its values to other sources. Python raises an error only when the number of values differs from the number of sources in a vote.

Do not set one in the class that you tune. The command `pyrover tune` refuses [most of these parameters](cli.md#fixed-values-with---param).

## Why the best source votes first

The merge order decides ties (see [Source order](order.md)). The sources with the fewest training errors come first, so a tie goes to the source that is most likely right. The same order holds for every item.

---
[← Choose a class](choose.md) · [Home](index.md) · [Measure →](measure.md)
