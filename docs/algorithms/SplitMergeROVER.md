# SplitMergeROVER

**In short.** Some systems write two words where others write one, for example "ice cream" and "icecream". This class first sees that the letters are the same, so that both forms vote together. Then it votes as `CrowdKitROVER` does.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

```python
from pyrover import ROVER, SplitMergeROVER

texts = ["I like icecream", "I like ice cream", "I like ice scream"]
print(ROVER()(texts))            # I like ice icecream
print(SplitMergeROVER()(texts))  # I like ice cream
```

`ROVER` lines up "icecream" with the second word of "ice cream", and the output repeats "ice". `SplitMergeROVER` joins "ice cream" to the form that another source wrote, and votes. Then it writes the spelling that has the most votes. Here each spelling has one vote, and the longer one wins.

## When to use it

- Use it when your systems often disagree about where one word ends and the next starts.
- Use it when you have a list of forms that must be written in one way (the `convention` table).
- Do not use it when the sources have no boundary disagreement (use [`CrowdKitROVER`](CrowdKitROVER.md)): it can then join two real words into one.
- Do not expect a general gain: on six public speech sets the repair gave no clear one.

**Label: alternative.** No difference shown: The repair of this class gave no clear gain over `CrowdKitROVER` on six public speech sets (exploratory, no interval) ([when it helps and hurts](../algorithms/SplitMergeROVER.md#when-it-helps-and-hurts)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` (all 1) | One weight for each source. |
| `null_penalty` | 1.0 | Factor on the weight of the null candidate. |
| `mbr` | 0.0 | 0 is the count vote. A value above 0 is the minimum-risk vote. |
| `align21` | `False` | Use the cost of Part 2. The split/merge aligner has its own cost, so `align21=True` with a `cost` argument raises `ValueError`. With `align21=False`, `cost` goes to `CrowdKitROVER`. |
| `max21` | 0.25 | The largest `c` of a 2:1 move. |
| `convention` | `None` | A mapping from a form to its canonical form (Part 3). |
| `key` | `None` | The key function of the network, `pyrover.network.default_key` when `None`. See [With a key](#with-a-key). |

Other keyword arguments go to `CrowdKitROVER`. `voter` replaces the voter that `mbr` and `null_penalty` build, and a non-default `mbr` or `null_penalty` with it raises `ValueError` (see [the contract](../contract.md), section 5.5).

The stages are public:

| Name | What it does |
| :--- | :--- |
| `JoinSplits(max_n=3, convention=None).join(hypotheses)` | Returns the joined hypotheses. |
| `JoinSplits.spellings(joined)` | Returns the spelling of each joined value. |
| `pyrover.splitmerge.SplitMergeCost(max21)` | The cost of Part 2. |

## Part 1: join the splits

`SplitMergeROVER` is `CrowdKitROVER` with a repair step for split and merged words. Different sources write "go on" and "goon" for the same word. Without repair, the two forms are two candidates in two [slots](../concepts.md#glossary). With repair, they vote in one slot.

`pyrover.splitmerge.JoinSplits` runs before alignment. It is always on. It joins only a run of `str` tokens, and only to a `str` value of another source. A value that is not a `str` is never joined and never changed.

### Which tokens are joined?

Let `V_i` be the set of `str` token values of source `i`. Let `O_i` be the union of `V_j` for every other source `j`, minus `V_i`. In plain words, `O_i` holds the words that only the other sources wrote.

1. Scan source `i` from left to right with index `k`.
2. At `k`, try `n = 3`, then `n = 2`. Skip a run that holds a value that is not a `str`.
    - When the tokens `k` to `k + n - 1` joined with no separator are in `O_i`, replace them by one token with the joined value. Record the occurrence of the form (the `n` tokens joined with one space). Move `k` on by `n`.
    - Otherwise keep the token and move `k` on by 1.
3. After all sources are scanned, look at each token of each new token list. When its value is a joined value and is also in the original list of the same source, record the occurrence of the merged form (the value itself).
4. Vote on the new token lists as `CrowdKitROVER` does.
5. The spelling of a joined value is the recorded form with the largest key `(summed weight, length, form)`. Each occurrence adds the weight of its source. A winning token that holds a joined value is written with the spelling.

### What does a joined token hold?

- **Times:** the start of the first token and the end of the last. When any token has no times, the joined token has none.
- **Confidence:** the mean of the confidences, or `None` when any is `None`.
- **Parts:** a joined token is a `JoinedToken` ([contract](../contract.md), section 2.1) that holds the tokens it replaces (its `parts`).
- **`meta`:** `None`. A `meta` of a source token never marks a join.

Every output token is a plain `Token`.

### How is the winner written?

When the spelling is a split form, the decision gets one token for each word, and the flag `split_merge`. The times come from one of two places:

- When the output token was joined from parts that spell the same words and all have times, the decision gets those parts with their own times.
- Otherwise the span of the token goes to the words in equal parts.

A merged spelling leaves one token and no flag. Only a winner of one token is respelled. A winner of two or more tokens (a `Span` from the 2:1 move) keeps its tokens as written.

The respelling runs before the policies, so a policy sees the final tokens.

### When is the flag `joined` set?

The decision gets the flag `joined` when at least one supporter of the winning candidate has a cell that comes from a join. Such a cell is one of these:

- a joined token with two or more parts.
- a cell of two or more tokens from the 2:1 move.

A single token that the `convention` table respells is not a join: it gets `convention` only. A decision that no join supports does not get the flag `joined`.

The flag is set whatever the spelling of the winner, with `split_merge` or `convention` as well. `joined` describes the vote, so a policy that changes the winner removes it.

## Part 2: the 2:1 move

With `align21=True`, the aligner can put two tokens of one source against one slot. The alignment cost then changes to the table below.

The normalised distance of two strings is the character edit distance (insert, delete, substitute, cost 1) of the strings without spaces, divided by the longer length, and at least 1.

| Move | Cost |
| :--- | :--- |
| One token against a slot | 0 when its key is a candidate. Else the smallest normalised distance to a non-null candidate. 1 when the slot has only the null candidate. |
| Two tokens against one slot | `c` = 0 when the two values joined by one space are the form of a candidate key. Else the smallest normalised distance to a non-null candidate. Allowed only when `c <= max21`. The cost is `c + 0.5`. |
| Delete | 0 when the slot holds the null candidate, else 1. |
| Insert | 1. |
| Split | not allowed. |

The 2:1 move needs two `str` values. It compares them only with the candidates that are `str` values, and with the cells that hold only `str` values.

The cell of a 2:1 move holds two tokens. Its key is `Span((a, b))`, with the form "a b". It is a different candidate from "ab". Part 1 runs before Part 2.

### Exact rules

- The boundary is `unit`. Ties go to the pair, delete, insert, merge, in this order.
- With `align21=True` and `mbr > 0`, the risk distance joins the two words of a `Span` key without a space, so "porta bagagli" is measured as "portabagagli". A custom voter for this case passes `join=""`.

## Part 3: the convention table

Sources can write one word in several ways that the vote does not see as one word, for example "sopra tutto" and "sopratutto". The option `convention` is a mapping from a form to its canonical form, for example `{"sopra tutto": "soprattutto", "sopratutto": "soprattutto"}`.

A form is one token value, or several token values joined with one space (the form that Part 1 records).

```python
from pyrover import SplitMergeROVER

table = {"sopra tutto": "soprattutto", "sopratutto": "soprattutto"}
texts = ["mi piace sopra tutto", "mi piace soprattutto", "mi piace sopra tutto", "mi piace sopratutto"]
print(SplitMergeROVER().combine(texts).text)  # mi piace sopra tutto
print(SplitMergeROVER(convention=table).combine(texts).text)  # mi piace soprattutto
```

Without the table, the forms "sopra tutto" and "soprattutto" share one slot, and "sopra tutto" has the most weight. With the table, the three forms are one key, and the table decides the spelling.

With a table, the output can hold a canonical form that no source wrote. This is the only case in which the output of `SplitMergeROVER` is not a form that a source produced.

### What does the table change?

1. Part 1 tries each run of 2 to `max_n` tokens. A run whose form the table holds is joined, and the joined value is the canonical form. See [runs of several tokens](#runs-of-several-tokens).
2. A single token whose value is a `str` and a key becomes a joined token with the canonical form as its value. It keeps the times and the confidence of the token.
3. A decision is written with the canonical form, whatever the weights of the forms, when a source that supports the winning value wrote a token that the table produced. The decision gets the flag `convention`, and not the flag `split_merge`.
4. A form that is not in the table is not changed, except with a key ([With a key](#with-a-key)). With `convention=None`, the output is the same as without Part 3.

The flag is set for each decision on its own: a decision where all sources wrote the canonical form themselves has no flag. A policy that changes a decision removes the flag `convention`. A switch to a token that the table produced, and `keep_anchor` on such a cell, write the canonical form and set the flag again.

### Runs of several tokens

A run is joined when its form is a key of the table, or is a canonical form that has spaces. This holds even when no other source wrote it as one token. Two cases follow:

- A run that is equal to a canonical form with spaces is joined and flagged as well. So a table `{"soprattutto": "sopra tutto"}` gives the decision the flag `convention` when all sources wrote "sopra tutto".
- A run that Part 1 joins because another source wrote its letters as one token is mapped too: when that one token is a key, the joined value is the canonical form.

### Canonical forms with spaces

When the canonical form has spaces, the decision gets one token for each word, with the rules of Part 1 for the times.

In a cell of two tokens from the 2:1 move, each token follows rule 3 on its own: with `{"nyc": "New York"}`, the cell "nyc city" gives "New York city". When the cell has no times and takes the span of another source, all words of the decision share that span in equal parts.

### Which tables are refused?

Each of these raises `ValueError`:

- A chain: a canonical form that is also a key with another value. An entry that maps a form to itself is allowed.
- A key or a value that is not a string, is empty, has a space at its start or end, or has two spaces in a row.
- A key of more words than `max_n`, because no run of that length is ever tried.

The class copies the mapping, so a change by the caller after construction has no effect.

## With a key

`key` groups the words of a slot for the vote, for example a function that folds case. The output holds words that a source wrote, or the canonical form of the table. It never holds the key.

- Part 1 compares the written values, not the keys. "Ice Cream" joins to "IceCream" and not to "icecream". The spelling vote also counts the written values: a source that wrote "icecream" has no part in the spelling of "IceCream".
- Part 2 compares the keys: the distance uses the text of the key. Give a key that returns a `str`. With a key that returns another type, such as a tuple, no 2:1 move is made.
- Part 3 looks up the written values in the table. One supporter of the winning key with a token of the table is enough for the canonical form. The other supporters can write the word in another way.

```python
from pyrover import SplitMergeROVER

def lower(values):
    return " ".join(values).lower() or None

table = {"nyc": "New York"}
print(SplitMergeROVER(convention=table, key=lower)(["in nyc", "In nyc"]))             # in New York
print(SplitMergeROVER(key=lower)(["Ice Cream", "Ice Cream", "IceCream"]))             # Ice Cream
```

### Rare cases of the table with a key

**The supporters have two canonical forms.** A form that the vote put in front stays. Otherwise the first in merge order is written.

**A word that is not in the table can change too.** The decision gets the whole cell of the supporter whose form is written, with the times of the form in front.

**Two supporters have a table word in cells with different values,** for example "nyc City" and "nyc CITY". When neither is the form in front, the cell of the first supporter in merge order is written, whatever the weights:

- When the two cells have the same number of tokens, each token keeps its own time.
- Otherwise the words share the span in equal parts.

## A longer example

```python
from pyrover import SplitMergeROVER

print(SplitMergeROVER(weights=[3, 1])(["go on", "goon"]))  # go on
print(SplitMergeROVER(weights=[1, 3])(["go on", "goon"]))  # goon
```

In the first call, "goon" is in `O_0`, so the two tokens of source 0 become "goon". The form "go on" weighs 3 and "goon" weighs 1, so the spelling is "go on". In the second call, the weights are the other way round, so the spelling is "goon".

```python
from pyrover import SplitMergeROVER

texts = ["abcde", "abc df", "abc df"]
print(SplitMergeROVER().align(texts).pretty())
# *   abcde
# abc df
# abc df
print(SplitMergeROVER(align21=True).align(texts).pretty())
# abcde
# abc+df
# abc+df
```

No source writes "abcdf" as one token, so Part 1 does nothing. Without Part 2, the words "abc" and "df" fill two slots. With Part 2, the two tokens "abc" and "df" go to the slot "abcde" in one 2:1 move. Its `c` is 0.2 (one edit in 5 characters), so the cost is 0.7.

## When it helps and hurts

`SplitMergeROVER` is `CrowdKitROVER` plus the repair, so the difference between these two classes is the effect of the repair. The table gives it for the six Italian speech sets of the [public benchmark](../benchmark.md), in WER points. Below 0 is better. Both classes vote with the same number of sources on each set. The last two columns compare `SplitMergeROVER` with `ROVER()`.

![On the test parts the repair changes the WER of CrowdKitROVER by -0.02 to +0.08 points, without intervals. Against ROVER the 95 % interval is above 0 on Common Voice 17 and VoxPopuli and below 0 on mTEDx. The other intervals hold 0.](../img/split-merge.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Sources | Against `CrowdKitROVER`, test | Against `CrowdKitROVER`, development, 3 to 13 sources | Sources of `ROVER()` | Against `ROVER()`, test, 95 % interval |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Common Voice 17 | 7 | +0.01 | +0.01 to +0.03 | 13 | +0.11 [+0.05, +0.17] |
| FLEURS | 5 | +0.02 | -0.01 to +0.06 | 5 | -0.03 [-0.09, +0.03] |
| MINDS-14 | 3 | +0.00 | +0.01 to +0.04 | 3 | -0.08 [-0.21, +0.05] |
| MLS | 9 | +0.08 | -0.01 to +0.13 | 9 | +0.01 [-0.10, +0.13] |
| mTEDx | 5 | -0.01 | -0.01 to +0.03 | 3 | -0.17 [-0.29, -0.04] |
| VoxPopuli | 3 | -0.02 | +0.00 to +0.03 | 3 | +0.35 [+0.20, +0.53] |

- **The repair gives no clear gain on this data.** On the test parts it changes the WER by -0.02 to +0.08 points. The largest loss is on MLS. The data file has no interval for this comparison.
- **On the development parts, the repair is more often worse than better.** With 3, 5, 7, 9, 11 and 13 sources on six sets, it is worse in 29 of 36 cases, better in 3 and equal in 4. There is no interval.
- **The clear differences to `ROVER()` come from the base class, not from the repair.** `CrowdKitROVER` without the repair has almost the same differences to `ROVER()`: +0.11 on Common Voice 17, -0.16 on mTEDx and +0.37 on VoxPopuli.

On Common Voice 17 and mTEDx, `ROVER()` also votes with a different number of sources.

These comparisons are exploratory. The test parts of MLS and mTEDx have only 5 speakers and 4 talks, so their intervals are weak. The intervals of FLEURS, MINDS-14 and VoxPopuli can be too narrow, because their units are not speakers.

### When can the repair do harm?

The repair is made for sources that disagree about word boundaries. It joins "a b" into "ab" only when another source wrote "ab", or when the convention table holds the form.

It can join two real words when another source wrote their concatenation as one word. Use [`CrowdKitROVER`](CrowdKitROVER.md) when the sources have no boundary disagreement.

`align21` also can merge two words that are close in form to a word of another source, so keep `max21` low.

`bench/public.py` computes the numbers in `docs/data/public.json`; the system outputs are not in this repository.

## Source

Key `original`: original to pyrover. See [sources](../sources.md).

---
[← CrowdKitROVER](CrowdKitROVER.md) · [Home](../index.md) · [LVROVER →](LVROVER.md)
