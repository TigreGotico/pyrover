# CrowdKitROVER

**In short.** Crowd-Kit is a Python library that combines the answers of many people. This class gives, with its default settings, the same text as the `ROVER` of Crowd-Kit, and you can also give each source a weight. It mostly differs from plain `ROVER` in how it decides a draw: the longer word wins.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

```python
from pyrover import ROVER, CrowdKitROVER

print(ROVER()(["cat", "cart"]))          # cat
print(CrowdKitROVER()(["cat", "cart"]))  # cart
```

The two words have one vote each. `ROVER` takes the word of the first source, and `CrowdKitROVER` takes the longer word.

## When to use it

- Use it when the sources are transcripts typed by crowd workers: on such data it had fewer errors than `ROVER` on all four test sets.
- Use it when you replace Crowd-Kit and you need the same output.
- Do not use it when you have no need for its rules (use [`ROVER`](ROVER.md)).

**Label: special case.** On crowd transcripts, `CrowdKitROVER` had fewer errors than `ROVER()` on all four splits (exploratory) ([crowd answers](../domains/crowd.md#results)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` (all 1) | One weight for each source. |
| `null_penalty` | 1.0 | Factor on the weight of the null candidate. |
| `mbr` | 0.0 | 0 is the count vote. A value above 0 is the minimum-risk vote. |
| `keep_empty` | `False` | Keep the empty winners in the text. |
| `cost` | `None` (`ZeroOne`) | The alignment cost, for example `CharCost()`. See [costs](../costs.md). |
| `key` | `None` | The key function of the network, `pyrover.network.default_key` when `None`. Words with one key are one candidate, and the output is a word that a source wrote. See [the contract](../contract.md), section 2.4. |
| `prefer` | `PREFER` | The rule for equal costs in the alignment. The default is the rule of Crowd-Kit. `"most_equal"` takes the alignment with the most equal words: see [ties of the alignment](../order.md#ties-of-the-alignment). |

Other keyword arguments go to `ROVER`, except `aligner`.

- The aligner is part of the cited method, so `aligner` raises `TypeError`, also for `SplitMergeROVER`.
- `voter` replaces the voter that `mbr` and `null_penalty` build. With a `voter`, a non-default `mbr` or `null_penalty` raises `ValueError` (see [the contract](../contract.md), section 5.5).
- An `mbr` outside 0 to 1 raises `ValueError`.

## What differs from `ROVER`

`CrowdKitROVER` reproduces the ROVER of Crowd-Kit and adds source weights and a minimum-risk vote. With the default parameters, it gives the same text as Crowd-Kit.

| Point | `ROVER` | `CrowdKitROVER` |
| :--- | :--- | :--- |
| Boundary | `cumulative` | `unit` |
| Tie chain, `mbr = 0` | `score`, `weight`, `order` | `score`, `length`, `text_desc` |
| Empty winners | not in the output | dropped, or kept with `keep_empty=True` |

### Boundary rule

The boundary rule gives the cost at the edges of the alignment table. The table has one row for each token of the new source and one column for each [slot](../concepts.md#glossary).

- With `boundary="unit"`, row 0 holds `D[0][j] = j` and column 0 holds `D[i][0] = i`. This is true also when a slot holds the [null](../concepts.md#glossary) candidate.
- Ties go to the pair, then the deletion, then the insertion.

The cells inside the table have these costs:

| Step | Cost |
| :--- | :--- |
| Pair | 0 when the token is a candidate of the slot, else 1 |
| Deletion | 0 when the slot holds the null candidate, else 1 |
| Insertion | 1 |

### Tie chains

**`mbr = 0`, the count vote.** The winner of a slot has the largest source weight (the count with unit weights). Ties go to the longer word, then to the word that is last in code point order. The null candidate is the empty word. Its weight is multiplied by `null_penalty`.

**`mbr > 0`, the minimum-risk vote** of `MinRiskROVER`. Ties go to the higher weight, then the longer word, then the word that is first in code point order. The weight in this tie is the weight in the risk: `W * null_penalty` for the null candidate, `W` for a word.

Two golden cases, a null of weight 2 against a word of weight 1 with `null_penalty` 0.5, fix this rule for both vote paths.

### `keep_empty`

Crowd-Kit drops the empty winners before it joins the words. With `keep_empty=False` (the default), `CrowdKitROVER` does the same. With `keep_empty=True`, the text joins the word of every slot, so it can hold double, leading or trailing spaces.

## A longer example

```python
from pyrover import CrowdKitROVER

print(CrowdKitROVER()(["a b", "a", "a"]))                    # a
print(repr(CrowdKitROVER(keep_empty=True)(["a b", "a", "a"])))  # 'a '
print(CrowdKitROVER()(["ab", "c"]))                          # ab
print(CrowdKitROVER()(["a", "b"]))                           # b
```

A key that folds case puts "Not" and "not" in one candidate:

```python
from pyrover import CrowdKitROVER

def lower(values):
    return " ".join(values).lower() or None

print(CrowdKitROVER()(["Not x", "not x", "no x"]))           # not x
print(CrowdKitROVER(key=lower)(["Not x", "not x", "no x"]))  # Not x
```

The two forms have the same weight, so the output has the form of the first source.

## Source

Key `pavlichenko2021`. See [sources](../sources.md).

`weights`, `mbr`, `null_penalty`, `key` and `prefer` are additions of pyrover: Crowd-Kit does not have them. With no `key`, each word is its own candidate, as in Crowd-Kit. With `mbr` above 0, the vote is that of [MinRiskROVER](MinRiskROVER.md).

Behaviour of the ROVER class of Crowd-Kit (Apache-2.0, Copyright 2020 Crowd-Kit team authors); pyrover's code is its own.

---
[← MinRiskROVER](MinRiskROVER.md) · [Home](../index.md) · [SplitMergeROVER →](SplitMergeROVER.md)
