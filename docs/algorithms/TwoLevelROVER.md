# TwoLevelROVER

**In short.** `TwoLevelROVER` votes on whole words first. When the words are tied, the sources vote again on that word, letter by letter. So the result can be a word that no source wrote.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import ROVER, TwoLevelROVER

engines = ["23", "120", "153"]
print(ROVER()(engines))
print(TwoLevelROVER(align="right")(engines))
print(TwoLevelROVER(align="right")(["123", "120", "123"]))
```

```text
23
123
123
```

All three readings differ, so plain `ROVER` takes the first, `23`. This class votes digit by digit and gets `123`. `align="right"` puts the last digits under each other, as in a column of numbers. When two sources agree, their word wins.

## When to use it

- Use it when the sources often all differ on a word but each has part of it right, as with numbers.
- Do not expect it to repair a letter that most sources get wrong in the same way: the letter vote keeps that mistake.
- Do not use it when the sources are speech transcripts from crowd workers: the class had more word errors than `ROVER` there.

**Label: special case.** In a simulation with character errors, `TwoLevelROVER` with `contested="tie"` had fewer errors than `ROVER`, but it had 0.28 to 0.74 points more errors than `ROVER` on the four splits of the crowd transcripts, and a higher mean character error rate in both settings of the OCR simulation (exploratory) ([when it helps](../algorithms/TwoLevelROVER.md#when-it-helps), [crowd answers](../domains/crowd.md#results), [OCR result](../domains/ocr.md#result)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A slot is one word position after the sources are lined up, a candidate is one word proposed for it, and the null is the answer that the position is empty. Other words are in the [glossary](../concepts.md#glossary).

`TwoLevelROVER` votes on words first. In each slot that the word vote leaves open, the sources vote again, character by character. The winner can be a word that no source wrote.

The procedure is a choice of pyrover. The nearest source is Correia and Luck (2022, section 3.2.1). The paper gives a worked example, not a formal algorithm. Three OCR engines read the number 123 as 23, 120 and 153. "Here, no single value wins the vote, so we can right-align the values and have the engines vote at the character level". The engines vote among blank, 1 and 1 for the first digit, among 2, 2 and 5 for the second, and among 3, 0 and 3 for the third. The result is 123, a number that no engine read.

## About the example

The three engines of Correia and Luck. The word vote ties, and the first source wins it. The right-aligned character vote gives 123. When two engines agree, the word vote decides.

## A longer example

The three alignments can give three outputs. The sources are `xab`, `ab` and `abz`. Right-aligned, the first position holds the null character, `a` and `x`, a tie, and the first source writes `x`. Left-aligned, the first position gives `a`, the second gives `b`, and the third position (`b`, null, `z`) ties and the first source writes `b`. In the aligned network, `x` and `z` are in slots of one source each, and the null character wins both:

```python
from pyrover import TwoLevelROVER

for align in ("aligned", "right", "left"):
    print(align, TwoLevelROVER(align=align)(["xab", "ab", "abz"]))
```

```text
aligned ab
right xab
left abb
```

A word with 2 of 5 votes wins the word vote. It is not a majority. With `contested="no_majority"`, the characters vote. In the first position, `p` has 2 votes and `r` has 3. In the second position, `q` has 2 votes and the other three letters have one each:

```python
forms = ["pq", "pq", "rt", "ru", "rv"]
print(TwoLevelROVER(align="right")(forms))
print(TwoLevelROVER(align="right", contested="no_majority")(forms))
```

```text
pq
rq
```

With a custom key, the characters of the keys vote, so the forms that a key joins vote together. A word that no source proposed has no written form, and the output is the text of the key:

```python
from pyrover import ProgressiveAligner

def lower(values):
    return " ".join(values).lower() or None

print(TwoLevelROVER(align="right")(["CAT", "COB", "BOT"]))
print(TwoLevelROVER(align="right", aligner=ProgressiveAligner(key=lower))(["CAT", "COB", "BOT"]))
```

```text
COT
cot
```

Give a key that returns a `str`. With a key of another type, such as a tuple, a word that no source proposed cannot be written, and `combine` raises `TypeError`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `contested` | `"tie"` | `"tie"` or `"no_majority"`. |
| `align` | `"aligned"` | `"aligned"`, `"right"` or `"left"`. |

The other keyword arguments go to `ROVER`. A value that is not allowed for `contested` or `align` raises `ValueError`. Both parameters are keyword-only.

## Steps

1. Word vote. `ROVER` runs with the given keyword arguments (voter, aligner, order and the others). The policies run after step 4.
2. Test. A slot is contested when `contested` says so:
   - `contested="tie"`: the winner has the flag `tie`. This is the case of Correia and Luck: "no single value wins the vote".
   - `contested="no_majority"`: the summed weight of the winner is not above half of the summed weight of the sources that vote in the slot. This option is a choice of pyrover.
3. Character vote, in each contested slot. The forms of the cells of the slot vote. A source whose word the voter removed does not vote on the characters: `StackedVoter`, for example, drops a candidate with score 0. A null cell is the empty string. Each position votes by the summed source weight. The null character (no character) is a candidate as any other. A position where the null character wins gives no character. A slot where no candidate has a source keeps the word vote: `StackedVoter` can remove every word of the sources.
4. Result. The string of step 3 becomes the key of the decision:
   - When the string is the form of a candidate, that candidate wins, with its sources and flags.
   - Otherwise the string is a new candidate with `sources=()` and `weight=0.0`. It goes at the end of `Decision.candidates`. The decision has the flag `unproposed`. The output token is `Token(string)`, with the times that the engine gives to a winner that no source proposed (see the contract, "unproposed").
   - The empty string is the null decision.

Each decision that step 3 decided has the flag `char_vote`, also when the character vote gives the word of the word vote. A policy that replaces the winner removes `char_vote` and `unproposed`. `Decision.score` is the score of the winner, 0.0 for a new candidate. `Decision.agreement` is the weight of the winner divided by the weight of all sources, 0.0 for a new candidate. `Decision.margin` is the score of the winner minus the score of the first other candidate.

## Alignment of the characters

| `align` | Rule |
| :--- | :--- |
| `"aligned"` (default) | A choice of pyrover. `ProgressiveAligner` aligns the strings with `align()`, in merge order, with the cost `ZeroOne`. |
| `"right"` | The strings are right-aligned and padded on the left with the null character. This is the rule of Correia and Luck. |
| `"left"` | The strings are left-aligned and padded on the right with the null character. The ISRI `vote` program pads in this way inside a region, but it also ends the region when the null candidate wins (see [ISRIVote](ISRIVote.md)). |

A tie between two characters in one position goes to the character of the first source in merge order. A tie with the null character goes to the null character when its source is first.

## When it helps

It helps when the sources fail in different positions of a word and the word vote has no winner, as with numbers. The words that the word vote decides stay as they are. `CharROVER` votes on every character, and a character that sources share can win slots that the word vote would keep right.

The simulation is the one of [CharROVER](CharROVER.md), with the script `bench/chars.py`. Mean word error and character error (in percent) over 5 seeds:

![With independent errors, every character vote has a word error rate of at most 1.73 %, against 10.21 % for ROVER. With shared errors, only TwoLevelROVER with contested="tie" has a lower word error rate than ROVER, 22.00 % against 23.36 %, and its 95 % interval is below 0 in 5 of 5 seeds.](../img/chars.png)

`docs/img/plot_results.py` makes this figure from `docs/data/chars.json`.

| System | Independent: word | Independent: char | Shared: word | Shared: char |
| :--- | ---: | ---: | ---: | ---: |
| `ROVER` | 10.21 | 1.80 | 23.36 | 3.56 |
| `TwoLevelROVER`, `contested="tie"` | 1.12 | 0.17 | 22.00 | 3.19 |
| `TwoLevelROVER`, `contested="no_majority"` | 1.09 | 0.16 | 24.48 | 3.55 |

A paired bootstrap against `ROVER` (B = 2000, two-sided 95 %) puts the interval of `contested="tie"` below 0 on every seed, in both settings and on both measures. The interval of `contested="no_majority"` is below 0 on every seed in "independent". In "shared" it is above 0 on 3 of 5 seeds for the word error. With 5 sources, `contested="no_majority"` sends many more slots to the character vote than `contested="tie"` does, and in "shared" the character vote keeps the shared wrong character.

## Source

Key `correia2022`: section 3.2.1 (journal pp. 16 and 17). `correia2022` right-aligns the values: use `align="right"` for the rule of the paper. The default `align="aligned"` is original to pyrover. The ISRI program votes from the left. The step-by-step procedure here is pyrover's. See [sources](../sources.md).

---
[← WeightedCharVote](WeightedCharVote.md) · [Home](../index.md) · [ConsensusMT →](ConsensusMT.md)
