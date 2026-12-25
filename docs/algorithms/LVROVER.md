# LVROVER

**In short.** This class is for many systems. It first leaves out the systems whose number of words is not the most common one. Then it picks word by word, and each word must follow the previous one in at least one of the outputs. You can give it a list of real words, and it prefers those.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

Seven sources. Four write "a" first and three write "e f c".

```python
from pyrover import LVROVER, ROVER

sources = ["a b c", "a b c", "a g c", "a h c", "e f c", "e f c", "e f c"]
print(ROVER()(sources))                       # a f c
print(LVROVER()(sources))                     # a b c
print(LVROVER({"e", "f", "c"})(sources))      # e f c
```

`ROVER` picks each word on its own and writes "a f c", which no source wrote. `LVROVER` picks a word only when it follows the last pick in some source, so it writes "a b c". With a list of words that holds "e", "f" and "c", it writes "e f c".

## When to use it

- Use it when you have many sources, few errors in the number of words and a list of words (a lexicon) that covers the language. Each word must follow the word before it in some output, so fewer outputs mix two sources. A word from your list wins against a larger group of unknown words.
- Do not use it when some sources write one word as two, or two as one: the class leaves out the sources with the less common number of words, and their votes are lost (use [`SplitMergeROVER`](SplitMergeROVER.md)).
- Do not use it with few sources: leaving out sources loses a large part of the votes. With three sources and three different counts, one source is left (use [`ROVER`](ROVER.md)).
- Do not use it with a list that misses real words: a wrong word from the list then wins against a right word that is not in it.

**Label: alternative.** Higher error (exploratory): Against `ROVER()`, `LVROVER` had more errors on four of six public speech sets and fewer on one ([benchmark](../benchmark.md#classes-against-rover)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `lexicon` | `None` | A container or a function of one token value that returns a bool. |
| `weights` | `None` (all 1) | One weight for each source. |

Other keyword arguments (`tokenizer`, `detokenizer`, `normalizer`, `policies`, `segment_bounds`) go to `ROVER`. `LVROVER` sets `voter`, `aligner`, `order`, `cost` and `gaps` itself: `voter` raises `TypeError("LVROVER sets its own voter; use ROVER(voter=...) for another voter")`, `aligner` raises `TypeError("LVROVER takes no aligner: its aligner is part of the cited method")`, and `order`, `cost` or `gaps` raise `TypeError("LVROVER sets its own <name>")`.

`Result.dropped` holds the sources that the count vote dropped, in caller order. A policy can name a dropped source as `anchor`: it counts as silent in every [slot](../concepts.md#glossary) ([policies](../policies.md)).

## Steps

`LVROVER` is the LV-ROVER of Stuner, Chatelain and Paquet (2017). It combines many sources that have no language model. It first drops the sources that have a minority token count. It then aligns the rest by position and votes on each slot with a lexicon check.

1. Token-count vote (Algorithm 1, p. 4). Count the tokens of each source. Add the weights of the sources for each count. Keep only the sources of the count with the largest sum. With all weights 1, this is the majority vote of the paper. The kept sources keep the order of the caller. The network holds only the kept sources, so `Decision.cells` index the kept sources.
2. Positional alignment. All kept sources have the same count `W`. Slot `j` holds token `j` of each kept source. There is no dynamic programming. `PositionalAligner().build(hypotheses)` does this step and raises `ValueError` when the counts differ.
3. Forward vote (Algorithm 2, p. 6). The set `next` starts as every token of slot 0. At slot `j`, a token counts only when it is in `next`. The counted tokens form two groups: tokens in the lexicon and tokens out of the lexicon. For each token, record its summed weight and the set of tokens that follow it (slot `j + 1`) in the sources that counted it. When the in-lexicon group is not empty, its heaviest token wins. Otherwise the heaviest out-of-lexicon token wins. `next` becomes the follower set of the winner.
4. Backward vote. The same pass runs from the last slot to the first. The set holds the tokens that come before (slot `j - 1`).
5. Choice of the pass. "The solution containing the highest number of lexicon verified words form both ways is selected" (p. 4). The output is the pass with more in-lexicon output tokens.

About the [example](#example). `ROVER` votes on each slot alone: in slot 1, "f" has 3 votes and "b" has 2, so it writes "a f c", a path that no source wrote. `LVROVER` without a lexicon: "a" has 4 votes in slot 0, so only the followers of "a" (b, g, h) count in slot 1, and "b" wins. With the lexicon, "e" is the only in-lexicon token of slot 0, so it wins with 3 votes against 4, and the path "e f c" follows.

## Rules that the paper leaves open

| Rule | Choice of pyrover |
| :--- | :--- |
| Two token counts have the same summed weight | The smaller count wins. The paper takes `argMax` over an array indexed by the count, which returns the first maximum. |
| Two tokens of a slot have the same summed weight | The token whose first supporting source comes first in the kept order wins. |
| The two passes have the same number of in-lexicon tokens | The forward pass wins. |
| Source weights | Each source adds its weight, in the count vote and in the token vote. The paper counts 1 for each source. |
| A lexicon test | `lexicon` is a container (tested with `in` on the token value) or a function that returns a bool, or `None`. With `None`, no token is in the lexicon, so the two passes tie and the output is the forward pass. The engine never changes a token. A caller who wants case-insensitive matching passes a function. |

## Decisions

A `Decision` holds the winner of the slot and, in `candidates`, every counted token with its weight. The candidates are in vote order: in-lexicon tokens first, then by weight, then by first supporting source. `score` is the weight of the candidate divided by the weight of all kept sources, as in `ROVER`. `margin` is the score of the winner minus the score of the runner-up. It is negative when a lighter in-lexicon token wins against a heavier out-of-lexicon token. It is 0 for a tie. The flag `tie` is set when the runner-up has the same weight as the winner and both are in the lexicon or both are out of it. A slot that the lexicon decides can have margin 0 or less without `tie`. [`Abstain`](../policies.md#contested-slot) does not read `margin`. It compares the two largest `vote_weight` values, so `Abstain()` masks such a slot only when the two largest weights are equal. A source whose token is not in `next` is not a supporter, but it can lend its times to the winner (`time_borrowed`). The output times follow the rules in [times](../times.md).

## Source

Key `stuner2017`: Stuner, Chatelain and Paquet 2017, section 3 (PDF pages 3 to 5), Algorithm 1 (p. 4) and Algorithm 2 (p. 6). See [sources](../sources.md).

---
[← SplitMergeROVER](SplitMergeROVER.md) · [Home](../index.md) · [StarROVER →](StarROVER.md)
