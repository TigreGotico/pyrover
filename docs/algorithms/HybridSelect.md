# HybridSelect

**In short.** When your sources mostly agree, it mixes them word by word. When they disagree a lot, a mix can be nonsense, so it gives back one whole source.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import HybridSelect

texts = ["a b c", "a x d", "e b d"]
print(HybridSelect().combine(texts).text)
print(HybridSelect(min_agreement=0.7).combine(texts).text)
# a b d
# a b c
```

The sources agree on two of three in each place. With the normal setting the mix "a b d" wins, which no source wrote. With a stricter setting the class gives back a whole source, where plain `ROVER()` still mixes.

## When to use it

- Use it when your inputs are sometimes close to each other and sometimes very different.
- Do not use it when you always want the word-by-word mix (use [ROVER](ROVER.md)).
- Do not use it when you always want one whole source (use [MBRSelect](MBRSelect.md)).

**Label: alternative.** No difference shown: `HybridSelect` had the word error rate of `ROVER()` on the six public speech sets (exploratory) ([benchmark](../benchmark.md#classes-against-rover)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote, and a slot is one position of the vote, with one entry for each source ([glossary](../concepts.md#glossary)).

## About the example

The agreement of the three slots is 2/3 each. The vote "a b d" is in no source. With the threshold 0.7, `MBRSelect` has the three scores equal (-4/3), and the first source wins.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `rover` | `ROVER()` | The engine of the vote. It holds the weights, the tokenizer, the normalizer and the detokenizer. `ConfusionNetworkCombination` and `MaxPosteriorCombination` raise `TypeError`, because their sources are bins. `FrameROVER`, the `Select` classes and the interval classes raise it too, because they give no network. `WPDVWordROVER` raises it, because its `combine` needs the words. `OracleROVER` raises it, because it needs a reference. An object that is not a `ROVER` raises it too. |
| `select` | `MBRSelect()` | The engine of the choice. `OracleSelect` raises `TypeError`, because it needs a reference. `CharVote`, `WeightedCharVote` and a `HybridSelect` with a `CharROVER` or an `ISRIVote` raise it too, because their output is characters and not words. An object that is not a `Select`, for example a `ROVER`, raises it too. |
| `min_agreement` | 0.5 | From 0 to 1. Another value raises `ValueError`. |

`combine(hyps, weights=None)` gives its input to `rover`. `select` gets the sources of that vote (`result.network.sources`), with their weights and normalized tokens. For `SplitMergeROVER`, these are the tokens before its joins, so the choice is a source as it was written. For `ConsensusMT` and `MultiSkeletonMT`, these are the sources before the class moves their words, with the weights of the caller. `result.network.sources` holds the moved words, which can be a text that no source wrote. With `NBestROVER`, these are the hypotheses of all lists with their posterior weights. Weights or a normalizer that you give to `select` itself apply on top. `MajoritySelect` gives each source one vote, whatever its weight: use `WeightedSumSelect` to keep the weights. `index` is an index into `sources`: a source that `rover` dropped is not there.

With a `CharROVER` or an `ISRIVote` as `rover`, a choice that reads times needs characters with their own times. Such a choice is `FrameROVER`, or a `HybridSelect` with `TimeROVER` or `TimeCost`. Give each source as a list of character tokens. The characters of a word have only [the times of the word](CharROVER.md#times), and `combine` raises `ValueError` when it comes to the choice.

## Algorithm

`HybridSelect` uses the vote of a `ROVER` when the sources agree, and the choice of a `pyrover.selection.Select` when they do not. A vote can build a string that no source has. When the sources differ much, such a string can be wrong in all slots, and a whole source is safer.

```
agreement = mean of Decision.agreement over the slots of the vote   (1.0 when there are no slots)
agreement >= min_agreement:  the output is the vote
else:                        the output is select.combine(...)
```

The test is "at least": an agreement equal to `min_agreement` gives the vote.

With the vote: `index` is `None`, `hypothesis` holds the tokens of the result, `score` is the agreement, `scores` is `()`, and `result` is the `Result`. With the choice: the `Selection` of `select`, with `result` set to the `Result` of the vote.

## Limits

- The mean agreement is one number for the whole text. A text with some sure slots and some split slots has the same mean as a text with equal slots.
- The vote runs always, also when the choice is the output.

## Source

Key `original`: original to pyrover. See [sources](../sources.md).

---
[← RASA](RASA.md) · [Home](../index.md) · [OracleSelect →](OracleSelect.md)
