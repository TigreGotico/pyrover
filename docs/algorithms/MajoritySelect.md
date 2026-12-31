# MajoritySelect

**In short.** You give it several answers to the same question. It gives back one of them, whole: one with the answer that most of them give. It is like a show of hands, with one vote for each source.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import MajoritySelect

texts = ["so it is 42", "I think 42", "maybe 17", "42"]
selection = MajoritySelect(key=lambda h: h.tokens[-1].value).combine(texts)
print(selection.text, selection.index, selection.scores)
# so it is 42 0 (0.75, 0.75, 0.25, 0.75)
```

Three of the four texts end in 42, so the first of these three is the output. You tell the class to read the answer from the last word. Plain `ROVER()` votes word by word, and gives "is 42" here, a text that no source wrote.

## When to use it

- Use it when each output ends in a short answer, such as a number or a choice, and the wording around it differs.
- Use it when you want one of the outputs as it is, and not a mix of them.
- Do not use it when the outputs are long free text that is rarely equal (use [MBRSelect](MBRSelect.md)).
- Do not use it when some sources are more reliable than others, and you have numbers for that (use [WeightedSumSelect](WeightedSumSelect.md)).

**Label: recommended.** On six public speech sets, `MajoritySelect` had fewer errors than the best single system on five (exploratory, intervals in `docs/data/public.json`) ([all classes](../benchmark.md#all-classes)), and `WeightedWordVote` had higher error than it on Common Voice 17 ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)).

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `key` | `None` | `key(hypothesis)` gives a hashable answer, or `None` when the source has no answer that can be read. `None` uses the tuple of the token values. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

The class takes no `weights`: "each source has one vote". The weight of a `Hypothesis` has no effect.

## Algorithm

`MajoritySelect` returns a source with the answer that most sources give. Each source has one vote. The sources can differ in their words: the vote counts only the answer.

Wang et al. (2022, p. 3) describe self-consistency, which "applies a marginalization over r_i by taking a majority vote over a_i, i.e., arg max_a sum_{i=1}^{m} 1(a_i = a)". Table 1 names it "Unweighted sum (majority vote)".

In plain text:

```
key(W)   = the answer of source W
score(W) = number of sources W' with key(W') = key(W), divided by the number of sources
```

A source whose key is `None` takes no part: its score is `None`, and it stays in the divisor. The source with the highest score is the output. A tie goes to the first source in the order of the caller. When every key is `None`, `ValueError`.

With the default `key`, this is also the WordVote of Preiß (2022, printed p. 15): "The prediction that occurred most often is then used as the final result", and on a tie "the first found maximum is then chosen as the output".

Table 1 of Wang et al. has two more methods, which use one weight for each source: [WeightedSumSelect](WeightedSumSelect.md) and [WeightedAverageSelect](WeightedAverageSelect.md).

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The items are single words, and the engines draw their errors for each character. The data favours the votes on characters over the votes on whole texts, because a character vote can build the right word when no engine wrote it. The engines are in the order of their nominal error rates, the best one first.

In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does.

`MajoritySelect` gives a tie to the first source, so it gives ties to the best engine.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `MajoritySelect` | character error rate | 1.52 [1.46, 1.59] | +0.779 [+0.725, +0.836] to `ROVER` | -3.359 [-3.533, -3.219] |
| single words, independent errors | `ROVER` | character error rate | 0.74 [0.70, 0.79] | - | -4.138 [-4.331, -3.977] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `MajoritySelect` | character error rate | 2.03 [1.96, 2.11] | +0.539 [+0.491, +0.586] to `ROVER` | -2.738 [-2.822, -2.654] |
| single words, shared confusion | `ROVER` | character error rate | 1.49 [1.43, 1.56] | - | -3.277 [-3.341, -3.211] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |

## Limits

- With the default key, two sources count together only when all tokens are equal.
- The output is the first source of the winning answer, not a rewrite of the answer.

## Source

Key `wang2022`: Wang et al. 2022, p. 3. Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 15 (WordVote). See [sources](../sources.md).

---
[← MultiSkeletonMT](MultiSkeletonMT.md) · [Home](../index.md) · [WeightedSumSelect →](WeightedSumSelect.md)
