# SequenceMajorityVoting

**In short.** You give it several answers, and a function of your own that turns a text into numbers. It gives back the answer whose numbers are closest to the average of all of them.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import SequenceMajorityVoting

vectors = {"yes": (1.0, 0.0), "yeah": (0.9, 0.1), "no": (0.0, 1.0)}
vote = SequenceMajorityVoting(lambda h: vectors[h.tokens[0].value])
selection = vote.combine(["yes", "yeah", "no"])
print(selection.text, [round(s, 3) for s in selection.scores])   # yeah [0.865, 0.915, 0.501]
```

"yeah" is closest to the average of the three. Plain `ROVER()` sees three different words and gives "yes", the first one.

## When to use it

- Use it when answers that differ as text can mean nearly the same, and you have a function that shows it.
- Do not use it when you have no such function (use [MBRSelect](MBRSelect.md)).
- Do not use it when you combine transcripts with a function that only counts pairs of neighbouring letters: it had more errors than `ROVER()` on two of four splits ([embedding classes](../domains/crowd.md#embedding-classes)). Use [ROVER](ROVER.md).

**Label: alternative.** Higher error (exploratory): On crowd transcripts, with character pairs as the embedding, `SequenceMajorityVoting` had more errors than `ROVER()` on two of four splits and fewer on none ([embedding classes](../domains/crowd.md#embedding-classes)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `embed` | required | `embed(hypothesis)` gives a sequence of finite numbers. All vectors of one item must have the same length, else `ValueError`. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

## Algorithm

`SequenceMajorityVoting` returns the source whose embedding is closest to the mean embedding of all sources. The caller gives the embedding function. The class builds no network and changes no word.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). An embedding is a list of numbers that stands for a text. The cosine similarity of two lists is high when they point the same way.

### The rule of the paper

Li and Fukumoto (2019), section 3.1, p. 26:

> "it first estimates the embeddings of the true answers by ê_i = mean(e(L_i)); after that it extracts the worker answer ẑ_i = arg max_{a_i^k} sim(e(a_i^k), ê_i) as the true answer."

L_i is the set of the answers to question i, and e is the encoder. The similarity (p. 26): "We use cosine similarity for sim computation."

In plain text:

```
mean     = sum of weight(W) * e(W) over all sources / sum of all weights
score(W) = cos(e(W), mean)
```

The source with the highest score is the output. Ties go to the higher weight, then to the first source in the order of the caller, as in every [`pyrover.selection.Select` class](MBRSelect.md#algorithm).

The paper has no weights. The weighted mean is a choice of pyrover. With all weights 1.0 it is the mean of the paper. A zero vector has the cosine 0.0 with every vector.

## A longer example

The mean of the [example](#example) at the top is (1.9, 1.1) / 3. An embedding can also be a count of words or characters:

```python
from pyrover import SequenceMajorityVoting

def letters(hypothesis):
    text = " ".join(t.value for t in hypothesis.tokens)
    return [text.count(c) for c in " abcdefghijklmnopqrstuvwxyz"]

print(SequenceMajorityVoting(letters)(["the red cup", "the red cap", "a bed cup"]))   # the red cup
```

## Limits

- The quality of the choice depends on the embedding function. The class has none.
- Every source counts the same, whether it is good or not. [RASA](RASA.md) learns one reliability for each source from many items.
- [SequenceMaximumSimilarity](SequenceMaximumSimilarity.md) can choose another source from the same vectors, but not when all vectors have the length 1 and all weights are equal.
- The class is measured on crowd transcriptions with one embedding: see [Embedding classes](../domains/crowd.md#embedding-classes).

## Source

Key `li2019`: Li and Fukumoto 2019, section 3.1, p. 26. See [sources](../sources.md).

---
[← BAYCOM](BAYCOM.md) · [Home](../index.md) · [SequenceMaximumSimilarity →](SequenceMaximumSimilarity.md)
