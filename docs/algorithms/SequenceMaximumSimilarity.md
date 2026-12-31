# SequenceMaximumSimilarity

**In short.** You give it several answers, and a function of your own that turns a text into numbers. It compares each answer with every other one, and gives back the one that is most like the rest.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import SequenceMaximumSimilarity

vectors = {"yes": (1.0, 0.0), "yeah": (0.9, 0.1), "no": (0.0, 1.0)}
vote = SequenceMaximumSimilarity(lambda h: vectors[h.tokens[0].value])
selection = vote.combine(["yes", "yeah", "no"])
print(selection.text, [round(s, 3) for s in selection.scores])   # yeah [0.994, 1.104, 0.11]
```

"yeah" is the answer most like the other two. Plain `ROVER()` sees three different words and gives "yes", the first one.

## When to use it

- Use it when answers that differ as text can mean nearly the same, and you have a function that shows it.
- Do not use it when you have no such function (use [MBRSelect](MBRSelect.md)).
- Do not use it when you combine transcripts with a function that only counts pairs of neighbouring letters: it had more errors than `ROVER()` on two of four splits ([embedding classes](../domains/crowd.md#embedding-classes)). Use [ROVER](ROVER.md).

**Label: alternative.** Higher error (exploratory): On crowd transcripts, with character pairs as the embedding, `SequenceMaximumSimilarity` had more errors than `ROVER()` on two of four splits and fewer on none ([embedding classes](../domains/crowd.md#embedding-classes)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `embed` | required | `embed(hypothesis)` gives a sequence of finite numbers. All vectors of one item must have the same length, else `ValueError`. |
| `weights`, `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | |

## Algorithm

`SequenceMaximumSimilarity` returns the source whose embedding has the largest sum of similarities to the other sources. The caller gives the embedding function. The class builds no network and changes no word.

A source is one output that takes part in the vote ([glossary](../concepts.md#glossary)). An embedding is a list of numbers that stands for a text. The cosine similarity of two lists is high when they point the same way.

### What the source says

Li and Fukumoto (2019), section 3.2, p. 26: "For each question, it extracts the worker answer which has largest sum of similarity with other answers of this question." The similarity (p. 26): "We use cosine similarity for sim computation."

The paper adapts the method from Kobayashi (2018), which was not read for this page.

### The score

In plain text:

```
score(W) = sum of weight(W') * cos(e(W), e(W')) over the other sources W' (W' is not W)
```

The source with the highest score is the output. The own weight of W is not in its score.

The paper has no weights. The weighted sum is a choice of pyrover. With all weights 1.0 it is the sum of the paper.

### Ties and rare cases

- Scores within 1e-12 of the highest are tied, so weights below about 1e-12 can tie sources that differ.
- Ties go to the higher weight, then to the first source in the order of the caller, as in every [`pyrover.selection.Select` class](MBRSelect.md#algorithm).
- A zero vector has the cosine 0.0 with every vector.
- One source alone has the score 0.

## A longer example

The class and [SequenceMajorityVoting](SequenceMajorityVoting.md) can choose different sources from the same vectors:

```python
from pyrover import SequenceMajorityVoting, SequenceMaximumSimilarity

vectors = {"a": (1, 0), "b": (0, 1), "c": (2, 1), "d": (-1, 1)}
embed = lambda h: vectors[h.tokens[0].value]
for cls in (SequenceMaximumSimilarity, SequenceMajorityVoting):
    selection = cls(embed).combine(["a", "b", "c", "d"])
    print(selection.text, [round(s, 3) for s in selection.scores])
# b [0.187, 1.154, 1.025, -0.316]
# c [0.555, 0.832, 0.868, 0.196]
```

A long vector pulls the mean toward itself. Here c is the longest vector. The sum of cosines does not depend on the length of a vector.

With vectors of length 1 and equal weights, the two classes make the same choice. The cosine of W to the mean is then the sum of the cosines of W to all sources, times a factor that is the same for every W. That sum is the score of this class plus 1.

## Limits

- The quality of the choice depends on the embedding function. The class has none.
- The cost grows with the square of the number of sources.
- Every source counts the same, whether it is good or not. [RASA](RASA.md) learns one reliability for each source from many items.
- The class is measured on crowd transcriptions with one embedding: see [Embedding classes](../domains/crowd.md#embedding-classes).

## Source

Key `li2019`: Li and Fukumoto 2019, section 3.2, p. 26. See [sources](../sources.md).

---
[← SequenceMajorityVoting](SequenceMajorityVoting.md) · [Home](../index.md) · [RASA →](RASA.md)
