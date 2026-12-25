# LMNetworkROVER

**In short.** A language model is a table of which words usually follow each other. In this class the table chooses among all the words that any system wrote, and the votes count only when the table cannot tell. It did much worse than plain `ROVER` in a measurement.

New to this? Read [Write your own part](../guide/custom-parts.md) first.

## Example

```python
from pyrover import ArpaLM, LMNetworkROVER, LMROVER

bigrams = {("<s>", "I"): -0.2, ("I", "want"): -0.2, ("want", "to"): -0.3, ("want", "do"): -1.2,
           ("to", "go"): -0.4, ("do", "go"): -1.5, ("go", "</s>"): -0.3}
lm = ArpaLM(bigrams, {}, 2)
sources = ["I want do go", "I want do go", "I want to go"]
print(LMROVER(lm)(sources))
print(LMNetworkROVER(lm)(sources))
```

```text
I want do go
I want to go
```

Two of three sources have "do", so the vote and `LMROVER` keep it. The model finds "I want to go" more likely.

## When to use it

- Use it when you want to repeat the comparison method of the paper.
- **Do not use it to get a better text** (use [`LMROVER`](LMROVER.md) or [`ROVER`](ROVER.md)): on crowd transcripts it had 18.91 points more errors than `ROVER()`, because a word that one source has can win against a word that all other sources have.

**Label: alternative.** Higher error: `LMNetworkROVER` had 18.9 points more errors than `ROVER()` on crowd transcripts ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Algorithm

`LMNetworkROVER` lets an n-gram model choose the word sequence from the whole network. The counts of the votes decide only when the scores of the model tie.

It is the comparison method of section 5 of Schwenk and Gauvain (2000): "For comparison, the LM has been used on the whole WTN, that means disregarding all information on the number of occurrences of each word. As expected, the results were worse than when breaking ties arbitrarily".

The paper gives this method as a comparison, not as a recommendation. [LMROVER](LMROVER.md) is the method of the paper: the model chooses only among tied words.

### The steps

1. `ROVER` aligns the sources, scores the candidates of each [slot](../concepts.md#glossary) and ranks them.
2. Every candidate of a slot is an option. The path with the best LM score wins.
3. Between paths with the same LM score, the rank of the vote decides.

The LM score, the search, the flag `lm_choice`, the parameters and the model are those of [LMROVER](LMROVER.md#state-and-search).

### The example by hand

In the [example](#example), the two texts have these log10 probabilities:

- "I want to go" has -0.2 - 0.2 - 0.3 - 0.4 - 0.3 = -1.4.
- "I want do go" has -0.2 - 0.2 - 1.2 - 1.5 - 0.3 = -3.4.

## A longer example

A model that does not list two words gives both the same score. The vote then decides. This model lists neither "cat" nor "dog".

```python
from pyrover import ArpaLM, LMNetworkROVER

lm = ArpaLM({("a",): -1.0}, {}, 1)
print(LMNetworkROVER(lm)(["a cat", "a dog", "a dog"]))
print(LMNetworkROVER(lm)(["a cat", "a cat", "a dog"]))
```

```text
a dog
a cat
```

## Measurement

The class has a higher error than `ROVER()` on crowd transcripts. On CrowdSpeech, each recording has the answers of seven workers. The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

- The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other.
- The group of an interval is a block of 100 consecutive recording numbers, not a speaker.
- The model is the pruned LibriSpeech 3-gram model of OpenSLR 11.
- dev-clean and dev-other choose the settings.

The comparison with `ROVER()` is a main comparison of the planned runs. After the Holm correction over the 18 main comparisons (Holm p = 0.000130), the error of `LMNetworkROVER` is higher.

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `LMNetworkROVER` | main | `null_penalty` 4 | 24.91 | 31.82 | 28.36 [27.03, 29.74] | +18.91 [+18.37, +19.45] |

The class has 18.91 points more errors than `ROVER()`. Do not use it on transcripts like these. The development part chose `null_penalty` 4, the highest value of the grid. A higher value can be better. It was not tried.

`OneCoinROVER` (8.56 %) and `CrowdKitROVER` (8.94 %) have a lower error than each language-model class, with no model. This compares point values: no interval of these differences exists.

## Limits

- A word that one source has can win against a word that all other sources have.
- The model scores the key of a word. With a key that lowers case, use a model in lower case.
- The limits of [LMROVER](LMROVER.md#limits) apply.

## Source

Key `schwenk2000` in [sources](../sources.md): section 5, PDF p. 5.

---
[← LMROVER](LMROVER.md) · [Home](../index.md) · [LMSearchROVER →](LMSearchROVER.md)
