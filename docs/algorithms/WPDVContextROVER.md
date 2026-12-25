# WPDVContextROVER

**In short.** `WPDVContextROVER` is like `WPDVROVER`, and it also looks at the tags of the word before and the word after. So the place in the sentence can change the answer.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WPDVContextROVER, WPDVROVER

items, references = [["a a b"]], ["P Q R"]
result = WPDVContextROVER(threshold=1).fit(items, references).combine(["a a b"])
print(result.text)
print({c.key: round(c.score, 3) for c in result.decisions[0].candidates})
print(WPDVROVER(threshold=1).fit(items, references).combine(["a a b"]).text)
```

```text
P Q R
{'P': 0.927, 'Q': 0.052, 'R': 0.021}
P P R
```

The first two words both have the tag `a`. This class gives them `P` and `Q`, because their neighbours differ. `WPDVROVER` gives `P` for both.

## When to use it

- Use it when you have data with correct tags, and each item is one sequence, such as one sentence.
- Do not use it when the order of the items in a list has no meaning (use [WPDVROVER](WPDVROVER.md)).
- Do not use it when you want the smaller model: on real tags this class showed no difference from [WPDVROVER](WPDVROVER.md).

**Label: alternative.** No difference shown: Against `WPDVROVER`, `WPDVContextROVER` shows no difference on real tags ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A feature is one piece of information that the model reads about a token. A token is one word or one label. Other words are in the [glossary](../concepts.md#glossary).

`WPDVContextROVER` combines label sequences that are already aligned. It is the vote of [WPDVROVER](WPDVROVER.md) with two more features: the tags that the sources gave to the previous token, and those that they gave to the next token.

Use it when the order of the tokens has a meaning and each item is one sequence, for example one sentence. The features come from the sources, so the class needs no more input than `WPDVROVER`.

## About the example

One tagger, which gives the tag a to the first two tokens.

The first token has the features "tag a", "no previous token" and "next tag a". Each subset of these features adds to the score of P:

| Subset | What each gives | Weight of each |
| :--- | :--- | ---: |
| The empty subset | 1/3 to each tag | 1 |
| The tag a | 1/2 to P and to Q | 1 |
| Two other subsets of one feature | 1 to P | 1 |
| Three subsets of two features | 1 to P | 2 |
| One subset of three features | 1 to P | 6 |

Each of the last six subsets occurs in the first token only, so it gives 1 to P. W_norm is 1 + 3 + 6 + 6 = 16, and P(P) = (1/3 + 1/2 + 2 + 6 + 6) / 16 = 0.927.

Without the context, the first two tokens have the same features.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `threshold` | 5 | The least number of training tokens that a subset needs. In the paper it is always 5. |

The other keyword arguments, `fit(items, references)` and `combine(sources)` are those of `WPDVROVER`. The normalizer applies to the tags of the context too.

## Algorithm

The system WPDV(Tags+Context) of van Halteren et al. (2001). The vote is Figure 3 (PDF p. 6, journal p. 204), and [WPDVROVER](WPDVROVER.md#algorithm) explains it: each subset of the features of a token gives the probability of each tag, with the weight n! for n features.

### Which features does a token have?

The features are in Figure 4 (PDF p. 7, journal p. 205). They are the tags of the sources, and the "Compressed form of the context tags, used by WPDV(Tags+Context), because the system was unable to cope with the large number of features".

In the example of the figure, four taggers give the previous token the tags JJ, NN, NN and JJ, and the feature is `Prev = JJ+NN+NN+JJ`. So the previous tags of all sources are one feature with one value. The next tags are another one.

For m sources, a token has m + 2 features and 2^(m + 2) subsets. A context feature is equal in two tokens only when every source gave the same tag to the neighbour in both.

### Choices of pyrover

The choices of pyrover for `WPDVROVER` apply: [the empty subset, the ties and the tags that no source proposed](WPDVROVER.md#choices-of-pyrover).

One more choice is the edge of an item. The paper does not say what the feature is when a token has no previous or no next token. In pyrover the feature then has a value of its own, "no token". So the model can learn from the start and the end of an item.

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `WPDVContextROVER` | main | 2.72 [2.28, 3.29] | +0.033 [-0.043, +0.116] | -0.443 [-0.727, -0.176] |

`WPDVContextROVER` had 0.033 points more errors than `WPDVROVER()` [-0.043, +0.116], p = 0.544615. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

On these tags, the run gives no reason to take this class in place of [WPDVROVER](WPDVROVER.md).

## Limits

- The cost is 2^(m + 2) subsets for each token, for m sources.
- An item must be one sequence. Two sentences in one item make neighbours of the last token of one and the first token of the other.
- The limits of [WPDVROVER](WPDVROVER.md#limits) apply.

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figures 3 and 4, pp. 204 and 205. The value at the edge of an item is a choice of pyrover.

---
[← WPDVWordROVER](WPDVWordROVER.md) · [Home](../index.md) · [MemoryBasedROVER →](MemoryBasedROVER.md)
