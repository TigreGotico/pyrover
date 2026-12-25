# WPDVWordROVER

**In short.** `WPDVWordROVER` is like `WPDVROVER`, and it also looks at the word that is tagged. So it can learn that the same tags mean one thing for one word and another thing for a different word.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WPDVROVER, WPDVWordROVER

items, references, words = [["a a a b"]], ["P P Q Q"], ["u u v v"]
rover = WPDVWordROVER(threshold=1).fit(items, references, words)
result = rover.combine(["a a"], "u v")
print(result.text)
print({c.key: round(c.score, 3) for c in result.decisions[1].candidates})
print(WPDVROVER(threshold=1).fit(items, references).combine(["a a"]).text)
```

```text
P Q
{'Q': 0.767, 'P': 0.233}
P P
```

The tagger says `a` for both words. This class gives `P` for the word `u` and `Q` for the word `v`. `WPDVROVER`, which does not see the words, gives `P` for both.

## When to use it

- Use it when you have data with correct tags, you have the words, and the same words come back.
- Do not use it when you have no words next to the tags (use [WPDVROVER](WPDVROVER.md)).
- Do not use it when you want the smaller model: on real tags this class showed no difference from [WPDVROVER](WPDVROVER.md).

**Label: alternative.** No difference shown: Against `WPDVROVER`, `WPDVWordROVER` shows no difference on real tags ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

The words of this page (others are in the [glossary](../concepts.md#glossary)):

- A feature is one piece of information that the model reads about a token, such as a tag or the word.
- A token is one word or one label.

`WPDVWordROVER` combines label sequences that are already aligned. It is the vote of [WPDVROVER](WPDVROVER.md) with one more feature: the word that the sources gave the tags to. Thus the model can learn that a pair of tags means another thing for one word than for the others.

Use it when the words are known, and the same words occur in the training data and in the data to combine. A word that the training data has fewer than `threshold` times adds nothing.

## About the example

One tagger, which gives the tag a to two kinds of word.

The second token has the tag a and the word v:

| Subset | n! | Tokens | P(P \| subset) | P(Q \| subset) |
| :--- | ---: | ---: | ---: | ---: |
| empty | 1 | 4 | 1/2 | 1/2 |
| tag a | 1 | 3 | 2/3 | 1/3 |
| word v | 1 | 2 | 0 | 1 |
| tag a, word v | 2 | 1 | 0 | 1 |

W_norm is 5, so P(Q) = (1/2 + 1/3 + 1 + 2) / 5 = 0.767. Without the word, both tokens have the same features, and P wins.

## Parameters and input

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `threshold` | 5 | The least number of training tokens that a subset needs. In the paper it is always 5. |

The other keyword arguments are those of `WPDVROVER`.

- `fit(items, references, words)`: `words[j]` holds the words of item j, one for each token of its reference.
- `combine(sources, words)`: one word for each token of a source.

The words of an item are a string, which the tokenizer of the rover splits, or a list of hashable values. Another number of words than tokens raises `ValueError`.

The normalizer changes the tags and not the words. To ignore the case of the words, change them before the call.

`vote(network, words)` takes the words too.

## Algorithm

This class is the system WPDV(Tags+Word) of van Halteren et al. (2001). The vote is Figure 3 (PDF p. 6, journal p. 204), and [WPDVROVER](WPDVROVER.md#algorithm) explains it: each subset of the features of a token gives the probability of each tag, with the weight n! for n features.

The features are in Figure 4 (PDF p. 7, journal p. 205): the tags of the sources, and "The focus token, used by stacked classifiers at level Tags+Word". The text says: "In the more advanced versions, we add information about the word in question (Tags+Word)".

For m sources, a token has m + 1 features and 2^(m + 1) subsets. For one source, the four subsets are the empty one, the tag, the word, and both, with the weights 1, 1, 1 and 2.

The choices of pyrover for `WPDVROVER` apply: [the empty subset, the ties and the tags that no source proposed](WPDVROVER.md#choices-of-pyrover).

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `WPDVWordROVER` | main | 2.71 [2.28, 3.28] | +0.025 [+0.000, +0.057] | -0.451 [-0.751, -0.175] |

`WPDVWordROVER` had 0.025 points more errors than `WPDVROVER()` [+0.000, +0.057], p = 0.250027. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

On these tags, the run gives no reason to take this class in place of [WPDVROVER](WPDVROVER.md).

## Limits

- The cost is 2^(m + 1) subsets for each token, for m sources.
- The command line does not take the class, because its files have no words next to the labels.
- `HybridSelect(rover=...)` raises `TypeError` for this class, and `ROVER(voter=pyrover.stacked.StackedVoter(...))` raises `ValueError`. Neither has the words.
- The limits of [WPDVROVER](WPDVROVER.md#limits) apply.

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figures 3 and 4, pp. 204 and 205.

---
[← WPDVROVER](WPDVROVER.md) · [Home](../index.md) · [WPDVContextROVER →](WPDVContextROVER.md)
