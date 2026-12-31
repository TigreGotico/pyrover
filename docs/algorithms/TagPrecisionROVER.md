# TagPrecisionROVER

**In short.** `TagPrecisionROVER` is a vote on tags. It asks of each tagger: when you said this tag before, how often were you right? That share is the weight of the vote.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import TagPrecisionROVER

reference = [["N", "N", "V", "V"], ["N", "V", "V", "J"]]
items = [
    [["N", "N", "V", "N"], ["N", "V", "V", "V"], ["V", "N", "V", "X"]],
    [["N", "V", "V", "V"], ["N", "N", "V", "J"], ["N", "V", "J", "J"]],
]
rover = TagPrecisionROVER().fit(items, reference)
result = rover.combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]])
print(result.values)
print({d.key: round(d.score, 3) for d in result.decisions[1].candidates})
```

```text
['V', 'J', 'J']
{'J': 1.0, 'N': 0.75, 'X': 0.0}
```

In the second word the three taggers say three different tags, so a plain majority has a tie and takes the tag of the first tagger, `N`. This class gives `J`, because the tagger that says `J` was always right when it said `J` on the practice data.

## When to use it

- Use it when you have data with correct tags, and you want the vote to follow how reliable each tag from each tagger is.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when a tag is rare in the practice data: its share is then unsure.
- Do not use it when the sources split the text into different words (use [ROVER](ROVER.md)).

**Label: alternative.** No difference shown: On real tags, one data set, the interval of `TagPrecisionROVER` against `WPDVROVER` is above 0 (exploratory; one data set is too few for a finding of higher error) ([run on real tags](../algorithms/WPDVROVER.md#run-on-real-tags)), and `PrecisionRecallROVER` of the same paper had a lower mean error in a simulation (no interval) ([simulation](../algorithms/LabelROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

Precision (here `Prec`) is the share of right answers among the times a source gave a tag. A token is one word or one label. Other words are in the [glossary](../concepts.md#glossary).

`TagPrecisionROVER` is the `TagPrecision` vote of van Halteren et al. (2001, Figure 1) over label sequences that are already aligned. Each source votes for its tag with Prec(T_i, tag), its precision on that tag on a set that has references.

## About the example

Three taggers, two sentences of four tokens for `fit`. The tags are invented. The accuracies of the three taggers on these sentences are 0.75, 0.75 and 0.625.

In the second slot:

- N has Prec(T_1, N) = 3/4 and J has Prec(T_2, J) = 1.
- X has Prec(T_3, X) = 0, because the one X of the third tagger is wrong.

In the third slot:

- The first tagger never proposed J in `fit`, so J takes its accuracy 0.75.
- N has Prec(T_2, N) = 2/3, so J wins.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 (PDF p. 4, journal p. 202) gives:

V(tag, tok) = sum over i of: Prec(T_i, tag) if S_i(tok) = tag, else 0

The paper says (p. 203): "each tagger is weighted by the quality in relation to the current situation, i.e., each tagger votes its precision on the tag it suggests (TagPrecision)." The voter is `pyrover.labels.TagPrecisionVoter`. The candidate with the highest V wins the slot.

The class is a subclass of [LabelROVER](LabelROVER.md). That page gives the alignment, [the qualities](LabelROVER.md#the-qualities) and `fit`, [the ties](LabelROVER.md#ties) and [the parameters](LabelROVER.md#parameters). The class raises `ValueError` without qualities, from `fit` or from the argument `qualities`.

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `TagPrecisionROVER` | exploratory | 2.80 [2.38, 3.37] | +0.117 [+0.040, +0.203] | -0.359 [-0.627, -0.104] |

`TagPrecisionROVER` had 0.117 points more errors than `WPDVROVER` [+0.040, +0.203]. The interval does not hold 0. This comparison is exploratory.

## Limits

- A tag with few tokens in the development set has a noisy precision.
- The limits of [LabelROVER](LabelROVER.md#limits) apply.

A comparison of the four classes on simulated taggers is in [LabelROVER](LabelROVER.md#simulation).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203.

---
[← TotPrecisionROVER](TotPrecisionROVER.md) · [Home](../index.md) · [PrecisionRecallROVER →](PrecisionRecallROVER.md)
