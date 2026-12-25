# TotPrecisionROVER

**In short.** `TotPrecisionROVER` is a vote on tags in which a better tagger counts for more. Each tagger votes with its share of right tags on practice data that has the correct tags.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import LabelROVER, TotPrecisionROVER

items, reference = [["N V N V N V", "V N V N N V", "N N V N N V"]], ["N V N V N V"]
print(LabelROVER()(["N", "V", "V"]))                               # V
print(TotPrecisionROVER().fit(items, reference)(["N", "V", "V"]))  # N
```

On the practice sentence, the first tagger was always right, and the two others often wrong. So its one `N` counts for more than their two `V`. A plain majority takes `V`.

## When to use it

- Use it when you have data with correct tags, and some taggers are better than others overall.
- Do not use it with three taggers that are each right more than half of the time: it then gives the same tags as a fitted `LabelROVER`, where a tie goes to the best tagger.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when a tagger is good on some tags and weak on others (use [PrecisionRecallROVER](PrecisionRecallROVER.md)).
- Do not use it when the sources split the text into different words (use [ROVER](ROVER.md)).

**Label: alternative.** No difference shown: On real tags, `TotPrecisionROVER` shows no difference from `WPDVROVER` (exploratory) ([run on real tags](../algorithms/WPDVROVER.md#run-on-real-tags)), and in a simulation it gave the error rates of `LabelROVER` in all five seeds (no interval) ([simulation](../algorithms/LabelROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

Precision (here `Prec`) is a share of right answers. A token is one word or one label. Other words are in the [glossary](../concepts.md#glossary).

`TotPrecisionROVER` is the `TotPrecision` vote of van Halteren et al. (2001, Figure 1) over label sequences that are already aligned. Each source votes for its tag with Prec(T_i), its accuracy on a set that has references.

## A longer example

```python
from pyrover import TotPrecisionROVER

reference = [["N", "N", "V", "V"], ["N", "V", "V", "J"]]
items = [
    [["N", "N", "V", "N"], ["N", "V", "V", "V"], ["V", "N", "V", "X"]],
    [["N", "V", "V", "V"], ["N", "N", "V", "J"], ["N", "V", "J", "J"]],
]
rover = TotPrecisionROVER().fit(items, reference)
result = rover.combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]])
print(result.values)
print({d.key: round(d.score, 3) for d in result.decisions[0].candidates})
```

```text
['V', 'N', 'J']
{'V': 1.375, 'N': 0.75}
```

The class learns from two tagged sentences and then tags three words. In the first word, two taggers that say `V` together outweigh the one that says `N`.

In the other words all three differ. The first two taggers are equally good, so that is a tie, and the first one wins. Here a plain majority gives the same tags.

## About the example

The numbers here are those of [A longer example](#a-longer-example).

Three taggers, two sentences of four tokens for `fit`. The tags are invented. The accuracies of the three taggers on these sentences are 0.75, 0.75 and 0.625.

In the first slot, N has the accuracy 0.75 of the first tagger. V has 0.75 + 0.625 = 1.375 from the two others. In the second and the third slot, the first and the second tagger both have 0.75, so the first one wins the tie.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 (PDF p. 4, journal p. 202) gives:

V(tag, tok) = sum over i of: Prec(T_i) if S_i(tok) = tag, else 0

The paper says (p. 203): "We will call the voting method where each tagger is weighted by its general quality TotPrecision, i.e., each tagger votes its overall precision." The voter is `pyrover.labels.TotPrecisionVoter`. The candidate with the highest V wins the slot.

The class is a subclass of [LabelROVER](LabelROVER.md). That page gives:

- the alignment,
- [the qualities](LabelROVER.md#the-qualities) and `fit`,
- [the ties](LabelROVER.md#ties),
- [the parameters](LabelROVER.md#parameters).

The class raises `ValueError` without qualities, from `fit` or from the argument `qualities`.

## Measurement

On real tags, `TotPrecisionROVER` shows no difference from `WPDVROVER` (exploratory).

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `TotPrecisionROVER` | exploratory | 2.75 [2.33, 3.31] | +0.067 [-0.019, +0.157] | -0.410 [-0.675, -0.157] |

`TotPrecisionROVER` had 0.067 points more errors than `WPDVROVER` [-0.019, +0.157]. No difference is shown. This is not proof of equality. This comparison is exploratory.

## Limits

- The weight of a source is the same for every tag.
- The limits of [LabelROVER](LabelROVER.md#limits) apply.

A comparison of the four classes on simulated taggers is in [LabelROVER](LabelROVER.md#simulation).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203.

---
[← LabelROVER](LabelROVER.md) · [Home](../index.md) · [TagPrecisionROVER →](TagPrecisionROVER.md)
