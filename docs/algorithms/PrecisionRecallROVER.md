# PrecisionRecallROVER

**In short.** `PrecisionRecallROVER` is a vote on tags that also listens to silence. A tagger votes for its own tag. It also gives some support to the other tags, more when it often misses them.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import PrecisionRecallROVER

reference = [["N", "N", "V", "V"], ["N", "V", "V", "J"]]
items = [
    [["N", "N", "V", "N"], ["N", "V", "V", "V"], ["V", "N", "V", "X"]],
    [["N", "V", "V", "V"], ["N", "N", "V", "J"], ["N", "V", "J", "J"]],
]
rover = PrecisionRecallROVER().fit(items, reference)
result = rover.combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]])
print(result.values)
print({d.key: round(d.score, 3) for d in result.decisions[2].candidates})
```

```text
['V', 'J', 'N']
{'N': 1.0, 'J': 0.75, 'X': 0.5}
```

In the second and third words the taggers all differ. A plain majority has a tie there and takes the tags of the first tagger, `N` and `J`. This class gives `J` and `N`, because it also counts how often each tagger misses a tag.

## When to use it

- Use it when you have data with correct tags, and the quality of a tagger differs from tag to tag.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when two taggers often get the same tag wrong, each in its own fixed way (use [WPDVROVER](WPDVROVER.md) or [TagPairROVER](TagPairROVER.md)).
- Do not use it when the sources split the text into different words (use [ROVER](ROVER.md)).

**Label: special case.** In a simulation in which the quality of a source differs by tag, `PrecisionRecallROVER` had fewer errors than `LabelROVER` ([simulation](../algorithms/LabelROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

Precision (`Prec`) is the share of right answers among the times a source gave a tag. Recall (`Rec`) is the share of the true cases of a tag that the source found. Other words are in the [glossary](../concepts.md#glossary).

`PrecisionRecallROVER` is the `Precision-Recall` vote of van Halteren et al. (2001, Figure 1) over label sequences that are already aligned. A source votes for its tag with its precision on that tag. It also adds 1 - Rec(T_i, tag) to the vote of each other candidate.

## About the example

Three taggers, two sentences of four tokens for `fit`. The tags are invented. The accuracies of the three taggers on these sentences are 0.75, 0.75 and 0.625.

The third slot has J from the first tagger, N from the second and X from the third:

- N: Prec(T_2, N) = 2/3 from its tagger, plus 1 - Rec(T_1, N) = 0 and 1 - Rec(T_3, N) = 1/3 from the two others. The sum is 1.0.
- J: the first tagger never proposed J in `fit`, so Prec(T_1, J) is its accuracy 0.75. The other two add 1 - Rec(T_2, J) = 0 and 1 - Rec(T_3, J) = 0. The sum is 0.75.
- X: Prec(T_3, X) = 0, plus 0.25 and 0.25. No reference has X, so Rec(T_1, X) and Rec(T_2, X) are the accuracy 0.75. The sum is 0.5.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 (PDF p. 4, journal p. 202) gives:

V(tag, tok) = sum over i of: Prec(T_i, tag) if S_i(tok) = tag, else 1 - Rec(T_i, tag)

The paper says (p. 203): "This information can be used by forcing each tagger to add to the vote for tags suggested by the opposition too, by an amount equal to 1 minus the recall on the opposing tag (Precision-Recall)." The voter is `pyrover.labels.PrecisionRecallVoter`. The candidate with the highest V wins the slot.

The class is a subclass of [LabelROVER](LabelROVER.md). That page gives the alignment, [the qualities](LabelROVER.md#the-qualities) and `fit`, [the ties](LabelROVER.md#ties) and [the parameters](LabelROVER.md#parameters). The class raises `ValueError` without qualities, from `fit` or from the argument `qualities`.

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `PrecisionRecallROVER` | exploratory | 2.69 [2.27, 3.25] | +0.008 [-0.082, +0.097] | -0.468 [-0.752, -0.205] |

`PrecisionRecallROVER` had 0.008 points more errors than `WPDVROVER` [-0.082, +0.097]. No difference is shown. This is not proof of equality. This comparison is exploratory.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

Two of the three taggers confuse one tag in a fixed way. The data favours the classes that learn what the taggers write over `PrecisionRecallROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tags | `PrecisionRecallROVER` | tag error rate | 13.07 [12.80, 13.43] | +4.170 [+3.900, +4.500] to `WPDVROVER` | -12.763 [-13.250, -12.236] |
| tags | `WPDVROVER` | tag error rate | 8.90 [8.73, 9.07] | - | -16.933 [-17.297, -16.565] |
| tags | best source | tag error rate | 25.84 [25.52, 26.20] | +16.933 [+16.565, +17.297] to `WPDVROVER` | - |

## Limits

- The sum for the example of the paper on p. 203 is misprinted: see [sources](../sources.md).
- The limits of [LabelROVER](LabelROVER.md#limits) apply.

A comparison of the four classes on simulated taggers is in [LabelROVER](LabelROVER.md#simulation).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203.

---
[← TagPrecisionROVER](TagPrecisionROVER.md) · [Home](../index.md) · [TagPairROVER →](TagPairROVER.md)
