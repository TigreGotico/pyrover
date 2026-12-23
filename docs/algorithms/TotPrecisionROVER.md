# TotPrecisionROVER

`TotPrecisionROVER` is the `TotPrecision` vote of van Halteren et al. (2001, Figure 1) over label sequences that are already aligned. Each source votes for its tag with Prec(T_i), its accuracy on a set that has references.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 (PDF p. 4, journal p. 202) gives:

V(tag, tok) = sum over i of: Prec(T_i) if S_i(tok) = tag, else 0

The paper says (p. 203): "We will call the voting method where each tagger is weighted by its general quality TotPrecision, i.e., each tagger votes its overall precision." The voter is `pyrover.labels.TotPrecisionVoter`. The candidate with the highest V wins the slot.

The class is a subclass of [LabelROVER](LabelROVER.md). That page gives the alignment, [the qualities](LabelROVER.md#the-qualities) and `fit`, [the ties](LabelROVER.md#ties) and [the parameters](LabelROVER.md#parameters). The class raises `ValueError` without qualities, from `fit` or from the argument `qualities`.

## Example

Three taggers, two sentences of four tokens for `fit`. The tags are invented. The accuracies of the three taggers on these sentences are 0.75, 0.75 and 0.625.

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

In the first slot, N has the accuracy 0.75 of the first tagger. V has 0.75 + 0.625 = 1.375 from the two others. In the second and the third slot, the first and the second tagger both have 0.75, so the first one wins the tie.

## Limits

- The weight of a source is the same for every tag.
- The limits of [LabelROVER](LabelROVER.md#limits) apply.

A comparison of the four classes on simulated taggers is in [LabelROVER](LabelROVER.md#simulation).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203.
