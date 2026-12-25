# MemoryBasedROVER

**In short.** `MemoryBasedROVER` remembers every set of answers that the taggers gave on practice data, with the correct tag. For a new word it looks up the most similar sets and takes their most common correct tag.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import MemoryBasedROVER

items = [["a a a a a b b b", "x x x y y x y y"]]
rover = MemoryBasedROVER().fit(items, ["P P Q Q Q P Q P"])
result = rover.combine(["a a z", "x z x"])
for d in result.decisions:
    print({c.key: round(c.score, 3) for c in d.candidates})
```

```text
{'P': 0.667, 'Q': 0.333}
{'Q': 0.6, 'P': 0.4}
{'P': 0.75, 'Q': 0.25}
```

The taggers wrote `a`, `x` and `z`, and the answers are `P` and `Q`, learnt from the stored cases. Each dictionary shows the share of each tag among the cases that the class used for one word. A plain vote could only choose a tag that a tagger wrote.

## When to use it

- Use it when you have data with correct tags, and you want to see which stored cases gave each result.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when you do not need to see the stored cases (use [WPDVROVER](WPDVROVER.md): on real tags it showed no difference from this class).

**Label: alternative.** No difference shown: Against `WPDVROVER`, `MemoryBasedROVER` shows no difference on real tags ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A case is the list of the tags that the sources gave to one token. A token is one word or one label. k is the number of nearest cases that the method takes. Other words are in the [glossary](../concepts.md#glossary).

`MemoryBasedROVER` combines label sequences that are already aligned. It stores the tags that the sources gave to each training token, with the reference tag. To combine a token:

1. It finds the training tokens with the most similar source tags.
2. It takes their most frequent reference tag. The winner can be a tag that no source proposed.

Use it when training data with references is available and a vote must be easy to explain: each result comes from a set of training tokens. `fit` only counts, and the class has no parameter to choose.

The alignment is `PositionalAligner`. Sources with different token counts raise `ValueError`.

## About the example

Two taggers and one training sentence of eight tokens. The tags are invented.

The stored cases, with their reference tags:

| Case | P | Q |
| :--- | ---: | ---: |
| a, x | 2 | 1 |
| a, y | 0 | 2 |
| b, x | 1 | 0 |
| b, y | 1 | 1 |

- (a, x) is a stored case: P has 2 of 3.
- (a, z) is not. The cases (a, x) and (a, y) have one tag in common with it: P has 2 of 5 and Q has 3.
- (z, x) has one tag in common with (a, x) and (b, x): P has 3 of 4.

## Parameters

`MemoryBasedROVER(**rover_kwargs)` has no parameter of its own. The keyword arguments, `fit(items, references)` and the errors are those of [TagPairROVER](TagPairROVER.md#parameters).

## Algorithm

The system MBL(Tags) of van Halteren et al. (2001, section 2.3, PDF p. 7, journal p. 205). A case is the list of the tags of the sources for one token.

- "If the case to be classified has been observed before, that is, if it is found among the stored cases (in the case base), the most frequent corresponding output is used."
- "If the case is not found in the case base, k nearest neighbors are determined with some similarity metric, and the output is based on the observed outputs for those neighbors."
- "For the Tags version, the similarity metric used is Overlap (a count of the number of matching feature values between a test and a training item) and k is kept at 1."

The score of a tag is its share of the training tokens that are used.

### Choices of pyrover

The paper gives no rule for ties. These rules are choices of pyrover:

- **Two or more nearest cases.** With k = 1, several stored cases can have the same overlap with the token. All of them are used, and each training token counts once.
- **No tag in common.** The overlap is then 0 for every stored case. By the same rule all training tokens are used, and the most frequent reference tag wins.
- **Two tags with the same share.** The ranking and the flag `tie` are those of [TagPairROVER](TagPairROVER.md#ties): the tag of the most accurate source first.

The paper has two more versions, MBL(Tags+Word) and MBL(Tags+Context), with k = 3 and a weight for each feature. They are not in pyrover. The paper does not say which cases are the three neighbours when several are equally near, or how the outputs of the neighbours are counted.

## Measurement

On real tags, `MemoryBasedROVER` had fewer errors than the best tagger (exploratory). It had more errors than `WPDVROVER` by point value, and after the Holm correction no difference is shown.

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `MemoryBasedROVER` | main | 2.83 [2.40, 3.40] | +0.150 [+0.021, +0.281] | -0.326 [-0.614, -0.058] |

`MemoryBasedROVER` had 0.150 points more errors than `WPDVROVER()` [+0.021, +0.281], p = 0.032270. The interval does not hold 0, but the sign-flip test with the Holm correction for 18 comparisons decides, and p = 0.032 before the correction does not pass.

After the Holm correction over the 18 main comparisons (Holm p = 0.225888), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

On these tags, the run gives no reason to take this class in place of [WPDVROVER](WPDVROVER.md).

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

Two of the three taggers confuse one tag in a fixed way. The data favours the classes that learn what the taggers write over `PrecisionRecallROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tags | `MemoryBasedROVER` | tag error rate | 9.49 [9.27, 9.72] | +0.591 [+0.469, +0.713] to `WPDVROVER` | -16.342 [-16.716, -15.953] |
| tags | `WPDVROVER` | tag error rate | 8.90 [8.73, 9.07] | - | -16.933 [-17.297, -16.565] |
| tags | best source | tag error rate | 25.84 [25.52, 26.20] | +16.933 [+16.565, +17.297] to `WPDVROVER` | - |

## Limits

- A token whose case was not stored is compared with every stored case. The number of cases grows with the training data, up to the product of the tagset sizes of the sources.
- One stored token with the same tags wins against many tokens that differ in one tag. The class has no threshold as `WPDVROVER` has.
- Each tag of a case counts the same. The accuracy of a source is used in the ranking of ties only.
- The sources must be aligned, and the training data must be like the data to combine. See the limits of [TagPairROVER](TagPairROVER.md#limits).

## Source

Key `vanhalteren2001` in [sources](../sources.md): section 2.3, p. 205.

---
[← WPDVContextROVER](WPDVContextROVER.md) · [Home](../index.md) · [CharROVER →](CharROVER.md)
