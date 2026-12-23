# MemoryBasedROVER

`MemoryBasedROVER` combines label sequences that are already aligned. It stores the tags that the sources gave to each training token, with the reference tag. For a token to combine, it finds the training tokens with the most similar source tags, and takes their most frequent reference tag. The winner can be a tag that no source proposed.

Use it when training data with references is available and a vote must be easy to explain: each result comes from a set of training tokens. `fit` only counts, and the class has no parameter to choose.

The alignment is `PositionalAligner`. Sources with different token counts raise `ValueError`.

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

## Parameters

`MemoryBasedROVER(**rover_kwargs)` has no parameter of its own. The keyword arguments, `fit(items, references)` and the errors are those of [TagPairROVER](TagPairROVER.md#parameters).

## Example

Two taggers and one training sentence of eight tokens. The tags are invented.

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

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0). The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `MemoryBasedROVER` | main | 2.83 [2.40, 3.40] | +0.150 [+0.021, +0.281] | -0.326 [-0.614, -0.058] |

`MemoryBasedROVER` had 0.150 points more errors than `WPDVROVER` [+0.021, +0.281]. The interval does not hold 0, but the sign-flip test decides, and its p value is 0.032. No difference is shown. This is a main comparison of the planned runs. The decision waits for the other runs.

On these tags, the run gives no reason to take this class in place of [WPDVROVER](WPDVROVER.md).

## Limits

- A token whose case was not stored is compared with every stored case. The number of cases grows with the training data, up to the product of the tagset sizes of the sources.
- One stored token with the same tags wins against many tokens that differ in one tag. The class has no threshold as `WPDVROVER` has.
- Each tag of a case counts the same. The accuracy of a source is used in the ranking of ties only.
- The sources must be aligned, and the training data must be like the data to combine. See the limits of [TagPairROVER](TagPairROVER.md#limits).

## Source

Key `vanhalteren2001` in [sources](../sources.md): section 2.3, p. 205.
