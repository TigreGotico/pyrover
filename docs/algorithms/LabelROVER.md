# LabelROVER

**In short.** `LabelROVER` combines tags that several taggers gave to the same words, such as noun or verb. All taggers tag the same list of words. For each word, the tag with most votes wins.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import LabelROVER

taggers = [["N", "V", "J"], ["N", "N", "J"], ["V", "V", "N"]]
print(LabelROVER().combine(taggers).values)   # ['N', 'V', 'J']
```

Each position is one vote of three, and the tag with two votes wins. The class compares position with position and never shifts a list, as plain `ROVER` can do to line up two lists.

## When to use it

- Use it when every source gives exactly one label for each item of the same list.
- Do not use it when the sources split the text into different words: the class raises `ValueError` (use [ROVER](ROVER.md)).
- Do not use it when the quality of a source differs from tag to tag and you have data with correct tags (use [PrecisionRecallROVER](PrecisionRecallROVER.md)).

**Label: recommended.** On real part-of-speech tags, `LabelROVER` had fewer errors than the best tagger (exploratory) ([run on real tags](../algorithms/WPDVROVER.md#run-on-real-tags)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

- A token here is one word or one label.
- The qualities are numbers that say how often a source was right on data with correct answers.

Other words are in the [glossary](../concepts.md#glossary).

`LabelROVER` is the majority vote over label sequences that are already aligned, such as the tags of several part-of-speech taggers for one sentence. Every source has the same number of tokens, and token j of each source is one slot. In each slot, each source has one vote for the tag that it proposes.

### The three weighted classes

Three classes are subclasses of `LabelROVER` and use a quality of each source as its weight: [TotPrecisionROVER](TotPrecisionROVER.md), [TagPrecisionROVER](TagPrecisionROVER.md) and [PrecisionRecallROVER](PrecisionRecallROVER.md).

The four classes are the four votes of van Halteren et al. (2001, Figure 1). They share the alignment, the qualities, the ties, `fit` and the parameters that this page gives.

The alignment is `PositionalAligner`, so sources with different token counts raise `ValueError`. The classes do not align tokens that come from different tokenisations.

## A longer example

Three taggers, two sentences of four tokens for `fit`. The tags are invented.

```python
from pyrover import LabelROVER

reference = [["N", "N", "V", "V"], ["N", "V", "V", "J"]]
items = [
    [["N", "N", "V", "N"], ["N", "V", "V", "V"], ["V", "N", "V", "X"]],
    [["N", "V", "V", "V"], ["N", "N", "V", "J"], ["N", "V", "J", "J"]],
]
rover = LabelROVER().fit(items, reference)
print([float(a) for a in rover.qualities.accuracy])
result = rover.combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]])
print(result.values)
print({d.key: d.score for d in result.decisions[0].candidates})
print(sorted(result.decisions[2].flags))
```

```text
[0.75, 0.75, 0.625]
['V', 'N', 'J']
{'V': 2.0, 'N': 1.0}
['tie']
```

- In the first slot, two taggers say V and one says N, so V has 2 votes and N has 1.
- In the second and the third slot, the three taggers say three different tags, so each tag has one vote. The most accurate tagger wins these ties. The first and the second tagger have the same accuracy, so the first one wins.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `qualities` | `None` | A `LabelQualities`, for example the attribute `qualities` of a fitted `LabelROVER`. |
| `ties` | `"accuracy"` | `accuracy` or `order`. |

`qualities` is the first positional argument. The other keyword arguments go to `ROVER`. The class sets its own voter and aligner, and it takes no `weights`, `order`, `cost` or `gaps`.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 of van Halteren et al. (2001, PDF p. 4, journal p. 202) gives for `Majority`:

V(tag, tok) = sum over i of: 1 if S_i(tok) = tag, else 0

The paper says: "The most democratic option is to give each tagger one vote (Majority). This does not require any tuning of the voting mechanism on training data." The voter is `pyrover.labels.LabelVoter`.

In a positional network every source has one cell in every slot, so each source adds one term to each candidate, and no candidate is null.

The score of a candidate is V, not a share of it. The winner of the slot is the candidate with the highest score.

### The qualities

Three qualities say how good source i is (van Halteren et al. 2001, PDF p. 5, journal p. 203):

| Quality | Meaning |
| :--- | :--- |
| Prec(T_i, tag) | The share of the tokens that source i labels with the tag, and that have the tag in the reference. |
| Rec(T_i, tag) | The share of the tokens that have the tag in the reference, and that source i labels with the tag. |
| Prec(T_i) | The accuracy: the share of all tokens that source i labels right. |

`LabelROVER` needs no qualities to vote. With `ties="accuracy"` it uses `accuracy` when it has it. The three other classes raise `ValueError` without qualities.

#### How to get the qualities

`fit(hyps_list, references)` counts the qualities and returns the rover. `hyps_list[j]` holds one label sequence for each source, and `references[j]` has the reference of the same length. The caller can also give the qualities to the constructor or set `qualities`.

#### What `LabelQualities` holds

`pyrover.labels.LabelQualities(accuracy, precision, recall)` holds the qualities:

- `accuracy[i]` is Prec(T_i).
- `precision[i]` and `recall[i]` map a tag to Prec(T_i, tag) and Rec(T_i, tag).
- Each value is a number in [0, 1], and the three tuples have one entry for each source.
- At vote time the number of sources must equal the length of `accuracy`.

The counted qualities are `fractions.Fraction` objects, so the voter adds them without rounding, and two tags with equal votes always tie. The score is the sum as a `float`.

For JSON or a format string use `float(value)`. To store a value without loss use `str(value)` and read it with `Fraction(text)`.

#### A tag with no count

A source that never proposed a tag has no precision for it, and a tag that no reference holds has no recall. Both take Prec(T_i).

The paper says that, when no tag is in view, precision and recall are equal and are the accuracy (p. 203). So the accuracy is the best estimate that the counts leave open.

### Ties

By default, a tie goes to the most accurate source, or to the first source when the class has no qualities. The decision has the flag `tie` when the two best scores are equal.

| `ties` | The winner among the candidates with the highest score |
| :--- | :--- |
| `"accuracy"` (the default) | The candidate that the source with the highest Prec(T_i) proposes. Sources with equal accuracy go in caller order, and so do all sources when there are no qualities. |
| `"order"` | The candidate of the first source in caller order. |

#### Where the rule comes from

The paper resolves ties "by a random selection from among the winning tags" (footnote 2, p. 202). pyrover has no random choice, so this is a stated deviation.

Brill and Wu (1998, section 3.1, p. 194) break a tie, when all taggers disagree, with the tagger of the highest accuracy on held-out data. pyrover extends this rule to every tie of equal scores.

#### Rare cases of a tie

- The vote does not use the number of supporters to break a tie. A single accurate source can win against two sources when the scores are equal.
- Qualities that the caller gives as `float` are added as `float`, and there rounding can decide between equal votes.

#### The order of the sources in the result

The class sets the order of the sources in the network by accuracy, and the voter ranks by score, then by that order.

- With `ties="accuracy"`, `result.network.order` and `Candidate.sources` come out in accuracy order. The output token of a slot (its confidence, times, `meta` and `time_source`) comes from the most accurate supporter of the winner.
- With `ties="order"` they come from the first supporter in caller order.
- The network that the caller passes to `vote` keeps its order.

## Which class to choose

- Start with `LabelROVER`. It needs no qualities and no references. Give the sources best first, because a tie goes to the first source. None of the four classes had fewer errors than `WPDVROVER` on real tags.
- For sources whose quality differs by tag, use `PrecisionRecallROVER`. In the [simulation](#simulation) of that case, it had fewer errors than `LabelROVER`, with a 95 % interval below 0 in all 5 seeds.
- The run on real tags has no interval for the differences between the four classes.

### Results on real tags

On real tags, `PrecisionRecallROVER` had the lowest tag error rate of the four, 2.69 %, and `TagPrecisionROVER` the highest, 2.80 %. No interval between the four classes exists. The best tagger alone had 3.16 %.

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group.

The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `LabelROVER` | exploratory | 2.77 [2.34, 3.33] | +0.084 [+0.000, +0.172] | -0.393 [-0.659, -0.141] |
| `TotPrecisionROVER` | exploratory | 2.75 [2.33, 3.31] | +0.067 [-0.019, +0.157] | -0.410 [-0.675, -0.157] |
| `TagPrecisionROVER` | exploratory | 2.80 [2.38, 3.37] | +0.117 [+0.040, +0.203] | -0.359 [-0.627, -0.104] |
| `PrecisionRecallROVER` | exploratory | 2.69 [2.27, 3.25] | +0.008 [-0.082, +0.097] | -0.468 [-0.752, -0.205] |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |

`LabelROVER` had 0.084 points more errors than `WPDVROVER` [+0.000, +0.172]. No difference is shown. This is not proof of equality. This comparison is exploratory.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

## Simulation

In this simulation, each tagger is good on different tags, and `PrecisionRecallROVER` has fewer errors than `LabelROVER` in all 5 seeds. It also has the lowest rate of the four classes in each seed, with no interval against the two others.

The simulation has three taggers over a tagset of 5 tags:

- Tagger 0 is right on 0.95 of the tokens with the true tag A or B, tagger 1 on C or D, and tagger 2 on E.
- On every other token a tagger is right in 0.6 of the cases.
- A wrong tag is one of the 4 other tags, drawn at random.

For each seed, `fit` sees 2000 tokens and the test set has 5000 tokens, in segments of 50 tokens. The numbers are the error rate of the test set in percent. `bench/labels.py` writes them to `docs/data/labels.json` and prints the tables. The generator is in `bench/labels.py`.

![PrecisionRecallROVER has the lowest mean error rate, 9.90 % against 12.82 % for LabelROVER, and its 95 % interval is below 0 in every seed. The interval of TagPrecisionROVER is above 0 in one seed.](../img/label-rover.png)

`docs/img/plot_results.py` makes this figure from `docs/data/labels.json`.

| Seed | Tagger 0 | Tagger 1 | Tagger 2 | `LabelROVER` | `TotPrecisionROVER` | `TagPrecisionROVER` | `PrecisionRecallROVER` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26.44 | 25.36 | 32.62 | 13.58 | 13.58 | 12.00 | 10.36 |
| 1 | 25.70 | 25.98 | 32.50 | 12.84 | 12.84 | 11.34 | 10.06 |
| 2 | 26.22 | 25.62 | 31.70 | 12.88 | 12.88 | 11.10 | 9.84 |
| 3 | 26.14 | 24.66 | 32.70 | 12.18 | 12.18 | 10.88 | 9.54 |
| 4 | 26.56 | 24.96 | 32.62 | 12.64 | 12.64 | 13.84 | 9.68 |
| Mean | 26.21 | 25.32 | 32.43 | 12.82 | 12.82 | 11.83 | 9.90 |

Paired bootstrap of the difference to `LabelROVER` (B = 2000, alpha = 0.025, so a 95 % interval), in percentage points:

| Seed | `TagPrecisionROVER` minus `LabelROVER` | `PrecisionRecallROVER` minus `LabelROVER` |
| ---: | ---: | ---: |
| 0 | -1.58 [-2.22, -0.92] | -3.22 [-3.96, -2.52] |
| 1 | -1.50 [-2.16, -0.84] | -2.78 [-3.50, -2.04] |
| 2 | -1.78 [-2.24, -1.38] | -3.04 [-3.68, -2.36] |
| 3 | -1.30 [-1.92, -0.70] | -2.64 [-3.32, -1.96] |
| 4 | +1.20 [+0.66, +1.76] | -2.96 [-3.54, -2.44] |

### Why the classes differ here

The tagger errors go to the other tags without a bias, so the taggers differ in recall by tag but hardly in precision. Thus `PrecisionRecallROVER` is below `LabelROVER` in every seed.

`TagPrecisionROVER` is not below `LabelROVER` in every seed: its weights are close to the accuracy, and the noise of the counts decides the sign.

### When two classes give the same output

- **`TotPrecisionROVER` and `LabelROVER`, `ties="accuracy"`.** With three sources and every accuracy above 0.5, the outputs are the same. Two sources that agree outweigh the third, and the tie goes to the most accurate source in both.
- **`TotPrecisionROVER` and `LabelROVER`, `ties="order"`.** `LabelROVER` takes the first source in caller order and `TotPrecisionROVER` the most accurate one, so the outputs can differ.
- **Equal qualities.** When accuracy, precision and recall are equal across sources and tags, `TotPrecisionROVER` and `TagPrecisionROVER` give the output of `LabelROVER`.
- **Equal precision p and recall r.** A tag with k of m votes scores k p + (m - k)(1 - r) under `PrecisionRecallROVER`, so it follows `LabelROVER` when p + r > 1.

Precision and recall that are equal across sources but differ by tag do not give the same output. An example has accuracy 0.8 and precision 0.3 on A and 0.99 on B for every source. The sources A, A, B then give A under `LabelROVER` and B under `TagPrecisionROVER`.

## Limits

- The sources must be aligned: one label for each token of each source. The class does not align sequences from different tokenisations.
- `LabelROVER` needs no qualities. The three weighted classes need them, and the qualities come from references.
- Without references, use `LabelROVER`, or use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md) in place of a weighted class. These two learn one accuracy for each source.
- A vote that can output a tag that no source proposed is in [TagPairROVER](TagPairROVER.md), [WPDVROVER](WPDVROVER.md), [WPDVWordROVER](WPDVWordROVER.md), [WPDVContextROVER](WPDVContextROVER.md) and [MemoryBasedROVER](MemoryBasedROVER.md).
- A tag with few tokens in the development set has noisy counts. The fallback to the accuracy covers only a tag with no count.
- The qualities must come from data like the data to combine. The paper counts them by cross-validation on the training set of the combiner (p. 203).
- A tie goes to the most accurate source, not to a random tag as in the paper.

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203. The tie rule extends that of Brill and Wu (1998), key `brill1998`, section 3.1, p. 194. The fallback of a tag with no count is a choice of pyrover.

---
[← CATD](CATD.md) · [Home](../index.md) · [TotPrecisionROVER →](TotPrecisionROVER.md)
