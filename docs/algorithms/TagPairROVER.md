# TagPairROVER

**In short.** `TagPairROVER` learns what each pair of answers from two taggers usually means. It learns from data with correct tags. So it can give a tag that no tagger wrote.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import TagPairROVER

reference = [["A", "A", "C", "C", "B", "C", "C"]]
items = [[["A", "A", "A", "A", "Q", "R", "R"], ["Y", "Y", "Z", "Z", "B", "B", "B"]]]
rover = TagPairROVER().fit(items, reference)
result = rover.combine([["A", "A"], ["B", "Y"]])
print(result.values)
print(sorted(result.decisions[0].flags))
print({c.key: round(c.score, 3) for c in result.decisions[0].candidates})
print(result.decisions[1].key, result.decisions[1].score)
```

```text
['C', 'A']
['unproposed']
{'C': 0.583, 'A': 0.25, 'B': 0.167}
A 1.0
```

In the first word the taggers say `A` and `B`, and the class gives `C`: in the practice data, those tags often stood where the correct tag was `C`. A plain vote can only choose `A` or `B`.

## When to use it

- Use it when you have data with correct tags, and the taggers make the same mistakes again and again.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when the practice data is small: most pairs of tags then occur too rarely to teach anything.
- Do not use it when the sources split the text into different words (use [ROVER](ROVER.md)).

**Label: alternative.** No difference shown: On real tags, `TagPairROVER` shows no difference from `WPDVROVER` (exploratory), the later stacked vote of the same paper ([run on real tags](../algorithms/WPDVROVER.md#run-on-real-tags)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A stacked vote is a second model that learns from the answers of the sources. A token is one word or one label. Other words are in the [glossary](../concepts.md#glossary).

`TagPairROVER` combines label sequences that are already aligned, as [LabelROVER](LabelROVER.md) does. It is a stacked vote: a model, trained on data with references, gives the probability of each tag when the sources propose a given pair of tags. Thus the winner can be a tag that no source proposed.

The class is for taggers that can share an error in a systematic way, for example two taggers that both label a tag C as A or B.

The alignment is `PositionalAligner`. Sources with different token counts raise `ValueError`.

## About the example

Two taggers and one training sentence of seven tokens. The tags are invented. The pair (A, B) never occurs in the training data, so the vote of the pair falls back on the single probabilities.

In the first [slot](../concepts.md#glossary), the first tagger proposes A and the second proposes B. The training data says this about the two tags:

| Tagger and tag | Tokens in the training data | Reference of these tokens |
| :--- | ---: | :--- |
| First tagger, A | 4 | A two times, C two times |
| Second tagger, B | 3 | B one time, C two times |

Each probability counts for 1/2, so:

- A: 1/2 x 1/2 = 1/4.
- B: 1/2 x 1/3 = 1/6.
- C: 1/2 x 1/2 + 1/2 x 2/3 = 7/12.

C wins, and no tagger proposed it. In the second slot the pair (A, Y) occurs twice, both times with the reference A, so A has the score 1.

## Parameters

`TagPairROVER(**rover_kwargs)` has no parameter of its own. The keyword arguments go to `ROVER`, for example `normalizer`. The class sets its own voter and aligner, and it takes no `weights`, `order`, `cost` or `gaps`.

`fit(items, references)` returns the rover. `items[j]` is a list of one label sequence for each source, and `references[j]` is the reference of the same length. The normalizer of the rover applies to the training tags and to the tags of a vote.

The checks and the error texts are those of `LabelROVER.fit`. Two more cases raise `ValueError`:

- `combine` before `fit`, with the text "call fit() first";
- a vote with another number of sources than `fit` saw.

## Algorithm

The method looks at each pair of taggers, and asks how often each tag was correct when the two taggers wrote these two tags. A pair that never occurred falls back on the two single taggers.

S_i(tok) is the tag of source i for the token tok. Figure 2 of van Halteren et al. (2001, PDF p. 6, journal p. 204):

- V(tag, tok) = sum over the pairs i < j of V_ij(tag, tok).
- IF frequency(S_i(tok_x) = S_i(tok), S_j(tok_x) = S_j(tok)) > 0, THEN V_ij(tag, tok) = P(tag | S_i(tok_x) = S_i(tok), S_j(tok_x) = S_j(tok)).
- ELSE V_ij(tag, tok) = 1/2 P(tag | S_i(tok_x) = S_i(tok)) + 1/2 P(tag | S_j(tok_x) = S_j(tok)).

The text of section 2.2 (journal p. 203) says two things about the method:

- It "looks at all situations where one tagger suggests tag_1 and the other tag_2 and estimates the probability that in this situation the tag should actually be tag_x".
- "it is in fact also a stacked classifier, because it does not necessarily select one of the tags suggested by the component taggers".

### How are the probabilities counted?

`fit(items, references)` counts the probabilities on the training tokens.

- P(tag | S_i = a, S_j = b) is the number of tokens with the reference tag, S_i = a and S_j = b, divided by the number of tokens with S_i = a and S_j = b.
- P(tag | S_i = a) is the same with one source.

The score of a candidate is V(tag, tok), the sum of one term for each pair. It is not a share of one.

### The example of the paper

The paper gives an example (p. 203). MXPOST proposes DT and TnT proposes CS. In the training data, the tag has these probabilities:

| Tag | DT | CS | CS22 | WPR | QL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Probability | 0.4966 | 0.4623 | 0.0171 | 0.0137 | 0.0103 |

With two sources there is one pair, so these values are V, and DT wins. One test of pyrover builds this case with 10000 training tokens.

### Choices of pyrover

These parts are not in the paper:

- A source tag a that the training data never holds has no P(tag | S_i = a). pyrover uses 1 for the tag a and 0 for every other tag. The tag is then the only tag that this source supports.
- One source has no pair. pyrover uses P(tag | S_0 = a), with the same fallback.
- The candidates of a slot are the tags with V > 0. A tag that a source proposed but that has V = 0 is not a candidate.
- The paper has no tie rule for TagPair. See the next section.

### Ties

The ranking of the candidates has five levels. It is a choice of pyrover.

1. The score V, high to low.
2. The tag that the most accurate source proposed. `fit` counts the accuracy of each source on the training tokens. Equal accuracy keeps caller order. A tag that no source proposed comes after every tag that a source proposed.
3. The frequency of the tag in the training references, high to low.
4. `str(tag)`, in ascending order.
5. The type name of the tag, then `repr(tag)`, in ascending order. This level orders tags that share `str`, for example 1 and "1", so that the result does not depend on the order of the training items.

The decision has the flag `tie` when the two best scores are equal. `Decision.score` is V of the winner, and `margin` is the winner minus the runner-up.

The shares are ratios of counts. pyrover adds them in integers over one denominator and rounds only the sum, so two scores that are equal in exact arithmetic always tie.

### Tags that no source proposed

A candidate that no source proposed has `sources=()` and `weight=0.0`. When it wins, the decision has the flag `unproposed`, `agreement` is 0.0, and the output token is `Token(tag)`.

The times follow the rule of the engine for a slot with no supporter. The token takes the times of the timed cell with the largest source weight, and the decision has the flag `time_borrowed`.

When no cell of the slot has times, the token has none, and the later steps of the engine can interpolate them. See [times](../times.md).

## Simulation

The simulation shows the case that the class is made for: two taggers that write one tag wrong in a fixed way. It does not test taggers that err without a pattern.

There are three taggers over a tagset of 6 tags, A to F:

| Tagger | When the true tag is C | On every other tag |
| :--- | :--- | :--- |
| 0 | says A in 0.55 of the cases, else right | right in 0.8 |
| 1 | says B in 0.55 of the cases, else right | right in 0.8 |
| 2 | right in 0.7 | right in 0.7 |

A wrong tag is one of the other tags, drawn at random. For each seed, `fit` sees 2000 tokens and the test set has 5000 tokens, in segments of 50 tokens. The numbers are the error rate of the test set in percent. `WPDVROVER` runs with its default threshold of 5. See [WPDVROVER](WPDVROVER.md).

`bench/labels.py` writes the numbers to `docs/data/labels.json` and prints the tables. The generator is in `bench/generators.py`.

![The stacked votes have the lowest mean error rates, 8.86 % for WPDVROVER and 9.04 % for TagPairROVER, against 13.08 % for PrecisionRecallROVER. Every 95 % interval of the difference is below 0.](../img/label-stacked.png)

`docs/img/plot_results.py` makes this figure from `docs/data/labels.json`.

| Seed | Tagger 0 | Tagger 1 | Tagger 2 | `LabelROVER` | `PrecisionRecallROVER` | `TagPairROVER` | `WPDVROVER` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 25.80 | 25.34 | 29.38 | 14.36 | 13.50 | 9.44 | 8.80 |
| 1 | 26.30 | 26.20 | 29.00 | 15.40 | 12.80 | 9.28 | 9.26 |
| 2 | 26.22 | 26.20 | 30.40 | 14.68 | 13.24 | 9.10 | 8.88 |
| 3 | 26.50 | 26.04 | 30.00 | 14.92 | 12.54 | 8.92 | 8.90 |
| 4 | 26.08 | 25.80 | 31.30 | 15.30 | 13.32 | 8.46 | 8.46 |
| Mean | 26.18 | 25.92 | 30.02 | 14.93 | 13.08 | 9.04 | 8.86 |

Paired bootstrap of the difference to `PrecisionRecallROVER` (B = 2000, alpha = 0.025, so a 95 % interval), in percentage points:

| Seed | `TagPairROVER` minus `PrecisionRecallROVER` | `WPDVROVER` minus `PrecisionRecallROVER` |
| ---: | ---: | ---: |
| 0 | -4.06 [-4.72, -3.38] | -4.70 [-5.36, -4.08] |
| 1 | -3.52 [-4.14, -2.90] | -3.54 [-4.14, -2.94] |
| 2 | -4.14 [-4.86, -3.42] | -4.36 [-5.06, -3.62] |
| 3 | -3.62 [-4.24, -3.02] | -3.64 [-4.30, -3.00] |
| 4 | -4.86 [-5.54, -4.16] | -4.86 [-5.56, -4.18] |

When a tagger says A and the other says B, the votes of `LabelROVER` and of its subclasses pick one of the two tags. The stacked model learns that this pair of tags most often has the reference C, and outputs C.

## Measurement

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](WPDVROVER.md#run-on-real-tags) gives the method and all label classes.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `TagPairROVER` | exploratory | 2.69 [2.28, 3.24] | +0.008 [-0.081, +0.097] | -0.468 [-0.745, -0.220] |

`TagPairROVER` had 0.008 points more errors than `WPDVROVER` [-0.081, +0.097]. No difference is shown. This is not proof of equality. This comparison is exploratory.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

Two of the three taggers confuse one tag in a fixed way. The data favours the classes that learn what the taggers write over `PrecisionRecallROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tags | `TagPairROVER` | tag error rate | 9.02 [8.82, 9.23] | +0.121 [-0.004, +0.250] to `WPDVROVER` | -16.812 [-17.189, -16.433] |
| tags | `WPDVROVER` | tag error rate | 8.90 [8.73, 9.07] | - | -16.933 [-17.297, -16.565] |
| tags | best source | tag error rate | 25.84 [25.52, 26.20] | +16.933 [+16.565, +17.297] to `WPDVROVER` | - |

## Limits

- The [policies](../policies.md) measure the support of a candidate (`vote_weight`, the summed weight of its sources), not its score. `Abstain` uses the agreement and margin of the sources.
- A tag that no source proposed has support 0. `Blend` switches to it only when the scores of the scorer differ by `threshold`. The exception is a slot where no source proposed any candidate: `Blend` treats it as a tie.
- The sources must be aligned: one label for each token of each source.
- The model needs references. Without them, use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md).
- The table of pairs grows with the square of the tagset size. A pair with few training tokens has noisy probabilities. The fall back to single tags covers only a pair with no token.
- Each pair counts equally. The vote does not weight the pairs by the number of training tokens that they have.
- The training data must be like the data to combine. The taggers must make the same kind of errors on it as on new data, so the taggers must not have seen the references of the training tokens.
- The class stacks the tags of the sources only. For the word or the tags of the neighbours as more features, see [WPDVWordROVER](WPDVWordROVER.md) and [WPDVContextROVER](WPDVContextROVER.md). For subsets of more than two tags, see [WPDVROVER](WPDVROVER.md).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 2, p. 204, and the text of section 2.2, p. 203. The fall back for a tag that the training data never holds, the single-source case, the ranking of ties and the candidates with V > 0 are choices of pyrover.

---
[← PrecisionRecallROVER](PrecisionRecallROVER.md) · [Home](../index.md) · [WPDVROVER →](WPDVROVER.md)
