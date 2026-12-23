# LabelROVER

`LabelROVER` combines label sequences that are already aligned, such as the tags of several part-of-speech taggers for one sentence. Every source has the same number of tokens, and token j of each source is one slot. The vote of a slot is the vote of van Halteren et al. (2001, Figure 1): each source adds a weight to the tag that it proposes. The weight can come from the precision and the recall that the source has for each tag, counted on a set that has references.

The alignment is `PositionalAligner`, so sources with different token counts raise `ValueError`. The class does not align tokens that come from different tokenisations.

## Algorithm

S_i(tok) is the tag of source i for the token tok. V(tag, tok) is the vote for a tag. Figure 1 of van Halteren et al. (2001, PDF p. 4, journal p. 202):

| `scheme` | V(tag, tok) |
| :--- | :--- |
| `majority` | sum over i of: 1 if S_i(tok) = tag, else 0 |
| `tot_precision` | sum over i of: Prec(T_i) if S_i(tok) = tag, else 0 |
| `tag_precision` | sum over i of: Prec(T_i, tag) if S_i(tok) = tag, else 0 |
| `precision_recall` | sum over i of: Prec(T_i, tag) if S_i(tok) = tag, else 1 - Rec(T_i, tag) |

In `precision_recall`, a source that proposes another tag adds 1 - Rec(T_i, tag) to the vote of the tag. In a positional network every source has one cell in every slot, so each source adds one term to each candidate, and no candidate is null. The score of a candidate is V, not a share of it. The winner of the slot is the candidate with the highest score.

### The qualities

Prec(T_i, tag) is the share of the tokens that source i labels with the tag, and that have the tag in the reference. Rec(T_i, tag) is the share of the tokens that have the tag in the reference, and that source i labels with the tag. Prec(T_i) is the accuracy: the share of all tokens that source i labels right (van Halteren et al. 2001, PDF p. 5, journal p. 203).

`LabelQualities(accuracy, precision, recall)` holds them: `accuracy[i]` is Prec(T_i), and `precision[i]` and `recall[i]` map a tag to Prec(T_i, tag) and Rec(T_i, tag). Each value is a number in [0, 1], and the three tuples have one entry for each source. `fit(hyps_list, references)` counts them: `hyps_list[j]` holds one label sequence for each source, and `references[j]` has the reference of the same length. The caller can also give the qualities to the constructor or set `qualities`. At vote time the number of sources must equal the length of `accuracy`.

A source that never proposed a tag has no precision for it, and a tag that no reference holds has no recall. Both take Prec(T_i). The paper says that, when no tag is in view, precision and recall are equal and are the accuracy (p. 203), so the accuracy is the best estimate that the counts leave open. `majority` needs no qualities. With `ties="accuracy"` it uses `accuracy` when it has it. The other schemes raise `ValueError` without qualities.

### Ties

The paper resolves ties "by a random selection from among the winning tags" (footnote 2, p. 202). pyrover has no random choice, so this is a stated deviation. With `ties="accuracy"` (the default), the candidate that the source with the highest Prec(T_i) proposes wins among the candidates with the highest score. Brill and Wu (1998, section 3.1, p. 194) break a tie, when all taggers disagree, with the tagger of the highest accuracy on held-out data. pyrover extends this rule to every tie of equal scores. Sources with equal accuracy go in caller order. With `ties="order"`, the first source in caller order wins. The decision has the flag `tie` when the two best scores are equal.

The vote does not use the number of supporters to break a tie. A single accurate source can win against two sources when the scores are equal. The class sets the order of the sources in the network by accuracy, and the voter ranks by score, then by that order. With `ties="accuracy"`, `result.network.order` and `Candidate.sources` come out in accuracy order, and the output token of a slot (its confidence, times, `meta` and `time_source`) comes from the most accurate supporter of the winner. With `ties="order"` they come from the first supporter in caller order. The network that the caller passes to `vote` keeps its order.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `scheme` | `"majority"` | `majority`, `tot_precision`, `tag_precision` or `precision_recall`. |
| `qualities` | `None` | A `LabelQualities`, for example the attribute `qualities` of a fitted `LabelROVER`. |
| `ties` | `"accuracy"` | `accuracy` or `order`. |

The other keyword arguments go to `ROVER`. The class sets its own voter and aligner, and it takes no `weights`, `order`, `cost` or `gaps`.

## Example

Three taggers, two sentences of four tokens for `fit`. The tags are invented.

```python
from pyrover import LabelROVER

reference = [["N", "N", "V", "V"], ["N", "V", "V", "J"]]
items = [
    [["N", "N", "V", "N"], ["N", "V", "V", "V"], ["V", "N", "V", "X"]],
    [["N", "V", "V", "V"], ["N", "N", "V", "J"], ["N", "V", "J", "J"]],
]
rover = LabelROVER("precision_recall").fit(items, reference)
print([round(a, 3) for a in rover.qualities.accuracy])
result = rover.combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]])
print(result.values)
print({d.key: round(d.score, 3) for d in result.decisions[2].candidates})
print(LabelROVER("majority").combine([["N", "N", "J"], ["V", "J", "N"], ["V", "X", "X"]]).values)
```

```text
[0.75, 0.75, 0.625]
['V', 'J', 'N']
{'N': 1.0, 'J': 0.75, 'X': 0.5}
['V', 'N', 'J']
```

In the first slot, two taggers say V and one says N. In the second and the third slot, the three taggers say three different tags. The third slot has J from the first tagger, N from the second and X from the third:

- N: Prec(T_2, N) = 2/3 from its tagger, plus 1 - Rec(T_1, N) = 0 and 1 - Rec(T_3, N) = 1/3 from the two others. The sum is 1.0.
- J: the first tagger never proposed J in the development set, so Prec(T_1, J) is its accuracy 0.75. The other two add 1 - Rec(T_2, J) = 0 and 1 - Rec(T_3, J) = 0. The sum is 0.75.
- X: Prec(T_3, X) = 0, plus 0.25 and 0.25. No reference has X, so Rec(T_1, X) and Rec(T_2, X) are the accuracy 0.75. The sum is 0.5.

`majority` has three tags with one vote each in these slots, so the most accurate tagger wins. The first and the second tagger have the same accuracy, so the first one wins.

## Simulation

Three taggers over a tagset of 5 tags. Tagger 0 is right on 0.95 of the tokens with the true tag A or B, tagger 1 on C or D, and tagger 2 on E. On every other token a tagger is right in 0.6 of the cases. A wrong tag is one of the 4 other tags, drawn at random. For each seed, `fit` sees 2000 tokens and the test set has 5000 tokens, in segments of 50 tokens. The numbers are the error rate of the test set in percent. `bench/labels.py` writes them to `docs/data/labels.json` and prints the tables. The generator is in `tests/test_label_rover.py`.

![precision_recall has the lowest mean error rate, 9.90 % against 12.82 % for majority, and its 95 % interval is below 0 in every seed. The interval of tag_precision is above 0 in one seed.](../img/label-rover.png)

`docs/img/plot_results.py` makes this figure from `docs/data/labels.json`.

| Seed | Tagger 0 | Tagger 1 | Tagger 2 | `majority` | `tot_precision` | `tag_precision` | `precision_recall` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26.44 | 25.36 | 32.62 | 13.58 | 13.58 | 12.00 | 10.36 |
| 1 | 25.70 | 25.98 | 32.50 | 12.84 | 12.84 | 11.34 | 10.06 |
| 2 | 26.22 | 25.62 | 31.70 | 12.88 | 12.88 | 11.10 | 9.84 |
| 3 | 26.14 | 24.66 | 32.70 | 12.18 | 12.18 | 10.88 | 9.54 |
| 4 | 26.56 | 24.96 | 32.62 | 12.64 | 12.64 | 13.84 | 9.68 |
| Mean | 26.21 | 25.32 | 32.43 | 12.82 | 12.82 | 11.83 | 9.90 |

Paired bootstrap of the difference to `majority` (B = 2000, alpha = 0.025, so a 95 % interval), in percentage points:

| Seed | `tag_precision` minus `majority` | `precision_recall` minus `majority` |
| ---: | ---: | ---: |
| 0 | -1.58 [-2.22, -0.92] | -3.22 [-3.96, -2.52] |
| 1 | -1.50 [-2.16, -0.84] | -2.78 [-3.50, -2.04] |
| 2 | -1.78 [-2.24, -1.38] | -3.04 [-3.68, -2.36] |
| 3 | -1.30 [-1.92, -0.70] | -2.64 [-3.32, -1.96] |
| 4 | +1.20 [+0.66, +1.76] | -2.96 [-3.54, -2.44] |

The tagger errors go to the other tags without a bias, so the taggers differ in recall by tag but hardly in precision. Thus `precision_recall` is below `majority` in every seed, and `tag_precision` is not: its weights are close to the accuracy, and the noise of the counts decides the sign. With `ties="accuracy"`, three sources and every accuracy above 0.5, `tot_precision` gives the output of `majority`: two sources that agree outweigh the third, and the tie goes to the most accurate source in both. With `ties="order"`, `majority` takes the first source in caller order and `tot_precision` the most accurate one, so the outputs can differ. When accuracy, precision and recall are equal across sources and tags, `tot_precision` and `tag_precision` give the output of `majority`. Precision and recall that are equal across sources but differ by tag do not: with accuracy 0.8 and precision 0.3 on A and 0.99 on B for every source, the sources A, A, B give A under `majority` and B under `tag_precision`. With equal precision p and recall r, a tag with k of m votes scores k p + (m - k)(1 - r) under `precision_recall`, so it follows `majority` when p + r > 1.

## Limits

- The sources must be aligned: one label for each token of each source. The class does not align sequences from different tokenisations.
- The qualities need references. Without them, use [AgreementROVER](AgreementROVER.md) or [DawidSkeneROVER](DawidSkeneROVER.md), which have one accuracy for each source.
- A vote that can output a tag that no source proposed is in [TagPairROVER](TagPairROVER.md) and [WPDVROVER](WPDVROVER.md).
- A tag with few tokens in the development set has noisy counts. The fallback to the accuracy covers only a tag with no count.
- The qualities must come from data like the data to combine. The paper counts them by cross-validation on the training set of the combiner (p. 203).
- A tie goes to the most accurate source, not to a random tag as in the paper.

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 1, p. 202, and the qualities, p. 203. The tie rule extends that of Brill and Wu (1998), key `brill1998`, section 3.1, p. 194. The fallback of a tag with no count is a choice of pyrover.
