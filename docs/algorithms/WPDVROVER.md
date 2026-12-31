# WPDVROVER

**In short.** `WPDVROVER` learns from data with correct tags what each combination of tagger answers usually means: one tagger alone, two together, or more. So it can give a tag that no tagger wrote.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import WPDVROVER

reference = [["P", "P", "Q", "Q", "Q", "P", "Q", "P"]]
items = [[["a", "a", "a", "a", "a", "b", "b", "b"], ["x", "x", "x", "y", "y", "x", "y", "y"]]]
rover = WPDVROVER(threshold=2).fit(items, reference)
print(rover.combine([["a"], ["x"]]).values)   # ['P']
```

The taggers say `a` and `x`, and the class answers `P`, a tag that neither of them wrote: the practice data shows that `P` is the most likely correct tag for that pair.

## When to use it

- Use it when you have data with correct tags, a few taggers, and they make the same mistakes again and again.
- Do not use it when you have no correct tags (use [LabelROVER](LabelROVER.md)).
- Do not use it when you have many taggers: the time and memory double with each one.
- Do not use it when the sources split the text into different words (use [ROVER](ROVER.md)).

**Label: special case.** In a simulation with taggers that confuse one tag, `WPDVROVER` had fewer errors than `PrecisionRecallROVER` ([simulation](../algorithms/WPDVROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A stacked vote is a second model that learns from the answers of the sources. A token is one word or one label. A subset is a group of some of the answers. Other words are in the [glossary](../concepts.md#glossary).

`WPDVROVER` combines label sequences that are already aligned, as [LabelROVER](LabelROVER.md) does. It is a stacked vote like [TagPairROVER](TagPairROVER.md), but it uses every subset of the source tags, not only the pairs. The probability of each tag comes from training data with references, and the winner can be a tag that no source proposed.

The alignment is `PositionalAligner`. Sources with different token counts raise `ValueError`.

## A longer example

Two taggers and one training sentence of eight tokens. The tags are invented. The vote is for the tags a and x.

```python
from pyrover import WPDVROVER

reference = [["P", "P", "Q", "Q", "Q", "P", "Q", "P"]]
items = [[["a", "a", "a", "a", "a", "b", "b", "b"], ["x", "x", "x", "y", "y", "x", "y", "y"]]]
for threshold in (2, 4, 6):
    rover = WPDVROVER(threshold=threshold).fit(items, reference)
    result = rover.combine([["a"], ["x"]])
    print(threshold, {c.key: round(c.score, 3) for c in result.decisions[0].candidates})
```

```text
2 {'P': 0.597, 'Q': 0.403}
4 {'P': 0.55, 'Q': 0.45}
6 {'P': 0.5, 'Q': 0.5}
```

The four subsets of the case, with their counts in the training data:

| Subset | n | n! | Tokens | P(P \| subset) | P(Q \| subset) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| empty | 0 | 1 | 8 | 4/8 | 4/8 |
| S_1 = a | 1 | 1 | 5 | 2/5 | 3/5 |
| S_2 = x | 1 | 1 | 4 | 3/4 | 1/4 |
| S_1 = a, S_2 = x | 2 | 2 | 3 | 2/3 | 1/3 |

- Threshold 2: all four subsets are used. W_norm = 1 + 1 + 1 + 2 = 5. P(P) = (1/2 + 2/5 + 3/4 + 2 x 2/3) / 5 = 0.597.
- Threshold 4: the pair has 3 tokens and is not used. W_norm = 3. P(P) = (1/2 + 2/5 + 3/4) / 3 = 0.55.
- Threshold 6: only the empty subset has enough tokens. W_norm = 1, and the scores are the shares of P and Q in the references.

With the threshold 6, the two scores are equal, no tagger proposed either tag, and both tags have 4 reference tokens, so `str(tag)` gives P.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `threshold` | 5 | The least number of training tokens that a subset needs. An integer of at least 1. |

The other keyword arguments go to `ROVER`. The class sets its own voter and aligner, and it takes no `weights`, `order`, `cost` or `gaps`. `fit(items, references)` takes the same input as `TagPairROVER.fit` and returns the rover. `combine` before `fit` raises `ValueError("call fit() first")`.

## Algorithm

### The formula of the paper

The class is the Weighted Probability Distribution Voting of van Halteren et al. (2001), Figure 3 (PDF p. 6, journal p. 204). F_case is the set of feature-value pairs of the case, here {S_1 = v_1, ..., S_m = v_m}: the tag of each of the m sources.

The probability of each class C_x is "a weighted sum over all possible subsets F_sub of F_case":

P̂(C_x) = Σ_{F_sub ⊆ F_case} W_Fsub P(C_x | F_sub)

The figure continues: "with the weight W_Fsub for an F_sub containing n elements equal to n!/W_norm, where W_norm is a normalizing constant so that Σ_{C_x} P̂(C_x) = 1".

The text below the figure says that the original system "weights a combination of order n with a factor n!", and: "Its only parameter is a threshold for the number of times a combination must be observed in the training data". In the paper this parameter is always 5 (footnote 3, p. 204).

### The fit and the vote

`fit(items, references)` counts each subset of the source tags on the training tokens.

- P(C_x | F_sub) is the number of tokens with the reference C_x and the subset F_sub, divided by the number of tokens with F_sub.
- A subset is used only when it occurs at least `threshold` times.
- W_norm is the sum of n! over the subsets that are used, so the scores add up to 1.
- The score of a candidate is P(C_x), and a candidate is a tag with P(C_x) > 0.

The number of subsets and their weights depend on the number of sources:

- For 2 sources, a case has 4 subsets: the empty subset, each tag alone, and the pair. The weights are 1, 1, 1 and 2.
- For 3 sources, there are 8 subsets with the weights 1, 1, 1, 1, 2, 2, 2 and 6.

### Choices of pyrover

These parts are not in the paper:

- "All possible subsets" includes the empty subset: n = 0, weight 0! = 1, and P(C_x | empty subset) is the share of C_x in the training references.
- The empty subset is always used, also when the training data has fewer tokens than `threshold`. Thus every token has a defined answer when no other subset reaches the threshold.
- The ranking of ties and the flag `tie` are the same as in TagPairROVER. See [the tie rule](TagPairROVER.md#ties). The sum is in integers over one denominator, as there, so two scores that are equal in exact arithmetic always tie.
- A tag that no source proposed can win. It has `sources=()` and `weight=0.0`, and the decision has the flag `unproposed`. The output token and its times follow [the rule of TagPairROVER](TagPairROVER.md#tags-that-no-source-proposed).
- The class has no limit on the number of sources. See the cost below.

### Cost

A case with m sources has 2^m subsets. `fit` counts all of them for each training token, and a vote looks up all of them for each token. The time and the size of the table grow with 2^m. Four sources give 16 subsets, ten sources give 1024. The class sets no limit, so the caller decides.

## Simulation

On simulated data, `WPDVROVER` has fewer errors than `PrecisionRecallROVER` in all 5 seeds. Its mean is also below that of `TagPairROVER`, but over 20 seeds the [interval of that difference](#run-on-simulated-data) holds 0.

The data is that of [TagPairROVER](TagPairROVER.md#simulation): three taggers, 6 tags, and two taggers that confuse the tag C in a systematic way. `WPDVROVER` runs with the threshold 5 and three sources, so 8 subsets for each token.

The numbers are the error rate of the test set in percent. `bench/labels.py` writes them to `docs/data/labels.json` and prints the tables. The generator is in `bench/generators.py`.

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

In every seed, `WPDVROVER` is at most 0.64 points below `TagPairROVER`, and it is equal in seed 4. This table has no interval of that difference. The simulation does not test a case in which a subset of three tags carries information that no pair has.

## Run on real tags

`bench/tags.py` compares the nine label classes on the tags of the CoNLL 2018 shared task systems for English-EWT, with the reference of UD English-EWT 2.2 (CC BY-SA 4.0). The script gets both files into `DIR`: the archive of the system outputs (484 MB, LINDAT 11234/1-2885) and the reference (1.7 MB).

```bash
uv pip install -e .
python bench/tags.py --data DIR --work WORK --jobs 2
```

| Step | Rule |
| :--- | :--- |
| Tokens | Matched by character position. A reference sentence with other tokens than those of most systems is left out |
| Reference in the archive | The folder `00-gold-standard` holds the reference, and the script leaves it out |
| Halves | The documents in the order of the SHA-256 of their names. The first half chooses the systems and is the training data |
| Systems | The five with the fewest tag errors on the first half. Equal tags count once |
| Training | `fit` of each class on the first half. The sources are in the order of their accuracy there, so a tie of `LabelROVER` goes to the first one with `fit` and without it |
| Groups | The documents of the second half |
| Main comparisons | `MemoryBasedROVER`, `WPDVWordROVER` and `WPDVContextROVER` against `WPDVROVER` |

The script stops before it writes numbers if the token score or a tag score of a system is not one of the [results of the shared task](https://universaldependencies.org/conll18/results-upos.html). It writes `docs/data/tags.json`.

- `WORK` keeps each result, so a second start continues the run.
- `python bench/main_comparisons.py` applies the Holm correction to the main comparisons of all result files.
- `--dry` runs the script on invented data.

### Result

Each label class had fewer errors than the best tagger (exploratory). `WPDVROVER` has the lowest rate, but most of the other classes show no difference from it.

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

The reference has 2,077 sentences. 147 are left out, 929 are in the first half and 1,001 are in the second half, the test part. The first half has 10,546 tokens. 20 systems of the archive have the tokens of the baseline, with the token score 99.03 of the results page.

The intervals are a paired bootstrap over documents (B = 10,000, 95 %). The p value of a main comparison is from a two-sided sign-flip test with 100,000 random flips.

| Class | Kind | Tag error rate, 95 % interval | Difference to `WPDVROVER`, 95 % interval | Difference to the best tagger, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| `LabelROVER` | exploratory | 2.77 [2.34, 3.33] | +0.084 [+0.000, +0.172] | -0.393 [-0.659, -0.141] |
| `TotPrecisionROVER` | exploratory | 2.75 [2.33, 3.31] | +0.067 [-0.019, +0.157] | -0.410 [-0.675, -0.157] |
| `TagPrecisionROVER` | exploratory | 2.80 [2.38, 3.37] | +0.117 [+0.040, +0.203] | -0.359 [-0.627, -0.104] |
| `PrecisionRecallROVER` | exploratory | 2.69 [2.27, 3.25] | +0.008 [-0.082, +0.097] | -0.468 [-0.752, -0.205] |
| `TagPairROVER` | exploratory | 2.69 [2.28, 3.24] | +0.008 [-0.081, +0.097] | -0.468 [-0.745, -0.220] |
| `WPDVROVER` | comparator | 2.68 [2.26, 3.25] | - | -0.476 [-0.775, -0.197] |
| `MemoryBasedROVER` | main | 2.83 [2.40, 3.40] | +0.150 [+0.021, +0.281] | -0.326 [-0.614, -0.058] |
| `WPDVWordROVER` | main | 2.71 [2.28, 3.28] | +0.025 [+0.000, +0.057] | -0.451 [-0.751, -0.175] |
| `WPDVContextROVER` | main | 2.72 [2.28, 3.29] | +0.033 [-0.043, +0.116] | -0.443 [-0.727, -0.176] |
| Best tagger | one source | 3.16 [2.70, 3.74] | +0.476 [+0.197, +0.775] | - |

![Tag error rates on UD English-EWT: the label classes have 2.68 to 2.83 %, and the best tagger has 3.16 %. WPDVROVER has the lowest rate.](../img/label-tags.png)

`docs/img/plot_results.py` makes this figure from `docs/data/tags.json`.

`WPDVROVER` is the comparator of the three main comparisons. `WPDVROVER` had 0.476 points fewer errors than the best tagger [-0.775, -0.197]. This comparison is exploratory.

Each of the 9 label classes had fewer errors than the best tagger, with every 95 % interval below 0. These comparisons are exploratory.

`LabelROVER`, `TotPrecisionROVER`, `PrecisionRecallROVER` and `TagPairROVER` show no difference from `WPDVROVER`. This is not proof of equality. [LabelROVER](LabelROVER.md#which-class-to-choose) says which vote class to take.

`MemoryBasedROVER` had 0.150 points more errors than `WPDVROVER()` [+0.021, +0.281], p = 0.032270. The interval does not hold 0, but the sign-flip test with the Holm correction for 18 comparisons decides, and p = 0.032 before the correction does not pass.

After the Holm correction over the 18 main comparisons (Holm p = 0.225888), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

`WPDVWordROVER` had 0.025 points more errors than `WPDVROVER()` [+0.000, +0.057], p = 0.250027. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

`WPDVContextROVER` had 0.033 points more errors than `WPDVROVER()` [-0.043, +0.116], p = 0.544615. After the Holm correction over the 18 main comparisons (Holm p = 1.000000), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

Two of the three taggers confuse one tag in a fixed way. The data favours the classes that learn what the taggers write over `PrecisionRecallROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tags | `WPDVROVER` | tag error rate | 8.90 [8.73, 9.07] | - | -16.933 [-17.297, -16.565] |
| tags | `PrecisionRecallROVER` | tag error rate | 13.07 [12.80, 13.43] | +4.170 [+3.900, +4.500] to `WPDVROVER` | -12.763 [-13.250, -12.236] |
| tags | `TagPairROVER` | tag error rate | 9.02 [8.82, 9.23] | +0.121 [-0.004, +0.250] to `WPDVROVER` | -16.812 [-17.189, -16.433] |
| tags | `MemoryBasedROVER` | tag error rate | 9.49 [9.27, 9.72] | +0.591 [+0.469, +0.713] to `WPDVROVER` | -16.342 [-16.716, -15.953] |
| tags | best source | tag error rate | 25.84 [25.52, 26.20] | +16.933 [+16.565, +17.297] to `WPDVROVER` | - |

## Limits

- The policies measure the support of a candidate (`vote_weight`, the summed weight of its sources), not its score. `Abstain` uses the agreement and margin of the sources.
- A tag that no source proposed has support 0. `Blend` switches to it only when the scores of the scorer differ by `threshold`. The exception is a slot where no source proposed any candidate: `Blend` treats it as a tie.
- The sources must be aligned: one label for each token of each source.
- The model needs references. Without them, use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md).
- The cost is 2^m subsets for each token, for m sources.
- A subset with few training tokens has noisy probabilities. The threshold removes a subset with fewer tokens than `threshold`, and a subset with exactly `threshold` tokens is still noisy.
- The training data must be like the data to combine.
- The class stacks the tags of the sources only. The word is a feature of [WPDVWordROVER](WPDVWordROVER.md), and the tags of the neighbours are features of [WPDVContextROVER](WPDVContextROVER.md). Later versions of WPDV, with more parameters and other weights, are not built (footnote 3).

## Source

Key `vanhalteren2001` in [sources](../sources.md): Figure 3, p. 204, the text below it, and footnote 3. The empty subset, the rule that it is always used, the tie ranking and the unlimited number of sources are choices of pyrover.

---
[← TagPairROVER](TagPairROVER.md) · [Home](../index.md) · [WPDVWordROVER →](WPDVWordROVER.md)
