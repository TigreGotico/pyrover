# BAYCOM

**In short.** First you show it answers whose correct result you know. It learns how often each source is right, and how sure each source is when it is right and when it is wrong. Then it returns one whole answer: the one with the best evidence from the sources that gave it.

One reliable source that is sure can win against two weak sources that agree.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import BAYCOM, Hypothesis, MajoritySelect, Token


def said(text, conf):
    return Hypothesis(tuple(Token(word, conf=conf) for word in text.split()))


# Eight known items; the correct answer is always "yes". Source 0 is right in 7 of them, sources 1 and 2 in 5.
dev = (
    [[said("yes", 0.9), said("yes", 0.9), said("yes", 0.9)]] * 5
    + [[said("yes", 0.9), said("no", 0.9), said("no", 0.9)]] * 2
    + [[said("no", 0.2), said("no", 0.9), said("no", 0.9)]]
)
baycom = BAYCOM(bins=2).fit(dev, ["yes"] * 8)

sure = [said("stop", 0.9), said("go", 0.9), said("go", 0.9)]
unsure = [said("stop", 0.2), said("go", 0.9), said("go", 0.9)]
print(baycom(sure), baycom(unsure))                                 # stop go
print([round(s, 2) for s in baycom.combine(sure).scores])           # [2.37, 0.95, 0.95]
print(MajoritySelect()(sure))                                       # go
```

Source 0 was sure when it was right and unsure when it was wrong. So "stop" wins when source 0 is sure of it, and loses when it is not. `MajoritySelect` and plain `ROVER` count two votes against one, so they give "go" in both cases.

## When to use it

- Use it when each source gives one whole answer, you have items with correct answers, and the quality of the sources differs.
- Use it when the sources report a confidence for each word, and a wrong answer often has a low one. It also works without confidences: then only the accuracy counts.
- Do not use it when an answer is a long sentence (use [BayesROVER](BayesROVER.md), which learns and votes word by word). One wrong word makes the whole answer wrong, so few answers are right and few sources agree.
- Do not use it as it is when a source is right in fewer than half of the items: see `labels` in [Parameters](#parameters).
- Do not use it without correct answers (use [MajoritySelect](MajoritySelect.md)).

**Label: special case.** This class is not measured: it needs a fit on whole answers with references, and no benchmark of pyrover runs it. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

**What was read.** BAYCOM is the method of Sankar (2005, key `sankar2005`). No open copy of that paper was found, and it was not read.

The class follows a thesis that restates the method: Lecouteux (2008, key `lecouteux2008`), section 5.5.8, printed pp. 109 to 111, Eq. 5.33 to 5.38. If the thesis differs from the paper, this class follows the thesis.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `log_prior` | `None` | A function from a `Hypothesis` to the natural logarithm of its probability P(h), a finite number. It runs once for each different hypothesis, on the first source that has it. With `None`, all hypotheses are equally likely. |
| `labels` | 2 | The least number N of competing hypotheses. An integer of at least 2. |
| `bins` | 10 | The number of equal bins of the confidence from 0 to 1. An integer of at least 1. With 1, the confidences have no effect. |
| `tokenizer`, `detokenizer`, `normalizer` | as `MBRSelect` | They also apply to the references of `fit`. |

### Errors

- The class takes no `weights`, in the constructor or in `combine`: "the learned probabilities are the weights".
- `combine` before `fit` raises `ValueError`.
- Another number of sources than at the fit raises `ValueError`: the probabilities belong to the index of a source in the list of the caller.

### The fit

`fit(hyps_list, references)` takes one list of sources and one reference for each item. It returns the engine and sets three attributes, each with one entry for each source:

| Attribute | Holds |
| :--- | :--- |
| `accuracies` | P_i(Cor), the probability that source i is right |
| `right_scores` | P_i(S\|Cor), one probability for each bin |
| `wrong_scores` | P_i(S\|Err), one probability for each bin |

## Algorithm

### The model

The class returns the answer that is most probable after the sources have spoken. M sources give the hypotheses h_1 to h_M, and S_i is the score of source i for its hypothesis.

The thesis chooses the hypothesis h with the highest posterior P(h | h_1, ..., h_M, S_1, ..., S_M) (Eq. 5.33). It uses the rule of Bayes and takes the sources as independent (Eq. 5.34):

```
h* = argmax over h of  P(h) * product over i of  P(S_i | h_i, h) * P(h_i | h)
```

A source is right with the probability P_i(Cor). It is wrong with the probability P_i(Err) = 1 - P_i(Cor), which the N - 1 wrong hypotheses share equally (Eq. 5.35). N is "le nombre d'hypothèses en concurrence" (p. 111), the number of competing hypotheses:

```
P(h_i | h)      = P_i(Cor)          when h_i = h,   P_i(Err) / (N - 1)  when not
P(S_i | h_i, h) = P_i(S_i | Cor)    when h_i = h,   P_i(S_i | Err)      when not     (Eq. 5.36)
```

### The score

Divide the product by the "when not" terms of all the sources. This divisor is the same for each h, and only the sources with h_i = h stay (Eq. 5.37). The logarithm is the score (Eq. 5.38):

```
score(h) = log P(h) + sum over the sources i with h_i = h of
           [ log( P_i(Cor) * (N - 1) / P_i(Err) ) + log( P_i(S_i | Cor) / P_i(S_i | Err) ) ]
```

`Selection.scores` holds this score for each source. Sources with the same hypothesis have the same score.

### The example by hand

These are the numbers of the first line of the example, with N = 2.

| Source | P(Cor) | P(S\|Cor) | P(S\|Err) |
| :--- | :--- | :--- | :--- |
| 0 | (7 + 1) / (8 + 2) = 0.8 | (7 + 1) / (7 + 2) = 8/9 | (0 + 1) / (1 + 2) = 1/3 |
| 1 and 2 | 0.6 | 6/7 | 4/5 |

- Source 0: its 7 right answers are in the upper of 2 bins, and its one wrong answer is in the lower bin.
- "stop" has log(0.8 / 0.2 * (8/9) / (1/3)) = log(32/3) = 2.37.
- "go" has 2 * log(45/28) = 0.95.

### Choices of pyrover

The thesis says that the three probabilities "doivent être estimés sur un corpus d'apprentissage" (p. 111): they must be estimated on a training corpus. It gives no estimator, no prior and no rule for the special cases. These rules are choices of pyrover:

- **Accuracy.** A hypothesis is right when all its tokens equal the reference. P_i(Cor) = (right items + 1) / (items + 2), so it is never 0 or 1.
- **One score.** The thesis has L scores for each hypothesis. The class has one: the mean of the confidences of the tokens. For a score of the whole sentence, give each token that score.
- **Confidences.** A token without a confidence is not in the mean. A confidence outside 0 to 1 raises `ValueError`.
- **Distributions.** A histogram with `bins` equal bins. A bin holds its upper edge and not its lower one, and 0 is in the first bin.
- **Probability of a bin.** P_i(S\|Cor) of a bin is (right hypotheses in the bin + 1) / (right hypotheses with a score + `bins`), and P_i(S\|Err) is the same count for the wrong ones. Thus no probability is 0.
- **No score.** A hypothesis with no confidence, for example one with no tokens, leaves out its second logarithm. In `fit` it counts for the accuracy only.
- **Equal hypotheses.** The thesis writes only h_i = h. Here two hypotheses are the same when their token values are equal.
- **N.** The number of different hypotheses of the item, or `labels` when that is larger. The thesis does not say whether equal hypotheses count once; here they do.
- **All sources agree.** The formula has no value for N = 1. With the default `labels=2`, an item where all sources agree has N = 2, and its only hypothesis wins.
- **Prior.** Equal for all hypotheses, or `log_prior`. A prior of 0 has no finite logarithm, and a score that is not finite raises `ValueError`.
- **Ties.** Scores within 1e-12 of the highest are tied (above 1, within 1e-12 times the score). The first source in the order of the caller wins.

### The value of `labels`

A source that is right too seldom can count against its own answer, and `labels` sets the limit.

With N = 2, a source that is right in fewer than half of the items is evidence against its own hypothesis: P(Cor) / P(Err) is below 1. Two such sources that agree then lose against an equally good one that stands alone.

The limit is P(Cor) = 1 / N, so a larger `labels` moves it down, and it also makes an agreement stronger evidence. `labels` of [BayesROVER](BayesROVER.md#the-value-of-labels) has the same effect on a slot. Choose it on a development set, for example with [`tune.select`](../tune.md).

```python
weak = BAYCOM().fit([["a", "a", "a"]] + [["b", "c", "d"]] * 3, ["a"] * 4)  # each source is right in 1 of 4 items
print(weak(["x", "y", "y"]))                                        # x
weak.labels = 4
print(weak(["x", "y", "y"]))                                        # y
```

## Limits

- No measurement of this class exists. The thesis reports that the method "obtient de meilleurs résultats qu'avec un *ROVER*" (p. 111), gets better results than a ROVER, and gives no number.
- The method is for "des scores globaux sur les phrases" (p. 111), scores of whole sentences. The class has no version for words.
- The sources must err independently (p. 111). Sources that share errors agree on wrong answers more often than the formula expects.
- The histograms need data. In a bin that no training item reached, the ratio is (wrong hypotheses + `bins`) / (right hypotheses + `bins`). That is below 1 for a source that is mostly right.
- Use fewer `bins` with a small development set.
- The development set must look like the data, and its confidences must come from the same version of each source.

## Source

Key `lecouteux2008`: Lecouteux 2008, section 5.5.8, printed pp. 109 to 111, checked on the page images of pp. 110 and 111. The method is of Sankar (2005), key `sankar2005`, which was not read. The add-one counts, the histogram, the mean over the tokens, `labels` and the rules for missing scores are original to pyrover. See [sources](../sources.md).

---
[← WeightedWordVote](WeightedWordVote.md) · [Home](../index.md) · [SequenceMajorityVoting →](SequenceMajorityVoting.md)
