# IROVER

**In short.** `IROVER` learns how to choose between the words of the sources. It studies practice items with correct answers. Then, for each word, it looks at the number of votes, how sure the sources were and which source said it.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, IROVER

dev = [["p", "p", "a"], ["q", "q", "b"], ["r", "r", "c"], ["d", "e", "e"], ["f", "f", "f"], ["g", "h", "g"],
       ["i", "j", "j"], ["k", "k", "l"], ["m", "n", "m"]]
references = ["a", "b", "c", "e", "f", "g", "j", "l", "m"]

irover = IROVER().fit(dev, references)
print(irover.trained)                       # Trained(rows=16, positives=8)
print(ROVER()(["y", "y", "z"]))             # y
print(irover(["y", "y", "z"]))              # z
print(irover.combine(["y", "y", "z"]).decisions[0].flags)  # {'classifier_choice'}
```

Two sources say `y` and one says `z`, so plain `ROVER` gives `y`. `IROVER` gives `z`, because in the practice items the third source was always right.

## When to use it

- Use it when you have enough items with correct answers, the sources often disagree, and they report how sure they are.
- Do not use it when you have no correct answers (use [AgreementROVER](AgreementROVER.md)).
- Do not use it when the sources report no confidence. First try a `ROVER` in which "no word here" counts less than a word: `ROVER(voter=pyrover.voting.FrequencyVoter(null_penalty=p))`, with `p` below 1 (see the [simulation](#simulation)).

**Label: special case.** In a simulation with informative confidences, `IROVER` had fewer errors than `ROVER` ([simulation](../algorithms/IROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

`IROVER` is a ROVER whose choice in each slot comes from a classifier. The classifier learns on items that have a reference. It reads features of each candidate: the vote, the confidences and the source that supports it.

The method is iROVER of Hillard et al. (2007). pyrover adapts it, because pyrover has no lattices and no dependency.

| Term | Meaning |
| :--- | :--- |
| classifier | a program that learns from examples to say yes or no |
| feature | one number that the classifier reads about a candidate |
| lattice | the graph of all the word sequences that a recogniser considered |

Other words are in the [glossary](../concepts.md#glossary).

## About the example

The development set has 9 items with 3 sources. The third source is always right. The first two sources often agree on a wrong word. The test item has two sources that agree on `y` and one source that says `z`.

The item "f f f" has no disagreement, so it does not train. The other 8 items each give 2 rows. `BayesROVER` fitted on the same items also gives `z`, because it counts one accuracy for each source.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `classifier` | `None` | An object with `fit(rows, labels)` and `predict_proba(rows)`. With `None`, the class uses `LogisticRegression(l2)`. |
| `features` | `None` | A function `features(candidate, slot_index, network)` that returns a sequence of floats. The values follow the default features. It must return the same number of values for every candidate. |
| `l2` | 1.0 | The L2 penalty of the default classifier. A finite number above 0. |
| `null_threshold` | `None` | A number from 0 to 1, or `None`. |

`predict_proba` returns a float for each row, or a pair `[p0, p1]` as scikit-learn does: pyrover takes `p1`.

The other keyword arguments go to `ROVER`. The class sets its own voter, so `voter` raises `TypeError`. `tune.select(lambda **p: IROVER(**p), items, fit=True)` works: it fits the engine on each fold.

### LogisticRegression

`LogisticRegression(l2=1.0, max_iter=50, tol=1e-10)` has no dependency.

- **Standard scale.** It standardises each feature with the mean and the standard deviation of the training rows.
- **Loss.** The loss is the summed log loss plus `l2 / 2` times the sum of the squared weights. The intercept has no penalty.
- **Fit.** Newton's method (IRLS) fits the model. Each step solves a linear system with Gauss-Jordan elimination and partial pivoting. The result is the same on every run.
- **One class only.** The weights are 0 and the probability is `(k + 1) / (n + 2)` for `k` of `n` rows in the class.
- **Attributes.** `weights` are in the standardised space. `intercept`, `mean` and `scale` are attributes too.

#### Rare case: a feature that does not change

A feature with the same value in all training rows stays 0 for every input. The test is `min == max`, not the computed deviation: the rounding error of a mean can give a constant a deviation above 0.

A feature that differs between rows only by rounding is not constant. The default features of `IROVER` prevent such a difference in two places:

- in the confidences, by the way that their means are computed (see [Features](#features))
- in the margin, by its single division, when the source weights add without rounding.

### Features that pyrover does not compute

The paper has six classes of features. pyrover computes the first class of the paper, in the form of vote share, rank, agreement with the vote and the indicators of the sources, and the confidence of the tokens. It does not compute these classes:

- confusion network confidence, slot entropy and the number of alternatives of the lattice;
- LM and acoustic scores, and the frame-based confidences of the acoustic model alone and the language model alone;
- durations: frame duration, frames per character, and the same value normalised over ten words;
- the lists of the top error words of each system and of their context;
- cross-system confidences and the min-fWER features.

The hook can pass such values. It can read these fields:

- `candidate.sources` holds the indexes of the supporters, in merge order. Each index is the place of the source in the list of the caller.
- `candidate.key` is the key of the form.
- `network.tokens(slot_index, source)` returns the tokens of the cell with their times and confidences.

For example, the character length of the form and the duration of the first supporter:

```python
def hook(candidate, slot, network):
    if candidate.key is None:
        return [0.0, 0.0]
    first = network.tokens(slot, candidate.sources[0])
    duration = (first[-1].end - first[0].start) if first[0].start is not None else 0.0
    return [len(str(candidate.key)), duration]
```

## Algorithm

The paper (section 3.4, p. 67) gives the classes and the training data:

> The target classes include one for each system and a null class (which is selected when none of the system outputs are chosen, i.e. a system insertion).

> The training data begins with the multiple alignment of the hypothesis systems, which is then aligned to the reference words. The learning target for each slot is the set of systems which match the reference word, or the null class if no systems match the reference word. Only slots where there is disagreement between the systems' 1-best hypotheses are included in training and testing.

The paper builds the features from lattices (section 3.3, p. 66) and trains Boostexter, a boosting classifier: "real Adaboost.MH with logistic loss" (section 3.4, p. 67).

## Steps in pyrover

### Training

`fit(hyps_list, references)` takes one list of sources and one reference for each item.

1. **Align the sources.** The engine aligns the sources with its aligner. The result is the network.
2. **Align the reference.** The reference passes the normaliser and the tokenizer of the class. `align()` aligns it to the slots with the cost of the class. The network does not change.
3. **Label the slots.** A reference word that the alignment puts against one slot is the reference form of that slot. A slot with no reference word has the null form.
4. **Choose the slots.** The vote of `ROVER()` ranks the candidates of each slot. A slot with 2 or more candidates is a disagreement slot, and only these slots train.
5. **Make the rows.** Each candidate is one row. The label is 1 when the key of the candidate equals the key of the reference form, else 0.
6. **Learn.** `classifier.fit(rows, labels)` learns from all rows. The attribute `trained` holds `(rows, positives)`.

`fit` returns the engine. A second `fit` replaces the first.

#### Slots with a special label

- A reference word that has no slot (an insertion) gives no label.
- A slot that a split move shares with another slot gets no label.
- A slot where no candidate has the label 1 still trains, with all labels 0.

#### Errors of `fit`

| Case | Error |
| :--- | :--- |
| The items do not all have the same number of sources. | `ValueError`, which names the item |
| The list is empty. | `ValueError` |
| The number of references is not the number of items. | `ValueError` |
| No item has a disagreement slot. | `ValueError` |

#### Copies of an engine

After `copy.copy`, the engine and its copy share the classifier until one of them fits. That `fit` trains a deep copy of the classifier, so the other engine keeps its model. It raises `TypeError` when `copy.deepcopy` refuses the classifier.

### Features

The features of a candidate are in this order. They have no knowledge of words or of a language.

| # | Feature |
| :--- | :--- |
| 0 | Vote share: the summed weight of the supporters divided by the total weight of all sources |
| 1 | Rank in the vote of the slot: 0 for the winner |
| 2 | 1 when the candidate is the vote winner, else 0 |
| 3 | 1 for the null candidate, else 0 |
| 4 | Number of tokens of the form |
| 5 | Number of supporters divided by the number of sources |
| 6 | Mean confidence of the supporters that have one (a supporter with a token that has no confidence does not count) |
| 7 | Highest confidence of a supporter |
| 8 | 1 when a supporter has a confidence, else 0 |
| 9 | Margin of the slot: the vote weight of the first candidate minus that of the second, divided by the total weight of all sources |
| 10 | Number of candidates in the slot |
| 11 and after | One feature for each source, in the order of the caller: 1 when that source supports the candidate |

The values of the `features` hook follow the indicators.

The confidence of a cell is the mean confidence of its tokens:

- A cell with a token that has no confidence, and a null cell, have no confidence.
- Each confidence is converted to a float.
- The mean of equal confidences is that value itself. The mean of other confidences is their `math.fsum` divided by their number.
- Without a confidence the features 6 and 7 are 0, and feature 8 is 0.

### Decoding

`IROVER` replaces only the choice of the winner, as `LMROVER` does.

1. A slot with one candidate keeps it.
2. In a slot with 2 or more candidates, the classifier scores each candidate. The candidate with the highest probability wins. Equal probabilities go to the vote rank.
3. A decision whose winner is not the first candidate of the vote has the flag `classifier_choice`.

`candidates`, `score` and the other values stay as the vote set them. `score` and `agreement` are those of the winner, and `margin` is negative when the first candidate has a higher score. `Abstain` and the other policies remove `classifier_choice` from a decision that they replace.

`combine` before `fit` raises `RuntimeError("IROVER needs fit")`. A network with another number of sources than the fit raises `ValueError`.

### The null option

`null_threshold` lets the null win in a slot where every source has a word. The default is `None` (off). The option is not measured on the simulated data of this page, so keep it off unless a development set shows a gain.

The paper has a null class in every slot. In pyrover the null is a candidate only where a source has no word in the slot.

With `null_threshold=t`, the null becomes the winner of a slot when all of these are true:

- The slot has 2 or more candidates.
- The slot has no null cell.
- Every candidate has a probability below `t`. The comparison is strict: a probability equal to `t` keeps the candidate.

The decision then has no tokens and the flag `classifier_choice`.

## What pyrover keeps

- The ROVER alignment of the sources.
- The alignment of the reference to the slots.
- Training on the slots where the sources disagree.
- One choice for each slot, made by a classifier.

## What pyrover changes

| The paper | pyrover |
| :--- | :--- |
| One class for each system, and a null class | A score for each candidate of a slot. One feature for each source says whether that source supports the candidate, so the model can learn which source to trust. |
| Features from lattices: CN confidences, LM and acoustic scores, durations, top error words, character distances, cross-system confidences, min-fWER | Features from the network and the token confidences. Other features come from the `features` hook. |
| Boostexter | `pyrover.irover.LogisticRegression` in pure Python. Any object with `fit` and `predict_proba` can replace it. |
| The null class in every slot | The null candidate exists when a source has no word in the slot. The option `null_threshold` adds the null to other slots. It is off by default. |

## Simulation

With informative confidences, `IROVER` has fewer errors than `ROVER`. Without them, a null penalty chosen on the training part takes most of the gain with no classifier.

### How the simulation is made

`bench/irover.py` holds the generator, writes the numbers to `docs/data/irover.json` and prints the tables.

- The sources are made with `pyrover.sim`: 40 words, items of 15 words, 5 sources.
- The classifier trains on 200 items and the test uses 200 other items (3000 words).
- Each row of a table has fixed seeds.
- The intervals come from `paired_bootstrap` with 1000 samples and alpha 0.025, so they are 95 % intervals.

### Informative confidence

The sources have the substitution rates 0.12, 0.15, 0.18, 0.20 and 0.25. The confidence is `"informative"`.

![IROVER has a WER of 1.93 %, against 3.23 % for ROVER, and the 95 % interval is below 0. It is also below 0 against MaxConfidenceROVER with its defaults. Against the settings chosen on the training part, the interval holds 0.](../img/irover-confidence.png)

`docs/img/plot_results.py` makes this figure from `docs/data/irover.json`.

| System | WER (%) |
| :--- | :--- |
| `ROVER()` | 3.23 |
| `IROVER` | 1.93 |

The difference is -1.30 points, with the 95 % interval -1.70 to -0.90. The interval is below 0.

#### Against `MaxConfidenceROVER`

`ROVER()` does not read the confidence. `MaxConfidenceROVER` reads it and needs no classifier. It has two settings, `alpha` and `null_conf`.

The second row of the next table takes the pair with the lowest WER on the 200 training items. The values to choose from are `alpha` 0.1, 0.3, 0.5, 0.7 and 0.9 and `null_conf` 0.2, 0.4, 0.6 and 0.8.

| `MaxConfidenceROVER` | WER (%) | `IROVER` minus it, points, 95 % interval |
| :--- | ---: | :--- |
| defaults, `alpha=0.7`, `null_conf=0.6` | 2.23 | -0.30 [-0.53, -0.07] |
| chosen on the training part, `alpha=0.5`, `null_conf=0.4` | 1.60 | +0.33 [+0.00, +0.67] |

Try the two settings before you train a classifier. `IROVER` has fewer errors than `MaxConfidenceROVER` with its default settings. With settings chosen on the training part, `MaxConfidenceROVER` has a lower WER than `IROVER`, but the interval holds 0. These data do not show that either is better.

### Noise confidence, equal sources

Five equal sources have the substitution rate 0.2 and the confidence `"noise"`. The test repeats this on 6 seeds, and it also trains and tests `IROVER` with the confidences removed.

![The 95 % interval of IROVER minus ROVER is below 0 in 5 of 6 seeds. The mean difference is -0.86 points.](../img/irover-noise.png)

`docs/img/plot_results.py` makes this figure from `docs/data/irover.json`.

| Seed | `ROVER()` | `IROVER` | `IROVER`, no confidence | `IROVER` minus `ROVER()`, 95 % interval |
| :--- | :--- | :--- | :--- | :--- |
| 21 | 4.93 | 3.87 | 3.70 | -1.07 [-1.53, -0.63] |
| 22 | 4.77 | 4.40 | 4.33 | -0.37 [-0.77, +0.07] |
| 23 | 4.33 | 3.20 | 3.10 | -1.13 [-1.63, -0.67] |
| 24 | 4.80 | 3.77 | 3.83 | -1.03 [-1.47, -0.60] |
| 25 | 4.20 | 3.60 | 3.53 | -0.60 [-1.00, -0.20] |
| 26 | 4.67 | 3.70 | 3.87 | -0.97 [-1.47, -0.53] |

`IROVER` has a lower WER than `ROVER()` in every seed, by 0.9 points on average. The interval is below 0 on 5 seeds. On seed 22, it holds 0.

Without the confidence, `IROVER` keeps its gain: the mean difference between the two columns of `IROVER` is 0.03 points (+0.03 [-0.04, +0.09] over all seeds). On seed 21 alone, the noise adds errors (+0.17 [+0.03, +0.33]). So the gain does not come from the noise. It comes from the features of the vote.

#### Which decisions change

On seed 21 without confidence, `IROVER` changes 48 decisions of `ROVER()`, and the errors go from 148 to 111:

![43 of the 48 decisions that IROVER changes are ties of ROVER.](../img/irover-slots.png)

`docs/img/plot_results.py` makes this figure from `docs/data/irover.json`.

| Slot in `ROVER()` | Votes | `ROVER()` gives | `IROVER` gives | Decisions |
| :--- | :--- | :--- | :--- | ---: |
| tie | 2 against 2 | null | a word | 25 |
| tie | 2 against 2 | a word | another word | 16 |
| no tie | 3 against 2 | null | a word | 5 |
| tie | 1 against 1 | null | a word | 2 |

43 of the 48 changes are ties, which `ROVER()` gives to the earliest supporter in merge order. `IROVER` learns a better rule for ties, mostly a word against the null. A null penalty chosen on the training part takes most of this gain with no classifier: see the [baseline](#baseline-with-a-null-penalty).

### Noise confidence, unequal sources

The substitution rates are 0.05, 0.15, 0.30, 0.40 and 0.50. The WER is 4.13 % for `IROVER` and 4.43 % for `ROVER()`. The difference is -0.30 points, with the 95 % interval -0.50 to -0.13. The confidence has no information, so the gain comes from the other features.

### Unequal sources, no confidence

The substitution rates are 0.05, 0.12, 0.20, 0.30 and 0.40, with `BayesROVER` fitted on the same training part. WER in percent:

![With unequal sources and no confidence, the 95 % interval of IROVER against ROVER and against BayesROVER is below 0 in every seed.](../img/irover-unequal.png)

`docs/img/plot_results.py` makes this figure from `docs/data/irover.json`.

| Seed | `IROVER` | `ROVER()` | `BayesROVER` | `IROVER` minus `ROVER()`, 95 % interval | `IROVER` minus `BayesROVER`, 95 % interval |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 11 | 2.33 | 2.67 | 2.83 | -0.33 [-0.57, -0.13] | -0.50 [-0.73, -0.27] |
| 12 | 2.00 | 2.37 | 2.33 | -0.37 [-0.60, -0.13] | -0.33 [-0.60, -0.13] |
| 13 | 2.50 | 3.13 | 3.03 | -0.63 [-0.97, -0.33] | -0.53 [-0.83, -0.20] |
| 14 | 2.53 | 3.13 | 3.07 | -0.60 [-0.90, -0.30] | -0.53 [-0.87, -0.20] |
| 15 | 1.93 | 2.37 | 2.27 | -0.43 [-0.70, -0.20] | -0.33 [-0.60, -0.07] |

`IROVER` has a lower WER than `ROVER()` and `BayesROVER` in each of the 5 seeds, and every interval is below 0. These sources make independent errors.

### Baseline with a null penalty

Without informative confidence, a null penalty alone gives a gain close to that of `IROVER`. `ROVER(voter=pyrover.voting.FrequencyVoter(null_penalty=p))` gives a null fewer votes, and needs only the same references to choose `p`.

Over the items of all seeds, the penalty changes the WER of `ROVER()` by -0.72 points [-0.89, -0.56] for the equal sources and by -0.53 points [-0.69, -0.38] for the unequal sources. `IROVER` changes it by -0.86 points [-1.04, -0.68] and by -0.47 points [-0.60, -0.35].

For each seed, `p` is the value from 0.3 to 1.0 (step 0.1) with the lowest WER on the training part of `IROVER`. On a tie, the largest `p` wins. WER in percent on the test part:

![Against ROVER with a null penalty chosen on the training part, the 95 % interval of IROVER is below 0 on seeds 23 and 26 and holds 0 on the other 9 seeds. On seed 23, the upper end is close to 0, at -0.03 points.](../img/irover-penalty.png)

`docs/img/plot_results.py` makes this figure from `docs/data/irover.json`.

| Sources | Seed | Chosen `p` | `ROVER`, null penalty `p` | `IROVER` | `IROVER` minus the penalty, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Equal, noise confidence | 21 | 0.6 | 3.67 | 3.87 | +0.20 [-0.20, +0.60] |
| Equal, noise confidence | 22 | 0.6 | 4.20 | 4.40 | +0.20 [-0.30, +0.67] |
| Equal, noise confidence | 23 | 0.6 | 3.60 | 3.20 | -0.40 [-0.77, -0.03] |
| Equal, noise confidence | 24 | 0.6 | 3.97 | 3.77 | -0.20 [-0.53, +0.17] |
| Equal, noise confidence | 25 | 0.6 | 3.63 | 3.60 | -0.03 [-0.40, +0.33] |
| Equal, noise confidence | 26 | 0.9 | 4.30 | 3.70 | -0.60 [-0.97, -0.23] |
| Unequal, no confidence | 11 | 0.6 | 2.07 | 2.33 | +0.27 [+0.00, +0.53] |
| Unequal, no confidence | 12 | 0.9 | 2.00 | 2.00 | +0.00 [+0.00, +0.00] |
| Unequal, no confidence | 13 | 0.6 | 2.50 | 2.50 | +0.00 [-0.27, +0.27] |
| Unequal, no confidence | 14 | 0.6 | 2.57 | 2.53 | -0.03 [-0.30, +0.23] |
| Unequal, no confidence | 15 | 0.6 | 1.90 | 1.93 | +0.03 [-0.27, +0.30] |

Try the null penalty first: it has one parameter and no classifier. Without informative confidence, these data do not show that one of the two is better.

- The means are 3.89 % against 3.76 % for the equal sources, and 2.21 % against 2.26 % for the unequal sources.
- The interval of the difference is below 0 on seeds 23 and 26, where `IROVER` has fewer errors. On seed 23, the upper end is close to 0.
- The interval holds 0 on the other 9 seeds.

## Limits

- It needs a reference for each training item.
- The classifier can overfit when there are few disagreement slots. Use `tune.select(..., fit=True)` to see the WER on held-out groups.
- The number of sources and their order must be the same at training and at decoding. The source indicators belong to the source at that index.
- The default classifier is linear in the features. A non-linear classifier can be given through `classifier`.
- The `null_threshold` option is not measured here.
- `tune.select(..., fit=True)` chooses the parameters of each fold by the WER on the training part of that fold, so it can prefer a small `l2`. The held-out WER that it reports is not affected.
- An alignment error counts as a wrong word of the sources.
- With `TimeCost`, the reference needs times too. The error of `fit` names the item of an untimed reference.

## Source

Key `hillard2007`: Hillard et al. 2007, section 3.3 (p. 66) and section 3.4 (p. 67). See [sources](../sources.md). The candidate ranker, the logistic regression and the features of the network are original to pyrover.

---
[← NaiveBayesROVER](NaiveBayesROVER.md) · [Home](../index.md) · [AgreementROVER →](AgreementROVER.md)
