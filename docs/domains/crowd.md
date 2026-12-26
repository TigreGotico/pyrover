# Crowd answers

**In short.** Many people type what they hear in the same recording, and they do not all agree. pyrover combines their answers into one text for each recording. This page is for people who collect such answers and need one of them, or one mix of them, per item.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

In a crowd task, several workers answer each item. A requester wants one answer for each item.

CrowdSpeech (Pavlichenko, Stelmakh and Ustalov 2021) is a public set of crowd transcriptions of speech. Each recording has seven worker transcriptions. This page shows how to read the files, which pyrover classes apply, and how they compare with the published baselines.

## Read the files

`read_crowd` reads a crowd file into `{item: [Hypothesis, ...]}`. The source of each `Hypothesis` is the worker. See [Crowd answers](../io.md#crowd-answers) for the rules.

```python
from pyrover import ROVER
from pyrover.io import read_crowd

text = (
    "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"
    "clip1\tthe red cup\tw1\n"
    "clip1\tthe red cap\tw2\n"
    "clip1\tthe bed cup\tw3\n"
)
print(ROVER()(read_crowd(text)["clip1"]))   # the red cup
```

The CrowdSpeech files have a header `INPUT:audio`, `OUTPUT:transcription`, `ASSIGNMENT:worker_id`. Some answers contain a line break and are in quotes, so use `read_crowd` and not a split on lines.

## Common tasks

- Choose a class for your data: [Which classes apply](#which-classes-apply).
- You have worker names on each answer: [Worker-keyed classes](#worker-keyed-classes).
- See how well each class did: [Results](#results).
- See what the tie rule of the alignment changes: [`most_equal` on real sources](../order.md#most_equal-on-real-sources).
- Run the comparison again: [Reproduce](#reproduce).

## Which classes apply

The seven workers of one recording are not the seven workers of the next recording. A class that learns one accuracy for each source index needs the same sources on every item. A class that keys the accuracy by the name of the worker does not.

| Applies | Class | Reason |
| :--- | :--- | :--- |
| Yes | `ROVER`, `CrowdKitROVER`, `CharROVER`, `CharVote`, `TwoLevelROVER` | The vote uses no source identity. |
| Yes | `MBRDecoding` | The loop uses the answers of one item only. |
| Yes | `LMROVER`, `LMNetworkROVER`, `LMSearchROVER` | They need a language model. The vote uses no source identity. |
| Yes | `MBRSelect`, `MajoritySelect`, `HybridSelect` | The choice uses the answers of one item only. |
| Yes, as a bound | `OracleSelect` | It needs the reference. |
| Yes, with `by="source"` | `BayesROVER`, `OneCoinROVER`, `AgreementROVER` | They keep one accuracy for each worker name, `Hypothesis.source`. |
| Yes, with `by="source"` | [`CATD`](../algorithms/CATD.md) | It keeps one weight for each worker name, and a worker with few answers gets a small one. It is not measured on this page. |
| Yes, with an embedding function | `SequenceMajorityVoting`, `SequenceMaximumSimilarity` | The choice uses the answers of one item only. |
| Yes, with an embedding function and `by="source"` | `RASA`, `HRRASA` | They keep one reliability for each worker name. `HRRASA` is not measured on this page. |
| No, for transcripts | `DawidSkeneROVER` | It is for a small set of labels, with `by="source"` for crowd workers. See [when to use it](../algorithms/DawidSkeneROVER.md#when-to-use-it). On one set of crowd labels it had more errors than `OneCoinROVER`, see [Run on crowd labels](#run-on-crowd-labels). |
| No | `NaiveBayesROVER`, `IROVER`, `WeightedROVER`, `ClassAwareROVER`, `WeightedWordVote`, `WeightedCharVote`, `BAYCOM` | They keep one accuracy, weight or rank for each source index of the caller. |

### Why the worker name matters

Use `by="source"` for crowd answers. The key of a source is then `Hypothesis.source`, which `read_crowd` sets to the worker. The accuracy of a worker is counted over all items of that worker, and the items may have different numbers of workers.

By default, `accuracies[i]` of `BayesROVER`, `OneCoinROVER` and `AgreementROVER` belongs to the source at index i of the caller. Index i is a position in the list, and in CrowdSpeech position i is a different worker on each item.

Dawid and Skene (1979) model one error rate for each observer over all patients, and Zhang et al. (2016) model one accuracy for each worker. A worker name is therefore the key of the models, and the index is the case where the observers are fixed systems.

### Workers with few answers

Many workers answer few items. A worker with `n` answers moves toward the pooled accuracy with the weight `prior` (k).

The accuracy of a worker is (hits + k p) / (n + k), with p the pooled accuracy. The prior is a choice of pyrover. See [BayesROVER](../algorithms/BayesROVER.md#worker-key).

A class that applies can still do badly. See [Language model and other classes](#language-model-and-other-classes) for `CharVote`, `MBRDecoding` and the language-model classes.

## Evaluation rule

The comparison uses the evaluation rule of the CrowdSpeech code (`baselines.py` and `agreement.py`, commit 7a43b79). The rule is not part of pyrover.

- The reference and each answer pass through `normalize`: lower case, `ё` to `е`, then the pattern `(\s{2,})|([^\w' ]|^\s+|\s+$)` is deleted.
- A run of two or more white-space characters is deleted, not replaced by one space, so the words on both sides of the run join.
- The metric is the mean over recordings of the word error rate of each recording. It is not the pooled word error rate.
- pyrover counts the errors of each recording with `edit_counts`. The script checks 20 recordings against its own edit distance.

### How the published rows compare

**Oracle.** The published Oracle takes, for each recording, the best of the seven answers. pyrover's Oracle is the mean over recordings of the lowest word error rate of the seven answers. It equals the published value to two decimals on all four splits.

**Random.** The published Random is one random draw. pyrover reports the expected value: the mean over recordings of the mean word error rate of the seven answers.

**ROVER.** The published ROVER is the own implementation of the authors, not `ROVER()` of pyrover. A difference between the two rows has more than one cause.

## Results

`ROVER(centroid)` and `CrowdKitROVER` have fewer errors than `ROVER()` on all four splits.

### Mean word error rate

Word error rate in percent, mean over recordings. All numbers are in `docs/data/crowd.json`. Every class uses its default settings, except `ROVER(centroid)`, which is `ROVER(order="centroid")`. The classes and the settings are pyrover's choice.

![Mean WER without intervals. The lowest value of a class is that of ROVER(centroid) with 6.61 % on dev-clean, ROVER(centroid) with 12.99 % on dev-other, CrowdKitROVER with 7.15 % on test-clean and ROVER(centroid) with 13.25 % on test-other.](../img/crowd-wer.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd.json`.

| System | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| Oracle (pyrover) | 3.81 | 8.26 | 4.32 | 8.50 |
| Oracle (published) | 3.81 | 8.26 | 4.32 | 8.50 |
| Random, expected value (pyrover) | 17.30 | 27.19 | 19.00 | 27.41 |
| Random, one draw (published) | 17.39 | 27.73 | 18.89 | 27.28 |
| `ROVER()` | 6.94 | 13.69 | 7.52 | 13.88 |
| `ROVER(centroid)` | 6.61 | 12.99 | 7.20 | 13.25 |
| `CrowdKitROVER` | 6.71 | 13.19 | 7.15 | 13.35 |
| `MBRSelect` | 6.73 | 13.24 | 7.52 | 13.66 |
| `MajoritySelect` | 11.88 | 21.63 | 13.59 | 21.09 |
| `HybridSelect` | 6.92 | 13.69 | 7.56 | 13.90 |
| `CharROVER` | 8.17 | 16.43 | 8.90 | 16.58 |
| `TwoLevelROVER` | 7.20 | 14.43 | 7.90 | 14.64 |
| ROVER (published) | 6.76 | 13.19 | 7.29 | 13.41 |
| RASA (published) | 7.50 | 14.21 | 8.60 | 15.67 |
| HRRASA (published) | 7.45 | 14.20 | 8.59 | 15.66 |

RASA and HRRASA are published methods that choose one worker answer for each item.

- RASA (reliability-aware sequence aggregation) embeds each answer and estimates one reliability for each worker. It takes the answer closest to the weighted mean embedding. pyrover has the class [RASA](../algorithms/RASA.md).
- HRRASA ([class](../algorithms/HRRASA.md)) also uses a local reliability, from the distance of an answer to the other answers of the item (Pavlichenko et al. 2021, section 6.1).

Published numbers: Table 4 of Pavlichenko et al. 2021, page 9. Each split has the recordings and answers of Table 2:

- dev-clean: 2703 recordings and 18921 answers.
- dev-other: 2864 and 20048.
- test-clean: 2620 and 18340.
- test-other: 2939 and 20573.

No reference is empty after normalisation.

### Pooled word error rate

![ROVER(centroid) and CrowdKitROVER have fewer errors than ROVER on all four splits, with every 95 % interval below 0. ROVER(centroid) is at -0.32 to -0.75 points.](../img/crowd-difference.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd.json`.

Pooled word error rate (errors over all reference words), in percent:

| Class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `ROVER()` | 6.26 | 12.65 | 6.65 | 12.26 |
| `ROVER(centroid)` | 5.94 | 11.90 | 6.28 | 11.56 |
| `CrowdKitROVER` | 5.98 | 12.04 | 6.29 | 11.60 |
| `MBRSelect` | 6.13 | 12.27 | 6.58 | 12.05 |
| `MajoritySelect` | 12.91 | 22.21 | 14.64 | 21.34 |
| `HybridSelect` | 6.25 | 12.65 | 6.66 | 12.27 |
| `CharROVER` | 7.41 | 15.18 | 7.88 | 14.62 |
| `TwoLevelROVER` | 6.53 | 13.39 | 6.99 | 12.91 |

Difference of the pooled word error rate to `ROVER()`, in points, with the 95 % paired bootstrap interval over recordings (B = 2000, `paired_bootstrap`). A negative value means fewer errors than `ROVER()`. The interval is for the pooled rate, not for the mean over recordings.

| Class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `ROVER(centroid)` | -0.32 [-0.42, -0.22] | -0.75 [-0.92, -0.60] | -0.37 [-0.48, -0.26] | -0.71 [-0.85, -0.56] |
| `CrowdKitROVER` | -0.28 [-0.37, -0.20] | -0.61 [-0.75, -0.47] | -0.36 [-0.45, -0.27] | -0.66 [-0.79, -0.54] |
| `MBRSelect` | -0.13 [-0.31, +0.04] | -0.38 [-0.67, -0.13] | -0.07 [-0.27, +0.11] | -0.21 [-0.45, +0.04] |
| `MajoritySelect` | +6.66 [+5.98, +7.33] | +9.56 [+8.81, +10.38] | +7.99 [+7.23, +8.82] | +9.08 [+8.32, +9.91] |
| `HybridSelect` | -0.01 [-0.01, +0.00] | +0.00 [-0.02, +0.02] | +0.01 [+0.00, +0.02] | +0.00 [-0.02, +0.03] |
| `CharROVER` | +1.16 [+1.02, +1.29] | +2.53 [+2.34, +2.73] | +1.22 [+1.07, +1.36] | +2.36 [+2.18, +2.55] |
| `TwoLevelROVER` | +0.28 [+0.21, +0.35] | +0.74 [+0.64, +0.84] | +0.33 [+0.26, +0.41] | +0.64 [+0.55, +0.74] |

### Time

Time in seconds for one split, in one process on one run:

| Class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `ROVER()` | 5.1 | 4.6 | 4.9 | 4.8 |
| `ROVER(centroid)` | 8.6 | 7.4 | 8.2 | 7.7 |
| `CrowdKitROVER` | 5.1 | 4.7 | 4.9 | 4.8 |
| `MBRSelect` | 3.6 | 2.9 | 3.3 | 3.1 |
| `MajoritySelect` | 0.2 | 0.2 | 0.2 | 0.2 |
| `HybridSelect` | 5.1 | 4.6 | 4.9 | 4.8 |
| `CharROVER` | 61.1 | 50.6 | 59.8 | 53.4 |
| `TwoLevelROVER` | 5.5 | 5.3 | 5.3 | 5.5 |

### What the tables show

- `ROVER(centroid)` and `CrowdKitROVER` beat `ROVER()` on all four splits: the interval excludes 0.
- `ROVER(centroid)` has the lowest mean on dev-clean, dev-other and test-other. `CrowdKitROVER` has the lowest mean on test-clean.
- `MBRSelect` is lower than `ROVER()` on dev-other. On the three other splits, its interval holds 0.
- `HybridSelect` differs from `ROVER()` by at most 0.01 point of pooled word error rate.
- `MajoritySelect` is far worse. In dev-clean, 1657 of 2703 recordings have two or more workers with the same string. In the other recordings all answers tie and the first answer wins, which is a random answer.
- `CharROVER` and `TwoLevelROVER` are worse than `ROVER()` on all four splits.
- `ROVER()`, `ROVER(centroid)`, `CrowdKitROVER`, `MBRSelect` and `HybridSelect` are below the published RASA and HRRASA on all four splits. These are comparisons of means: the paper gives no result for each recording, so no paired interval is possible.
- `ROVER()` is 0.18 to 0.50 point above the published ROVER on each split. `CrowdKitROVER` is within 0.14 point of it.
- No class closes the gap to the Oracle.

## Worker-keyed classes

`BayesROVER`, `OneCoinROVER` and `AgreementROVER` learn how reliable each worker is. Each has fewer errors than `ROVER()` on every split that it votes on.

### How the classes run

The three classes run with `by="source"` and `prior=10`. They differ in what they fit on:

- `OneCoinROVER` and `AgreementROVER` fit on the crowd answers of the split that they vote on. They use no reference, as crowd-kit does for its own aggregators. The fit and the vote use the same answers.
- `BayesROVER` fits with the references of dev-clean and votes on the other three splits, so its dev-clean cell is empty. A worker that dev-clean does not have gets the pooled accuracy of dev-clean as `default`.

### Results of the worker-keyed classes

![OneCoinROVER and AgreementROVER have fewer errors than ROVER and CrowdKitROVER on all four splits, with every 95 % interval below 0. OneCoinROVER is at -0.57 to -1.19 points from ROVER.](../img/crowd-workers.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd.json`.

Word error rate in percent, mean over recordings:

| Worker-keyed class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `OneCoinROVER(by="source")` | 6.35 | 12.67 | 6.92 | 12.91 |
| `AgreementROVER(by="source")` | 6.36 | 12.69 | 6.93 | 12.93 |
| `BayesROVER(by="source")` | - | 13.25 | 7.15 | 13.49 |

Difference of the pooled word error rate to `ROVER()`, in points, with the 95 % paired bootstrap interval over recordings (B = 2000, seed 0). A negative value means fewer errors than `ROVER()`.

| Worker-keyed class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `OneCoinROVER(by="source")` | -0.57 [-0.69, -0.46] | -1.19 [-1.36, -1.02] | -0.65 [-0.76, -0.55] | -1.12 [-1.29, -0.95] |
| `AgreementROVER(by="source")` | -0.56 [-0.67, -0.45] | -1.13 [-1.30, -0.98] | -0.64 [-0.75, -0.54] | -1.07 [-1.24, -0.91] |
| `BayesROVER(by="source")` | - | -0.47 [-0.58, -0.36] | -0.38 [-0.47, -0.30] | -0.51 [-0.63, -0.39] |

The same difference to `CrowdKitROVER`:

| Worker-keyed class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `OneCoinROVER(by="source")` | -0.29 [-0.39, -0.20] | -0.58 [-0.71, -0.45] | -0.29 [-0.39, -0.20] | -0.46 [-0.57, -0.33] |
| `AgreementROVER(by="source")` | -0.28 [-0.37, -0.19] | -0.52 [-0.65, -0.40] | -0.28 [-0.37, -0.19] | -0.41 [-0.52, -0.29] |
| `BayesROVER(by="source")` | - | +0.14 [+0.03, +0.26] | -0.02 [-0.10, +0.06] | +0.15 [+0.04, +0.26] |

Workers in each split. Dev-clean has no share, because it is the fit set of `BayesROVER`.

| Workers | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| Workers | 748 | 1353 | 769 | 1441 |
| Answers per worker, median [Q1, Q3] | 13 [6, 28] | 7 [6, 15] | 13 [7, 29] | 7 [6, 15] |
| Share of answers by workers of dev-clean, in percent | - | 27.9 | 49.4 | 39.2 |

### The choice of the prior

The sweep of the prior k on dev-clean gives the mean word error rate in percent. The sweep does not choose the prior: the other tables use k = 10, the default.

- `OneCoinROVER` and `AgreementROVER` fit on the split.
- `BayesROVER` has a reference, so it is fitted on the even recordings and votes on the odd ones, then the other way round (the recordings sorted by name).

![The prior k from 0 to 100 changes the mean WER of a class by at most 0.11 points. Each class has its highest value at k = 100. The values have no intervals.](../img/crowd-prior.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd.json`.

| Prior k | `OneCoinROVER(by="source")` | `AgreementROVER(by="source")` | `BayesROVER(by="source")` |
| :--- | ---: | ---: | ---: |
| 0 | 6.34 | 6.34 | 6.29 |
| 1 | 6.34 | 6.34 | 6.26 |
| 3 | 6.34 | 6.35 | 6.28 |
| 10 | 6.35 | 6.36 | 6.27 |
| 30 | 6.38 | 6.39 | 6.31 |
| 100 | 6.41 | 6.41 | 6.37 |

Reading of the tables:

- `OneCoinROVER` and `AgreementROVER` beat `ROVER()` and `CrowdKitROVER` on all four splits: no interval holds 0. They differ from each other by at most 0.03 point of the mean.
- Their means are below the published means of ROVER, RASA and HRRASA on all four splits, with no paired interval.
- `BayesROVER` beats `ROVER()` on the three splits. Against `CrowdKitROVER` it is higher on dev-other and test-other, and its interval holds 0 on test-clean.
- `BayesROVER` knows only the workers of dev-clean. They give 28 to 49 percent of the answers of the other splits, and the other answers get the pooled accuracy.
- The prior changes the mean by at most 0.08 point over k from 0 to 100 for `OneCoinROVER` and `AgreementROVER`.
- A large k gives all workers nearly the same accuracy, which is a plain vote, so the word error rate rises with k.
- The cross-fitted `BayesROVER` has its lowest value at k = 1 and its highest at k = 100.
- Time of the fit and the vote on one split: `OneCoinROVER` 12 to 14 seconds, `AgreementROVER` 65 to 118 seconds.
- The vote of `BayesROVER` takes 6 seconds, and its fit on dev-clean takes 5 seconds.

## Embedding classes

An embedding is a list of numbers that stands for a text. Three classes choose one answer by its embedding: [SequenceMajorityVoting](../algorithms/SequenceMajorityVoting.md), [SequenceMaximumSimilarity](../algorithms/SequenceMaximumSimilarity.md) and [RASA](../algorithms/RASA.md). With the embedding of this run, none of them has a lower pooled error rate than `ROVER()`.

`RASA` runs with `by="source"` and its default settings. It fits on the answers of the split that it votes on, with no reference.

### The embedding of this run

The embedding of this run is the count of the pairs of neighbouring characters in an answer, scaled to the length 1. It has 29 symbols: the 26 letters, the space, the apostrophe and one symbol for every other character. It needs no model.

The embedding is a choice of pyrover, made before the run. No other embedding was tried.

The published RASA row uses the RoBERTa encoder (Pavlichenko et al. 2021, p. 8). So the two RASA rows differ in the embedding and do not compare the implementations.

### Results of the embedding classes

Word error rate in percent, mean over recordings:

| Embedding class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `SequenceMajorityVoting` | 7.17 | 13.92 | 8.01 | 14.08 |
| `SequenceMaximumSimilarity` | 7.17 | 13.92 | 8.01 | 14.08 |
| `RASA(by="source")` | 7.34 | 13.67 | 8.18 | 15.14 |
| RASA (published) | 7.50 | 14.21 | 8.60 | 15.67 |

Difference of the pooled word error rate to `ROVER()`, in points, with the 95 % paired bootstrap interval over recordings (B = 2000, seed 0). A negative value means fewer errors than `ROVER()`.

| Embedding class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `SequenceMajorityVoting` | +0.37 [+0.16, +0.58] | +0.25 [-0.08, +0.57] | +0.40 [+0.17, +0.61] | +0.10 [-0.20, +0.41] |
| `SequenceMaximumSimilarity` | +0.37 [+0.16, +0.58] | +0.25 [-0.08, +0.57] | +0.40 [+0.17, +0.61] | +0.10 [-0.20, +0.41] |
| `RASA(by="source")` | +0.62 [+0.32, +0.90] | +0.34 [-0.04, +0.74] | +0.68 [+0.40, +0.96] | +1.27 [+0.85, +1.72] |

The same difference to `SequenceMajorityVoting`, which is `RASA` with equal reliabilities:

| Embedding class | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| `SequenceMaximumSimilarity` | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| `RASA(by="source")` | +0.24 [-0.02, +0.53] | +0.10 [-0.20, +0.42] | +0.28 [+0.03, +0.55] | +1.17 [+0.80, +1.60] |

### Workers at the floor

The iteration of `RASA` [collapses](../algorithms/RASA.md#the-iteration-collapses) onto single workers. The table counts the workers whose summed squared distance is at the floor of 1e-5:

| RASA | dev-clean | dev-other | test-clean | test-other |
| :--- | ---: | ---: | ---: | ---: |
| Rounds | 153 | 130 | 108 | 151 |
| Workers at the floor | 75 | 72 | 66 | 121 |
| Their answers | 517 | 340 | 446 | 445 |
| Recordings with one of them | 504 | 333 | 432 | 431 |

Reading of the tables:

- Pooled word error rate: every embedding class is above `ROVER()` on all four splits.
- The interval of `RASA` is above 0 on dev-clean, test-clean and test-other, and it holds 0 on dev-other.
- The intervals of the two other classes are above 0 on dev-clean and test-clean, and hold 0 on dev-other and test-other.
- Mean over recordings: every embedding class is above `ROVER()` on all four splits, with one exception. On dev-other, `RASA` has 13.67 and `ROVER()` has 13.69. No interval of the mean is computed.
- The learned reliabilities do not lower the pooled rate with this embedding. Against `SequenceMajorityVoting`, the pooled rate of `RASA` is higher on all four splits. The interval is above 0 on test-clean and test-other, and it holds 0 on dev-clean and dev-other.
- The mean of `RASA` is higher than that of `SequenceMajorityVoting` on dev-clean, test-clean and test-other, and lower on dev-other (13.67 against 13.92).
- `SequenceMajorityVoting` and `SequenceMaximumSimilarity` choose the same answers, because all vectors have the length 1. See [the reason](../algorithms/SequenceMaximumSimilarity.md#a-longer-example).
- The mean of `RASA` is below that of the published row on all four splits. The encoder is another one, so this says nothing about the method.
- The workers at the floor gave 3.7 to 6.9 answers each on average. They decide 12 to 19 percent of the recordings.
- `RASA` takes 89 to 129 seconds for the embedding, the fit and the choice on one split. The two other classes take 27 to 42 seconds. The machine was under load.

## Language model and other classes

`OneCoinROVER`, which needs no model, has the lowest error rate of this comparison. The comparison uses the pooled word error rate (errors over all reference words) of test-clean and test-other together, 5,559 recordings. All numbers are in `docs/data/crowd-lm.json`.

- `LMROVER`, `LMNetworkROVER` and `LMSearchROVER` use the pruned LibriSpeech 3-gram model of OpenSLR 11, and dev-clean and dev-other choose their settings.
- `OneCoinROVER` runs with `by="source"` and fits on the answers of each split, with no reference.
- The other classes use their default settings.

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `LMROVER` | main | `null_penalty` 4 | 6.50 | 11.90 | 9.19 [8.23, 10.26] | -0.26 [-0.34, -0.18] |
| `LMNetworkROVER` | main | `null_penalty` 4 | 24.91 | 31.82 | 28.36 [27.03, 29.74] | +18.91 [+18.37, +19.45] |
| `LMSearchROVER` | main | `null_penalty` 4, `lm_weight` 0.05 | 6.37 | 11.69 | 9.02 [8.06, 10.07] | -0.43 [-0.53, -0.33] |
| `MBRDecoding` | exploratory | default | 7.39 | 13.27 | 10.32 [9.22, 11.48] | +0.87 [+0.67, +1.08] |
| `CharVote` | exploratory | default | 42.35 | 51.85 | 47.09 [44.73, 49.40] | +37.64 [+35.97, +39.25] |
| `CrowdKitROVER` | exploratory | default | 6.29 | 11.60 | 8.94 [7.98, 9.98] | -0.51 [-0.59, -0.43] |
| `MBRSelect` | exploratory | default | 6.58 | 12.05 | 9.31 [8.30, 10.40] | -0.14 [-0.29, +0.00] |
| `OneCoinROVER` | exploratory | default | 6.00 | 11.14 | 8.56 [7.63, 9.58] | -0.89 [-1.01, -0.77] |

The interval and the difference come from 10,000 bootstrap samples of 57 groups. A group is a block of 100 consecutive recording numbers in one test set. It is not a speaker, because the files name no speaker. A speaker at a block border is in two groups.

![Difference to ROVER in pooled WER on test-clean and test-other. OneCoinROVER, CrowdKitROVER, LMSearchROVER and LMROVER have fewer errors, with intervals below 0. MBRDecoding has more, at +0.87 points. The interval of MBRSelect holds 0.](../img/crowd-lm.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd-lm.json`.

What the table shows:

- The three rows marked "main" are main comparisons of the planned runs. After the Holm correction, `LMROVER` has lower error, `LMNetworkROVER` has higher error and `LMSearchROVER` has lower error. All other rows are exploratory.
- The development part chose `null_penalty` 4 for the three language-model classes, and `lm_weight` 0.05 for `LMSearchROVER`. Both are at the edge of the grid (`null_penalty` 0, 0.5, 1, 2 and 4, `lm_weight` 0.05 to 1.6).
- A setting outside the grid can be better. It was not tried.
- `OneCoinROVER` (8.56 %) and `CrowdKitROVER` (8.94 %) have a lower error than each language-model class, with no model. This compares point values: no interval of these differences exists.
- `LMNetworkROVER` has about three times the error of `ROVER()`. The paper of the method also reports a loss (see [LMNetworkROVER](../algorithms/LMNetworkROVER.md)).
- `CharVote` has 47.09 % of errors. Do not use it for transcripts.
- `MBRDecoding` has 0.87 points more errors than `ROVER()`. On the [Italian speech benchmark](../benchmark.md) the largest set shows no difference from `ROVER()`.

## Reproduce

Use the Zenodo files. The Hugging Face copy of the set reads the dev-clean file for dev-other.

### The main tables

Download the eight files of the Zenodo record 5574585 (`crowdspeech-<split>-crowd.tsv` and `crowdspeech-<split>-gt.txt` for the four splits) into one folder, then run:

```bash
python bench/crowd.py --data DIR
```

The command prints the counts of recordings and answers, then the table, and writes `docs/data/crowd.json`. `CharROVER` takes about one minute for each split. The embedding classes, the worker-keyed classes and the prior sweep follow.

| Option | What it does |
| :--- | :--- |
| `--splits dev-clean` | Runs one split. |
| `--classes ROVER,MBRSelect` | Runs some classes. |
| `--skip-workers` | Leaves out the worker-keyed classes and the prior sweep. |
| `--embeddings-only`, `--workers-only` | Each adds one part to the splits of an existing `--out` file. |

The bootstrap seed is 0. After normalisation, 11 answers in dev-clean, 10 in dev-other, 1 in test-clean and 4 in test-other are empty. They enter the vote as empty hypotheses.

### The language-model table

`bench/crowd_lm.py` compares `LMROVER`, `LMNetworkROVER` and `LMSearchROVER` with `ROVER()`. It uses the model `3-gram.pruned.3e-7.arpa.gz` of OpenSLR 11. dev-clean and dev-other choose the settings, and test-clean and test-other give the numbers.

The script also measures `MBRDecoding`, `CharVote`, `CrowdKitROVER`, `MBRSelect` and `OneCoinROVER` on the test splits, and writes `docs/data/crowd-lm.json`.

`bench/crowd_lm_data.py` gets the model and the eight CrowdSpeech files (29 MB) and checks their MD5 sums. `bench/report_classes.py` prints the tables of the class pages. `--dry` runs `bench/crowd_lm.py` or `bench/crowd_lm_data.py` on invented data.

```bash
uv pip install -e .
python bench/crowd_lm_data.py DIR
python bench/crowd_lm.py --data DIR --lm DIR/3-gram.pruned.3e-7.arpa.gz --work WORK --jobs 2
```

The files name no speaker. A group of the interval and of the test is a block of 100 consecutive recording numbers in one test set. Blocks hold most of the dependence between neighbours. A speaker at a block border is in two groups.

The result file has the WER of the mean answer in place of a best single source. Each recording has 7 answers, and no worker answers all recordings. Of the 1,945 test workers, 967 are also development workers.

A second start reuses the results in the work folder. A change of the code of pyrover, of the script or of a setting does not reuse them.

## Run on crowd labels

With three possible answers for each task, `DawidSkeneROVER` had more errors than `OneCoinROVER`.

The data is part 1 of NetEaseCrowd, with three choices for each task, and `bench/crowd_labels.py` makes these numbers. The method is in [Run on crowd labels](../algorithms/DawidSkeneROVER.md#run-on-crowd-labels).

The file holds 401,088 answers to 75,763 tasks in 137 task sets. A task set is a group.

| System | Kind | Wrong answers, percent, 95 % interval | Difference to `OneCoinROVER(labels=3)`, 95 % interval | Difference to the mean worker, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| `DawidSkeneROVER` | main | 7.45 [5.65, 10.11] | +4.599 [+3.166, +6.801] | -9.136 [-12.373, -5.407] |
| `OneCoinROVER(labels=3)` | comparator | 2.85 [2.03, 3.87] | - | -13.734 [-16.456, -11.363] |
| `OneCoinROVER(labels=10)` | exploratory | 3.15 [2.05, 4.42] | +0.298 [-0.181, +0.894] | -13.436 [-15.591, -11.488] |
| `ROVER` | exploratory | 3.75 [2.16, 5.71] | +0.901 [-0.187, +2.290] | -12.833 [-14.231, -11.434] |
| `AgreementROVER` | exploratory | 3.16 [2.06, 4.43] | +0.306 [-0.168, +0.898] | -13.428 [-15.585, -11.477] |
| mean worker | one source | 16.59 [13.90, 19.77] | +13.734 [+11.363, +16.456] | - |

`DawidSkeneROVER` had 4.599 points more errors than `OneCoinROVER(labels=3)` [+3.166, +6.801], p = 0.000010. After the Holm correction over the 18 main comparisons (Holm p = 0.000130), the error of `DawidSkeneROVER` is higher.

The Dawid-Skene fit stopped at its limit of 100 rounds without convergence, and no run with more rounds is stored.

The model has one class prior for all items. This part of the data has task sets in which one answer is true for nearly all tasks. Most answers there come from a few workers who almost always give that answer.

The model finds that such a worker carries no information and gives the worker no weight. The majority vote counts these answers, which are mostly right there.

## Data licence and attribution

The licences of all data of this page are in [Data licences](../benchmark.md#data-licences).

The data is CC BY 4.0 (Zenodo record 5574585). The recordings and transcriptions come from LibriSpeech, also CC BY 4.0. The repository holds no copy of the data.

Pavlichenko, N., Stelmakh, I. and Ustalov, D. 2021. CrowdSpeech and VoxDIY: Benchmark Datasets for Crowdsourced Audio Transcription. NeurIPS Datasets and Benchmarks. arXiv:2107.01091. Key `pavlichenko2021` in [Sources](../sources.md).

---
[← Language model samples](llm.md) · [Home](../index.md) · [Aligners →](../aligners.md)
