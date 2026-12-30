# Benchmark on public speech

**In short.** This page tests whether voting beats the best single speech recogniser on real recordings. On six public Italian sets, `ROVER()` made fewer word errors than the best single system. You do not need this page to use ROVER.

New to this? Read [Did it help?](guide/measuring.md) first.

The main facts:

- On Common Voice, 4.01 of 100 words are wrong with the best single system, and 3.19 with the vote of 13 systems.
- Of these six comparisons of `ROVER()` with the best single system, only the one on Common Voice was fixed in advance. The other five are exploratory.
- The data is Italian speech. Other languages and other kinds of input can behave differently.

## Common tasks

- I want the main table: [result](#result).
- I want to know which class to prefer: [classes against ROVER](#classes-against-rover).
- I want the comparisons that were fixed in advance: [planned comparisons](#planned-comparisons).
- I want to know how the test was done: [method](#method).
- I want to know what the numbers do not show: [limits](#limits).
- I want the licences of the data: [data licences](#data-licences).
- I want to run it on my own systems: [reproduce](#reproduce).

## The question

Six public Italian speech sets, 13 speech recognisers and the classes of pyrover in [All classes](#all-classes). The question: is a vote better than the best single recogniser?

On all six sets, `ROVER()` has a lower word error rate (WER) than the best single system. On Common Voice, the WER is 3.19 % against 4.01 %.

![WER of ROVER minus WER of the best single recogniser, in points: Common Voice -0.82, FLEURS -0.59, MINDS-14 -0.91, MLS -1.29, mTEDx -0.33, VoxPopuli -0.87.](img/benchmark.png)

## Result

| Set | Best single system | WER | Sources | `ROVER` WER | Difference, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | `parakeet-ultra` | 4.01 | 13 | 3.19 | -0.82 [-0.94, -0.70] |
| FLEURS | `voxtral-mini-3b` | 2.12 | 5 | 1.53 | -0.59 [-0.85, -0.34] |
| MINDS-14 | `rumble-2-flash` | 11.06 | 3 | 10.15 | -0.91 [-1.31, -0.52] |
| MLS | `whisper-distil-it` | 10.26 | 9 | 8.97 | -1.29 [-1.95, -0.75] |
| mTEDx | `whisper-large-v3` | 9.39 | 3 | 9.05 | -0.33 [-0.48, -0.11] |
| VoxPopuli | `canary-1b-v2` | 16.30 | 3 | 15.43 | -0.87 [-1.51, -0.24] |

WER in percent, differences in points, on the test part of each set. "Sources" is the number of systems that vote.

**The main comparison of this benchmark is the first row.** It was fixed before the first score. Common Voice is the only set with thousands of speakers.

All other numbers on this page are exploratory, except these:

- [Planned comparisons](#planned-comparisons) has all 18 main comparisons of the planned runs.
- [Accuracies learned for each source](#accuracies-learned-for-each-source) has one more, outside them.

The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks. The intervals of FLEURS, MINDS-14 and VoxPopuli can be too narrow, because their units are not speakers.

## Planned comparisons

The planned runs have 18 main comparisons. They get one Holm correction together, at 0.05. `bench/main_comparisons.py` applies it to the result files in `docs/data`.

How to read the table:

- A negative difference is in favour of the class.
- The simulated rows show the order of the classes under errors of a known form, not the size of a gain on real data.

### What the p values mean

The p value is from a two-sided sign-flip test on the differences of the groups. It is exact for 20 groups or fewer, and else it has 100,000 random flips.

Of the p values, 9 are the smallest that the test can give: 5 are 2 / 2^20 (the exact test), and 4 are 1 / 100,001 (random flips). A p value at this limit does not measure the size of the difference, so these two values do not rank the evidence.

### The 18 comparisons

| Class | Against | Data | Difference in points, 95 % interval | p | Holm p | Decision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LMROVER` | `ROVER()` | CrowdSpeech | -0.257 [-0.336, -0.182] | 0.000010 | 0.000130 | lower error |
| `LMNetworkROVER` | `ROVER()` | CrowdSpeech | +18.908 [+18.369, +19.448] | 0.000010 | 0.000130 | higher error |
| `LMSearchROVER` | `ROVER()` | CrowdSpeech | -0.429 [-0.526, -0.335] | 0.000010 | 0.000130 | lower error |
| `MBRDecoding` | `ROVER()` | Common Voice 17 | -0.009 [-0.037, +0.017] | 0.566544 | 1.000000 | no difference shown |
| `WeightedWordVote` | `MajoritySelect` | Common Voice 17 | +0.082 [+0.027, +0.137] | 0.003700 | 0.029663 | higher error |
| `CharVote` | `CharROVER()` | simulated data | +0.171 [+0.134, +0.213] | 0.000002 | 0.000034 | higher error |
| `WeightedCharVote` | `CharVote()` | simulated data | +0.516 [+0.477, +0.551] | 0.000002 | 0.000034 | higher error |
| `IntervalVote` | the best source | simulated data | -17.362 [-18.165, -16.583] | 0.000002 | 0.000034 | lower error |
| `SCTKROVER` | `AvgConfidenceROVER()` | simulated data | -0.024 [-0.036, -0.012] | 0.003296 | 0.029663 | lower error |
| `ConfidenceSelect` | the best source | simulated data | -2.361 [-2.526, -2.194] | 0.000002 | 0.000034 | lower error |
| `MaxPosteriorCombination` | `ConfusionNetworkCombination()` | simulated data | +7.269 [+7.140, +7.402] | 0.000002 | 0.000034 | higher error |
| `MemoryBasedROVER` | `WPDVROVER()` | UD English-EWT tags | +0.150 [+0.021, +0.281] | 0.032270 | 0.225888 | no difference shown |
| `WPDVWordROVER` | `WPDVROVER()` | UD English-EWT tags | +0.025 [+0.000, +0.057] | 0.250027 | 1.000000 | no difference shown |
| `WPDVContextROVER` | `WPDVROVER()` | UD English-EWT tags | +0.033 [-0.043, +0.116] | 0.544615 | 1.000000 | no difference shown |
| `DawidSkeneROVER` | `OneCoinROVER(labels=3)` | NetEaseCrowd labels | +4.599 [+3.166, +6.801] | 0.000010 | 0.000130 | higher error |
| `MultiAnchorDOVER` | `DOVER()` | AMI meetings | +0.060 [+0.005, +0.127] | 0.109375 | 0.586794 | no difference shown |
| `GlobalMappingDOVER` | `DOVER()` | AMI meetings | +0.000 [+0.000, +0.000] | 1.000000 | 1.000000 | no difference shown |
| `NBestROVER` | the first hypothesis | HyPoradise WSJ lists | +0.071 [+0.000, +0.148] | 0.097799 | 0.586794 | no difference shown |

### What a reader may conclude

The list is in the order of the table:

- On CrowdSpeech, `LMROVER` has a lower error than `ROVER()`.
- On CrowdSpeech, `LMNetworkROVER` has a higher error than `ROVER()`.
- On CrowdSpeech, `LMSearchROVER` has a lower error than `ROVER()`.
- On Common Voice 17, no difference between `MBRDecoding` and `ROVER()` is shown.
- On Common Voice 17, `WeightedWordVote` has a higher error than `MajoritySelect`.
- On simulated data, `CharVote` has a higher error than `CharROVER()`; the form of the errors favours `CharROVER`, and the size of the difference says nothing about real data.
- On simulated data, `WeightedCharVote` has a higher error than `CharVote()`; the form of the errors favours a class that aligns, which neither of the two does, and the size of the difference says nothing about real data.
- On simulated data, `IntervalVote` has a lower error than the best source; the construction favours the vote, and the size of the difference says nothing about real data.
- On simulated data, `SCTKROVER` has a lower error than `AvgConfidenceROVER()`; the confidences come from the truth, and the chosen `alpha` is at an edge of its grid for most seeds, and the size of the difference says nothing about real data.
- On simulated data, `ConfidenceSelect` has a lower error than the best source; the construction favours the class, and the size of the difference says nothing about real data.
- On simulated data, `MaxPosteriorCombination` has a higher error than `ConfusionNetworkCombination()`; the form of the posteriors is a choice of this study, and the size of the difference says nothing about real data.
- On UD English-EWT tags, no difference between `MemoryBasedROVER` and `WPDVROVER()` is shown.
- On UD English-EWT tags, no difference between `WPDVWordROVER` and `WPDVROVER()` is shown.
- On UD English-EWT tags, no difference between `WPDVContextROVER` and `WPDVROVER()` is shown.
- On NetEaseCrowd labels, `DawidSkeneROVER` has a higher error than `OneCoinROVER(labels=3)`; the data has task sets with one dominant answer, and the model has one class prior for all items.
- On AMI meetings, no difference between `MultiAnchorDOVER` and `DOVER()` is shown.
- On AMI meetings, no difference between `GlobalMappingDOVER` and `DOVER()` is shown.
- On HyPoradise WSJ lists, no difference between `NBestROVER` and the first hypothesis is shown; the lists are from one recogniser.

![Differences of the 18 main comparisons in points: 5 intervals are below 0, 8 are above 0, and the others touch or hold 0. The decision comes from the test and not from the interval.](img/main-comparisons.png)

`docs/img/plot_results.py` makes this figure from the result files.

## Method

### How the test was done

1. **Split.** The speakers of each set, or the units below, are put in the order of the SHA-256 of their name. The first half is the development part, and the rest is the test part.
2. **Rank.** The systems are ranked by their WER on the development part. "Best single system" is the first of that rank.
3. **Combine.** Each class combines the first 3, 5, 7, 9, 11 or 13 systems of the rank, best first. The development part chooses the number.
4. **Score.** The test part gives the numbers of this page, except where a table says "development part".
5. **Intervals.** They come from 10,000 bootstrap samples of speakers, sessions, talks, calls or utterances. See [confidence intervals](evaluation.md).

Two classes have a special case in step 3. For `WeightedWordVote` the number starts at 5, because with 3 sources it gives the text of the best one. `WeightedWordVote` and `WeightedCharVote` also learn their ranking on the development part.

The classes that learn an accuracy have one more setting that the development part chooses: see [the rules](#rules-of-this-comparison). No other setting is tuned.

### What the units are

Common Voice and MLS name the speakers, so no speaker name is in both parts. The other sets give no speaker names here, and a speaker can be in both parts. Their unit is:

- VoxPopuli: a session
- mTEDx: a talk
- MINDS-14: a call
- FLEURS: an utterance.

| Set | Dev groups | Dev utterances | Dev words | Test groups | Test utterances | Test words |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 1,903 | 7,591 | 74,368 | 1,904 | 7,564 | 74,573 |
| FLEURS | 432 | 432 | 10,239 | 433 | 433 | 10,462 |
| MINDS-14 | 339 | 344 | 7,264 | 339 | 352 | 6,600 |
| MLS | 5 | 584 | 18,477 | 5 | 678 | 22,377 |
| mTEDx | 4 | 504 | 9,383 | 4 | 488 | 8,993 |
| VoxPopuli | 84 | 573 | 18,375 | 85 | 596 | 17,953 |

### How the text is cleaned

References and outputs get the same cleaning. The library [text2spoken](https://pypi.org/project/text2spoken/) writes numbers and dates as words. Then the text is in lower case and without punctuation, and number words such as "venti tre" are joined.

The licences of all data are in [Data licences](#data-licences).

### The systems

The 13 systems come from 12 public models. The two `fastconformer` systems are the two decoders (CTC and RNN-T) of one model.

| System | Model | Licence |
| :--- | :--- | :--- |
| `canary-1b-v2` | `nvidia/canary-1b-v2` | CC BY 4.0 |
| `fastconformer-it-ctc` | `nvidia/stt_it_fastconformer_hybrid_large_pc` | CC BY 4.0 |
| `fastconformer-it-rnnt` | `nvidia/stt_it_fastconformer_hybrid_large_pc` | CC BY 4.0 |
| `parakeet-tdt-v3` | `nvidia/parakeet-tdt-0.6b-v3` | CC BY 4.0 |
| `parakeet-ultra` | `moondream/parakeet-ultra` | CC BY 4.0 |
| `qwen3-asr-0.6b` | `Qwen/Qwen3-ASR-0.6B` | Apache 2.0 |
| `qwen3-asr-1.7b` | `Qwen/Qwen3-ASR-1.7B` | Apache 2.0 |
| `rumble-2-flash` | `Reson8/Rumble-2-Flash` | Apache 2.0 |
| `vosk-it-0.22` | `vosk-model-it-0.22` | Apache 2.0 |
| `voxtral-mini-3b` | `mistralai/Voxtral-Mini-3B-2507` | Apache 2.0 |
| `whisper-distil-it` | `bofenghuang/whisper-large-v3-distil-it-v0.2` | MIT |
| `whisper-large-v3` | `openai/whisper-large-v3` | Apache 2.0 |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | MIT |

The Vosk model is on the model page of alphacephei.com. All other models are on Hugging Face, and the licence is the one of the model card.

Other systems had outputs too. They are left out because their origin or licence was not checked, or because one repeats text without end. The outputs of one other system are not published.

## All classes

Difference to the best single system, in WER points. Below 0 is better than the best single system.

![Difference to the best single system. 9 of 18 classes have a 95 % interval below 0 on all six sets. Only CharVote has an interval above 0. On MINDS-14 and VoxPopuli the estimate of LVROVER is above 0, and both intervals hold 0.](img/benchmark-best.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Class | Common Voice 17 | FLEURS | MINDS-14 | MLS | mTEDx | VoxPopuli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AgreementROVER` | -0.81 | -0.61 | -0.91 | -1.03 | -0.33 | -0.87 |
| `BayesROVER` | -0.81 | -0.57 | -0.91 | -1.27 | -0.33 | -0.87 |
| `ClassAwareROVER` | -0.76 | -0.57 | -1.06 | -1.22 | -0.34 | -0.77 |
| `ConfusionNetworkCombination` | -0.83 | -0.59 | -0.91 | -1.30 | -0.32 | -0.87 |
| `CrowdKitROVER` | -0.71 | -0.64 | -0.98 | -1.35 | -0.49 | -0.50 |
| `OneCoinROVER` | -0.81 | -0.61 | -0.91 | -1.03 | -0.33 | -0.58 |
| `HybridSelect` | -0.82 | -0.59 | -0.91 | -1.29 | -0.33 | -0.87 |
| `LVROVER` | -0.73 | -0.54 | +0.05 | -0.82 | -0.50 | +0.11 |
| `MBRSelect` | -0.82 | -0.57 | -1.09 | -1.06 | -0.31 | -0.45 |
| `MajoritySelect` | -0.73 | -0.50 | -0.36 | -0.11 | -0.33 | -0.12 |
| `MinRiskROVER` | -0.71 | -0.60 | -0.95 | -1.26 | -0.29 | -0.65 |
| `ROVER` | -0.82 | -0.59 | -0.91 | -1.29 | -0.33 | -0.87 |
| `SplitMergeROVER` | -0.71 | -0.62 | -0.98 | -1.28 | -0.50 | -0.52 |
| `WeightedROVER` | -0.81 | -0.57 | -0.91 | -1.27 | -0.33 | -0.87 |
| `MBRDecoding` | -0.83 | -0.59 | -0.91 | -1.30 | -0.61 | -1.16 |
| `CharVote` | +0.23 | +0.69 | +6.18 | +3.39 | +2.24 | +11.61 |
| `WeightedWordVote` | -0.65 | -0.47 | -0.42 | -0.22 | -0.41 | -0.28 |
| `WeightedCharVote` | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |

- `HybridSelect` is almost the same test as `ROVER`. It gives the vote when the mean agreement is at least 0.5. Its difference to `ROVER()` is +0.00 on all six sets.
- `ConfusionNetworkCombination` gets no posteriors here, so it is also close to `ROVER`. Its difference to `ROVER()` is at most 0.01 point.
- On MINDS-14 and VoxPopuli, `LVROVER` is not better than the best single system. It ran without a lexicon, and it uses only the sources that have the most common length.
- On Common Voice, MINDS-14, MLS and VoxPopuli, `MajoritySelect` gains less than `ROVER`: the 95 % interval of its difference to `ROVER` is above 0. It needs two equal whole texts.
- `MBRDecoding` has a 95 % interval below 0 on all six sets.
- `CharVote` has more errors than the best single system on all six sets, with every interval above 0.
- `WeightedCharVote` chose 3 sources on every set. It gives the text of the best system there, so its difference is 0.
- `WeightedWordVote` has a 95 % interval below 0 on all six sets. It gains less than `ROVER` on Common Voice, MINDS-14 and MLS, and more on mTEDx. FLEURS and VoxPopuli show no difference between the two.
- The outputs have no confidences, so the confidence classes are not here.

The intervals of each class are in `docs/data/public.json`.

## Classes against `ROVER()`

Difference to `ROVER()`, in WER points, on the test part. Each class has the number of sources that the development part chose for it. Below 0 is better than `ROVER()`. Bold: the 95 % interval does not contain 0.

![Difference to ROVER. No class has a 95 % interval below 0 on all six sets, and none has one on Common Voice 17, the largest set. The largest loss in the figure for that set is +0.82 points, of WeightedCharVote.](img/benchmark-rover.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Class | Common Voice 17 | FLEURS | MINDS-14 | MLS | mTEDx | VoxPopuli |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AgreementROVER` | +0.01 | -0.02 | +0.00 | **+0.25** | +0.00 | +0.00 |
| `BayesROVER` | +0.01 | +0.02 | +0.00 | +0.01 | +0.00 | +0.00 |
| `ClassAwareROVER` | **+0.06** | +0.02 | **-0.15** | **+0.06** | -0.01 | +0.10 |
| `ConfusionNetworkCombination` | -0.01 | +0.00 | +0.00 | -0.01 | +0.01 | +0.00 |
| `CrowdKitROVER` | **+0.11** | -0.05 | -0.08 | **-0.07** | **-0.16** | **+0.37** |
| `OneCoinROVER` | +0.01 | -0.02 | +0.00 | **+0.25** | +0.00 | **+0.28** |
| `HybridSelect` | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| `LVROVER` | **+0.09** | +0.05 | **+0.95** | **+0.46** | **-0.17** | **+0.97** |
| `MBRSelect` | -0.00 | +0.02 | **-0.18** | **+0.23** | +0.02 | **+0.42** |
| `MajoritySelect` | **+0.10** | +0.10 | **+0.55** | **+1.18** | +0.00 | **+0.75** |
| `MinRiskROVER` | **+0.11** | -0.01 | -0.05 | **+0.03** | +0.04 | +0.22 |
| `SplitMergeROVER` | **+0.11** | -0.03 | -0.08 | +0.01 | **-0.17** | **+0.35** |
| `WeightedROVER` | +0.01 | +0.02 | +0.00 | +0.02 | +0.00 | +0.00 |
| `MBRDecoding` | -0.01 | +0.00 | +0.00 | -0.01 | **-0.28** | **-0.30** |
| `CharVote` | **+1.05** | **+1.28** | **+7.09** | **+4.68** | **+2.57** | **+12.48** |
| `WeightedWordVote` | **+0.18** | +0.12 | **+0.48** | **+1.06** | **-0.08** | +0.59 |
| `WeightedCharVote` | **+0.82** | **+0.59** | **+0.91** | **+1.29** | **+0.33** | **+0.87** |

These comparisons are exploratory. The table has 102 cells, so some cells can be bold by chance.

- No class is better than `ROVER()` on all sets. On Common Voice, the largest set, no class has a bold value below 0.
- `ClassAwareROVER`, `CrowdKitROVER`, `SplitMergeROVER`, `LVROVER`, `MBRSelect` and `WeightedWordVote` have a bold value below 0 on one or two sets and a bold value above 0 on two or more others.
- `MBRDecoding` has a bold value below 0 on mTEDx and VoxPopuli, and none above 0.
- `CharVote` and `WeightedCharVote` have a bold value above 0 on all six sets.

## Accuracies learned for each source

`BayesROVER` and `ClassAwareROVER` learn from references, and `OneCoinROVER` and `AgreementROVER` do not. The main comparison of this section is `BayesROVER` against `ROVER()` on Common Voice.

| Class | What it learns | From what |
| :--- | :--- | :--- |
| `BayesROVER` | the accuracy of each source | the references of the development part |
| `OneCoinROVER`, `AgreementROVER` | the accuracy of each source | the outputs alone |
| `ClassAwareROVER` | one accuracy for each source and class of word | the references |

### Rules of this comparison

These rules were fixed before the first score:

- `fit` sees the development part only.
- The development WER chooses the number of sources and `labels` (3, 10 or 100).
- For `ClassAwareROVER`, the development WER chooses the number of sources and the shrinkage `k` (1, 10 or 100), with `labels` at 10.

The classes of words are defined in `bench/public.py`:

| Class of word | Words |
| :--- | :--- |
| `number` | a digit, or a word that `text2spoken` writes for an integer from 0 to 1000, for 10^6 or for 10^9 |
| `short` | 3 characters or fewer |
| `other` | all other words |

A word in both `number` and `short` is a `number`.

### The numbers

| Set | Class | Sources | Setting | WER | Difference to `ROVER`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | `AgreementROVER` | 13 | `labels` 3 | 3.20 | +0.01 [-0.00, +0.03] |
| Common Voice 17 | `BayesROVER` | 13 | `labels` 3 | 3.20 | +0.01 [-0.00, +0.02] |
| Common Voice 17 | `ClassAwareROVER` | 13 | `k` 1 | 3.25 | +0.06 [+0.03, +0.09] |
| Common Voice 17 | `OneCoinROVER` | 13 | `labels` 3 | 3.20 | +0.01 [-0.00, +0.03] |
| FLEURS | `AgreementROVER` | 5 | `labels` 3 | 1.51 | -0.02 [-0.09, +0.05] |
| FLEURS | `BayesROVER` | 5 | `labels` 3 | 1.55 | +0.02 [+0.00, +0.05] |
| FLEURS | `ClassAwareROVER` | 3 | `k` 100 | 1.55 | +0.02 [-0.11, +0.15] |
| FLEURS | `OneCoinROVER` | 5 | `labels` 3 | 1.51 | -0.02 [-0.09, +0.05] |
| MINDS-14 | `AgreementROVER` | 3 | `labels` 3 | 10.15 | +0.00 [+0.00, +0.00] |
| MINDS-14 | `BayesROVER` | 3 | `labels` 3 | 10.15 | +0.00 [+0.00, +0.00] |
| MINDS-14 | `ClassAwareROVER` | 3 | `k` 1 | 10.00 | -0.15 [-0.29, -0.03] |
| MINDS-14 | `OneCoinROVER` | 3 | `labels` 3 | 10.15 | +0.00 [+0.00, +0.00] |
| MLS | `AgreementROVER` | 13 | `labels` 10 | 9.23 | +0.25 [+0.14, +0.42] |
| MLS | `BayesROVER` | 9 | `labels` 3 | 8.99 | +0.01 [-0.02, +0.07] |
| MLS | `ClassAwareROVER` | 9 | `k` 10 | 9.04 | +0.06 [+0.03, +0.10] |
| MLS | `OneCoinROVER` | 13 | `labels` 10 | 9.23 | +0.25 [+0.14, +0.42] |
| mTEDx | `AgreementROVER` | 3 | `labels` 3 | 9.05 | +0.00 [+0.00, +0.00] |
| mTEDx | `BayesROVER` | 3 | `labels` 3 | 9.05 | +0.00 [+0.00, +0.00] |
| mTEDx | `ClassAwareROVER` | 3 | `k` 1 | 9.04 | -0.01 [-0.05, +0.02] |
| mTEDx | `OneCoinROVER` | 3 | `labels` 3 | 9.05 | +0.00 [+0.00, +0.00] |
| VoxPopuli | `AgreementROVER` | 3 | `labels` 3 | 15.43 | +0.00 [+0.00, +0.00] |
| VoxPopuli | `BayesROVER` | 3 | `labels` 3 | 15.43 | +0.00 [+0.00, +0.00] |
| VoxPopuli | `ClassAwareROVER` | 3 | `k` 1 | 15.53 | +0.10 [-0.04, +0.25] |
| VoxPopuli | `OneCoinROVER` | 3 | `labels` 3 | 15.71 | +0.28 [+0.11, +0.48] |

### What the numbers show

Use `ROVER()` with a chosen number of sources for systems like these. The learned classes are for sources whose accuracies differ much more. The accuracies that `BayesROVER` learns for the voting sources differ by less than 0.06, so its rows do not test that case.

- No interval of `BayesROVER`, `OneCoinROVER` or `AgreementROVER` is below 0.
- On the development part, `BayesROVER` is within 0.05 points of `ROVER()` for each number of sources and each value of `labels`.
- `AgreementROVER` and `OneCoinROVER` choose the same setting on all six sets, and have the same WER on five of them. On VoxPopuli, `AgreementROVER` has the WER of `ROVER()` and `OneCoinROVER` is worse (+0.28). On MLS both are worse (+0.25).
- `ClassAwareROVER` has an interval below 0 on one set only, MINDS-14 (-0.15 [-0.29, -0.03]). It has an interval above 0 on Common Voice 17 (+0.06) and on MLS (+0.06). The other three intervals contain 0.

For `ClassAwareROVER`, there is no gain on the largest set. On MINDS-14 the development part chose `k` 1, and the set has 3 sources that vote.

### Why the learned accuracies change little

The word accuracies that `BayesROVER` learns for the sources that vote differ by less than 0.06 on each set. On Common Voice, all 13 systems vote, and their accuracies are 0.90 to 0.96. With such accuracies, two sources that agree always win against a third one. The accuracies decide only ties and close votes.

Across all 13 systems the development WER spans widely:

| Set | Lowest | Highest |
| :--- | ---: | ---: |
| FLEURS | 2.1 | 9.0 |
| MINDS-14 | 10.9 | 23.8 |
| MLS | 8.6 | 18.3 |
| VoxPopuli | 12.4 | 28.3 |

`ROVER()` gets the sources in the order of their development WER, and a tie goes to the first source. Thus it uses a part of the same knowledge.

`OneCoinROVER` trusts sources that share their errors, and the section on shared errors shows that these systems do. This can explain its two losses, but this page does not test it.

## More sources are not always better

WER of `ROVER()` on the development part, by the number of systems. The systems join in the order of their WER.

![WER of ROVER by the number of systems, on the development part, without intervals. The lowest value is at 13 systems on Common Voice 17, 5 systems on FLEURS, 3 systems on MINDS-14, 9 systems on MLS, 3 systems on mTEDx and 3 systems on VoxPopuli.](img/benchmark-sources.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Best single | 3 | 5 | 7 | 9 | 11 | 13 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3.95 | 3.77 | 3.49 | 3.29 | 3.29 | 3.30 | 3.24 |
| FLEURS | 2.06 | 1.66 | 1.58 | 1.64 | 1.71 | 1.73 | 1.71 |
| MINDS-14 | 10.94 | 10.30 | 10.88 | 10.99 | 11.01 | 11.04 | 10.60 |
| MLS | 8.65 | 8.49 | 7.56 | 7.47 | 7.23 | 7.33 | 7.25 |
| mTEDx | 6.64 | 6.22 | 6.31 | 6.28 | 6.30 | 6.45 | 6.39 |
| VoxPopuli | 12.41 | 11.76 | 11.87 | 12.03 | 12.10 | 12.56 | 12.73 |

Choose the number of sources on a development set.

- On VoxPopuli, the value for 11 and 13 systems is above that of the best single system. On MINDS-14, the same is true for 7, 9 and 11 systems.
- Weights of 1 - WER do not change this: `WeightedROVER` has 12.71 % with 13 systems on VoxPopuli, against 12.73 % for `ROVER`.
- These are point estimates on the development part, and `docs/data/public.json` has no interval for them.

## Shared errors

A vote removes errors that the sources do not share. Real systems share many errors. The table gives the median over the 78 pairs of systems. It comes from `error_overlap` (see [diagnostics](diagnostics.md)).

![Two systems that get the same word wrong give the same wrong output in 52 to 75 % of the cases. They are wrong together 5.3 to 14.0 times more often than independent systems.](img/benchmark-shared.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Same wrong output, % | Joint errors against chance |
| :--- | ---: | ---: |
| Common Voice 17 | 52 | 11.4 |
| FLEURS | 58 | 14.0 |
| MINDS-14 | 73 | 6.5 |
| MLS | 61 | 5.3 |
| mTEDx | 75 | 8.7 |
| VoxPopuli | 74 | 6.2 |

- "Same wrong output": both systems get a reference word wrong. The share of these words with the same wrong word, or with the word missing in both.
- "Joint errors against chance": how many times more often both systems are wrong than two independent systems with the same error rates.

## Order of the sources

`ROVER()` aligns the sources one by one, so their order can change the output. The columns compare the best-first order with 10 random orders, and the same for `order="centroid"`. "Texts that change" is the share of the utterances whose text changes in at least one of the 10 orders.

![A random order of the sources changes the WER by at most 0.37 points, and it changes the text in 5.1 to 34.7 % of the utterances. With centroid order no text changes.](img/benchmark-order.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Best first | 10 random orders | Texts that change, % | `centroid` | Texts that change, % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3.19 | 3.20 to 3.23 | 5.1 | 3.18 | 0.0 |
| FLEURS | 1.53 | 1.45 to 1.55 | 6.5 | 1.56 | 0.0 |
| MINDS-14 | 10.15 | 10.02 to 10.17 | 13.9 | 10.06 | 0.0 |
| MLS | 8.97 | 8.92 to 9.01 | 32.7 | 8.98 | 0.0 |
| mTEDx | 9.05 | 9.02 to 9.12 | 9.0 | 8.98 | 0.0 |
| VoxPopuli | 15.43 | 15.64 to 15.80 | 34.7 | 15.62 | 0.0 |

The WER changes by 0.4 points at most, but the text changes in up to 35 % of the utterances. With `order="centroid"`, the text did not change in any of the orders. See [source order](order.md).

The order also decides the exact ties between candidates: see [ties](order.md#ties).

## Bounds

These choices look at the reference, so no real system can make them. They show how much a better choice can gain with the same sources.

![On every set the best path of the network has the lowest WER, 0.86 to 5.42 points below ROVER. The best source of each utterance is between the two.](img/benchmark-bounds.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Sources | `ROVER` | Best source of each utterance | Best path of the network |
| :--- | ---: | ---: | ---: | ---: |
| Common Voice 17 | 13 | 3.19 | 1.43 | 1.11 |
| FLEURS | 5 | 1.53 | 0.83 | 0.67 |
| MINDS-14 | 3 | 10.15 | 8.70 | 7.67 |
| MLS | 9 | 8.97 | 6.42 | 3.56 |
| mTEDx | 3 | 9.05 | 7.88 | 7.45 |
| VoxPopuli | 3 | 15.43 | 13.59 | 12.32 |

## Limits

- The language is Italian and the domain is speech. Another language or another kind of source can behave differently.
- The references have their own errors and conventions. In mTEDx, some references name the speaker in brackets. Each system gets these errors, so the differences are safer than the absolute numbers.
- Some systems can have seen parts of these public sets in training. This was not checked.

## Tags and speaker labels

The label classes and the speaker classes have a measurement on public data that is not Italian speech.

### Tags

The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task (HIT-SCIR-18, LATTICE-18, CEA-LIST, TurkuNLP-18, SLT-Interactions) for UD English-EWT 2.2 (CC BY-SA 4.0).

The test part has 11,964 tokens in 158 documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points. The best tagger is HIT-SCIR-18, the one with the lowest error on the first half.

[Run on real tags](algorithms/WPDVROVER.md#run-on-real-tags) has all classes.

### Speakers

The data are three diarization outputs (VB, SC, RPN) for the 16 meetings of the AMI test set, with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group.

The error rate is the diarization error in percent against the full reference (9.4 hours of speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README of dover-lap, so its choice has seen the test set.

[Run on AMI](algorithms/DOVER.md#run-on-ami) has all classes.

### Result of the two runs

The five main comparisons of these two runs are in [Planned comparisons](#planned-comparisons). No class of the five has fewer errors than its comparator. This is not proof of equality. All other rows of the two runs are exploratory.

## Data licences

pyrover publishes error counts and error rates that were measured on these data. It publishes no audio, transcript, label or system output of them. The examples in the documentation and the tests use invented data or worked examples of the cited papers.

| Data | Part used | Licence | Publisher |
| :--- | :--- | :--- | :--- |
| Common Voice 17, Italian | test | CC0 1.0 (the Common Voice terms; no page for version 17 was read) | [Mozilla terms](https://raw.githubusercontent.com/mozilla/legal-docs/prod/en/common_voice_terms.md) |
| FLEURS | test | CC BY 4.0 | [google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| MINDS-14 | the only split | CC BY 4.0 | [PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14) |
| MLS | test | CC BY 4.0 | [OpenSLR 94](https://www.openslr.org/94/) |
| mTEDx | test | CC BY-NC-ND 4.0 | [OpenSLR 100](https://www.openslr.org/100/) |
| VoxPopuli, transcribed data | test | CC0 | [facebookresearch/voxpopuli](https://github.com/facebookresearch/voxpopuli) |
| CrowdSpeech | dev-clean, dev-other, test-clean, test-other | data CC BY 4.0, code Apache-2.0 | [Zenodo 5574585](https://zenodo.org/records/5574585) |
| LibriSpeech, the source of CrowdSpeech | the recordings and transcriptions of CrowdSpeech | CC BY 4.0 | [OpenSLR 12](https://www.openslr.org/12) |
| LibriSpeech language model | `3-gram.pruned.3e-7` | public domain | [OpenSLR 11](https://www.openslr.org/11/) |
| NetEaseCrowd | part 1 | CC BY-SA 4.0 | [fuxiAIlab/NetEaseCrowd-Dataset](https://github.com/fuxiAIlab/NetEaseCrowd-Dataset) |
| CoNLL 2018 system outputs | English-EWT, five taggers | Licence Universal Dependencies v2.2 | [hdl 11234/1-2885](https://hdl.handle.net/11234/1-2885) |
| UD English-EWT 2.2 | the reference | CC BY-SA 4.0 (annotations and database rights) | [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT) |
| AMI meeting corpus, credit: the AMI project | the 16 meetings of the test set | CC BY 4.0 by the AMI site (the OpenSLR 16 mirror states a non-commercial licence) | [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) |
| dover-lap example outputs | VB, SC, RPN and the reference | MIT for the repository | [desh2608/dover-lap](https://github.com/desh2608/dover-lap) |
| HyPoradise v0 | the WSJ lists | MIT by the data card; the terms of the WSJ text under it are not stated there | [PeacefulData/HyPoradise-v0](https://huggingface.co/datasets/PeacefulData/HyPoradise-v0) |

## Reproduce

The tables cannot be computed again from public files alone, because the outputs of the systems are not in this repository and are not published. You can run the same scripts on the outputs of your own systems, in the format below.

| Script | What it does |
| :--- | :--- |
| `bench/public.py` | It computes `docs/data/public.json` from the references and the outputs of the systems. |
| `bench/report_public.py` | It prints the tables of this page. |
| `bench/report_classes.py` | It prints the tables of the class pages. |
| `bench/main_comparisons.py` | It applies the Holm correction to the main comparisons of all result files. |
| `docs/img/plot_results.py` | It draws the figures. The plots need matplotlib. |

### Run it

Install pyrover and the version of `text2spoken` that the record names:

```bash
uv pip install -e . text2spoken==0.0.2a268
```

The run needs two folders. All files are tab-separated text.

| File | Columns |
| :--- | :--- |
| `--refs`, `<set>.tsv` | 5 columns: the id first, the reference text fifth |
| `--refs`, `commonvoice-client-ids.tsv` | A header line, then the client id and the file name `<id>.mp3` |
| `--outputs`, `<set>/<system>.hyp` | 4 columns: the id first, the output text fourth |

`--work` keeps each result, so a second start continues the run. A change of the code of pyrover needs an empty work folder.

```bash
python bench/public.py --refs REFS --outputs OUTPUTS --work WORK --jobs 2
```

`--dry` runs a script on invented data.

### Add four classes to a stored result

`--add` computes only `MBRDecoding`, `CharVote`, `WeightedWordVote` and `WeightedCharVote`, and it keeps every stored number. It also writes the two main comparisons on Common Voice: `MBRDecoding` against `ROVER()`, and `WeightedWordVote` against `MajoritySelect`.

It stops in these cases:

- The installed `text2spoken` has another version than the record.
- The data does not give the stored split, ranking, WER of each system on both parts, or test WER of `ROVER` and `MajoritySelect`.

## Sources

| Set | Key |
| :--- | :--- |
| Common Voice 17, test | `ardila2020` |
| FLEURS, test | `conneau2022` |
| MINDS-14, the only split | `gerz2021` |
| MLS, test | `pratap2020` |
| mTEDx, test | `salesky2021` |
| VoxPopuli, test | `wang2021` |

See [sources](sources.md). The method of the intervals is `bisani2004`.

---
[← Diagnostics](diagnostics.md) · [Home](index.md) · [Shared errors →](shared-errors.md)
