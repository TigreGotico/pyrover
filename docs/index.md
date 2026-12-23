# pyrover documentation
<!-- agent-hint
covers: the first result with pyrover, and all docs pages in reading order
source: pyrover/rover.py:ROVER, docs/data/public.json
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py "tests/test_examples.py::test_docs_examples[docs/index.md]" -q
see: concepts.md
-->

pyrover combines several outputs for the same input into one: it aligns them into slots, then votes slot by slot.

![WER of ROVER minus WER of the best single recogniser, in points: Common Voice -0.82, FLEURS -0.59, MINDS-14 -0.91, MLS -1.29, mTEDx -0.33, VoxPopuli -0.87.](img/benchmark.png)

On the Italian part of Common Voice 17, the word error rate (WER) is 3.19 % for the vote of 13 recognisers and 4.01 % for the best single one: a difference of -0.82 points, with a 95 % interval of [-0.94, -0.70]. The [benchmark](benchmark.md) has the method and the limits. A vote can also lose, when the sources make the same errors: see [shared errors](shared-errors.md).

`docs/img/plot_results.py` makes the figure from `docs/data/public.json`.

## Quickstart

pyrover needs Python 3.11 or later and has no dependencies. It is not on PyPI, so install it from a clone, into an active virtual environment:

```bash
git clone https://github.com/TigreGotico/pyrover
uv pip install ./pyrover
```

Give `ROVER` the outputs as strings:

```python
from pyrover import ROVER

result = ROVER().combine(["turn on the light please", "turn on a light", "turn the light"])
print(result.text)
print(result.network.pretty())
```

```text
turn on the light
turn on the light please
turn on a   light *
turn *  the light *
```

The first line is the output. The other lines are the aligned sources: one row for each source, one column for each slot, and `*` where a source has no word. In each slot, the word or the gap with the most votes wins.

`ROVER()(sources)` gives the text alone.

- For files, with no Python code: [Command line](cli.md).
- To read and write CTM and other files in Python: [Readers and joins](io.md).
- For a word that you do not know: the [glossary](concepts.md#glossary).
- For a name of the package: the [API reference](api.md).

## Which class to start with

For the outputs of speech recognisers. A development set is a set of utterances with correct transcripts (references) that you use to choose settings. Keep it apart from the utterances that measure the final result.

| What you have | Start with | Reason |
| :--- | :--- | :--- |
| Three or more outputs, and no confidences or no development set | [`ROVER`](algorithms/ROVER.md) | It needs no setting. In the [benchmark](benchmark.md), no other class is better than `ROVER()` on all six sets |
| Three or more outputs, confidences that are close to probabilities, and a development set | [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md), with `alpha` and `null_conf` chosen by [`tune.select`](tune.md) | It reads the confidences. With informative confidences, and with `alpha` and `null_conf` chosen on a development set, its WER is below that of `ROVER` in all 15 [simulated cases](shared-errors.md#all-classes), and each 95 % interval excludes 0. These cases do not test the default values, and no public set tests the class, so measure it on your data |
| Confidences on another scale, and a development set | [`Calibrate`](calibration.md), then `MaxConfidenceROVER` | The class reads a confidence as a probability |
| A development set, no confidences | [`tune.select`](tune.md) | It chooses the sources, their number and the parameters |
| Two outputs, no confidences | A third output | With two sources of equal weight, each difference is a tie, and `ROVER` returns the first source |

## Pages

The rows are in reading order.

### Start here

| Page | What you get there |
| :--- | :--- |
| [Concepts](concepts.md) | The words that all pages use, with one example from the sources to the output |
| [Command line](cli.md) | `pyrover combine`, `score`, `inspect`, `diagnose` and `tune` on files |
| [Readers and joins](io.md) | Segment files, Vosk JSON, word lists, CTM and RTTM files, hOCR and ALTO text, and `union_segments`, `join_segments` and `cut` |

### Classes by family

**Start with `ROVER`, the first row.** The table [above](#which-class-to-start-with) tells when another class is better. `pyrover.catalogue()` holds the same groups, and `pyrover classes` prints them.

"Needs" names what the class cannot work without. A class with no needs takes plain strings. Some classes also take what a fit learns as an argument, for example the `accuracies` of `BayesROVER`.

| Need | What the class cannot work without |
| :--- | :--- |
| `confidences` | a confidence on each token |
| `times` | a start and an end on each token |
| `nbest` | N-best lists as sources |
| `intervals` | labelled intervals as sources |
| `weights` | one weight for each source |
| `system_weights` | the system weights, alpha and null_conf |
| `classes` | a definition of the token classes |
| `lm` | a language model |
| `embed` | an embedding function |
| `scorer` | a function that scores the candidates |
| `fit` | a fit on items with references |
| `fit-unlabelled` | a fit on items without references |
| `reference` | the reference of each item |
| `words` | the words of each item, one for each label |

#### Vote on words

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [ROVER](algorithms/ROVER.md) | The frequency vote: the base class and its parameters | — |
| [SCTKROVER](algorithms/SCTKROVER.md) | The methods of the SCTK `rover` program | — |
| [WeightedROVER](algorithms/WeightedROVER.md) | The frequency vote with source weights | `weights` |
| [MinRiskROVER](algorithms/MinRiskROVER.md) | The candidate with the lowest expected edit distance to the others | — |
| [CrowdKitROVER](algorithms/CrowdKitROVER.md) | The ROVER of Crowd-Kit, with weights and minimum risk | — |
| [SplitMergeROVER](algorithms/SplitMergeROVER.md) | The Crowd-Kit vote with a repair of split and merged words | — |
| [LVROVER](algorithms/LVROVER.md) | A vote on the token count, positional alignment and a vote with a lexicon check | — |

#### Vote on another alignment

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [StarROVER](algorithms/StarROVER.md) | Centre-star alignment: each source is aligned to the most central source | — |
| [IterativeROVER](algorithms/IterativeROVER.md) | A base alignment, refined by the realignment of each source with the others | — |
| [POAROVER](algorithms/POAROVER.md) | Partial order alignment and the heaviest-link consensus path | — |
| [TimeROVER](algorithms/TimeROVER.md) | Alignment by word times, as in `rover -T` | `times` |

#### Vote with confidences, scores or time frames

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [AvgConfidenceROVER](algorithms/AvgConfidenceROVER.md) | Vote share and average confidence | `confidences` |
| [MaxConfidenceROVER](algorithms/MaxConfidenceROVER.md) | Vote share and maximum confidence | `confidences` |
| [SystemWeightedConfidenceROVER](algorithms/SystemWeightedConfidenceROVER.md) | Vote share and confidences with one weight for each system | `confidences`, `system_weights` |
| [FrameROVER](algorithms/FrameROVER.md) | No alignment: the cheapest path through the timed words of all sources, by the vote in each time frame | `times` |
| [AcousticROVER](algorithms/AcousticROVER.md) | Vote share and an outside score of each candidate, such as a forced-alignment likelihood | `scorer` |

#### Networks, N-best lists and language models

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [ConfusionNetworkCombination](algorithms/ConfusionNetworkCombination.md) | Alignment of confusion networks and a vote on the summed posteriors | — |
| [MaxPosteriorCombination](algorithms/MaxPosteriorCombination.md) | Alignment of confusion networks. The word with the largest single posterior wins | — |
| [NBestROVER](algorithms/NBestROVER.md) | All hypotheses of N-best lists vote, with posterior weights | `nbest` |
| [MBRDecoding](algorithms/MBRDecoding.md) | A loop of alignment and vote that lowers the expected edit distance to the sources. The output can be in no source | — |
| [LMROVER](algorithms/LMROVER.md) | An n-gram model chooses among the tied words, and the ARPA format | `lm` |
| [LMNetworkROVER](algorithms/LMNetworkROVER.md) | An n-gram model chooses on the whole network. The vote counts only break its ties | `lm` |
| [LMSearchROVER](algorithms/LMSearchROVER.md) | The votes and an n-gram model score each path together | `lm` |
| [OracleROVER](algorithms/OracleROVER.md) | The path through the network with the fewest errors against a reference: a bound | `reference` |

#### Learn how good each source is

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [BayesROVER](algorithms/BayesROVER.md) | One accuracy for each source, counted on a development set with references | `fit` |
| [ClassAwareROVER](algorithms/ClassAwareROVER.md) | One accuracy for each source and class of word, counted on a development set | `classes`, `fit` |
| [NaiveBayesROVER](algorithms/NaiveBayesROVER.md) | The vote of Boschetti et al. for OCR: P(key of each source given the true key), counted on items with a reference | `fit` |
| [IROVER](algorithms/IROVER.md) | A classifier, trained against references, chooses the candidate of each slot | `fit` |
| [AgreementROVER](algorithms/AgreementROVER.md) | Accuracies counted against the consensus of the sources, with no references | `fit-unlabelled` |
| [OneCoinROVER](algorithms/OneCoinROVER.md) | One accuracy for each source, learned by EM with no references, and its limit with sources that share errors | `fit-unlabelled` |
| [DawidSkeneROVER](algorithms/DawidSkeneROVER.md) | One full table of error rates for each source, learned by EM with no references, for a small set of labels | `fit-unlabelled` |

#### Label sequences

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [LabelROVER](algorithms/LabelROVER.md) | Majority vote of aligned label sequences | — |
| [TotPrecisionROVER](algorithms/TotPrecisionROVER.md) | Each source votes with its accuracy | `fit` |
| [TagPrecisionROVER](algorithms/TagPrecisionROVER.md) | Each source votes with its precision on the tag that it proposes | `fit` |
| [PrecisionRecallROVER](algorithms/PrecisionRecallROVER.md) | The precision for the proposed tag, and 1 minus the recall for each other candidate | `fit` |
| [TagPairROVER](algorithms/TagPairROVER.md) | Each pair of sources votes with the probability of each tag given the two tags. A tag that no source proposed can win | `fit` |
| [WPDVROVER](algorithms/WPDVROVER.md) | The probability of each tag given each subset of the source tags, weighted by the size of the subset | `fit` |
| [WPDVWordROVER](algorithms/WPDVWordROVER.md) | The vote of `WPDVROVER` with the word as one more feature | `fit`, `words` |
| [WPDVContextROVER](algorithms/WPDVContextROVER.md) | The vote of `WPDVROVER` with the tags of the previous and of the next token as two more features | `fit` |
| [MemoryBasedROVER](algorithms/MemoryBasedROVER.md) | The most frequent reference tag of the training tokens whose source tags are the most like those of the token | `fit` |

#### Characters

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [CharROVER](algorithms/CharROVER.md) | ROVER on characters, for OCR text | — |
| [ISRIVote](algorithms/ISRIVote.md) | The region vote of the ISRI `vote` program on characters | — |
| [CharVote](algorithms/CharVote.md) | A vote on each character position, with no alignment | — |
| [WeightedCharVote](algorithms/WeightedCharVote.md) | The vote on each character position, with points from a ranking of the sources | `fit` |
| [TwoLevelROVER](algorithms/TwoLevelROVER.md) | A word vote, then a character vote in each slot that the word vote leaves open. The paper aligns to the right; the default alignment is original to pyrover | — |

#### Translations

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [ConsensusMT](algorithms/ConsensusMT.md) | Translations reordered to a skeleton, then aligned and voted | — |
| [MultiSkeletonMT](algorithms/MultiSkeletonMT.md) | Every translation is the skeleton once, and the consensus closest to the sources wins | — |

#### Choose one whole source

The output of these classes is one source, not a new word string. `HybridSelect` can also give the output of a vote.

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [MajoritySelect](algorithms/MajoritySelect.md) | The answer that most sources give | — |
| [WeightedSumSelect](algorithms/WeightedSumSelect.md) | The answer with the largest summed weight | — |
| [WeightedAverageSelect](algorithms/WeightedAverageSelect.md) | The answer with the largest mean weight | — |
| [MBRSelect](algorithms/MBRSelect.md) | The source with the lowest expected edit distance to all sources | — |
| [ConfidenceSelect](algorithms/ConfidenceSelect.md) | The source with the highest mean token confidence times weight | `confidences` |
| [WeightedWordVote](algorithms/WeightedWordVote.md) | The whole prediction with the most points, from a ranking of the sources | `fit` |
| [SequenceMajorityVoting](algorithms/SequenceMajorityVoting.md) | The source that is closest to the mean of all sources in an embedding space | `embed` |
| [SequenceMaximumSimilarity](algorithms/SequenceMaximumSimilarity.md) | The source with the largest sum of similarities to the other sources | `embed` |
| [RASA](algorithms/RASA.md) | The mean embedding weighted by the reliability of each source, learned from many items with no references | `embed`, `fit-unlabelled` |
| [HybridSelect](algorithms/HybridSelect.md) | The vote of a `ROVER` when the sources agree, else a choice | — |
| [OracleSelect](algorithms/OracleSelect.md) | The source with the fewest errors against a reference: a bound | `reference` |

#### Labelled intervals

| Class | What you get there | Needs |
| :--- | :--- | :--- |
| [IntervalVote](algorithms/IntervalVote.md) | A vote on labelled intervals of a continuous axis, with labels in one space | `intervals` |
| [DOVER](algorithms/DOVER.md) | The interval vote after a mapping of anonymous labels, as in speaker diarization | `intervals` |
| [MultiAnchorDOVER](algorithms/MultiAnchorDOVER.md) | DOVER with each source once as the anchor, then DOVER on the outputs | `intervals` |
| [GlobalMappingDOVER](algorithms/GlobalMappingDOVER.md) | DOVER with the label mapping of `DOVERLap`: all sources at once | `intervals` |
| [DOVERLap](algorithms/DOVERLap.md) | The mapping of all sources at once, and a vote that keeps several labels in one region | `intervals` |

### Recipes for one kind of token

| Page | What you get there |
| :--- | :--- |
| [OCR](domains/ocr.md) | Characters as tokens, rank weights and hOCR input, with a simulation of four engines |
| [Grapheme-to-phoneme](domains/g2p.md) | Phone strings of several systems, aligned with a phone distance |
| [Language model samples](domains/llm.md) | The vote over sampled outputs of a language model, with weights from token log probabilities |
| [Crowd answers](domains/crowd.md) | `read_crowd` and the classes on CrowdSpeech, with the published baselines |

### Change the alignment and the output

| Page | What you get there |
| :--- | :--- |
| [Aligners](aligners.md) | Six aligners compared on sum-of-pairs, order sensitivity and word error rate |
| [Alignment compared](algorithms/alignment-compared.md) | Progressive, iterative, star and partial order alignment on public speech and simulated sources, with paired intervals |
| [Alignment costs](costs.md) | `ZeroOne`, `CharCost`, `DistanceCost` and `TimeCost`, and when each one helps |
| [DistanceCost](algorithms/DistanceCost.md) | The alignment cost with a distance from the caller |
| [Source order](order.md) | The merge orders, and how to make the output independent of the caller order |
| [Member gaps](gaps.md) | A source that is silent over a long run does not vote there |
| [Output times](times.md) | The rules and the flags for token times |
| [Policies](policies.md) | `Abstain`, `Protect`, `Arbitrate` and `Blend` change decisions after the vote |
| [Chunks](chunks.md) | `Result.chunks` cuts a result into independent results where the sources agree |

### Set the weights and the parameters

| Page | What you get there |
| :--- | :--- |
| [Tune](tune.md) | `tune.select` chooses the sources, their number and the parameters by cross-validation |
| [Calibration](calibration.md) | `Calibrate` maps the confidences of each source to probabilities. `nce` and `ece` measure them |
| [Cross-scoring](cross-scoring.md) | `cross_posteriors` changes a matrix of model scores into source weights |

### Measure

| Page | What you get there |
| :--- | :--- |
| [Metrics](metrics.md) | `edit_counts`, `wer`, `alignment`, `class_counts`, `oracle_wer` and `sum_of_pairs` |
| [Translation edit rate](ter.md) | `ter`, the edit rate with shifts of blocks of words |
| [Confidence intervals](evaluation.md) | Bootstrap intervals for the WER, and the paired bootstrap for two systems |
| [Diagnostics](diagnostics.md) | `agreement`, `error_overlap` and `contested` tell why a combination helps or not |

### Evidence

| Page | What you get there |
| :--- | :--- |
| [Benchmark](benchmark.md) | The classes against the best single recogniser on six public speech sets |
| [Shared errors](shared-errors.md) | When a vote loses to the best single source, on simulated sources that make the same errors |
| [Performance](performance.md) | Speed and memory, and how to measure them |
| [Robustness](robustness.md) | The fuzz of the network invariants, its inputs and its result |

### Reference

| Page | What you get there |
| :--- | :--- |
| [API reference](api.md) | Each public name, with one line and a link to its page |
| [Architecture contract](contract.md) | The data model, the stage protocols and the fixed rules |
| [Sources](sources.md) | The papers and programs that the algorithm pages cite |
