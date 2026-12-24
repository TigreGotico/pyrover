# pyrover documentation
<!-- agent-hint
covers: the first result with pyrover, and all docs pages in reading order
source: pyrover/rover.py:ROVER, docs/data/public.json
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py "tests/test_examples.py::test_docs_examples[docs/index.md]" -q
see: concepts.md
-->

**In short.** pyrover takes several versions of the same text, made by different systems or people, and writes one version that follows most of them. This page lists all the docs. Choose your line below.

## Where to start

- You have never heard of ROVER: read [the ROVER family](variants.md#rover-in-three-steps), then do the [quickstart](quickstart.md).
- You have data and want the best result: [choose a class](choose.md), and read the [recipe](#recipes-for-one-kind-of-token) if your input has one (OCR text, speech sounds, language model samples or crowd answers). Then [tune](tune.md) it, and [measure](measure.md) the result on items that the tuning did not use.
- You know the field and want the exact rules: the [contract](contract.md), the page of [each class](#classes-by-family), the [sources](sources.md), the [benchmark](benchmark.md) and how to [add a part](extend.md).

## What a vote does

pyrover combines several outputs for the same input into one: it aligns them into slots, then votes slot by slot.

The error of one source alone and of the combination, on public data (only the last row was fixed as a comparison before the first score, and the other three are exploratory):

| What was combined | Language | One source alone | Combined | Class |
| :--- | :--- | ---: | ---: | :--- |
| Transcripts of the same recording by crowd workers | English | 19.00 % word errors (average transcript) | 7.52 % | [`ROVER`](domains/crowd.md#results) |
| Part-of-speech tags of 5 taggers | English | 3.16 % wrong tags (best tagger) | 2.77 % | [`LabelROVER`](algorithms/LabelROVER.md) |
| Who spoke when in 16 meetings, 3 systems | English | 21.50 % diarization error (best system) | 19.84 % | [`DOVERLap`](algorithms/DOVER.md#run-on-ami) |
| 13 speech recognisers | Italian | 4.01 % word errors (best recogniser) | 3.19 % | [`ROVER`](benchmark.md) |

A vote can also lose to the best source, when most sources share an error or some are weak. The linked pages give the data and the method, and the [benchmark](benchmark.md) compares the classes on six speech sets.

## Quickstart

pyrover needs Python 3.11 or later and has no dependencies. Install it with pip:

```bash
pip install git+https://github.com/TigreGotico/pyrover
```

Give `ROVER` the outputs as strings:

```python
from pyrover import ROVER

print(ROVER()(["turn on the light please", "turn on a light", "turn the light"]))  # turn on the light
```

The [quickstart](quickstart.md) does the same with files. For a word that you do not know, see the [glossary](concepts.md#glossary). For a name of the package, see the [API reference](api.md).

## Pages

The rows are in reading order.

### Reading path

| Page | What you get there |
| :--- | :--- |
| [1. Quickstart](quickstart.md) | Install, and a first combined result from files and from Python |
| [2. Concepts](concepts.md) | Sources, alignment, vote, policies and the result, with one example |
| [3. The ROVER family](variants.md) | What ROVER is, step by step, and what each class changes |
| [4. Choose a class](choose.md) | The class to start with for each kind of input |
| [5. Tune](tune.md) | `tune.select` fits the sources, their number and the parameters to your data |
| [6. Measure](measure.md) | Whether the combination is better than your best source |
| [7. Add a part of your own](extend.md) | Your own voter, aligner, policy or class, each with an example that runs |

### Files

| Page | What you get there |
| :--- | :--- |
| [Command line](cli.md) | `pyrover combine`, `score`, `inspect`, `diagnose` and `tune` on files |
| [Readers and joins](io.md) | Segment files, Vosk JSON, word lists, CTM and RTTM files, hOCR and ALTO text, and `union_segments`, `join_segments` and `cut` |

### Classes by family

Each class has a [label](labels.md).

**Start with `ROVER`, the first row.** [Choose a class](choose.md) tells when another class fits your input. `pyrover.catalogue()` holds the same groups, and `pyrover classes` prints them.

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
| [CATD](algorithms/CATD.md) | Source weights from the errors of each source and from its number of answers, learned with no references | `fit-unlabelled` |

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
| [BAYCOM](algorithms/BAYCOM.md) | Bayesian model combination: the answer with the best evidence from the accuracy and the confidence of its sources | `fit` |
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
| [Aligners](aligners.md) | Aligners compared on sum-of-pairs, order sensitivity and word error rate |
| [Alignment compared](algorithms/alignment-compared.md) | Progressive, iterative, star and partial order alignment on public speech and simulated sources, with paired intervals |
| [TreeAligner](algorithms/TreeAligner.md) | The aligner that moves groups of sources, by the edges of a tree |
| [Alignment costs](costs.md) | `ZeroOne`, `CharCost`, `DistanceCost` and `TimeCost`, and when each one helps |
| [DistanceCost](algorithms/DistanceCost.md) | The alignment cost with a distance from the caller |
| [Source order](order.md) | The merge orders, how to make the output independent of the caller order, and what decides a tie |
| [Member gaps](gaps.md) | A source that is silent over a long run does not vote there |
| [Output times](times.md) | The rules and the flags for token times |
| [Policies](policies.md) | `Abstain`, `Protect`, `Arbitrate` and `Blend` change decisions after the vote |
| [Chunks](chunks.md) | `Result.chunks` cuts a result into independent results where the sources agree |

### Set the weights

| Page | What you get there |
| :--- | :--- |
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
| [Design and promises](design.md) | What you can rely on: values, order, ties, text comparison and errors |
| [Architecture contract](contract.md) | The data model, the stage protocols and the fixed rules |
| [Sources](sources.md) | The papers and programs that the algorithm pages cite |
| [Class labels](labels.md) | The label of each class (recommended, special case or alternative) and its evidence |
