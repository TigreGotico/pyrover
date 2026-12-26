# API reference
<!-- agent-hint
covers: each public name of the package, with one line and the page that explains it
source: pyrover/__init__.py and the __all__ of each module
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py -q
see: contract.md
-->

**In short.** This page lists every public name of pyrover, with one line for each. Use it to look up a name. If pyrover is new to you, start with the [guide](index.md). You do not need this page to use ROVER.

## A first example

```python
from pyrover import ROVER

result = ROVER().combine(["the cat sad", "a cat sat", "the bat sat"])
print(result.text)  # the cat sat
```

`ROVER` is a name of the top level. It took three versions of a sentence and gave the word that most of them have at each place.

## Common tasks

- I want to combine several texts -> [Combine sources with a vote](#combine-sources-with-a-vote)
- I want to choose one of the texts as it is -> [Choose one whole source](#choose-one-whole-source)
- I want to read the parts of a result -> [Data and results](#data-and-results)
- I want to count the errors of an output -> [Measure](#measure)
- I want to change words after the vote -> [Change decisions after the vote](#change-decisions-after-the-vote)
- I want to set weights and parameters -> [Set the weights and the parameters](#set-the-weights-and-the-parameters)
- I want to find a name of a module -> [Modules](#modules)

## How this list is arranged

The first part lists the names of the top level, by task: `from pyrover import ROVER`. Every other name is public in its module, and only there. The second part lists these names by module: `from pyrover.io import read_ctm`.

`tests/test_entry_pages.py` compares this list with the package. For the command line, see [Command line](cli.md).

## Top level

### Combine sources with a vote

Each class takes its sources with `combine(sources)`, which returns a `Result`. A call of the object, `ROVER()(sources)`, returns the text.

| Name | What it does |
| :--- | :--- |
| [`ROVER`](algorithms/ROVER.md) | Aligns the sources, takes the most frequent candidate of each slot, then runs the policies |
| [`WeightedROVER`](algorithms/WeightedROVER.md) | The frequency vote with one weight for each source |
| [`MinRiskROVER`](algorithms/MinRiskROVER.md) | Takes the candidate with the lowest expected edit distance to the others |
| [`CrowdKitROVER`](algorithms/CrowdKitROVER.md) | The ROVER of Crowd-Kit, with optional weights and minimum risk |
| [`SplitMergeROVER`](algorithms/SplitMergeROVER.md) | `CrowdKitROVER` that first joins words that another source wrote as one word |
| [`LVROVER`](algorithms/LVROVER.md) | Drops the sources with a minority token count, aligns by position and votes with a lexicon check |
| [`StarROVER`](algorithms/StarROVER.md) | `ROVER` on a centre-star alignment |
| [`IterativeROVER`](algorithms/IterativeROVER.md) | `ROVER` on a network where each source is realigned with the others |
| [`POAROVER`](algorithms/POAROVER.md) | Aligns to a partial order graph and takes the heaviest-link path |
| [`TimeROVER`](algorithms/TimeROVER.md) | `ROVER` that aligns by word times, as SCTK `rover -T` |
| [`AvgConfidenceROVER`](algorithms/AvgConfidenceROVER.md) | Mixes the vote share with the mean confidence |
| [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | Mixes the vote share with the largest confidence |
| [`SystemWeightedConfidenceROVER`](algorithms/SystemWeightedConfidenceROVER.md) | Mixes the vote share with the confidences, with one weight for each system |
| [`PriorityROVER`](algorithms/PriorityROVER.md) | The word that the best sources agree on wins. The other slots go to the vote |
| [`SCTKROVER`](algorithms/SCTKROVER.md) | The scoring methods of the SCTK `rover` program |
| [`AcousticROVER`](algorithms/AcousticROVER.md) | Mixes the vote share with an outside score of each candidate |
| [`LMROVER`](algorithms/LMROVER.md) | Chooses among the tied words with an n-gram model |
| [`LMNetworkROVER`](algorithms/LMNetworkROVER.md) | Chooses among all words with an n-gram model. The vote counts only break its ties |
| [`LMSearchROVER`](algorithms/LMSearchROVER.md) | Chooses among all words with the vote scores and an n-gram model |
| [`NBestROVER`](algorithms/NBestROVER.md) | All hypotheses of the N-best lists vote, with posterior weights |
| [`MBRDecoding`](algorithms/MBRDecoding.md) | Builds the word sequence with a low expected edit distance to the sources, in a loop of alignment and vote |
| [`FrameROVER`](algorithms/FrameROVER.md) | The path through the timed words of all sources with the lowest frame word error. Returns a `Selection`, because it has no slots |
| [`ConfusionNetworkCombination`](algorithms/ConfusionNetworkCombination.md) | Aligns confusion networks and adds the posteriors of each word |
| [`MaxPosteriorCombination`](algorithms/MaxPosteriorCombination.md) | Aligns confusion networks and takes the word with the largest single posterior |
| [`CharROVER`](algorithms/CharROVER.md) | Votes on characters |
| [`ISRIVote`](algorithms/ISRIVote.md) | The region vote of the ISRI `vote` program |
| [`CharVote`](algorithms/CharVote.md) | Votes on each character position, with no alignment. Returns a `Selection`, because it has no slots |
| [`TwoLevelROVER`](algorithms/TwoLevelROVER.md) | Votes on words, then on characters in the slots that stay open |
| [`ConsensusMT`](algorithms/ConsensusMT.md) | Reorders translations to a skeleton, then aligns and votes |
| [`MultiSkeletonMT`](algorithms/MultiSkeletonMT.md) | Uses every translation as the skeleton once, then keeps the closest consensus |

### Combine with learned accuracies

`fit` learns from many items. `BayesROVER`, `AgreementROVER` and `OneCoinROVER` can take known accuracies in place of `fit`, and `CATD` can take known weights.

| Name | What it does |
| :--- | :--- |
| [`BayesROVER`](algorithms/BayesROVER.md) | Weighs each source by its accuracy, counted against references |
| [`ClassAwareROVER`](algorithms/ClassAwareROVER.md) | One accuracy for each source and class of word, counted against references |
| [`NaiveBayesROVER`](algorithms/NaiveBayesROVER.md) | The naive Bayes vote of Boschetti et al., counted against references |
| [`AgreementROVER`](algorithms/AgreementROVER.md) | Accuracies counted against the consensus of the sources |
| [`OneCoinROVER`](algorithms/OneCoinROVER.md) | One accuracy for each source, learned by EM, with no references |
| [`DawidSkeneROVER`](algorithms/DawidSkeneROVER.md) | One table of error rates for each source, learned by EM, with no references |
| [`CATD`](algorithms/CATD.md) | One weight for each source, from its errors and its number of answers, with no references |
| [`IROVER`](algorithms/IROVER.md) | A classifier, trained against references, chooses the candidate |
| [`WeightedCharVote`](algorithms/WeightedCharVote.md) | `CharVote` with points from a ranking of the sources |

### Combine label sequences

| Name | What it does |
| :--- | :--- |
| [`LabelROVER`](algorithms/LabelROVER.md) | Majority vote of label sequences of equal length |
| [`TotPrecisionROVER`](algorithms/TotPrecisionROVER.md) | Votes weighted by the accuracy of each source |
| [`TagPrecisionROVER`](algorithms/TagPrecisionROVER.md) | Votes weighted by the precision of each source on the tag |
| [`PrecisionRecallROVER`](algorithms/PrecisionRecallROVER.md) | Votes from the precision and the recall of each source on the tag |
| [`TagPairROVER`](algorithms/TagPairROVER.md) | Each pair of sources votes with the probability of each tag |
| [`WPDVROVER`](algorithms/WPDVROVER.md) | Each subset of the source tags votes, weighted by its size |
| [`WPDVWordROVER`](algorithms/WPDVWordROVER.md) | The vote of `WPDVROVER` with the word as one more feature |
| [`WPDVContextROVER`](algorithms/WPDVContextROVER.md) | The vote of `WPDVROVER` with the tags of the previous and of the next token as two more features |
| [`MemoryBasedROVER`](algorithms/MemoryBasedROVER.md) | The most frequent reference tag of the most similar training tokens |

### Combine labelled intervals

| Name | What it does |
| :--- | :--- |
| [`IntervalVote`](algorithms/IntervalVote.md) | Weighted vote on each region, for labels in one space |
| [`DOVER`](algorithms/DOVER.md) | Maps anonymous labels to a common space, then votes |
| [`MultiAnchorDOVER`](algorithms/MultiAnchorDOVER.md) | Runs `DOVER` with each source once as the anchor, then on the outputs |
| [`GlobalMappingDOVER`](algorithms/GlobalMappingDOVER.md) | `DOVER` with the label mapping of `DOVERLap` |
| [`DOVERLap`](algorithms/DOVERLap.md) | Maps the labels of all sources at once, and can keep several labels in one region |
| [`Interval`](algorithms/IntervalVote.md) | A start, an end and a label |
| [`Labelling`](algorithms/IntervalVote.md) | One source: its intervals, with a name and a weight |

### Choose one whole source

| Name | What it does |
| :--- | :--- |
| [`MajoritySelect`](algorithms/MajoritySelect.md) | The answer that most sources give |
| [`WeightedSumSelect`](algorithms/WeightedSumSelect.md) | The answer with the largest summed weight |
| [`WeightedAverageSelect`](algorithms/WeightedAverageSelect.md) | The answer with the largest mean weight |
| [`MBRSelect`](algorithms/MBRSelect.md) | The source with the lowest expected distance to all sources |
| [`ConfidenceSelect`](algorithms/ConfidenceSelect.md) | The source with the highest mean confidence times weight |
| [`WeightedWordVote`](algorithms/WeightedWordVote.md) | The whole prediction with the most points, from a ranking of the sources |
| [`BAYCOM`](algorithms/BAYCOM.md) | Bayesian model combination: the answer with the best evidence from the accuracy and the confidence of its sources, learned with `fit` |
| [`SequenceMajorityVoting`](algorithms/SequenceMajorityVoting.md) | The source closest to the mean embedding of all sources |
| [`SequenceMaximumSimilarity`](algorithms/SequenceMaximumSimilarity.md) | The source with the largest sum of similarities to the other sources |
| [`RASA`](algorithms/RASA.md) | The source closest to the mean embedding, weighted by a reliability of each source learned without references |
| [`HRRASA`](algorithms/HRRASA.md) | `RASA` with a second reliability for each answer, from its similarity to the other answers of the item |
| [`HybridSelect`](algorithms/HybridSelect.md) | The vote of a `ROVER` when the sources agree, else the choice of a `Select` |
| [`Selection`](algorithms/MBRSelect.md) | The result: the chosen source, its index and the score of each source. The index is `None` when a vote made the output, as in `HybridSelect`, `FrameROVER` and `CharVote` |

### Data and results

| Name | What it does |
| :--- | :--- |
| [`Token`](contract.md#21-token-pyrovertokenspy) | One unit of a source: a value, and optional times and confidence |
| [`Hypothesis`](contract.md#22-hypothesis-pyrovertokenspy) | One source: its tokens, name and weight |
| [`Decision`](contract.md#6-result-pyroverresultpy) | The outcome of one slot |
| [`Result`](contract.md#6-result-pyroverresultpy) | All decisions and the network, with the output as `text`, `tokens` and `values` |
| [`NBestList`](algorithms/NBestROVER.md) | The N-best hypotheses of one system, with their log scores |
| [`ConfusionNetwork`](algorithms/ConfusionNetworkCombination.md#input) | One source of `ConfusionNetworkCombination`: a list of bins |

### Change the alignment

Give a cost to `ROVER(cost=...)` or an aligner to `ROVER(aligner=...)`.

| Name | What it does |
| :--- | :--- |
| [`ZeroOne`](contract.md#3-costs-pyrovercostspy) | The default cost: 0 for an equal value, else 1 |
| [`CharCost`](costs.md#charcost) | A cost that puts close spellings in one slot |
| [`DistanceCost`](algorithms/DistanceCost.md) | A cost with a distance from the caller |
| [`TimeCost`](costs.md#timecost) | A cost from the word times |
| [`ProgressiveAligner`](contract.md#44-progressivealigner) | The default aligner: merges the sources one at a time |
| [`StarAligner`](contract.md#45a-staraligner) | Aligns each source to the most central source |
| [`IterativeAligner`](contract.md#45b-iterativealigner) | Realigns each source with the others |
| [`TreeAligner`](algorithms/TreeAligner.md) | Realigns groups of sources, by the edges of a tree |
| [`POAligner`](contract.md#45c-poaligner-pyroverpoapy) | Aligns the sources to a partial order graph |
| [`MBRAligner`](algorithms/MBRDecoding.md) | Aligns the sources to the word sequence that a loop of alignment and vote builds |
| [`PositionalAligner`](contract.md#45-positionalaligner) | Slot j holds token j of each source |
| [`MemberGaps`](gaps.md) | A source does not vote in a long run of slots where it is silent |

### Language models

Give a model to `LMROVER`, `LMNetworkROVER` or `LMSearchROVER`.

| Name | What it does |
| :--- | :--- |
| [`ArpaLM`](algorithms/LMROVER.md#arpa-format) | An n-gram model from an ARPA file |

### Change decisions after the vote

Give policies to `ROVER(policies=[...])`.

| Name | What it does |
| :--- | :--- |
| [`Abstain`](policies.md#abstain) | Replaces the vote of a contested slot by a mask, by nothing or by the words of one source |
| [`Protect`](policies.md#protect) | Flags or settles a slot where a protected word is in dispute |
| [`Arbitrate`](policies.md#arbitrate) | Lets a judge choose the words of each run of contested slots |
| [`Blend`](policies.md#blend) | Lets an outside scorer change the vote |

### Set the weights and the parameters

| Name | What it does |
| :--- | :--- |
| [`Calibrate`](calibration.md#calibrate) | One map from confidence to probability for each source |

### Measure

| Name | What it does |
| :--- | :--- |
| [`wer`](metrics.md#edit_counts-and-wer) | The word error rate over a list of pairs |
| [`edit_counts`](metrics.md#edit_counts-and-wer) | The hits, substitutions, deletions and insertions of one pair |
| [`OracleROVER`](algorithms/OracleROVER.md) | The path through the network with the fewest errors: a bound |
| [`OracleSelect`](algorithms/OracleSelect.md) | The source with the fewest errors: a bound |
| [`paired_bootstrap`](evaluation.md#functions) | The interval of the difference between two systems |

### Package

| Name | What it does |
| :--- | :--- |
| [`catalogue`](contract.md#7-rover-pyroverroverpy) | Each algorithm class with its source, its family, its needs and one line of text |
| [`describe`](contract.md#6-result-pyroverresultpy) | The class, the version and the settings of an engine, ready for JSON |
| [`__version__`](cli.md) | The version string, as `pyrover --version` prints it |

## Modules

### `pyrover.voting`

| Name | What it does |
| :--- | :--- |
| [`Candidate`](contract.md#51-candidate) | One option of a slot: its key, weight, supporters and score |
| [`FrequencyVoter`](contract.md#public-voters) | The share of the source weight. The default of `ROVER` |
| [`MinRiskVoter`](contract.md#public-voters) | The lowest expected distance to the other candidates |
| [`ConfidenceVoter`](contract.md#public-voters) | The vote share mixed with the confidence |
| [`SystemWeightedConfidenceVoter`](contract.md#public-voters) | The vote of `SystemWeightedConfidenceROVER` |
| [`AcousticVoter`](contract.md#public-voters) | The vote share mixed with an outside score |
| [`Voter`](contract.md#55-a-custom-voter) | The base class of a voter |
| [`build_candidates`](contract.md#public-voters) | The candidates of one slot |
| [`rank`](algorithms/DOVERLap.md) | Sorts candidates by the [tie chain](contract.md#53-tie-chain) |
| [`total_weight`](contract.md#55-a-custom-voter) | The sum of the weights of the sources of a network |
| [`form`](contract.md#53-tie-chain) | The text of a candidate key |

### `pyrover.align`

| Name | What it does |
| :--- | :--- |
| [`align`](contract.md#42-align) | The alignment of one source with a network, as a list of steps |
| [`Step`](contract.md#41-step) | One move of `align` |
| [`PREFER`](contract.md#42-align) | The default order of the moves when their costs tie. The string `"most_equal"` is the other rule: see [ties of the alignment](order.md#ties-of-the-alignment) |

### `pyrover.costs`

| Name | What it does |
| :--- | :--- |
| [`Cost`](contract.md#3-costs-pyrovercostspy) | The base class of a cost |

### `pyrover.network`

| Name | What it does |
| :--- | :--- |
| [`Network`](contract.md#26-network-pyrovernetworkpy) | The aligned sources: a list of slots |
| [`Slot`](contract.md#25-slot-pyrovernetworkpy) | The cell of each source at one position, and the weight of each candidate |
| [`Span`](contract.md#23-span-pyrovernetworkpy) | The key of a cell with two or more tokens |
| [`default_key`](concepts.md#glossary) | The default function from the values of a cell to its candidate key |

### `pyrover.policies`

| Name | What it does |
| :--- | :--- |
| [`ContestedSpan`](policies.md#spans) | A run of contested slots, as the judge sees it |
| [`SpanForm`](policies.md#spans) | The words that one or more sources wrote over a whole span |

### `pyrover.splitmerge`

| Name | What it does |
| :--- | :--- |
| [`SplitMergeCost`](algorithms/SplitMergeROVER.md#parameters) | A cost with the move that puts two tokens in one slot |
| [`JoinSplits`](algorithms/SplitMergeROVER.md#part-1-join-the-splits) | Joins tokens of one source that another source wrote as one token |

### `pyrover.cn`

| Name | What it does |
| :--- | :--- |
| [`Bin`](algorithms/ConfusionNetworkCombination.md#input) | The posteriors of the words of one position |
| [`BinCost`](algorithms/ConfusionNetworkCombination.md#alignment-cost) | The cost of a bin of a confusion network against a slot |
| [`PosteriorVoter`](contract.md#public-voters) | The weighted sum of the posteriors of a word over all sources |
| [`MaxPosteriorVoter`](contract.md#public-voters) | The largest weighted posterior of a word |

### `pyrover.lm`

| Name | What it does |
| :--- | :--- |
| [`LM`](algorithms/LMROVER.md) | The protocol of the language model of `LMROVER`, `LMNetworkROVER` and `LMSearchROVER` |

### `pyrover.selection`

| Name | What it does |
| :--- | :--- |
| [`Select`](algorithms/HybridSelect.md) | The base class. A subclass implements `scores` |

### `pyrover.intervals`

| Name | What it does |
| :--- | :--- |
| [`IntervalResult`](algorithms/IntervalVote.md#result) | The output intervals and the vote of each region |
| [`RegionVote`](algorithms/IntervalVote.md#result) | The tally and the label of one region of `IntervalVote` and the `DOVER` classes |
| [`OverlapRegionVote`](algorithms/DOVERLap.md#result) | The tally and the kept labels of one region of `DOVERLap` |
| [`regions`](algorithms/IntervalVote.md#algorithm) | The segments between consecutive boundaries of any source |
| [`interval_error`](algorithms/DOVER.md) | Missed, false alarm and confusion time against a reference |
| [`IntervalErrors`](algorithms/DOVER.md) | The result of `interval_error` |

### `pyrover.io`

| Name | What it does |
| :--- | :--- |
| [`read_segments`](io.md#segment-files) | Reads a file with the text of one system for each segment |
| [`union_segments`](io.md#segment-files) | Collects the segments of several systems by key |
| [`read_vosk`](io.md#vosk-json) | Reads the Vosk JSON of one recording |
| [`read_words`](io.md#word-lists) | Reads a JSON list of words with times and confidences |
| [`read_ctm`](io.md#ctm) | Reads a CTM file |
| [`write_ctm`](io.md#ctm) | Writes a CTM file |
| [`read_rttm`](io.md#rttm-files) | Reads the intervals of an RTTM file |
| [`write_rttm`](io.md#rttm-files) | Writes an RTTM file |
| [`read_hocr`](io.md#hocr-and-alto) | Reads hOCR text into one hypothesis for each line or page |
| [`read_alto`](io.md#hocr-and-alto) | Reads ALTO text into one hypothesis for each line or page |
| [`read_crowd`](io.md#crowd-answers) | Reads a tab-separated file of crowd answers |
| [`join_segments`](io.md#joins-and-cuts) | Joins the segments of one recording into one hypothesis |
| [`cut`](io.md#joins-and-cuts) | The tokens of a hypothesis inside a time window |

### `pyrover.tune`

| Name | What it does |
| :--- | :--- |
| [`select`](tune.md#api) | Chooses the sources, their number and the parameters by cross-validation |
| [`Item`](tune.md#api) | One item: its sources, reference and group |
| [`Selection`](tune.md#api) | The result of `tune.select` |
| [`Fold`](tune.md#api) | The choice and the errors of one fold |
| [`Final`](tune.md#api) | The choice on all items |

### `pyrover.calibrate`

| Name | What it does |
| :--- | :--- |
| [`HistogramBinning`](calibration.md#histogram-binning) | A calibration map with bins of equal size |
| [`PlattScaling`](calibration.md#platt-scaling) | A calibration map with a sigmoid |
| [`word_labels`](calibration.md#labels) | 1 for each right word of a hypothesis, else 0 |
| [`nce`](calibration.md#nce) | Normalised cross entropy of confidences |
| [`ece`](calibration.md#ece) | Expected calibration error of confidences |
| [`carry`](calibration.md#carry) | Copies confidences to the equal aligned tokens of another hypothesis |

### `pyrover.cross`

| Name | What it does |
| :--- | :--- |
| [`cross_posteriors`](cross-scoring.md) | Source weights from a matrix of model scores |

### `pyrover.llm`

| Name | What it does |
| :--- | :--- |
| [`sample_weights`](domains/llm.md#weights-from-token-log-probabilities) | Weights of model samples from token log probabilities |

### `pyrover.irover`

| Name | What it does |
| :--- | :--- |
| [`LogisticRegression`](algorithms/IROVER.md#logisticregression) | The default classifier of `IROVER` |

### `pyrover.labels`

| Name | What it does |
| :--- | :--- |
| [`LabelQualities`](algorithms/LabelROVER.md#the-qualities) | The accuracy, precision and recall of each source, for `LabelROVER` and its subclasses `TotPrecisionROVER`, `TagPrecisionROVER` and `PrecisionRecallROVER` |
| [`LabelVoter`](contract.md#public-voters) | The vote of `LabelROVER` |
| [`TotPrecisionVoter`](contract.md#public-voters) | The vote of `TotPrecisionROVER` |
| [`TagPrecisionVoter`](contract.md#public-voters) | The vote of `TagPrecisionROVER` |
| [`PrecisionRecallVoter`](contract.md#public-voters) | The vote of `PrecisionRecallROVER` |

### `pyrover.stacked`

| Name | What it does |
| :--- | :--- |
| [`StackedROVER`](contract.md#public-voters) | The base class of `TagPairROVER`, `WPDVROVER`, `WPDVWordROVER`, `WPDVContextROVER` and `MemoryBasedROVER` |
| [`StackedVoter`](contract.md#public-voters) | The vote of the subclasses of `StackedROVER` |

### `pyrover.reliability`

| Name | What it does |
| :--- | :--- |
| [`ReliabilityVoter`](algorithms/BayesROVER.md) | The posterior from one accuracy for each source |
| [`ClassReliabilityVoter`](algorithms/ClassAwareROVER.md) | The posterior from one accuracy for each source and class of word |

### `pyrover.naive_bayes`

| Name | What it does |
| :--- | :--- |
| [`NaiveBayesVoter`](contract.md#public-voters) | The vote of `NaiveBayesROVER` |

### `pyrover.dawid_skene`

| Name | What it does |
| :--- | :--- |
| [`DawidSkeneVoter`](algorithms/DawidSkeneROVER.md) | The probability of each key, from the marginals and one table of error rates for each source |

### `pyrover.metrics`

| Name | What it does |
| :--- | :--- |
| [`EditCounts`](metrics.md#edit_counts-and-wer) | The result of `edit_counts` |
| [`alignment`](metrics.md#alignment) | The aligned index pairs of a reference and a hypothesis |
| [`class_counts`](metrics.md#class_counts) | The edit counts of each class of tokens |
| [`ClassCounts`](metrics.md#class_counts) | The counts of one class |
| [`gleu`](metrics.md#gleu) | The similarity of two texts, from their shared runs of 1 to 4 words |
| [`sum_of_pairs`](metrics.md#sum_of_pairs) | The slots where two sources differ, summed over the pairs of sources |
| [`oracle_wer`](metrics.md#oracle_wer) | The lowest error count of any path through a network |
| [`OracleResult`](metrics.md#oracle_wer) | The result of `oracle_wer` |

### `pyrover.mt`

| Name | What it does |
| :--- | :--- |
| [`ter`](ter.md) | The translation edit rate, with shifts of blocks |
| [`TER`](ter.md#result) | The result of `ter` |
| [`Shift`](ter.md#result) | One shift of a block of words |

### `pyrover.bootstrap`

| Name | What it does |
| :--- | :--- |
| [`segment_counts`](evaluation.md#functions) | The reference length and the errors of each segment, for the bootstrap |
| [`bootstrap_wer`](evaluation.md#functions) | The interval of a word error rate |
| [`WERInterval`](evaluation.md#functions) | The result of `bootstrap_wer` |
| [`PairedInterval`](evaluation.md#functions) | The result of `paired_bootstrap` |
| [`interval`](evaluation.md#functions) | The interval of a list of bootstrap values |
| [`mean_and_se`](evaluation.md#functions) | The mean and the standard error of a list of bootstrap values |

### `pyrover.diagnostics`

| Name | What it does |
| :--- | :--- |
| [`agreement`](diagnostics.md#agreement) | How often each pair of sources agrees, with no reference |
| [`PairAgreement`](diagnostics.md#agreement) | One pair of `agreement` |
| [`error_overlap`](diagnostics.md#error_overlap) | The errors that each pair of sources shares |
| [`PairErrors`](diagnostics.md#error_overlap) | One pair of `error_overlap` |
| [`contested`](diagnostics.md#contested) | Which sources win the slots with two or more candidates |
| [`Contest`](diagnostics.md#contested) | The result of `contested` |

### `pyrover.algorithms`

| Name | What it does |
| :--- | :--- |
| [`FAMILIES`](contract.md#7-rover-pyroverroverpy) | The families of `catalogue()`, with the title of each |
| [`NEEDS`](contract.md#7-rover-pyroverroverpy) | The needs of `catalogue()`, with the text of each |
| [`Algorithm`](contract.md#7-rover-pyroverroverpy) | The record of one class in `catalogue()` |

### `pyrover.cli`

| Name | What it does |
| :--- | :--- |
| [`accepted_classes`](robustness.md) | The classes that `combine` can use with a format |
| [`fit_classes`](robustness.md) | The classes that `tune` fits with references |
| [`main`](cli.md) | The `pyrover` command as a function that returns the exit code |

### `pyrover.sim`

| Name | What it does |
| :--- | :--- |
| [`simulate`](shared-errors.md#method) | Makes synthetic sources from a reference |
| [`corrupt`](algorithms/alignment-compared.md) | Makes one synthetic source from a reference |
| [`Channel`](calibration.md#simulation) | The error rates and the kind of confidence of a synthetic source |

---
[← Glossary](concepts.md) · [Home](index.md) · [Design and promises →](design.md)
