# Class labels

**In short.** Each class has a label that says whether to try it first. You do not need this page to use ROVER.

The main facts:

- **recommended**: try this class first for its kind of input.
- **special case**: use it when you have what it needs, or its kind of input.
- **alternative**: it works, but no measurement here shows a reason to prefer it.

## Common tasks

- I want the label of one class: [all classes](#all-classes).
- I want the exact rule for each label: [what a label means](#what-a-label-means).
- I want help to choose a class: [choose a class](choose.md).

## What a label means

Each class of pyrover has one of three labels. A label tells you which class to try first. It does not say that a class is better in general: each label rests on the evidence that its class page names.

The labels are the classification of this project. They are not a standard, and no cited paper gives them.

| Label | Criterion |
| :--- | :--- |
| recommended | It is the first class to try for its input and task, as [Choose a class](choose.md) leads you. No planned comparison of the [benchmark](benchmark.md#planned-comparisons) shows that its error is higher |
| special case | It needs something that you must have, or it serves one kind of input. In its case, the evidence shows a gain, or there is no measurement |
| alternative | It takes the same input as a recommended or special-case class, and no measurement here shows a reason to prefer it. It stays so that a cited result can be reproduced and methods can be compared |

A class that fits both of the first two criteria is recommended.

Examples of "something that you must have" are a fit on labelled data, confidences and times. Others are a language model, an N-best list, or labels in place of words.

### Which evidence counts

- For the 18 planned comparisons, the final table with the Holm correction decides: "lower error", "higher error" or "no difference shown".
- A result of a simulation supports a label only as a result "in a simulation".
- The classes that are original to pyrover get their labels by the same criteria, and their label lines say that they are original to pyrover.
- Each alternative class stays in the package and works as before.

### The first words of an alternative class

The evidence sentence of an alternative class starts with what was found. The first words say which evidence it is:

| First words | Evidence |
| :--- | :--- |
| Higher error: | A planned comparison on real data |
| Higher error (exploratory): | Exploratory intervals on real data |
| Higher error (simulation): | A simulation, planned or not |
| No difference shown: | All other runs. The sentence says "no interval" when there is none |

"No difference shown" does not mean equal.

"Higher error" needs one of two things. The comparison is against the class that it is an alternative to.

1. A planned comparison shows it. A planned comparison decides first, also when it is a simulation.
2. For a class without a planned comparison, exploratory 95 % intervals are above 0 on at least two data sets (or settings of a simulation), and on more of them than below 0.

For the second case, these rules say what counts:

- The real data sets are counted alone.
- The settings of a simulation are counted only for a class with no interval on real data.
- For the three embedding classes, the splits of one corpus count as data sets.

### The first words of a recommended class

- A recommended class with evidence from a simulation only, and no run on real data, starts with "Not measured on real data:".
- One with no gain in its own evidence starts with that or with "No gain shown:".

## All classes

The file `docs/data/class-labels.json` holds the label, the finding, the evidence and the sentence of each class. A test compares this table and each class page with it. There are 11 recommended classes, 28 special cases and 28 alternative classes.

| Class | Label | Finding | Evidence |
| :--- | :--- | :--- | :--- |
| [`ROVER`](algorithms/ROVER.md) | recommended | - | [benchmark](benchmark.md#result) |
| [`SCTKROVER`](algorithms/SCTKROVER.md) | special case | - | [benchmark](benchmark.md#planned-comparisons) |
| [`WeightedROVER`](algorithms/WeightedROVER.md) | alternative | no difference shown | [benchmark](benchmark.md#classes-against-rover) |
| [`MinRiskROVER`](algorithms/MinRiskROVER.md) | alternative | higher error (exploratory) | [benchmark](benchmark.md#classes-against-rover) |
| [`CrowdKitROVER`](algorithms/CrowdKitROVER.md) | special case | - | [crowd](domains/crowd.md#results) |
| [`SplitMergeROVER`](algorithms/SplitMergeROVER.md) | alternative | no difference shown | [SplitMergeROVER](algorithms/SplitMergeROVER.md#when-it-helps-and-hurts) |
| [`LVROVER`](algorithms/LVROVER.md) | alternative | higher error (exploratory) | [benchmark](benchmark.md#classes-against-rover) |
| [`StarROVER`](algorithms/StarROVER.md) | alternative | no difference shown | [alignment-compared](algorithms/alignment-compared.md#public-speech) |
| [`IterativeROVER`](algorithms/IterativeROVER.md) | special case | - | [alignment-compared](algorithms/alignment-compared.md#insertions) |
| [`POAROVER`](algorithms/POAROVER.md) | special case | - | [alignment-compared](algorithms/alignment-compared.md#deletions) |
| [`TimeROVER`](algorithms/TimeROVER.md) | recommended | - | [FrameROVER](algorithms/FrameROVER.md#simulation) |
| [`AvgConfidenceROVER`](algorithms/AvgConfidenceROVER.md) | special case | - | [AvgConfidenceROVER](algorithms/AvgConfidenceROVER.md#run-on-simulated-data) |
| [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | recommended | - | [shared-errors](shared-errors.md#all-classes) |
| [`SystemWeightedConfidenceROVER`](algorithms/SystemWeightedConfidenceROVER.md) | special case | - | [SystemWeightedConfidenceROVER](algorithms/SystemWeightedConfidenceROVER.md#measurement) |
| [`PriorityROVER`](algorithms/PriorityROVER.md) | special case | - | not measured |
| [`FrameROVER`](algorithms/FrameROVER.md) | special case | - | [FrameROVER](algorithms/FrameROVER.md#simulation) |
| [`AcousticROVER`](algorithms/AcousticROVER.md) | special case | - | not measured |
| [`ConfusionNetworkCombination`](algorithms/ConfusionNetworkCombination.md) | special case | - | [benchmark](benchmark.md#planned-comparisons) |
| [`MaxPosteriorCombination`](algorithms/MaxPosteriorCombination.md) | alternative | higher error (simulation) | [benchmark](benchmark.md#planned-comparisons) |
| [`NBestROVER`](algorithms/NBestROVER.md) | recommended | - | [benchmark](benchmark.md#planned-comparisons) |
| [`MBRDecoding`](algorithms/MBRDecoding.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`LMROVER`](algorithms/LMROVER.md) | special case | - | [benchmark](benchmark.md#planned-comparisons) |
| [`LMNetworkROVER`](algorithms/LMNetworkROVER.md) | alternative | higher error | [benchmark](benchmark.md#planned-comparisons) |
| [`LMSearchROVER`](algorithms/LMSearchROVER.md) | special case | - | [benchmark](benchmark.md#planned-comparisons) |
| [`OracleROVER`](algorithms/OracleROVER.md) | special case | - | [benchmark](benchmark.md#bounds) |
| [`BayesROVER`](algorithms/BayesROVER.md) | special case | - | [crowd](domains/crowd.md#worker-keyed-classes) |
| [`ClassAwareROVER`](algorithms/ClassAwareROVER.md) | special case | - | [ClassAwareROVER](algorithms/ClassAwareROVER.md#simulation) |
| [`NaiveBayesROVER`](algorithms/NaiveBayesROVER.md) | special case | - | [ocr](domains/ocr.md#result) |
| [`IROVER`](algorithms/IROVER.md) | special case | - | [IROVER](algorithms/IROVER.md#simulation) |
| [`AgreementROVER`](algorithms/AgreementROVER.md) | special case | - | [crowd](domains/crowd.md#worker-keyed-classes) |
| [`OneCoinROVER`](algorithms/OneCoinROVER.md) | special case | - | [crowd](domains/crowd.md#worker-keyed-classes) |
| [`DawidSkeneROVER`](algorithms/DawidSkeneROVER.md) | alternative | higher error | [benchmark](benchmark.md#planned-comparisons) |
| [`CATD`](algorithms/CATD.md) | alternative | no difference shown | not measured |
| [`LabelROVER`](algorithms/LabelROVER.md) | recommended | - | [WPDVROVER](algorithms/WPDVROVER.md#run-on-real-tags) |
| [`TotPrecisionROVER`](algorithms/TotPrecisionROVER.md) | alternative | no difference shown | [WPDVROVER](algorithms/WPDVROVER.md#run-on-real-tags) |
| [`TagPrecisionROVER`](algorithms/TagPrecisionROVER.md) | alternative | no difference shown | [WPDVROVER](algorithms/WPDVROVER.md#run-on-real-tags) |
| [`PrecisionRecallROVER`](algorithms/PrecisionRecallROVER.md) | special case | - | [LabelROVER](algorithms/LabelROVER.md#simulation) |
| [`TagPairROVER`](algorithms/TagPairROVER.md) | alternative | no difference shown | [WPDVROVER](algorithms/WPDVROVER.md#run-on-real-tags) |
| [`WPDVROVER`](algorithms/WPDVROVER.md) | special case | - | [WPDVROVER](algorithms/WPDVROVER.md#simulation) |
| [`WPDVWordROVER`](algorithms/WPDVWordROVER.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`WPDVContextROVER`](algorithms/WPDVContextROVER.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`MemoryBasedROVER`](algorithms/MemoryBasedROVER.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`CharROVER`](algorithms/CharROVER.md) | recommended | - | [CharROVER](algorithms/CharROVER.md#run-on-simulated-data) |
| [`ISRIVote`](algorithms/ISRIVote.md) | alternative | higher error (simulation) | [ISRIVote](algorithms/ISRIVote.md#run-on-simulated-data) |
| [`CharVote`](algorithms/CharVote.md) | alternative | higher error (simulation) | [benchmark](benchmark.md#planned-comparisons) |
| [`WeightedCharVote`](algorithms/WeightedCharVote.md) | alternative | higher error (simulation) | [benchmark](benchmark.md#planned-comparisons) |
| [`TwoLevelROVER`](algorithms/TwoLevelROVER.md) | special case | - | [TwoLevelROVER](algorithms/TwoLevelROVER.md#when-it-helps) |
| [`ConsensusMT`](algorithms/ConsensusMT.md) | recommended | - | [ConsensusMT](algorithms/ConsensusMT.md#simulation) |
| [`MultiSkeletonMT`](algorithms/MultiSkeletonMT.md) | special case | - | [ConsensusMT](algorithms/ConsensusMT.md#simulation) |
| [`MajoritySelect`](algorithms/MajoritySelect.md) | recommended | - | [benchmark](benchmark.md#all-classes) |
| [`WeightedSumSelect`](algorithms/WeightedSumSelect.md) | special case | - | [llm](domains/llm.md#measurement) |
| [`WeightedAverageSelect`](algorithms/WeightedAverageSelect.md) | alternative | higher error (simulation) | [llm](domains/llm.md#measurement) |
| [`MBRSelect`](algorithms/MBRSelect.md) | special case | - | [crowd](domains/crowd.md#results) |
| [`ConfidenceSelect`](algorithms/ConfidenceSelect.md) | special case | - | [benchmark](benchmark.md#planned-comparisons) |
| [`WeightedWordVote`](algorithms/WeightedWordVote.md) | alternative | higher error | [benchmark](benchmark.md#planned-comparisons) |
| [`BAYCOM`](algorithms/BAYCOM.md) | special case | - | not measured |
| [`SequenceMajorityVoting`](algorithms/SequenceMajorityVoting.md) | alternative | higher error (exploratory) | [crowd](domains/crowd.md#embedding-classes) |
| [`SequenceMaximumSimilarity`](algorithms/SequenceMaximumSimilarity.md) | alternative | higher error (exploratory) | [crowd](domains/crowd.md#embedding-classes) |
| [`RASA`](algorithms/RASA.md) | alternative | higher error (exploratory) | [crowd](domains/crowd.md#embedding-classes) |
| [`HRRASA`](algorithms/HRRASA.md) | alternative | no difference shown | not measured |
| [`HybridSelect`](algorithms/HybridSelect.md) | alternative | no difference shown | [benchmark](benchmark.md#classes-against-rover) |
| [`OracleSelect`](algorithms/OracleSelect.md) | special case | - | [benchmark](benchmark.md#bounds) |
| [`IntervalVote`](algorithms/IntervalVote.md) | recommended | - | [benchmark](benchmark.md#planned-comparisons) |
| [`DOVER`](algorithms/DOVER.md) | recommended | - | [DOVER](algorithms/DOVER.md#run-on-ami) |
| [`MultiAnchorDOVER`](algorithms/MultiAnchorDOVER.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`GlobalMappingDOVER`](algorithms/GlobalMappingDOVER.md) | alternative | no difference shown | [benchmark](benchmark.md#planned-comparisons) |
| [`DOVERLap`](algorithms/DOVERLap.md) | recommended | - | [DOVER](algorithms/DOVER.md#run-on-ami) |

---
[← Sources](sources.md) · [Home](index.md) · [All pages →](pages.md)
