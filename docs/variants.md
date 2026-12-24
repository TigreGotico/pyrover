# The ROVER family
<!-- agent-hint
covers: what ROVER is, step by step, and what each variant changes
source: pyrover/algorithms.py:catalogue
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py "tests/test_examples.py::test_docs_examples[docs/variants.md]" -q
see: choose.md
-->

**In short.** ROVER makes one text out of several versions of it, by a vote on each word. This page explains that from zero, and shows how the classes of pyrover differ, so that you can find yours.

## ROVER in three steps

ROVER means Recognizer Output Voting Error Reduction. Fiscus published it in 1997 (`fiscus1997` in [Sources](sources.md)) for speech recognition: several recognisers hear the same recording, and each one makes its own mistakes. ROVER combines their outputs into one text with fewer mistakes.

**1. Collect.** Three systems wrote down the same sentence, "turn on the light":

```text
A   turn on the light please
B   turn on a light
C   turn the light
```

Each system, with its text, is a **source**. You cannot compare them by position. The third word is "the" in A, "a" in B and "light" in C, because C lost a word.

**2. Align.** ROVER puts equal words under each other. Each column is a **slot**, and `*` marks a system that has no word there:

| | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | turn | on | the | light | please |
| B | turn | on | a | light | * |
| C | turn | * | the | light | * |

**3. Vote.** In each slot, the entry that most systems have wins. "No word" is an entry too:

| | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Votes | turn 3 | on 2, * 1 | the 2, a 1 | light 3 | * 2, please 1 |
| Winner | turn | on | the | light | * |

The output is "turn on the light". No system had it right, and the vote did.

```python
from pyrover import ROVER

result = ROVER().combine(["turn on the light please", "turn on a light", "turn the light"])
for decision in result.decisions:
    print(decision.key or "*", {candidate.key or "*": len(candidate.sources) for candidate in decision.candidates})
print(result.text)
```

```text
turn {'turn': 3}
on {'on': 2, '*': 1}
the {'the': 2, 'a': 1}
light {'light': 3}
* {'*': 2, 'please': 1}
turn on the light
```

The method knows nothing about speech or about words. It needs sequences that can be aligned, so it also works on characters, tags, labels and translations.

## What a variant can change

Each step has a weak point, and the variants come from there:

```mermaid
flowchart LR
    I["What is a source?<br>text, characters, tags,<br>lists of guesses, time stretches"] --> A["How are the sources aligned?<br>by words, spelling,<br>time or word order"]
    A --> V["How much does a vote count?<br>equal, confidence,<br>learned accuracy"]
    V --> O["Who decides?<br>the count, a language model,<br>a classifier"]
```

The name of a class says what is different. Each class has a [label](labels.md): start with the recommended ones, and take another one when its case is yours. Each class page has the source, the parameters and the measured evidence.

## The vote on words

Plain ROVER gives each source one equal vote.

| Class | What it changes |
| :--- | :--- |
| [`ROVER`](algorithms/ROVER.md) | Nothing: the method above. Start here |
| [`WeightedROVER`](algorithms/WeightedROVER.md) | You give each source a weight |
| [`MinRiskROVER`](algorithms/MinRiskROVER.md) | A word counts for more when the other candidates are spelled like it |
| [`SCTKROVER`](algorithms/SCTKROVER.md) | The vote of the original NIST program, with its rules |
| [`CrowdKitROVER`](algorithms/CrowdKitROVER.md) | The vote of the Crowd-Kit library |
| [`SplitMergeROVER`](algorithms/SplitMergeROVER.md) | It also repairs words that a source split or joined, such as "ice cream" and "icecream" |
| [`LVROVER`](algorithms/LVROVER.md) | For many sources: it keeps only those with the most common number of words, and prefers words from your word list |

## Another alignment

A wrong alignment puts unrelated words into one slot, and then the vote is about nothing. ROVER adds the sources one at a time, so an early mistake stays.

| Class | What it changes |
| :--- | :--- |
| [`IterativeROVER`](algorithms/IterativeROVER.md) | Each source is taken out and aligned again |
| [`StarROVER`](algorithms/StarROVER.md) | Each source is aligned only to the most central one |
| [`POAROVER`](algorithms/POAROVER.md) | The alignment is a graph, a method from the comparison of protein sequences |
| [`TimeROVER`](algorithms/TimeROVER.md) | Words are paired by the time at which they were said |

[TreeAligner](algorithms/TreeAligner.md) is an aligner for any class that takes `aligner=`: it takes out and aligns whole groups of sources.

## Confidences and times

Many systems say how sure they are of each word. A vote can use that.

| Class | What it changes |
| :--- | :--- |
| [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) | The vote count and the highest confidence of the word |
| [`AvgConfidenceROVER`](algorithms/AvgConfidenceROVER.md) | The vote count and the mean confidence of the word |
| [`SystemWeightedConfidenceROVER`](algorithms/SystemWeightedConfidenceROVER.md) | Also one weight for each system |
| [`AcousticROVER`](algorithms/AcousticROVER.md) | The vote count and a score that you compute, for example from the audio |
| [`FrameROVER`](algorithms/FrameROVER.md) | No alignment: the sources vote in each short frame of time |

## More than one guess from each source, and language models

A recogniser can give several guesses in place of one text. A language model can tell which word sequence is likely.

| Class | What it changes |
| :--- | :--- |
| [`NBestROVER`](algorithms/NBestROVER.md) | Each source gives a list of its best guesses, and all of them vote |
| [`ConfusionNetworkCombination`](algorithms/ConfusionNetworkCombination.md) | Each source gives the probability of several words for each position. The sums decide |
| [`MaxPosteriorCombination`](algorithms/MaxPosteriorCombination.md) | The same input, but the largest single probability decides |
| [`MBRDecoding`](algorithms/MBRDecoding.md) | It repeats the alignment and the vote until the output no longer changes |
| [`LMROVER`](algorithms/LMROVER.md) | A language model breaks the ties of the vote |
| [`LMSearchROVER`](algorithms/LMSearchROVER.md) | The votes and the language model decide together |
| [`LMNetworkROVER`](algorithms/LMNetworkROVER.md) | The language model decides, and the votes break its ties |
| [`OracleROVER`](algorithms/OracleROVER.md) | Not for real use: the best result that a perfect vote could reach |

## Learn whom to trust

Equal votes waste a good source. These classes learn from many items, with `fit`.

| Class | What it learns | Needs correct answers |
| :--- | :--- | :--- |
| [`BayesROVER`](algorithms/BayesROVER.md) | One accuracy for each source | yes |
| [`ClassAwareROVER`](algorithms/ClassAwareROVER.md) | One accuracy for each source and kind of word, such as numbers | yes |
| [`NaiveBayesROVER`](algorithms/NaiveBayesROVER.md) | What each source writes for each true value | yes |
| [`IROVER`](algorithms/IROVER.md) | A classifier that chooses the word | yes |
| [`AgreementROVER`](algorithms/AgreementROVER.md) | How often each source agrees with the vote | no |
| [`OneCoinROVER`](algorithms/OneCoinROVER.md) | One accuracy for each source, for example for crowd workers | no |
| [`DawidSkeneROVER`](algorithms/DawidSkeneROVER.md) | Which labels each source confuses, for a small set of labels | no |
| [`CATD`](algorithms/CATD.md) | One weight for each source, and a small one for a source with few answers | no |

## Tags and other labels

With one label for each word there is nothing to align, so the methods differ only in the vote. All except `LabelROVER` need correct answers: `fit` learns from them.

| Class | What it changes |
| :--- | :--- |
| [`LabelROVER`](algorithms/LabelROVER.md) | Nothing: the label that most sources give |
| [`TotPrecisionROVER`](algorithms/TotPrecisionROVER.md) | Each source counts by its accuracy |
| [`TagPrecisionROVER`](algorithms/TagPrecisionROVER.md) | Each source counts by its precision on that label |
| [`PrecisionRecallROVER`](algorithms/PrecisionRecallROVER.md) | Each source counts by its precision on its own label, and adds to each other label by how often it misses that one |
| [`TagPairROVER`](algorithms/TagPairROVER.md) | Pairs of sources vote. A label that no source gave can win |
| [`WPDVROVER`](algorithms/WPDVROVER.md) | Every group of sources votes, not only pairs |
| [`WPDVWordROVER`](algorithms/WPDVWordROVER.md) | Also the word itself |
| [`WPDVContextROVER`](algorithms/WPDVContextROVER.md) | Also the labels before and after |
| [`MemoryBasedROVER`](algorithms/MemoryBasedROVER.md) | It looks up the most similar training cases |

## Characters

OCR engines can all get a word wrong, each in a different letter. A vote on characters can then build the right word.

| Class | What it changes |
| :--- | :--- |
| [`CharROVER`](algorithms/CharROVER.md) | ROVER with characters in place of words |
| [`TwoLevelROVER`](algorithms/TwoLevelROVER.md) | Words first, then characters where the words are undecided |
| [`CharVote`](algorithms/CharVote.md) | No alignment: character 1 against character 1, and so on |
| [`WeightedCharVote`](algorithms/WeightedCharVote.md) | The same, with a ranking of the sources |
| [`ISRIVote`](algorithms/ISRIVote.md) | The vote of the ISRI program for OCR |

## Translations

Two good translations can have different word orders, and a plain alignment then fails.

| Class | What it changes |
| :--- | :--- |
| [`ConsensusMT`](algorithms/ConsensusMT.md) | It moves the phrases into the order of one translation, then aligns and votes |
| [`MultiSkeletonMT`](algorithms/MultiSkeletonMT.md) | It does this once with the word order of each translation, and keeps the result closest to all of them |

## Choose one source and mix nothing

A vote can build a sentence that nobody wrote. When you need a whole answer from one source, use one of these classes. Only `HybridSelect` can also give the result of a vote.

| Class | Which source wins |
| :--- | :--- |
| [`MajoritySelect`](algorithms/MajoritySelect.md) | The answer that most sources give, as in self-consistency for language models |
| [`WeightedSumSelect`](algorithms/WeightedSumSelect.md) | The answer with the largest sum of weights |
| [`WeightedAverageSelect`](algorithms/WeightedAverageSelect.md) | The answer with the largest mean weight |
| [`MBRSelect`](algorithms/MBRSelect.md) | The text that is closest to all the others |
| [`ConfidenceSelect`](algorithms/ConfidenceSelect.md) | The text with the highest confidence |
| [`WeightedWordVote`](algorithms/WeightedWordVote.md) | The answer with the most points, from a ranking of the sources |
| [`BAYCOM`](algorithms/BAYCOM.md) | The answer with the best evidence: how often its sources were right before, and how sure they are, learned with `fit` |
| [`SequenceMajorityVoting`](algorithms/SequenceMajorityVoting.md) | The text closest to the mean of all embeddings |
| [`SequenceMaximumSimilarity`](algorithms/SequenceMaximumSimilarity.md) | The text with the most similar embedding to the others |
| [`RASA`](algorithms/RASA.md) | The text closest to a mean embedding in which reliable sources count more, learned with `fit` |
| [`HybridSelect`](algorithms/HybridSelect.md) | The vote when the sources agree, else a whole source |
| [`OracleSelect`](algorithms/OracleSelect.md) | Not for real use: the best source, found with the correct answer |

## Who spoke when

Speaker diarization gives stretches of time with a speaker name, not words. Each system also makes up its own names, so "speaker 1" of one system can be "speaker B" of another.

| Class | What it changes |
| :--- | :--- |
| [`IntervalVote`](algorithms/IntervalVote.md) | A vote on each stretch of time, when all sources use the same names |
| [`DOVER`](algorithms/DOVER.md) | It finds out which names mean the same speaker, then votes |
| [`DOVERLap`](algorithms/DOVERLap.md) | The same for recordings where people talk at the same time |
| [`MultiAnchorDOVER`](algorithms/MultiAnchorDOVER.md) | `DOVER` from each source as the start, then a vote of the results |
| [`GlobalMappingDOVER`](algorithms/GlobalMappingDOVER.md) | `DOVER` with the name matching of `DOVERLap` |

## Build your own

`ROVER` takes a `voter`, an `aligner` and `policies`, so you can mix the ideas of this page or [add a part of your own](extend.md). [Concepts](concepts.md) has the terms, and the [contract](contract.md) has the exact rules.

---
[← Concepts](concepts.md) · [Home](index.md) · [Choose a class →](choose.md)
