# Robustness

**In short.** This page says how pyrover is tested with large amounts of random input, to find crashes and broken results. You do not need this page to use ROVER.

The main facts:

- A program makes random inputs, also odd ones such as empty lists and emoji, and gives them to the classes.
- It checks rules on each result, for example that the alignment keeps the words of each system. The exceptions are stated below.
- In a run of 100,000 cases, no case failed. Some of the cases ended in an expected refusal of the input.
- The run does not reach each class, and it does not check that the scores are right.

## Common tasks

- I want the outcome of the large run: [result](#result).
- I want to know which rules are checked: [invariants](#invariants).
- I want to know what is not tested: [not checked](#not-checked).
- I want to run it: [command](#command), or [run the tests](#run-the-tests).

## The fuzz test

`bench/fuzz.py` feeds random sources to the engines and checks the invariants of the network. `tests/test_fuzz.py` runs the same generator and checks on 300 cases with a fixed seed.

## Command

```
python bench/fuzz.py --cases 100000 --seed 0 --out docs/data/fuzz.json
```

The command prints the number of cases in and out, the number of cases for each class, and each failure. A failure has its case seed and a minimal repro. The shrinker removes sources and tokens, then times, confidences and weights, while the failure holds.

| Option | What it does |
| :--- | :--- |
| `--out` | Also writes the counts of each engine to a JSON file. |
| `--hash-cases N` | The size of the `PYTHONHASHSEED` check (default 1,000, 0 skips it). |
| `--perm-every N` | Checks the permutation of sources on each N-th case (default 10, 0 skips it). |

## Inputs

A seeded `random.Random` makes each case.

- 0 to 6 sources of 0 to 40 tokens each.
- Token values: `str` (ASCII, accented letters, a combining mark, CJK, an emoji, the empty string, a space), `int`, `tuple` (also the empty tuple) and a frozen dataclass. Never `None`.
- Sources: all equal, one source, edits of one base text (made with `pyrover.sim`), or fully random.
- Times: none, all, or a mix of timed and untimed sources. Times increase, and zero-length tokens occur. A few tokens have a `start` and no `end`.
- Confidences: none, all, or a mix. Weights: all 1, or random in (0, 5).

The engines are:

- Every class that `pyrover.cli.accepted_classes` returns.
- The thirteen classes of `pyrover.cli.fit_classes`: `BAYCOM`, `BayesROVER`, `IROVER`, `MemoryBasedROVER`, `NaiveBayesROVER`, `PrecisionRecallROVER`, `TagPairROVER`, `TagPrecisionROVER`, `TotPrecisionROVER`, `WPDVContextROVER`, `WPDVROVER`, `WeightedCharVote`, `WeightedWordVote`. Each is fitted on 1 to 4 generated training items with a reference and then run.
- `TwoLevelROVER` with each `align` and `contested`.
- `ROVER` with each source order (`given`, `weight`, `canonical`, `centroid`) and each aligner (progressive, anchored, exact, `boundary="unit"`, positional).
- `POAROVER` and `ROVER(aligner=POAligner(cost))` with `ZeroOne`, `CharCost` and `TimeCost(untimed=1.0)`.
- One to three of `Abstain`, `Protect`, `Blend` and `Arbitrate` with random settings on `ROVER` or `MinRiskROVER`.

### Which refusals are correct?

A refusal is a `ValueError` that the engine raises on purpose. The fuzz counts it as correct only when the message and the input fit one of these rules:

| Engine | Input | Message |
| :--- | :--- | :--- |
| `AvgConfidenceROVER`, `MaxConfidenceROVER`, `ConfidenceSelect` | a token without `conf` | missing confidence |
| `TimeROVER`, `FrameROVER` | a token without times | no times |
| `LabelROVER`, `TotPrecisionROVER`, `TagPrecisionROVER`, `PrecisionRecallROVER`, `TagPairROVER`, `WPDVROVER`, `WPDVContextROVER`, `MemoryBasedROVER`, positional aligner | sources with unequal token counts | token count |
| `IROVER` | training items with no slot where two or more candidates exist and the reference fills the slot 1:1. The fuzz finds this with `ProgressiveAligner` and `align`, and does not call `IROVER` | no slot with disagreement |
| `TotPrecisionROVER`, `TagPrecisionROVER`, `PrecisionRecallROVER`, `TagPairROVER`, `WPDVROVER`, `WPDVContextROVER`, `MemoryBasedROVER` | a training source with another token count than its reference (the generator never makes one) | tokens, the reference has |
| `Select` classes, `FrameROVER`, `CharVote` | no source | no source to choose from |
| `Abstain` with `outcome="keep_anchor"`, `Protect` | an `anchor` that is outside `0 .. n - 1`, or a name that matches a number of sources other than 1 | the message names that anchor |

### What is a failure?

Any other exception, and any run that takes more than 20 s of CPU time, is a failure. A refusal of a valid anchor is a failure. The timer is `ITIMER_PROF`, so the time limit works on Unix only. A run that waits and uses no CPU is not stopped.

Classes that need confidences or times (`AvgConfidenceROVER`, `MaxConfidenceROVER`, `ConfidenceSelect`, `TimeROVER`, `FrameROVER`) get fully confident or fully timed sources in at least 80 % of their cases.

## Invariants

| Id | Invariant |
| :--- | :--- |
| I1 | Each token of each source is in exactly one cell. Each slot has one cell for each source. For `ISRIVote`, a token is in at most one cell, and a source lacks only the characters after the round where the null candidate wins ([ISRIVote](algorithms/ISRIVote.md)). |
| I2 | The cells of one source, read in slot order, give its token indexes `0 .. n - 1` in order. For `ISRIVote`, they give them in order with only runs of the tail of a region missing. Each run starts after a slot whose decision is null, which is the last slot of the region. The next slot is an agreement slot that holds the index after the run, or the network ends. |
| I3 | There is one decision for each slot, in slot order. A decision with key `None` has no tokens. `Result.tokens` are the tokens of the decisions. |
| I4 | Each output token value is a value of a cell of its slot. The exceptions are a decision with the flag `joined`, `convention`, `split_merge` or `unproposed`, and the mask of a decision with the flag `abstained`. For `ConfusionNetworkCombination` and `MaxPosteriorCombination`, the values of a bin are the cell values. |
| I5 | `Decision.cells` points to tokens that exist, and equals `Slot.cells`. |
| I6 | When all sources are equal in values and times, and each source has increasing times, the output starts do not decrease (rule 1 of [Output times](times.md) gives the tokens of one source). The contract promises no order in other cases, so the fuzz checks no other case. |
| I7 | The same input gives the same output under `PYTHONHASHSEED` 0 and 1. A subprocess checks this on 1,000 cases. |
| I8 | With `order="canonical"` and with `order="centroid"`, a permutation of the sources gives the same decisions. This runs on each 10th case. |
| I9 | Each flag name is a name that a page lists. `Decision.agreement` is from 0 to 1. It is 0 only when the vote chose an `unproposed` winner, also after a policy replaced that winner. `time_source` is a source index. `Result.to_dict()` gives JSON when the values are `str` or `int`. `Result.chunks(3)` gives back the output tokens. |

## Result

No case failed in a run with `--cases 100000 --seed 0` on one core: 100,000 cases in, 100,000 out. 90,634 cases ran and passed. 9,366 cases ended in a refusal from the table above. The run found no permutation difference and no difference between the two hash seeds (1,000 cases).

The fit classes ran in 4,547 cases, `POAROVER` in 3,609, `ROVER` with `POAligner` in 2,477, `TwoLevelROVER` in 6,223, `CharROVER` in 1,129, `ISRIVote` in 1,133 and `IterativeROVER` in 1,207.

### How many cases does a class refuse?

The run prints the refused share of each class. The largest measured share is 0.41 (`TagPrecisionROVER`).

The command fails when a class with 200 cases or more has a share above 0.5. The largest measured share is 0.09 below this ceiling. A class that refuses more no longer tests its output. The ceiling is a choice of the fuzz, not a rule of the contract.

![TagPrecisionROVER refuses the largest share of its cases, 0.41. The ceiling of the fuzz is 0.50.](img/fuzz.png)

`docs/img/plot_results.py` makes this figure from `docs/data/fuzz.json`.

| Class | Refused share |
| :--- | ---: |
| `TagPrecisionROVER`, `TotPrecisionROVER` | 0.41 |
| `MemoryBasedROVER` | 0.40 |
| `IROVER` | 0.38 |
| `WPDVROVER` | 0.37 |
| `WPDVContextROVER`, `LabelROVER` | 0.35 |
| `TagPairROVER` | 0.34 |
| `PrecisionRecallROVER` | 0.33 |
| `FrameROVER` | 0.22 |
| `MinRiskROVER` (with the policies) | 0.20 |
| `ConfidenceSelect` | 0.18 |
| `TimeROVER`, `CharVote`, `ROVER` (with the aligners and policies) | 0.10 |
| `AvgConfidenceROVER`, `MaxConfidenceROVER`, `HybridSelect`, `WeightedAverageSelect` | 0.09 |
| `MajoritySelect`, `MBRSelect`, `WeightedSumSelect` | 0.08 |
| every other class | 0 |

### Which classes does it not run?

The fuzz runs the classes whose needs in `catalogue()` are only confidences, times or a fit with references. Each class that it does not run has another need, such as a language model, intervals, weights as an argument or a fit without references.

The fuzz prints the catalogue classes that it does not run: `AcousticROVER`, `AgreementROVER`, `CATD`, `ClassAwareROVER`, `DOVER`, `DOVERLap`, `DawidSkeneROVER`, `GlobalMappingDOVER`, `HRRASA`, `IntervalVote`, `LMNetworkROVER`, `LMROVER`, `LMSearchROVER`, `MultiAnchorDOVER`, `NBestROVER`, `OneCoinROVER`, `OracleROVER`, `OracleSelect`, `RASA`, `SequenceMajorityVoting`, `SequenceMaximumSimilarity`, `SystemWeightedConfidenceROVER`, `WPDVWordROVER` and `WeightedROVER`. `tests/test_fuzz.py` pins the names of the classes that it runs and of those that it does not.

Because of these fixed lists, a class that stops working cannot drop out unseen.

### How is the fuzz itself tested?

A defect that a run finds gets one `xfail(strict=True)` test with the shrunk repro.

The tests check the fuzz itself. A planted defect in the library fails them:

- a wrong refusal of a valid anchor, or a refusal of a valid named anchor.
- a tie key that depends on `hash`.
- a refusal of `IROVER.fit` when the training data has a disagreement.
- a fit that fails on the probe data.
- a token that `Network.merge` drops in a merge step or a split step.
- a cell that `ISRIVote` empties in an agreement slot or in a round slot.
- the defects that invariants I1 to I5 and I8 cover.

`Network.merge` has a unit test for a multi-item step and a multi-slot step, because no aligner that the fuzz runs makes them.

## Run the tests

```bash
.venv/bin/pytest tests/                          # the default run, without the slow tests
.venv/bin/pytest tests/ -m slow                  # only the slow tests
.venv/bin/pytest tests/ -m "slow or not slow"    # every test
```

**The default run** checks most rules on a small fixed sample. It is for your own work.

**The slow tests** repeat these checks on thousands of random cases, on every seed of a simulation and on every row of a large reference file. A few checks are only in the slow run.

The GitHub workflow runs every test, and so does the check before a release.

## Not checked

- The time rules 2 and 3 of [Output times](times.md): the borrowed span split into equal parts, and interpolation.
- Rule 5 is checked only as far as a null decision has no tokens. `Decision.time_source` is checked only to be a source index.
- I6 holds only for sources that are identical and fully timed. For other sources, the contract promises no order, and the fuzz checks none.
- The values of scores, margins and weights. The fuzz checks that they are the same under two hash seeds, not that they are right.
- The slowest inputs. The random cases of this run do not include every slow one. `MultiSkeletonMT` is slow on long sources that have only a few distinct words ([limits](algorithms/MultiSkeletonMT.md#limits)).
- Custom `key` functions, `MemberGaps`, `segment_bounds`, `LMROVER`, `LMNetworkROVER`, `LMSearchROVER` and the classes that need an argument other than a fit.

---
[← Performance](performance.md) · [Home](index.md) · [Glossary →](concepts.md)
