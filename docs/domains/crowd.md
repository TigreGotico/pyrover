# Crowd answers

In a crowd task, several workers answer each item. A requester wants one answer for each item. CrowdSpeech (Pavlichenko, Stelmakh and Ustalov 2021) is a public set of crowd transcriptions of speech. Each recording has seven worker transcriptions. This page shows how to read the files, which pyrover classes apply, and how they compare with the published baselines.

## Read the files

`read_crowd` reads a crowd file into `{item: [Hypothesis, ...]}`. The source of each `Hypothesis` is the worker. See [Crowd answers](../io.md#crowd-answers) for the rules.

```python
from pyrover import ROVER, read_crowd

text = (
    "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"
    "clip1\tthe red cup\tw1\n"
    "clip1\tthe red cap\tw2\n"
    "clip1\tthe bed cup\tw3\n"
)
print(ROVER()(read_crowd(text)["clip1"]))   # the red cup
```

The CrowdSpeech files have a header `INPUT:audio`, `OUTPUT:transcription`, `ASSIGNMENT:worker_id`. Some answers contain a line break and are in quotes, so use `read_crowd` and not a split on lines.

## Which classes apply

The seven workers of one recording are not the seven workers of the next recording. A class that learns one accuracy for each source index needs the same sources on every item.

| Applies | Class | Reason |
| :--- | :--- | :--- |
| Yes | `ROVER`, `CrowdKitROVER`, `CharROVER`, `TwoLevelROVER` | The vote uses no source identity. |
| Yes | `MBRSelect`, `MajoritySelect`, `HybridSelect` | The choice uses the answers of one item only. |
| Yes, as a bound | `OracleSelect` | It needs the reference. |
| No | `BayesROVER`, `DawidSkeneROVER`, `AgreementROVER`, `NaiveBayesROVER`, `IROVER`, `WeightedROVER` | They keep one accuracy or weight for each source index of the caller. |

In `pyrover/reliability.py`, `accuracies[i]` belongs to the source at index i of the caller. Index i is a position in the list, and in CrowdSpeech position i is a different worker on each item. A version for crowd data needs a table keyed by worker identity: the caller gives the worker of each position, the accuracy of a worker is counted over all items of that worker, and the vote reads the accuracy through the source name. Many workers answer few items, so the table also needs a prior for a worker with few answers. Such a version is not part of pyrover.

## Evaluation rule

The comparison uses the evaluation rule of the CrowdSpeech code (`baselines.py` and `agreement.py`, commit 7a43b79). The rule is not part of pyrover.

- The reference and each answer pass through `normalize`: lower case, `ё` to `е`, then the pattern `(\s{2,})|([^\w' ]|^\s+|\s+$)` is deleted. A run of two or more white-space characters is deleted, not replaced by one space, so the words on both sides of the run join.
- The metric is the mean over recordings of the word error rate of each recording. It is not the pooled word error rate.
- pyrover counts the errors of each recording with `edit_counts`. The script checks 20 recordings against its own edit distance.

The published Oracle takes, for each recording, the best of the seven answers. pyrover's Oracle is the mean over recordings of the lowest word error rate of the seven answers. It equals the published value to two decimals on all four splits.

The published Random is one random draw. pyrover reports the expected value: the mean over recordings of the mean word error rate of the seven answers.

The published ROVER is the own implementation of the authors, not `ROVER()` of pyrover. A difference between the two rows has more than one cause.

## Results

Word error rate in percent, mean over recordings. All numbers are in `docs/data/crowd.json`. Every class uses its default settings, except `ROVER(centroid)`, which is `ROVER(order="centroid")`. The classes and the settings are pyrover's choice.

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

Published numbers: Table 4 of Pavlichenko et al. 2021, page 9. Each split has the recordings and answers of Table 2: 2703 and 18921 (dev-clean), 2864 and 20048 (dev-other), 2620 and 18340 (test-clean), 2939 and 20573 (test-other). No reference is empty after normalisation.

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

Reading of the table:

- `ROVER(centroid)` and `CrowdKitROVER` beat `ROVER()` on all four splits: the interval excludes 0. `ROVER(centroid)` has the lowest mean on dev-clean, dev-other and test-other. `CrowdKitROVER` has the lowest mean on test-clean.
- `MBRSelect` is lower than `ROVER()` on dev-other. On the three other splits, its interval holds 0.
- `HybridSelect` differs from `ROVER()` by at most 0.01 point of pooled word error rate.
- `MajoritySelect` is far worse. In dev-clean, 1657 of 2703 recordings have two or more workers with the same string. In the other recordings all answers tie and the first answer wins, which is a random answer.
- `CharROVER` and `TwoLevelROVER` are worse than `ROVER()` on all four splits.
- `ROVER()`, `ROVER(centroid)`, `CrowdKitROVER`, `MBRSelect` and `HybridSelect` are below the published RASA and HRRASA on all four splits.
- `ROVER()` is 0.18 to 0.50 point above the published ROVER on each split. `CrowdKitROVER` is within 0.14 point of it.
- No class closes the gap to the Oracle.

## Reproduce

Use the Zenodo files. The Hugging Face copy of the set reads the dev-clean file for dev-other. Download the eight files of the Zenodo record 5574585 (`crowdspeech-<split>-crowd.tsv` and `crowdspeech-<split>-gt.txt` for the four splits) into one folder, then run:

```bash
python bench/crowd.py --data DIR
```

The command prints the counts of recordings and answers, then the table, and writes `docs/data/crowd.json`. Use `--splits dev-clean` to run one split and `--classes ROVER,MBRSelect` to run some classes. `CharROVER` takes about one minute for each split.

The bootstrap seed is 0. After normalisation, 11 answers in dev-clean, 10 in dev-other, 1 in test-clean and 4 in test-other are empty. They enter the vote as empty hypotheses.

## Data licence and attribution

The data is CC BY 4.0 (Zenodo record 5574585). The recordings and transcriptions come from LibriSpeech, also CC BY 4.0. The repository holds no copy of the data.

Pavlichenko, N., Stelmakh, I. and Ustalov, D. 2021. CrowdSpeech and VoxDIY: Benchmark Datasets for Crowdsourced Audio Transcription. NeurIPS Datasets and Benchmarks. arXiv:2107.01091. Key `pavlichenko2021` in [Sources](../sources.md).
