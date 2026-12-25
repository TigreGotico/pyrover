# NBestROVER

**In short.** A speech recogniser can give not one text but a list of its best guesses, each with a score. This class lets all the guesses of all systems vote, and a guess with a better score counts for more.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

System A: "the x sat" with 0.55 and "the y sat" with 0.45. System B: "the z sat" with 0.55 and "the y sat" with 0.45. Both weights are 1.

```python
import math
from pyrover import NBestList, NBestROVER

a = NBestList(["the x sat", "the y sat"], [[math.log(0.55)], [math.log(0.45)]], source="A")
b = NBestList(["the z sat", "the y sat"], [[math.log(0.55)], [math.log(0.45)]], source="B")
print(NBestROVER()([a, b]))  # the y sat
```

The first guesses of the two systems differ in the second word: "x" and "z". Both systems have "y" as their second guess, and the two second guesses together (0.45 + 0.45 = 0.9) beat each first guess (0.55). `ROVER` sees only the first guesses.

## When to use it

- Use it when you have lists of guesses with log scores, from one system or from several.
- Do not use it when you have one text from each system (use [`ROVER`](ROVER.md)).
- Do not expect a gain from the list of one recogniser: in a measurement it did not beat the first guess of the list.

**Label: recommended.** No gain shown: on the lists of one recogniser, `NBestROVER` had 0.071 points more errors than the first hypothesis [+0.000, +0.148], and it is the class to start with for N-best lists, those of one recogniser included ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | `None` (all 1.0) | One weight `mu_i` for each system, a finite number greater than 0. `combine(weights=...)` wins over this value. |
| `order` | `"weight"`, or `"given"` with `aligner` | The merge order of the aligner. With `aligner`, give the order to the aligner. |

Other keyword arguments (`tokenizer`, `detokenizer`, `normalizer`, `policies`, `cost`, `gaps`, `segment_bounds`) go to `ROVER`. `voter` raises `TypeError`.

`NBestList(hypotheses, scores, lambdas=None, source="")`:

| Parameter | Meaning |
| :--- | :--- |
| `hypotheses` | One or more `Hypothesis` objects or texts. The weight and the source name of a `Hypothesis` object are not used. |
| `scores` | One sequence of log scores for each hypothesis, all of the same length J, at least 1. |
| `lambdas` | J weights of the scores. Default: all 1.0. |
| `source` | The name of the system, the prefix of the source names. Give each system its own name when a policy names an anchor: two sources with one name are an error there. |

Every score and weight is a finite real number. `posteriors()` raises `ValueError` when a weighted sum of scores is not finite, or overflows on the way.

## Algorithm

`NBestROVER` is the N-best ROVER of Stolcke et al. (2000), section 5.2. Each system gives a list of hypotheses with log scores. All hypotheses of all systems vote in one network. The weight of a hypothesis is the weight of its system times its posterior in the list of its system.

The paper: "The "N-best ROVER" algorithm starts by word-aligning N-best hypotheses h from multiple systems S_i. Each system computes its own word posterior estimates by log-linear score weighting, followed by normalization over all hypotheses".

Equation (1), in plain text:

```
P_i(w|X) = ( sum over the h that contain w of exp(sum_j lambda_ij * s_ij(h|X)) )
           / ( sum over all h of exp(sum_j lambda_ij * s_ij(h|X)) )
```

`w` is a word hypothesis and `s_ij(h|X)` is the j-th log score of hypothesis `h` in system `S_i`.

Equation (2): "The combined posterior is computed as a linear combination", `P(w|X) = sum over i of mu_i * P_i(w|X)`.

The paper adds: "This way, for example, two second-ranked hypotheses could override a 1-best hypothesis if the combined posterior is high enough."

## Steps in pyrover

1. `NBestList.posteriors()` gives `P_i(h) = exp(a_h) / sum of exp(a_h')` with `a_h = sum_j lambda_j * s_j(h)`. The sum over the hypotheses that contain a word is the sum of the weights that the vote adds up (step 4).
2. Each hypothesis becomes one source with the weight `mu_i * P_i(h)`, the name `"<list.source>#<rank>"` (rank from 1, in the given order) and the tokens of the hypothesis.
3. All sources go into one network with `ProgressiveAligner`, by default the heaviest hypothesis first.
4. `pyrover.voting.FrequencyVoter` scores a word with its summed weight divided by the total weight. That is equation (2) divided by the sum of the `mu_i`. The division does not change which word wins.

**The merge order.** The paper aligns all hypotheses of all systems but gives no merge order. The default order `"weight"` (the heaviest hypothesis first) is the choice of pyrover. Hypotheses of equal weight keep the order of the caller. Pass `order=` for another order ([order](../order.md)).

**Very large and very small scores.** The largest `a_h` is subtracted before `exp`, so large scores do not overflow. A posterior that underflows stays 0.0.

**The [example](#example).** In [slot](../concepts.md#glossary) 1, "y" has (0.45 + 0.45) / 2 = 0.45, and "x" and "z" have 0.275 each. The second-ranked "y" of both systems beats the two first-ranked words. `ROVER` of the two first-ranked texts has a tie between "x" and "z".

## Dropped hypotheses

A hypothesis with the weight 0.0 does not enter the network, and its weight in the vote is 0. It is in `Result.dropped` with the weight `mu_i` of its system.

- A policy can name it as `anchor` ([policies](../policies.md)): it is silent in every slot.
- A number as `anchor` is an index into the sources of the network, and the dropped hypotheses are not in it.

## Run on N-best lists

On the lists of one recogniser, no difference is shown between `NBestROVER` and the first hypothesis of the list. `bench/nbest_lists.py` makes this comparison on the WSJ files of [HyPoradise](https://huggingface.co/datasets/PeacefulData/HyPoradise-v0) (Chen et al. 2023, tagged MIT by the publisher).

Each item has 5 hypotheses of one recogniser with their scores, so this is a vote inside one list and not a combination of systems. The script gets both files (30 MB) into `DIR`.

```bash
uv pip install -e .
python bench/nbest_lists.py --data DIR --work WORK --jobs 2
```

### Method

- **Factor of the score.** It takes 0, 0.5, 1, 2, 5, 10, 20 and 50 on 2,000 random training lists, and the factor with the fewest word errors of `NBestROVER` is used.
- **Other systems.** [MBRDecoding](MBRDecoding.md) and [MBRSelect](MBRSelect.md) take the same weights. The table also has the hypothesis of each list with the fewest errors, which is a bound and needs the reference.
- **Group.** The group of the intervals and of the test is the reference text: the test file has 836 utterances with 775 distinct references, and the repeats of one sentence are not independent.
- **Speakers.** The files name no speaker, so an interval can be too narrow.
- **Text.** The text is scored as published. Of the 14,038 tokens of the first hypotheses of the test file, 89 hold a comma, a point or a dollar sign, and 163 hold one of these or a hyphen. No reference does.
- **Equal lists.** In 332 of the 836 lists the five hypotheses are one text, so every system gives the first hypothesis there.

The script writes `docs/data/nbest.json`. `WORK` keeps the partial results, so a second start continues the run. `--dry` runs the script on invented lists.

### Result

| System | Kind | Word error rate, 95 % interval | Difference to the first hypothesis, 95 % interval |
| :--- | ---: | ---: | ---: |
| the first hypothesis | comparator | 6.03 [5.22, 6.89] | - |
| `NBestROVER` | main | 6.10 [5.29, 6.96] | +0.071 [+0.000, +0.148] |
| `MBRDecoding` | exploratory | 6.10 [5.29, 6.96] | +0.071 [+0.000, +0.148] |
| `MBRSelect` | exploratory | 6.10 [5.29, 6.96] | +0.071 [+0.000, +0.148] |
| best hypothesis of the list | bound, needs the reference | 4.56 [3.83, 5.36] | -1.469 [-1.752, -1.196] |

`NBestROVER` had 0.071 points more errors than the first hypothesis [+0.000, +0.148], p = 0.097799. After the Holm correction over the 18 main comparisons (Holm p = 0.586794), no difference is shown. This is not proof of equality. This is a main comparison of the planned runs.

`NBestROVER`, `MBRDecoding` and `MBRSelect` have the same word error rate, interval and difference. The file holds no outputs, so it does not show that they give the same output on each list.

The factor of the score is 50, the largest value of the grid. A wider grid can give another factor.

![Word error rate on N-best lists: the first hypothesis 6.03 %, NBestROVER 6.10 %, and the best hypothesis of each list 4.56 %.](../img/nbest.png)

`docs/img/plot_results.py` makes this figure from `docs/data/nbest.json`.

## Limits

- No reader for an N-best file format exists. The caller builds each `NBestList`.
- The scores must be log scores. Probabilities give wrong posteriors.
- The alignment of many hypotheses is slower than the alignment of the 1-best texts: the cost grows with the total number of hypotheses ([performance](../performance.md)).
- One run on the lists of one recogniser measures this class.

## Source

Key `stolcke2000`: Stolcke et al. 2000, section 5.2 (PDF p. 4). See [sources](../sources.md).

---
[← MaxPosteriorCombination](MaxPosteriorCombination.md) · [Home](../index.md) · [MBRDecoding →](MBRDecoding.md)
