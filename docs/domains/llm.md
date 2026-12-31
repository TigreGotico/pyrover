# Language model samples

**In short.** A language model can answer the same question several times, and the answers differ. pyrover takes the answer that most of them reach. This page is for people who call such a model and want a steadier answer.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import MajoritySelect

texts = ["so it is 7", "I think 7", "maybe 3", "7"]
selection = MajoritySelect(key=lambda h: h.tokens[-1].value).combine(texts)
print(selection.text, selection.index)
```

```text
so it is 7 0
```

Three of the four outputs end in 7, so the output is the first of those three. The `key` tells pyrover to read the answer from the last word.

## Common tasks

- Trust some answers more, from token log probabilities: [Weights from token log probabilities](#weights-from-token-log-probabilities).
- Answers with no fixed form, such as summaries: [Free-form output](#free-form-output).
- See what was measured: [Measurement](#measurement).

## How it works

A language model can give m sampled outputs for one question. Self-consistency (Wang et al. 2022) takes the answer that most samples reach. pyrover has this vote in [MajoritySelect](../algorithms/MajoritySelect.md).

pyrover makes no call to a model and imports no model library. The caller gives the sampled outputs, and the token log probabilities when they exist.

## Fixed answer

The task has a fixed answer, such as a number or a choice.

1. Sample m outputs. Each output holds the reasoning and the answer.
2. Use `key` to read the answer of each output. A `key` of `None` for an output skips that output.
3. Use `MajoritySelect` to take the answer with the most votes.

The [example](#example) at the top does these steps.

The output is a source of the winning answer, not a rewrite of the answer. When several sources have that answer, the output is the first of them.

### Weights from token log probabilities

A model can say how probable each token of its answer was. A log probability is the logarithm of such a number: the closer to 0, the more probable. `sample_weights` turns these numbers into one weight for each sample.

#### What the paper says

The paper says: "one can also weight each (r_i, a_i) by P(r_i, a_i | prompt, question) when aggregating the answers" (p. 3). The probability has two forms:

- "the unnormalized probability of the model generating (r_i, a_i) given (prompt, question)";
- "we can normalize the conditional probability by the output length", Eq. 1: exp((1/K) sum of the log probabilities of the K tokens).

#### What `sample_weights` does

`sample_weights` gives one weight for each sample from its token log probabilities.

| Setting | Meaning | Score of a sample |
| :--- | :--- | :--- |
| `normalize=True` | Eq. 1 | the mean of its log probabilities |
| `normalize=False` | the unnormalized probability | the sum |

The function returns exp(score - best score), so the best sample has weight 1.0.

```python
from pyrover import WeightedSumSelect
from pyrover.llm import sample_weights

texts = ["so it is 7", "I think 7", "maybe 3"]
logprobs = [[-0.2, -0.2, -0.4, -0.4], [-0.3, -0.3, -0.3], [-0.1, -0.1]]
weights = sample_weights(logprobs)
selection = WeightedSumSelect(key=lambda h: h.tokens[-1].value).combine(texts, weights)
print([round(w, 3) for w in weights])
print(selection.text, selection.index, [round(s, 3) for s in selection.scores])
```

```text
[0.819, 0.819, 1.0]
so it is 7 0 [0.621, 0.621, 0.379]
```

The mean log probabilities are -0.3, -0.3 and -0.1. The weights are exp(-0.2) = 0.819, 0.819 and 1.0. The answer 7 has the share 1.638 / 2.638 = 0.621.

#### Why the best weight is 1.0

`sample_weights` subtracts the best score before `exp`. This shift is a choice of pyrover. It keeps the weights of long outputs from underflowing to 0.0. The shift only raises weights.

- It changes no choice of `WeightedSumSelect`, because the score is a share of the total weight.
- In `WeightedAverageSelect` the score carries the scale of the weights, and a tie is a difference of 1e-12 or less. So the shift changes no vote while the weights are not below about 1e-12.

The weights of `sample_weights` are safe in this way, because the best weight is 1.0.

### The weighted average

[WeightedAverageSelect](../algorithms/WeightedAverageSelect.md) is the weighted average of the paper: "each a gets a score of its weighted sum divided by sum_{i=1}^{m} 1(a_i = a)" (p. 3). The paper reports that it "results in a much worse performance". [WeightedSumSelect](../algorithms/WeightedSumSelect.md) is the weighted sum.

### Very small weights

A weight below the smallest normal float, `sys.float_info.min` (about 2.2e-308), is raised to it. `Hypothesis` refuses a weight of 0.0, and a product with a smaller float loses its digits. Such a sample takes part with almost no weight.

This happens when the score of a sample is about 708 or more below the best score:

- with `normalize=False` and long outputs;
- with a normalized sample of one token with a very low log probability.

## Free-form output

The output has no fixed answer, such as a summary or a sentence. `MBRSelect` takes the sample with the lowest expected edit distance to the other samples. `ROVER` over the words can combine short outputs. The paper does not test these two uses, and this page gives no measurement for them.

## Length and the unnormalized weight

The unnormalized weight favours short samples. It is the product of the probabilities of the tokens of a sample, so it falls with every extra token. It helps when the wrong samples are longer than the correct ones, and it hurts when the correct samples are longer.

The normalized weight (Eq. 1) is the geometric mean of the token probabilities, and it removes the length.

## Measurement

In a simulation, the normalized weighted sum is better than the majority vote in most runs where the log probabilities carry information.

The script is `bench/llm.py`. It runs 3 settings. Every setting and every number of the simulation is a choice of the script. The simulation is not a model of a real language model, and the table does not reproduce the paper.

The paper reports, on real models (Table 1, PaLM-540B), the normalized weighted sum close to the majority vote and the unnormalized weighted sum below it.

### How it is measured

Common to the 3 settings:

- There are 400 questions. Each question has m samples, with m = 5, 10 and 20.
- The chance p that a sample is correct is drawn for each question from the uniform range 0.25 to 0.85.
- A wrong sample takes one of 4 wrong answers, with the shares 0.5, 0.25, 0.15 and 0.10. So wrong samples often agree.
- The log probability of a token is minus an exponential draw. The length of a sample is uniform in a range.
- `delta` is the accuracy of a method minus the accuracy of the majority vote. It has the paired bootstrap of `pyrover.bootstrap`: B = 2000 and 0.025 in each tail, which is a two-sided 95 % interval.
- Each seed makes new questions and new samples. There are 5 seeds.

The settings:

| Setting | Tokens, correct | Tokens, wrong | Mean of minus log probability, correct | Mean of minus log probability, wrong |
| :--- | :--- | :--- | :--- | :--- |
| `flat` | 20 to 40 | 20 to 40 | 0.30 | 0.30 |
| `informative` | 20 to 40 | 20 to 40 | 0.30 | 0.36 |
| `long-correct` | 30 to 60 | 20 to 40 | 0.30 | 0.36 |

In `flat` the weights carry no information. In `informative` a correct sample is a little more probable for each token. In `long-correct` the correct samples are also longer.

### How to read the table

- Each cell gives the mean accuracy over the 5 seeds.
- For a method other than the vote, the brackets give the mean `delta`, then the seeds above and below as "above/below". An interval above 0 or below 0 excludes 0. The other seeds hold 0.
- The accuracy and the interval of each seed are in `docs/data/llm.json`.

### Results

![In the settings informative and long-correct, the normalized weighted sum has 2.7 to 6.5 points more accuracy than the majority vote, and the 95 % interval is above 0 in 28 of 30 runs. In long-correct, the unnormalized weighted sum falls to 26.5 %.](../img/llm.png)

`docs/img/plot_results.py` makes this figure from `docs/data/llm.json`.

| Setting | m | first | majority | sum norm. | sum unnorm. | mean norm. | mean unnorm. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `flat` | 5 | 0.546 (-0.146, 0/5) | 0.692 | 0.691 (-0.001, 0/0) | 0.566 (-0.126, 0/5) | 0.418 (-0.274, 0/5) | 0.498 (-0.194, 0/5) |
| `flat` | 10 | 0.555 (-0.230, 0/5) | 0.784 | 0.785 (+0.001, 1/0) | 0.607 (-0.178, 0/5) | 0.285 (-0.500, 0/5) | 0.429 (-0.355, 0/5) |
| `flat` | 20 | 0.540 (-0.276, 0/5) | 0.816 | 0.819 (+0.004, 0/0) | 0.637 (-0.179, 0/5) | 0.170 (-0.646, 0/5) | 0.346 (-0.470, 0/5) |
| `informative` | 5 | 0.546 (-0.146, 0/5) | 0.692 | 0.736 (+0.045, 5/0) | 0.696 (+0.005, 0/0) | 0.702 (+0.010, 0/0) | 0.654 (-0.038, 0/1) |
| `informative` | 10 | 0.555 (-0.230, 0/5) | 0.784 | 0.816 (+0.032, 4/0) | 0.777 (-0.007, 0/0) | 0.691 (-0.094, 0/4) | 0.665 (-0.120, 0/5) |
| `informative` | 20 | 0.540 (-0.276, 0/5) | 0.816 | 0.843 (+0.028, 5/0) | 0.835 (+0.020, 2/0) | 0.705 (-0.111, 0/5) | 0.652 (-0.164, 0/5) |
| `long-correct` | 5 | 0.548 (-0.145, 0/5) | 0.693 | 0.757 (+0.065, 5/0) | 0.356 (-0.337, 0/5) | 0.715 (+0.022, 2/0) | 0.310 (-0.383, 0/5) |
| `long-correct` | 10 | 0.541 (-0.224, 0/5) | 0.764 | 0.793 (+0.029, 4/0) | 0.286 (-0.479, 0/5) | 0.705 (-0.060, 0/2) | 0.177 (-0.587, 0/5) |
| `long-correct` | 20 | 0.569 (-0.258, 0/5) | 0.827 | 0.854 (+0.027, 5/0) | 0.265 (-0.562, 0/5) | 0.711 (-0.116, 0/5) | 0.090 (-0.737, 0/5) |

### What the table shows

**One sample** is worse than the majority vote in every seed of every setting.

**`flat`**, where the weights carry no information:

- The mean accuracy of the normalized weighted sum is within 0.004 of the vote. One of its 15 intervals is above 0, and the others hold 0.
- The other 3 variants are much worse than the vote in all 5 seeds. With no information in the weights, they still let one heavy sample outweigh the others, and the unnormalized weights vary the most.

The paper explains its own result for the normalized weighted sum (close to the vote) in the same way: "the normalized conditional probabilities P(r_i, a_i | prompt, question) are quite close to each other" (p. 3).

**`informative`**, where a correct sample is a little more probable:

- The normalized weighted sum is better than the vote in 14 of 15 runs and never worse.
- The unnormalized weighted sum is about equal to the vote: above it in 2 of 5 seeds at m = 20, and not clearly different elsewhere.
- The weighted averages are worse than the vote at m = 10 and 20, in 4 or 5 of 5 seeds.

**`long-correct`**, where the correct samples are also longer:

- The normalized weighted sum is better than the vote in 14 of 15 runs.
- The unnormalized weighted sum is far worse than the vote in all 15 runs, because it penalises the correct samples for their length.
- The unnormalized weighted average has the lowest accuracy of the four variants in all 15 runs. No interval between the variants exists.

**Over all settings:**

- The weighted average is below the vote in most runs, as the paper reports. It is above the vote in 2 of 5 seeds only in `long-correct` at m = 5.
- The unnormalized variants are better than the vote in none of the 3 settings, except the 2 seeds named above.
- A setting in which wrong samples are longer than the correct ones would make them better by construction, for the reason in the section on [length](#length-and-the-unnormalized-weight).

## Limits

- The answer extraction is the work of the caller. A `key` of `None` skips a sample. The skipped sample keeps its weight in the divisor of the weighted sum, and it has no score.
- `sample_weights` needs the log probabilities of every token of every sample. The caller gets them from the model.
- With the default `key`, two samples vote together only when all their tokens are equal.
- The weights come from the model. The paper notes that the model "is not well calibrated" (p. 3, footnote 2), so a weight is not a measure of the correctness of a sample.

## Source

Key `wang2022`: Wang et al. 2022, p. 3 (the majority vote, Eq. 1 and Table 1). See [sources](../sources.md).

---
[← Grapheme-to-phoneme](g2p.md) · [Home](../index.md) · [Crowd answers →](crowd.md)
