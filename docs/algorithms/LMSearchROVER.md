# LMSearchROVER

**In short.** A language model is a table of which words usually follow each other. This class lets the votes of the systems and that table decide together, and you set how strong the table is.

New to this? Read [Write your own part](../guide/custom-parts.md) first.

## Example

```python
from pyrover import ArpaLM, LMSearchROVER

bigrams = {("<s>", "I"): -0.2, ("I", "want"): -0.2, ("want", "to"): -0.3, ("want", "do"): -1.2,
           ("to", "go"): -0.4, ("do", "go"): -1.5, ("go", "</s>"): -0.3}
lm = ArpaLM(bigrams, {}, 2)
sources = ["I want do go", "I want do go", "I want to go"]
print(LMSearchROVER(lm, lm_weight=0.1)(sources))
print(LMSearchROVER(lm)(sources))
```

```text
I want do go
I want to go
```

Two sources wrote "do" and one wrote "to", so `ROVER` takes "do". With `lm_weight=0.1` the table has little say and "do" stays. With the default weight the table has more say, and "to" wins.

## When to use it

- Use it when you have a language model and data with correct answers to choose `lm_weight`. The default weight, 1.0, is strong: on crowd transcripts the best value tried was 0.05.
- Do not use it when you have no language model (use [`ROVER`](ROVER.md)).
- Do not use it when the model must only break draws (use [`LMROVER`](LMROVER.md)).

**Label: special case.** With a language model, `LMSearchROVER` had lower error than `ROVER()` on crowd transcripts ([planned comparisons](../benchmark.md#planned-comparisons)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `lm_weight` | `1.0` | The weight of the LM score. A finite number. |

The other parameters are those of [LMROVER](LMROVER.md#parameters).

## Algorithm

`LMSearchROVER` chooses the word sequence by the votes and an n-gram model together. Every candidate of every [slot](../concepts.md#glossary) is an option. Original to pyrover: no source defines this score or its weight.

### The score of a path

`ROVER` aligns the sources, scores the candidates of each slot and ranks them. The score of a path is `lm_weight` times its LM score, plus the sum of log10 of the vote score of each chosen candidate. The path with the best score wins.

The LM score, the search, the flag `lm_choice` and the model are those of [LMROVER](LMROVER.md#state-and-search).

### Very small scores

A vote score below the smallest normal float (about 2.2e-308) raises `ValueError`.

- The logarithm of a score of 0 or less is not defined. `pyrover.voting.MinRiskVoter` gives scores of 0 or less, so use another voter.
- A positive score below that limit does not keep the ratios between candidates, as the posteriors of [BayesROVER](BayesROVER.md) do not after an underflow.

### The example by hand

In the [example](#example), with the weight `w`: "do" scores `-3.4 w + log10(2/3)` and "to" scores `-1.4 w + log10(1/3)`. The two are equal at `w = log10(2) / 2`, about 0.15.

## Measurement

On crowd transcripts, `LMSearchROVER` had lower error than `ROVER()`. The comparison is a main comparison of the planned runs. After the Holm correction over the 18 main comparisons (Holm p = 0.000130), the error of `LMSearchROVER` is lower.

- **Data.** CrowdSpeech: each recording has the answers of seven workers.
- **Error rate.** The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other.
- **Interval.** The group of an interval is a block of 100 consecutive recording numbers, not a speaker.
- **Language model.** The pruned LibriSpeech 3-gram model of OpenSLR 11.
- **Settings.** dev-clean and dev-other choose them.

The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `LMSearchROVER` | main | `null_penalty` 4, `lm_weight` 0.05 | 6.37 | 11.69 | 9.02 [8.06, 10.07] | -0.43 [-0.53, -0.33] |

The class has 0.43 points fewer errors than `ROVER()`. The development part chose `null_penalty` 4, the highest value of the grid, and `lm_weight` 0.05, the lowest. A setting outside the grid can be better. It was not tried.

`OneCoinROVER` (8.56 %) and `CrowdKitROVER` (8.94 %) have a lower error than each language-model class, with no model. This compares point values: no interval of these differences exists.

## Limits

- Choose the weight on a set with references. The [measurement](#measurement) tries one data set and one model.
- The model scores the key of a word. With a key that lowers case, use a model in lower case.
- The limits of [LMROVER](LMROVER.md#limits) apply.

## Source

Original to pyrover (`original` in [sources](../sources.md)). Background: Matusov et al. (2006, `matusov2006`, section 3.4, p. 37) rescore an N-best list of their combined network with a language model and other models. This class scores every path of the network, with the votes and one n-gram model.

---
[← LMNetworkROVER](LMNetworkROVER.md) · [Home](../index.md) · [OracleROVER →](OracleROVER.md)
