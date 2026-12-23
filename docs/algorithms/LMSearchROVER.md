# LMSearchROVER

`LMSearchROVER` chooses the word sequence by the votes and an n-gram model together. Every candidate of every slot is an option. Original to pyrover: no source defines this score or its weight.

## Algorithm

`ROVER` aligns the sources, scores the candidates of each slot and ranks them. The score of a path is `lm_weight` times its LM score, plus the sum of log10 of the vote score of each chosen candidate. The path with the best score wins.

The LM score, the search, the flag `lm_choice` and the model are those of [LMROVER](LMROVER.md#state-and-search).

A vote score below the smallest normal float (about 2.2e-308) raises `ValueError`. The logarithm of a score of 0 or less is not defined. A positive score below that limit does not keep the ratios between candidates, as the posteriors of [BayesROVER](BayesROVER.md) do not after an underflow. `pyrover.voting.MinRiskVoter` gives scores of 0 or less, so use another voter.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `lm_weight` | `1.0` | The weight of the LM score. A finite number. |

The other parameters are those of [LMROVER](LMROVER.md#parameters).

## Example

Two of three sources have "do". A small weight keeps the vote. The default weight follows the model.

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

By hand, with the weight `w`: "do" scores `-3.4 w + log10(2/3)` and "to" scores `-1.4 w + log10(1/3)`. The two are equal at `w = log10(2) / 2`, about 0.15.

## Limits

- The weight has no tested value. Choose it on a set with references.
- The model scores the key of a word. With a key that lowers case, use a model in lower case.
- The limits of [LMROVER](LMROVER.md#limits) apply.

## Source

Original to pyrover (`original` in [sources](../sources.md)). Background: Matusov et al. (2006, `matusov2006`, section 3.4, p. 37) rescore an N-best list of their combined network with a language model and other models. This class scores every path of the network, with the votes and one n-gram model.
