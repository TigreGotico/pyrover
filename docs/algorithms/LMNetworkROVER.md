# LMNetworkROVER

`LMNetworkROVER` lets an n-gram model choose the word sequence from the whole network. The counts of the votes decide only when the scores of the model tie. It is the comparison method of section 5 of Schwenk and Gauvain (2000): "For comparison, the LM has been used on the whole WTN, that means disregarding all information on the number of occurrences of each word. As expected, the results were worse than when breaking ties arbitrarily".

The paper gives this method as a comparison, not as a recommendation. [LMROVER](LMROVER.md) is the method of the paper: the model chooses only among tied words.

## Algorithm

`ROVER` aligns the sources, scores the candidates of each slot and ranks them. Every candidate of a slot is an option. The path with the best LM score wins. Between paths with the same LM score, the rank of the vote decides. The LM score, the search, the flag `lm_choice`, the parameters and the model are those of [LMROVER](LMROVER.md#state-and-search).

## Example

Two of three sources have "do", so the vote and `LMROVER` keep it. The model finds "I want to go" more likely.

```python
from pyrover import ArpaLM, LMNetworkROVER, LMROVER

bigrams = {("<s>", "I"): -0.2, ("I", "want"): -0.2, ("want", "to"): -0.3, ("want", "do"): -1.2,
           ("to", "go"): -0.4, ("do", "go"): -1.5, ("go", "</s>"): -0.3}
lm = ArpaLM(bigrams, {}, 2)
sources = ["I want do go", "I want do go", "I want to go"]
print(LMROVER(lm)(sources))
print(LMNetworkROVER(lm)(sources))
```

```text
I want do go
I want to go
```

By hand: "I want to go" has the log10 probability -0.2 - 0.2 - 0.3 - 0.4 - 0.3 = -1.4. "I want do go" has -0.2 - 0.2 - 1.2 - 1.5 - 0.3 = -3.4.

A model that does not list two words gives both the same score. The vote then decides. This model lists neither "cat" nor "dog".

```python
from pyrover import ArpaLM, LMNetworkROVER

lm = ArpaLM({("a",): -1.0}, {}, 1)
print(LMNetworkROVER(lm)(["a cat", "a dog", "a dog"]))
print(LMNetworkROVER(lm)(["a cat", "a cat", "a dog"]))
```

```text
a dog
a cat
```

## Limits

- A word that one source has can win against a word that all other sources have.
- The model scores the key of a word. With a key that lowers case, use a model in lower case.
- The limits of [LMROVER](LMROVER.md#limits) apply.

## Source

Key `schwenk2000` in [sources](../sources.md): section 5, PDF p. 5.
