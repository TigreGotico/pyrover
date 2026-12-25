# AcousticROVER

**In short.** You give this class a function that says how well each candidate word fits, for example by listening to the audio again. The class then decides with both the votes of the systems and the answers of your function.

New to this? Read [Use confidences](../guide/confidence.md) first.

## Example

```python
from pyrover import AcousticROVER

def scorer(candidates, slot, net):
    table = {"b": 0.0, "x": -2.0}  # log-likelihoods of one window
    return [table.get(c.key) for c in candidates]

print(AcousticROVER(scorer, alpha=0.5).combine(["a b c", "a x c", "a x c"]).text)  # a b c
```

Two systems wrote "x" and one wrote "b", so `ROVER` takes "x". The scorer says that "b" fits the audio much better, so this class writes "b". Here a fixed table takes the place of real audio.

## When to use it

- Use it when you can score the words of one place against the same piece of input, for example the same stretch of audio.
- Do not use it when you have no such scorer (use [`ROVER`](ROVER.md)).
- Do not use it when you need proof of a gain: the class is not measured.

**Label: special case.** This class is not measured: it needs a scorer of the audio, and no benchmark of pyrover has one. The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `scorer` | required | `scorer(candidates, slot, net)`: one score for each candidate, or `None`. Another list length raises `ValueError`. |
| `alpha` | 0.5 | Weight of the vote share, finite and from 0 to 1. With 1, the scorer is not called. |
| `temperature` | 1.0 | Finite and greater than 0. Divides the outside scores before the softmax. |
| `margin` | 0.0 | Finite and 0 or greater. The smallest lead of the best outside score that the vote uses. |
| `null_first` | `False` | Decide null against a word before the word choice. |

Other keyword arguments go to `ROVER`. `pyrover.voting.AcousticVoter` is the voter of the class.

## Formula

`AcousticROVER` mixes the share of votes with an outside score of each candidate. The caller gives the scorer. For speech, the scorer can force-align one window of audio with each candidate and return the log-likelihood ratio against a free phone loop. The class has no knowledge of audio: it reads only the numbers that the scorer returns.

```
score(k) = alpha * W(k) / W + (1 - alpha) * softmax(a / temperature)(k)
```

`W(k) / W` is the share of the votes for the candidate `k`. `a` holds the outside scores of the candidates of the [slot](../concepts.md#glossary). A higher score is better.

The candidates are only the words that the sources wrote. More alternatives give more false choices (`hoffmeister2008`).

### What must the scorer do?

Every candidate, the [null](../concepts.md#glossary) included, must be scored in the same fixed window of the input, so that two candidates compare. A score accumulated over a window that grows with the candidate can favour the null candidate. This is a design reason of pyrover, not a claim of the cited papers.

For speech, a ratio in the style of goodness of pronunciation (GOP) keeps the scores comparable: the forced-alignment likelihood of the window against the likelihood of a free phone loop.

### When does only the vote count?

The vote falls back to the plain share `W(k) / W` in these cases:

- The slot has one candidate.
- The scorer returns `None`, or `None` for one candidate.
- A score is NaN or positive infinity.
- All scores are negative infinity.
- With `null_first`, no word has a finite score.
- The best outside score leads the second by less than `margin`.

One negative-infinity score remains usable. It gets zero acoustic weight when another score is finite. A scorer list with a length different from the candidate count raises `ValueError`.

### Null first

With `null_first=True`, the vote decides null against a word first (`zhang2006`). The word class has the share of all words and the outside score of the best word.

1. The two classes use the formula above: the null has `alpha` times its own share, and the word class has `alpha` times the share of all words.
2. When the word class wins, the words are ranked by the same formula among themselves, and the best word gets the score of the word class.

With [member gaps](../gaps.md), a silent source adds to neither share, so the two shares sum to less than 1. The candidate scores are ranking scores and do not sum to 1.

### The numbers of the example

In the middle slot of the [example](#example), `b` scores 0.5 x 1/3 + 0.5 x 0.881 = 0.607 and `x` scores 0.5 x 2/3 + 0.5 x 0.119 = 0.393, so the audio overrides the majority.

## Limits

- No measurement of this class exists. The class needs a scorer that reads the audio, and no benchmark of pyrover has one.

## Source

Original to pyrover. The design follows `hoffmeister2008` and `zhang2006`. See [sources](../sources.md).

---
[← FrameROVER](FrameROVER.md) · [Home](../index.md) · [ConfusionNetworkCombination →](ConfusionNetworkCombination.md)
