# MinRiskROVER

**In short.** Like `ROVER`, this class votes word by word. It also looks at spelling: a word that looks much like the other words written at that place can win against a word that looks like none of them.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

```python
from pyrover import ROVER, MinRiskROVER

texts = ["kat", "cat", "cap"]
print(ROVER()(texts))         # kat
print(MinRiskROVER()(texts))  # cat
```

Each word has one vote, so `ROVER` takes the word of the first source. "cat" differs by one letter from each of the other two, so it is the closest to all of them.

## When to use it

- Use it when systems often write near-miss spellings of the same word and you want to test a vote that sees this.
- Do not use it when you have no test data to compare it (use [`ROVER`](ROVER.md)): on two of six public speech sets it had more errors, and on none fewer.

**Label: alternative.** Higher error (exploratory): Against `ROVER()`, `MinRiskROVER` had more errors on two of six public speech sets and fewer on none ([benchmark](../benchmark.md#classes-against-rover)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `mbr` | 0.5 | Weight of the distance in the risk, from 0 to 1. Another value raises `ValueError`. |
| `null_penalty` | 0.8 | Factor on the weight of the null candidate, finite and 0 or greater. |

Other keyword arguments of `MinRiskROVER` go to `ROVER`.

`pyrover.voting.MinRiskVoter` has more parameters:

- `distance(form_a, form_b)`, for another distance;
- `tie_break`, with the keys `"score"`, `"weight"`, `"vote_weight"`, `"order"`, `"length"`, `"text"` and `"text_desc"`;
- `join`, the string between the values of a `Span` key for the distance ([contract](../contract.md#the-join-of-minriskvoter)).

## Formula

`MinRiskROVER` picks the candidate with the lowest expected distance to the other candidates of the [slot](../concepts.md#glossary). It prefers a candidate that is close in form to the others, not only a frequent one.

```
w'(k)     = W(k)        times null_penalty when k is None
risk(a)   = sum over the other candidates b of  w'(b) * ((1 - mbr) + mbr * d(a, b))
score(a)  = -risk(a)
```

`d` is the character edit distance (insert, delete, substitute, cost 1) between `form(a)` and `form(b)`. `form(None)` is the empty string. With `mbr = 0`, the scores order the candidates as the frequency vote with the same `null_penalty` does.

Ties go to these candidates, in order:

1. the higher weight `w'` (the weight in the risk, with `null_penalty` on the [null](../concepts.md#glossary) candidate);
2. the longer form;
3. the form that is first by code point.

## A longer example

```python
from pyrover import Hypothesis, Token, MinRiskROVER

def source(words, confs):
    return Hypothesis.of([Token(w, conf=c) for w, c in zip(words.split(), confs)])

sources = [
    source("a b c", [0.9, 0.9, 0.9]),
    source("a x c", [0.9, 0.4, 0.9]),
    source("a b c", [0.9, 0.5, 0.9]),
    source("a c", [0.9, 0.9]),
]
print(MinRiskROVER().combine(sources).text)  # a b c
```

In the middle slot, `b` has risk 1.8, `x` has risk 2.8 and the null cell has risk 3.0.

## Source

Key `original`: original to pyrover. The risk form follows minimum Bayes risk decoding (see `xu2011` in [sources](../sources.md)), but the formula above is not from that paper.

### One special case

For candidates of one character, one special case is known. With `mbr=1`, `null_penalty=1` and equal weights, the winner is the consensus character of Shamir (1999, `shamir_lec05`, Definition 5.5, PDF p. 5): "the consensus character in column i of M is the character that minimizes the summed distance to it from all the characters in column i."

The definition is on single characters. A candidate here can be a word, and the distance is the character edit distance. The choice is limited to the candidates of the slot.

---
[← WeightedROVER](WeightedROVER.md) · [Home](../index.md) · [CrowdKitROVER →](CrowdKitROVER.md)
