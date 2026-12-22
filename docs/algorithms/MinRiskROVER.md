# MinRiskROVER

`MinRiskROVER` picks the candidate with the lowest expected distance to the other candidates of the slot. It prefers a candidate that is close in form to the others, not only a frequent one.

## Formula

```
w'(k)     = W(k)        times null_penalty when k is None
risk(a)   = sum over the other candidates b of  w'(b) * ((1 - mbr) + mbr * d(a, b))
score(a)  = -risk(a)
```

`d` is the character edit distance (insert, delete, substitute, cost 1) between `form(a)` and `form(b)`. `form(None)` is the empty string. With `mbr = 0`, the scores order the candidates as the frequency vote with the same `null_penalty` does.

Ties go, in order, to the higher weight `w'` (the weight in the risk, with `null_penalty` on the null candidate), the longer form, and the form that is first by code point.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `mbr` | 0.5 | Weight of the distance in the risk, from 0 to 1. Another value raises `ValueError`. |
| `null_penalty` | 0.8 | Factor on the weight of the null candidate, finite and 0 or greater. |

`MinRiskVoter` also takes `distance(form_a, form_b)` for another distance and `tie_break` (`"score"`, `"weight"`, `"vote_weight"`, `"order"`, `"length"`, `"text"`, `"text_desc"`). Other keyword arguments of `MinRiskROVER` go to `ROVER`.

## Example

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
