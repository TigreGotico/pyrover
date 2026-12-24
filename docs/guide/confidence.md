# Use confidences
<!-- agent-hint
covers: Use confidences
source: pyrover/rover.py:MaxConfidenceROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/confidence.md]" -q
see: ../index.md
-->

**In short.** Many systems say how sure they are of each word. This page shows a vote that uses it.

[When a vote fails](limits.md) ended badly: two sources with the same mistake beat the one that was right. But many systems tell you more than the word. They also say how sure they are, with a number from 0 to 1. This is the **confidence**.

| | Word | Confidence |
| :--- | :--- | ---: |
| Ann | night | 0.4 |
| Bob | night | 0.3 |
| Cleo | light | 0.95 |

Two unsure votes for "night", and one sure vote for "light". Whom would you believe?

## Give the confidences to pyrover

On the pages before this one, each word was a piece of text. A `Token` is a word that can carry more, such as its confidence:

```python
from pyrover import ROVER, MaxConfidenceROVER, Token

def words(text, *confidences):
    return [Token(word, conf=c) for word, c in zip(text.split(), confidences)]

ann = words("turn on the night", 0.9, 0.9, 0.9, 0.4)
bob = words("turn on the night", 0.9, 0.9, 0.9, 0.3)
cleo = words("turn on the light", 0.9, 0.9, 0.9, 0.95)

print(ROVER()([ann, bob, cleo]))
print(MaxConfidenceROVER(alpha=0.5)([ann, bob, cleo]))
```

```text
turn on the night
turn on the light
```

`ROVER` only counts, so "night" wins. `MaxConfidenceROVER` looks at both the count and the highest confidence of each word.

## What alpha does

`alpha` says how much the count matters:

```text
score = alpha × share of the votes + (1 − alpha) × highest confidence
```

| Word | Share of the votes | Highest confidence | Score with alpha 0.5 |
| :--- | ---: | ---: | ---: |
| night | 0.67 | 0.40 | 0.53 |
| light | 0.33 | 0.95 | **0.64** |

With `alpha=1` only the count matters, and you have plain ROVER again. With `alpha=0` only the confidence matters.

## Be careful

Some systems say 0.99 all the time, right or wrong. Such numbers do not help, and they can hurt. Two rules:

1. Use confidences only if you have references to test them, as in [Did it help?](measuring.md).
2. If the numbers of a system are too high or too low, correct them first. This is [calibration](../calibration.md).

## Summary

- A **confidence** says how sure a source is of one word.
- `MaxConfidenceROVER` mixes the votes and the confidences, and `alpha` sets the mix.

But what if your systems give no confidence, and you still know that one of them is better?

**Next:** [Trust some sources more](weights.md)

---
[← Did it help?](measuring.md) · [Home](../index.md) · [Trust some sources more →](weights.md)
