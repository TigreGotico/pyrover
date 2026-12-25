# Use confidences
<!-- agent-hint
covers: Use confidences
source: pyrover/rover.py:MaxConfidenceROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/confidence.md]" -q
see: ../index.md
-->

**In short.** Many systems say how sure they are of each word. This page shows a vote that uses it.

[When a vote fails](limits.md) shows two sources with the same mistake that beat the one that is right. Many systems tell you more than the word. They also say how sure they are, with a number from 0 to 1. This is the **confidence**. Look for it in the output of your system, next to each word.

| | Word | Confidence |
| :--- | :--- | ---: |
| Ann | night | 0.4 |
| Bob | night | 0.3 |
| Cleo | light | 0.95 |

These are two unsure votes for "night", and one sure vote for "light".

## Give the confidences to pyrover

A `Token` is a word together with what the system says about it, such as its confidence:

```python
from pyrover import ROVER, MaxConfidenceROVER, Token

def words(text, *confidences):
    return [Token(word, conf=c) for word, c in zip(text.split(), confidences)]

first = words("turn on the night", 0.9, 0.9, 0.9, 0.4)
second = words("turn on the night", 0.9, 0.9, 0.9, 0.3)
third = words("turn on the light", 0.9, 0.9, 0.9, 0.95)

print(ROVER()([first, second, third]))
print(MaxConfidenceROVER(alpha=0.5)([first, second, third]))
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

With `alpha=1` only the count matters, and you have plain ROVER again. With `alpha=0` only the confidence matters. "No word" has no confidence of its own, so it gets a fixed one, `null_conf`, which is 0.6 by default.

## Confidences in files

A text file has no place for a confidence. A CTM file has one: each line has one word with its time and its confidence. To use them in the vote, name the class:

```bash
pyrover combine a.ctm b.ctm c.ctm --format ctm --class MaxConfidenceROVER --param alpha=0.5
```

Without `--class`, `ROVER` only counts the votes. See [CTM](../io.md#ctm).

## Be careful

Some systems say 0.99 all the time, right or wrong. Such numbers do not help, and they can hurt. Two rules:

1. Use confidences only if you have references to test them, as in [Did it help?](measuring.md).
2. If the numbers of a system are too high or too low, correct them first. This is [calibration](../calibration.md).

When your systems give no confidence, you can still use that one of them is better than the others.

**Next:** [Trust some sources more](weights.md)

---
[← Did it help?](measuring.md) · [Home](../index.md) · [Trust some sources more →](weights.md)
