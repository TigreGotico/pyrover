# Letters, labels, answers and speakers
<!-- agent-hint
covers: Letters, labels, answers and speakers
source: pyrover/selection.py:MajoritySelect
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/other-data.md]" -q
see: ../index.md
-->

**In short.** The same idea works on data that is not made of words. This page shows which class to use for what.

Align, then vote: nothing in this idea needs speech. You only change **what votes**. Each kind of data has its class.

## Letters

Three programs read the word "kitchen" from a photo. Each one gets a different letter wrong:

```python
from pyrover import ROVER, CharROVER

photos = ["k1tchen", "kitchcn", "kitchon"]
print(ROVER()(photos))
print(CharROVER()(photos))
```

```text
k1tchen
kitchen
```

For `ROVER` these are three different words, so it returns the first one. `CharROVER` votes on each letter, and builds a word that no program read. Use it for scanned text.

## Labels

Three programs mark each word of a sentence as a noun, a verb and so on. There is one label for each word, so there is nothing to align:

```python
from pyrover import LabelROVER

print(LabelROVER()(["DET NOUN VERB", "DET VERB VERB", "DET NOUN NOUN"]))
```

```text
DET NOUN VERB
```

## Whole answers

You ask a language model the same question three times. You want one of its answers, and not a mix of them:

```python
from pyrover import MajoritySelect

print(MajoritySelect()(["The light is on", "The light is off", "The light is on"]))
```

```text
The light is on
```

Take care with this difference. A vote on words can build a sentence that nobody wrote. When that is a problem, **choose** an answer and do not mix.

## Who spoke when

Three systems listen to a meeting and say who spoke, from which second to which. Each one invents its own names:

```python
from pyrover import DOVERLap

result = DOVERLap().combine([
    [(0, 5, "ann"), (5, 9, "bob")],
    [(0, 4, "x"), (4, 9, "y")],
    [(0, 5, "S1"), (5, 9, "S2")],
])
for turn in result.intervals:
    print(turn.start, turn.end, turn.label)
```

```text
0 5 0:ann
5 9 0:bob
```

`DOVERLap` found out that "ann", "x" and "S1" are one person, then voted on the time of the change.

## Which class is for me?

| You have | Use | More |
| :--- | :--- | :--- |
| Words | `ROVER` | [Getting started](getting-started.md) |
| Scanned text | `CharROVER` | [OCR](../domains/ocr.md) |
| Speech sounds | `ROVER` with a sound distance | [Grapheme-to-phoneme](../domains/g2p.md) |
| One label for each word | `LabelROVER` | [its page](../algorithms/LabelROVER.md) |
| Answers of a language model | `MajoritySelect` | [Language model samples](../domains/llm.md) |
| Answers of many people | `OneCoinROVER` | [Crowd answers](../domains/crowd.md) |
| Translations | `ConsensusMT` | [its page](../algorithms/ConsensusMT.md) |
| Speaker turns | `DOVERLap` | [its page](../algorithms/DOVERLap.md) |

## Summary

The idea stays, and the unit changes: words, letters, labels, answers or time.

The table has the class for each kind. [Choose a class](../choose.md) has more cases. When the result is still wrong, look inside.

**Next:** [Inside ROVER](inside.md)

---
[← Choose sources and settings](choosing.md) · [Home](../index.md) · [Inside ROVER →](inside.md)
