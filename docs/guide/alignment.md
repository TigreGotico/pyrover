# Line up the words
<!-- agent-hint
covers: Line up the words
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/alignment.md]" -q
see: ../index.md
-->

**In short.** Before a vote, pyrover finds out which words of the sources belong together. This page shows how.

The [first example](getting-started.md) worked, but it hides a problem. Compare the three sources by position, and the vote goes wrong:

| Position | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ann | turn | on | the | light | please |
| Bob | turn | on | a | light | |
| Cleo | turn | the | light | | |

Cleo lost the word "on", so each word after it moved one place to the left. In position 2 the vote is "the" against "a" against "light". That makes no sense.

## Leave a gap

The fix is to leave a gap where a source lost a word:

| Slot | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ann | turn | on | the | light | please |
| Bob | turn | on | a | light | * |
| Cleo | turn | * | the | light | * |

In this form, each column is about one word. This step is the **alignment**. Each column is a **slot**, counted from 0, and `*` means "no word here".

pyrover does this for you. `combine` returns the full result, and not only the text:

```python
from example import ann, bob, cleo
from pyrover import ROVER

result = ROVER().combine([ann[0], bob[0], cleo[0]])
print(result.network.pretty())
```

```text
turn on the light please
turn on a   light *
turn *  the light *
```

The table of all slots is called the **network**.

## How does it choose the gaps?

There are many ways to put gaps in. pyrover takes the one with the fewest differences. Each word that lands on a different word costs 1, and each gap costs 1. Equal words cost nothing. A gap costs nothing in a slot where an earlier source already has one. The cheapest alignment wins. ([Alignment costs](../costs.md) has the exact prices.)

So with "turn the light", it is cheaper to leave one gap than to put "the" under "on" and "light" under "the".

The next page shows what happens in each slot.

**Next:** [Count the votes](voting.md)

---
[← Getting started](getting-started.md) · [Home](../index.md) · [Count the votes →](voting.md)
