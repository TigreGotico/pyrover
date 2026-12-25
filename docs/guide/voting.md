# Count the votes
<!-- agent-hint
covers: Count the votes
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/voting.md]" -q
see: ../index.md
-->

**In short.** In each place, the word that most sources have wins. This page shows how to read the result, and how to see where the sources disagree.

After the [alignment](alignment.md) you have slots. The second step is simple: in each slot, the entry with the most votes wins.

| Slot | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ann | turn | on | the | light | please |
| Bob | turn | on | a | light | * |
| Cleo | turn | * | the | light | * |
| **Winner** | **turn** | **on** | **the** | **light** | **\*** |
| Votes | 3 of 3 | 2 of 3 | 2 of 3 | 3 of 3 | 2 of 3 |

Look at slot 4. **"No word" can win too.** That is how the vote removes the "please" that only Ann heard.

## See the votes

`result.decisions` has one decision for each slot. `key` is the winner, and it is `None` for "no word". `agreement` is the part of the votes that it got:

```python
from example import ann, bob, cleo
from pyrover import ROVER

result = ROVER().combine([ann[0], bob[0], cleo[0]])
for decision in result.decisions:
    print(decision.key, round(decision.agreement, 2))
print(result.text)
```

```text
turn 1.0
on 0.67
the 0.67
light 1.0
None 0.67
turn on the light
```

## Find the words to check

The agreement is useful by itself. A word that all sources wrote is probably right. A word with two votes of three is worth a look. This prints the words that a person should check:

```python
for texts in zip(ann, bob, cleo):
    result = ROVER().combine(texts)
    check = [d.key for d in result.decisions if d.agreement < 1 and d.key]
    print(result.text, "| check:", check)
```

```text
turn on the light | check: ['on', 'the']
turn off the kitchen light | check: ['off', 'kitchen']
open the front door | check: ['front']
close the back door | check: ['back']
set the timer to ten minutes | check: ['the', 'ten']
play some music in the kitchen | check: ['some', 'the']
what is the weather today | check: ['the', 'today']
lock the front door | check: ['lock']
```

The list leaves out the words that lost to "no word", such as "please".

That is all of ROVER: **align**, then **vote**. Each entry of a slot is called a **candidate**, and "no word" is a candidate too.

In these examples the vote is always right. The next page shows when it is not.

**Next:** [When a vote fails](limits.md)

---
[← Line up the words](alignment.md) · [Home](../index.md) · [When a vote fails →](limits.md)
