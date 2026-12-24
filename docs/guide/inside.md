# Inside ROVER
<!-- agent-hint
covers: Inside ROVER
source: pyrover/costs.py:CharCost
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/inside.md]" -q
see: ../index.md
-->

**In short.** `ROVER` is made of a few parts, and you can swap each one. This page shows how to find the part that causes a wrong result.

ROVER [aligns](alignment.md), then [votes](voting.md). In the code these are separate parts, and you can change each one:

```mermaid
flowchart LR
    S[Sources] --> A["Aligner<br>+ cost"] --> V[Voter] --> P[Policies] --> R[Result]
```

| Part | Its question | Explained in |
| :--- | :--- | :--- |
| **Aligner** and **cost** | Which words belong together? | [Line up the words](alignment.md) |
| **Voter** | Which candidate wins? | [Count the votes](voting.md), [Use confidences](confidence.md), [Trust some sources more](weights.md) |
| **Policy** | Should this decision change after the vote? | [When a vote fails](limits.md#case-1-a-tie) |

## Find the broken part

The person said "paint the front door at noon". Each recogniser lost a different word, and the vote fails:

```python
from pyrover import ROVER

sources = ["the front door at noon", "paint the door at noon", "paint the front door noon"]
result = ROVER().combine(sources)
print(result.text)
print(result.network.pretty())
```

```text
paint the door at noon
the   front door  at   noon
paint the   door  at   noon
paint the   front door noon
```

Which part is guilty? Look at the first slots: "the" is over "paint", and "front" is over "the". The vote counted well, but it counted the wrong things. **The alignment is broken, not the vote.**

Why? By default each different word costs the same, so "the" on "paint" is as cheap as a gap.

## Swap the cost

`CharCost` looks at the spelling: "to" on "ten" is cheap, and "the" on "paint" is expensive. Then a gap is better:

```python
from pyrover import CharCost

result = ROVER(cost=CharCost()).combine(sources)
print(result.text)
print(result.network.pretty())
```

```text
paint the front door at noon
*     the front door at noon
paint the *     door at noon
paint the front door *  noon
```

No source had the full command, and the vote has it.

`CharCost` is not always better, so it is not the default. [Alignment costs](../costs.md) says when it helps. Measure it on your data, as in [Did it help?](measuring.md).

## Other parts on the shelf

- The sources join the alignment one after the other, and a bad first one can spoil it. [Aligners](../aligners.md) are other ways to do it.
- The order of the sources can change the result. [Source order](../order.md) shows how to avoid that.
- Some words must not go wrong, such as "not" or "left". [Policies](../policies.md) can protect them.

## Summary

- `ROVER` is an aligner with a cost, a voter and policies.
- When a result is wrong, look at the network first. It shows whether the alignment or the vote failed.

These are the parts that exist. You can also write your own.

**Next:** [Write your own part](custom-parts.md)

---
[← Letters, labels, answers and speakers](other-data.md) · [Home](../index.md) · [Write your own part →](custom-parts.md)
