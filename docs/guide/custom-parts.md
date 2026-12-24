# Write your own part
<!-- agent-hint
covers: Write your own part
source: pyrover/voting.py:Voter
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/custom-parts.md]" -q
see: ../index.md
-->

**In short.** You can add your own rule to pyrover with a few lines of Python. This page shows a policy and a voter.

Your smart home has a rule that no library knows: the door is dangerous. When the recognisers do not agree on "lock" or "open", nobody should guess.

## A policy

A **policy** is a function that gets the result after the vote. It can read the decisions and act on them. This one raises an alarm:

```python
from pyrover import ROVER

def careful(result):
    for decision in result.decisions:
        words = [candidate.key for candidate in decision.candidates]
        if decision.agreement < 1 and ("lock" in words or "open" in words):
            print("ASK AGAIN:", words)

home = ROVER(policies=[careful])
print(home(["lock the front door", "lock the front door", "lock the font door"]))
print(home(["lock the front door", "open the front door", "lock the front door"]))
```

```text
lock the front door
ASK AGAIN: ['lock', 'open']
lock the front door
```

The first command also has a disagreement ("font"), but not on a dangerous word. So only the second one raises the alarm.

## A voter

A **voter** gives each candidate a score, and the highest score wins. Write a class with the method `score`. This one knows the words of your home, and gives them a bonus:

```python
from pyrover.voting import Voter

class HomeVoter(Voter):
    known = {"lock", "open", "the", "front", "back", "door"}

    def score(self, candidates, slot, network):
        for candidate in candidates:
            bonus = 1.5 if candidate.key in self.known else 0
            candidate.score = len(candidate.sources) + bonus

sources = ["look the font door", "look the font door", "lock the front door"]
print(ROVER()(sources))
print(ROVER(voter=HomeVoter())(sources))
```

```text
look the font door
lock the front door
```

Two votes for "font" give 2 points. One vote for "front" gives 1, plus the bonus: 2.5 points. That is the answer to the [shared mistake](limits.md#case-2-a-shared-mistake): **bring in knowledge that the sources do not have.**

pyrover has bigger tools for the same idea. [`LMROVER`](../algorithms/LMROVER.md) uses a language model, which knows which words usually follow each other.

## Summary

- A **policy** acts after the vote. A **voter** decides it.
- Knowledge from outside can beat a mistake that most sources share.

[Add a part](../extend.md) has the exact rules, and an example of an aligner and of a full class.

**Next:** [A full example](full-example.md)

---
[← Inside ROVER](inside.md) · [Home](../index.md) · [A full example →](full-example.md)
