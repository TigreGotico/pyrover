# When a vote fails
<!-- agent-hint
covers: When a vote fails
source: pyrover/policies.py:Abstain
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/limits.md]" -q
see: ../index.md
-->

**In short.** A vote cannot help in two cases: when it is tied, and when most sources make the same mistake. This page shows both, and what to do.

A vote is not magic. It counts. So it fails when the count says nothing, and when most sources are wrong in the same way.

## Case 1: a tie

Cleo is down today, and only Ann and Bob vote:

```python
from example import ann, bob, cleo
from pyrover import ROVER

print(ROVER()([ann[0], bob[0]]))
print(ROVER()([bob[0], ann[0]]))
```

```text
turn on the light please
turn on a light
```

The same two texts, and two answers! With one vote against one, nobody wins. pyrover then takes the source that you gave first. So with two sources, you get the first one back.

**Use three sources or more.** And put your best source first, because it wins the ties.

If a wrong word is worse than a missing one, tell pyrover not to guess. `Abstain` writes a mark where the vote is tied:

```python
from pyrover import Abstain

print(ROVER(policies=[Abstain()])([ann[0], bob[0]]))
```

```text
turn on <?> light <?>
```

## Case 2: a shared mistake

The person said "close the back door". Ann heard "black", and today Bob makes the same mistake:

```python
print(ROVER()(["close the black door", "close the black door", "close the back door"]))
```

```text
close the black door
```

Two against one, and the wrong word wins. The vote does not know what is true. It knows what most sources say.

This is the most important limit of the method. **Three copies of one system are not three votes.** They make the same mistakes, and they win with them. Look for sources that differ: other models, other training data, other people.

| Your sources | What the vote does |
| :--- | :--- |
| Different mistakes | It removes most of them |
| The same mistakes | It keeps them |
| Only two sources | It returns the first one where they differ |

## Summary

- A tie goes to the source that came first. `Abstain` marks it instead.
- A mistake that most sources share wins.

You know how it works and when it fails. Now use it on real files.

**Next:** [Use your own files](files.md)

---
[← Count the votes](voting.md) · [Home](../index.md) · [Use your own files →](files.md)
