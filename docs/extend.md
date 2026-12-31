# Add a part of your own
<!-- agent-hint
covers: how to add a voter, an aligner, a policy, a class with its own stages and a choice between whole sources
source: pyrover/voting.py:Voter, pyrover/rover.py:ROVER, pyrover/selection.py:Select
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/extend.md]" -q
see: contract.md
-->

**In short.** You can change how pyrover combines texts with a few lines of your own Python code. This page is for programmers who want to do that. You do not need this page to use ROVER.

New to this? Read [Write your own part](guide/custom-parts.md) first.

## A first example

```python
from pyrover import ROVER

def report(result):
    for decision in result.decisions:
        if decision.agreement < 1:
            print("check:", decision.key)

print(ROVER(policies=[report])(["the cat sat", "the cot sat"]))
```

```text
check: cat
the cat sat
```

The function `report` ran after the vote and named the word on which the two sources disagree.

## The parts that you can change

A combination has [stages](contract.md#1-pipeline). You can make your own combination in three ways:

- Give `ROVER` your own [voter](#a-voter), [aligner](#an-aligner) or [policy](#a-policy).
- Write a [class that sets these stages](#a-class-that-sets-its-stages).
- Write a [class that chooses one whole source](#a-class-that-chooses-one-whole-source).

This page gives the smallest protocol for each and one example. The examples run in the order of the page, and each uses the names of the examples before it. For a word that you do not know, see the [glossary](concepts.md#glossary).

## A voter

A voter decides which word wins in each slot. It is a subclass of `Voter`. Its method `score(candidates, slot, net)` sets `score` on each candidate of one slot. A higher score is better. The key of a candidate is `None` for "no word".

A score must be a finite number. pyrover does not check it: a score of NaN gives a wrong output with no error. A voter that sets no score leaves the vote by weight.

This voter prefers the longest word. The tie chain decides between words of equal length:

```python
from pyrover import ROVER
from pyrover.voting import Voter


class Longest(Voter):
    def score(self, candidates, slot, net):
        for c in candidates:
            c.score = len(str(c.key or ""))


S = ["the cat sat", "the cot sat", "a cot sat down"]
print(ROVER(voter=Longest())(S))
```

```text
the cot sat down
```

The [custom voter](contract.md#55-a-custom-voter) section of the contract has the tie chain and the weights. The policy [Abstain](policies.md) reads `vote_weight` of a candidate and not its score.

## An aligner

An aligner puts the words of the sources under each other. It is an object with a method `build(hypotheses)` that returns a `Network`. This one merges the sources in the order that the caller gives:

```python
from pyrover import ZeroOne
from pyrover.align import align
from pyrover.network import Network


class InOrder:
    def build(self, hypotheses):
        net = Network(hypotheses)
        for s in range(len(hypotheses)):
            net.merge(s, align(hypotheses[s].tokens, net.slots, ZeroOne(), net))
        return net


print(ROVER(aligner=InOrder())(S))
```

```text
the cot sat
```

A cost of your own for `align` is another part that you can give. The [cost protocol](contract.md#3-costs-pyrovercostspy) says what it must have, and [alignment costs](costs.md) describes the costs of pyrover. For a cost from a function of your own, use [DistanceCost](algorithms/DistanceCost.md).

With `aligner=`, `ROVER` takes no `order` and no `cost`: give them to the aligner.

An aligner that changes the order of the sources, or that leaves one out, must say so in the network: see the [contract](contract.md#26-network-pyrovernetworkpy).

[IterativeROVER](algorithms/IterativeROVER.md) does not take an object of this kind as its `base`: it raises `TypeError`. This is on purpose. It realigns each source with the settings of its base. The base must thus be a [ProgressiveAligner](contract.md#44-progressivealigner) or a [StarAligner](contract.md#45a-staraligner).

## A policy

A policy is a callable that takes a `Result` and changes `result.decisions` in place. It runs after the vote. This one writes the output in capital letters:

```python
from dataclasses import replace


def upper_case(result):
    for i, decision in enumerate(result.decisions):
        tokens = tuple(replace(t, value=t.value.upper()) for t in decision.tokens)
        result.decisions[i] = replace(decision, tokens=tokens)


print(ROVER(policies=[upper_case])(S))
```

```text
THE COT SAT
```

[Policies](policies.md) lists the policies of pyrover.

## A class that sets its stages

A subclass of `ROVER` can give its own stage to `super().__init__`. The other arguments of `ROVER` stay open to the caller:

```python
class LongestROVER(ROVER):
    def __init__(self, **kwargs):
        super().__init__(voter=Longest(), **kwargs)


print(LongestROVER()(S))
```

```text
the cot sat down
```

## A class that chooses one whole source

A subclass of `Select` has a method `scores(sources)`. It returns one number for each source, or `None` for a source that does not take part. The source with the highest number wins. A subclass with its own `__init__` must call `super().__init__()`.

This one prefers the source with the fewest characters:

```python
from pyrover.selection import Select


class Shortest(Select):
    def scores(self, sources):
        return [-len(" ".join(t.value for t in source.tokens)) for source in sources]


print(Shortest()(S))
```

```text
the cat sat
```

## What works with your part

`describe` returns the settings of an object with your parts in it:

```python
from pyrover import describe

settings = describe(LongestROVER())
print(settings["class"].rsplit(".", 1)[-1])
print(settings["settings"]["voter"]["class"].rsplit(".", 1)[-1])
```

```text
LongestROVER
Longest
```

[HybridSelect](algorithms/HybridSelect.md) takes your subclass of `ROVER` as `rover` and your subclass of `Select` as `select`:

```python
from pyrover import HybridSelect

print(HybridSelect(rover=LongestROVER(), select=Shortest(), min_agreement=0.9)(S))
```

```text
the cat sat
```

The mean agreement of the vote is below 0.9 here, so `Shortest` chooses. The first two sources have the same length, and the first one wins.

[`tune.select`](tune.md) takes your class as the class to build. Here it chooses two or three of the sources, on two items:

```python
from pyrover import tune

items = [tune.Item(S, "the cot sat", group=1), tune.Item(S, "the cot sat", group=2)]
chosen = tune.select(LongestROVER, items, ks=[2, 3], folds=2)
print(chosen.final.sources, chosen.held_out_wer)
```

```text
(1, 0) 0.0
```

The [command line](cli.md) runs only the classes of `pyrover.catalogue()`. It does not run your part.

## Internal methods

Each method of pyrover whose name starts with an underscore is internal. It can change in any release. Do not call it and do not override it.

There is one exception. `pyrover.stacked.StackedROVER` is a public base class, and a subclass of it must give the methods `_count` and `_distribution`.

---
[← Measure](measure.md) · [Home](index.md) · [Command line →](cli.md)
