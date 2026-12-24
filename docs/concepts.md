# Concepts
<!-- agent-hint
covers: token, hypothesis, network, slot, null, cost, voter, policy, anchor and confidence, with one example
source: pyrover/tokens.py, pyrover/network.py, pyrover/costs.py, pyrover/voting.py, pyrover/policies.py, pyrover/result.py
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py "tests/test_examples.py::test_docs_examples[docs/concepts.md]" -q
see: algorithms/ROVER.md
-->

**In short.** This page explains the words that the docs use, and the steps that turn several texts into one. You do not need this page to use ROVER. Read it when a word is new to you, or when an output surprises you.

```python
from pyrover import ROVER

print(ROVER()(["the cat sad", "a cat sat", "the bat sat"]))  # the cat sat
```

Each of the three texts has one wrong word, and at each place the other two outvote it.

## Common tasks

- I want the meaning of a word: [glossary](#glossary).
- I want to see how the words are lined up: [network, slot and null](#network-slot-and-null).
- I want to know how a winner is chosen: [voter, candidate and weight](#voter-candidate-and-weight).
- I want to know when voting works: [when a vote helps](#when-a-vote-helps).
- I want to use how sure each system is: [confidence](#confidence).
- I want to change some decisions after the vote: [policy and anchor](#policy-and-anchor).

## From sources to a result

This page shows how sources become one output: the alignment, the vote, the policies and the result. One example runs through it: three outputs for the spoken sentence "turn on the light", each with one error. The [contract](contract.md) has the exact rules. For one word alone, see the [glossary](#glossary).

```mermaid
flowchart TD
    S["Sources<br>strings or lists"] --> H["Hypotheses<br>lists of tokens"]
    H --> A["Aligner<br>uses a cost"]
    A --> N["Network<br>a list of slots"]
    N --> V["Voter<br>scores the candidates of each slot"]
    V --> D["Decisions<br>one winner for each slot"]
    D --> P["Policies<br>optional changes"]
    P --> R["Result<br>text, tokens and decisions"]
```

## Token and hypothesis

A **source** is one output that takes part in the vote: from a recogniser, an engine, a model or a person. Give it as a string or as a list.

A **token** is one unit of a source, for example a word. Its `value` can be any hashable value except `None`: a string, a number or a tuple. It can also have a `start`, an `end` and a confidence `conf`.

A **hypothesis** is one source as pyrover holds it: a tuple of tokens, with a name and a weight. `combine` makes the hypotheses, and it splits a string at white space.

```python
from pyrover import Hypothesis

sources = ["turn on the light please", "turn on a light", "turn the light"]
hypothesis = Hypothesis.of(sources[1], source="B")
print([token.value for token in hypothesis.tokens], hypothesis.source, hypothesis.weight)
# ['turn', 'on', 'a', 'light'] B 1.0
```

## Network, slot and null

The aligner puts the hypotheses into a **network**. A network is a list of **slots**, and a slot holds what each source has at one position. The part of one source in one slot is a **cell**. A cell with no token is a **null** cell: the source has nothing there.

```python
from pyrover import ROVER

result = ROVER().combine(sources)
print(result.network.pretty())
```

```text
turn on the light please
turn on a   light *
turn *  the light *
```

Each row is a source, and each column is a slot. `*` marks a null cell. Slots count from 0. The network has five slots, 0 to 4. Three of them hold a difference:

- Slot 1 holds "on", "on" and null, because the third source lacks the word.
- Slot 2 holds "the", "a" and "the".
- Slot 4 holds "please" and two nulls, because only the first source has the word.

The sources join the network one at a time, in **merge order**. By default this is the order of the caller. See [source order](order.md).

## Cost

A **cost** sets the price of each alignment move, and the aligner takes the moves with the lowest sum. With `ZeroOne`, the default cost, a token that goes into a slot with the same value costs 0. A token that goes into another slot, or into a new slot, costs 1. A source that skips a slot costs 0 when the slot already has a null cell, and 1 when it has none. Other costs read the spelling, a distance of the caller or the word times. See [alignment costs](costs.md) and the [rules](contract.md#3-costs-pyrovercostspy).

## Voter, candidate and weight

Each different content of a slot is a **candidate**. The null is a candidate too, with the key `None`. The **weight** of a candidate is the summed weight of the sources that support it. A **voter** gives each candidate a score, and the highest score wins the slot.

`ROVER` uses `pyrover.voting.FrequencyVoter`. Its score is the weight of the candidate divided by the weight of all sources:

```python
for decision in result.decisions:
    print(decision.index, [(c.key, round(c.score, 2)) for c in decision.candidates])
print(result.text)
```

```text
0 [('turn', 1.0)]
1 [('on', 0.67), (None, 0.33)]
2 [('the', 0.67), ('a', 0.33)]
3 [('light', 1.0)]
4 [(None, 0.67), ('please', 0.33)]
turn on the light
```

The winner is the first candidate. In slot 4 the null wins with two of three votes, so the output has no word there. In slot 1 the null has one vote and loses.

By default each source has the weight 1. With the weight 3, the second source has 3 of 5 votes and decides each slot:

```python
print(ROVER().combine(sources, weights=[1, 3, 1]).text)  # turn on a light
```

A **tie** is a slot where the two best candidates have the same score. A fixed chain of rules then decides: the score, the weight, then the candidate that comes first in merge order. The decision gets the flag `tie`. See [tie chain](contract.md#53-tie-chain).

## Confidence

The **confidence** of a token is a number from its source that says how sure the source is. `ROVER` does not read it. [`AvgConfidenceROVER`](algorithms/AvgConfidenceROVER.md) and [`MaxConfidenceROVER`](algorithms/MaxConfidenceROVER.md) mix the share of votes with it, and read it as the probability that the token is right. `AvgConfidenceROVER` scores each candidate as follows:

```text
score = alpha * share of votes + (1 - alpha) * mean confidence
```

The defaults are `alpha=0.2`, and `null_conf=0.8` for the null. Here the two sources with "the" are not sure, and the source with "a" is sure:

```python
from pyrover import AvgConfidenceROVER, Token


def with_confidence(text, confidences):
    return [Token(word, conf=c) for word, c in zip(text.split(), confidences)]


scored = [
    with_confidence(sources[0], [0.9, 0.9, 0.4, 0.9, 0.3]),
    with_confidence(sources[1], [0.9, 0.8, 0.9, 0.9]),
    with_confidence(sources[2], [0.9, 0.4, 0.9]),
]
by_confidence = AvgConfidenceROVER().combine(scored)
print([(c.key, round(c.score, 3)) for c in by_confidence.decisions[2].candidates])
print(by_confidence.text)
```

```text
[('a', 0.787), ('the', 0.453)]
turn on a light
```

For "a", the score is 0.2 x 1/3 + 0.8 x 0.9 = 0.787. For "the", it is 0.2 x 2/3 + 0.8 x 0.4 = 0.453. So "a" wins with one vote of three. See [calibration](calibration.md).

## Decision and result

A **decision** is the outcome of one slot: the winner, its score, the ranked candidates and flags. The **result** holds the decisions and the network, and gives the output as `text`, `tokens` or `values`.

`agreement` is the weight of the winner divided by the weight of all sources. `margin` is the score of the winner minus the score of the next candidate. It is `None` when the slot has one candidate.

```python
decision = result.decisions[2]
print(decision.key, round(decision.agreement, 2), round(decision.margin, 2))  # the 0.67 0.33
```

## Policy and anchor

A **policy** changes decisions after the vote. A `ROVER` has no policy by default. `Abstain` changes a slot that is **contested**: its two strongest candidates have about the same weight. By default they must be equal. With only the first two sources, slots 2 and 4 are ties, and `Abstain` puts a mask there:

```python
from pyrover import Abstain

print(ROVER(policies=[Abstain()]).combine(sources[:2]).text)  # turn on <?> light <?>
```

The **anchor** of `Abstain` and `Protect` is one source that the policy can follow in place of the vote. The other policies are `Protect`, `Arbitrate` and `Blend`. See [policies](policies.md). The aligners use the word anchor for [another thing](performance.md#anchor-size-against-alphabet).

## Glossary

| Word | Meaning |
| :--- | :--- |
| Anchor | In a policy, the source that the policy follows in place of the vote. In an aligner, a run of equal tokens that a long alignment keeps fixed |
| Candidate | One option of a slot: a word, or the null |
| Catalogue | The table of the algorithm classes, `pyrover.catalogue()`. It gives the source, the family and the needs of each class. `pyrover classes` prints it |
| Cell | The part of one source in one slot |
| Development set | Utterances with references that are used to choose settings, weights or sources. The utterances that measure the final result are not in it |
| Hypothesis | One source as pyrover holds it: the object `Hypothesis`, with tokens, a name and a weight |
| Key | The value that identifies a candidate. By default `pyrover.network.default_key` makes it: `None` for the null, the word for one token, and a `Span` for two or more tokens. See [candidate key](contract.md#24-candidate-key) |
| Null | The empty content of a cell: the source has no token there. `pretty()` and `pyrover inspect` print it as `*`, and its key is `None` |
| `null_conf` | The fixed confidence that a confidence class gives to the null, which has none of its own |
| Reference | The correct text of an utterance |
| Segment, in time | A part of a recording with a start and an end. The [readers](io.md#segment-files) use this meaning |
| Segment, in the bootstrap | One unit that the bootstrap draws again, for example an utterance or all utterances of one speaker. [Confidence intervals](evaluation.md) uses this meaning |
| Slot | One position of the network, with one cell for each source. Slots count from 0 |
| Source | One output that takes part in a vote |
| Source key | The short name of a paper or a program in [Sources](sources.md), for example `fiscus1997`. It has no relation to the sources of a vote. `original` marks a class that is original to pyrover |
| System | The program or model that makes the outputs. One system gives one source to the vote of each utterance |

## When a vote helps

A vote removes an error when most of the sources do not make it. In the example the three errors are in three different slots, so the vote removes all of them. When most sources make the same error, the error wins. See [shared errors](shared-errors.md) and [diagnostics](diagnostics.md).

---
[← Quickstart](quickstart.md) · [Home](index.md) · [The ROVER family →](variants.md)
