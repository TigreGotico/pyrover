# DistanceCost

**In short.** Before a vote, pyrover lines up the outputs side by side. `DistanceCost` lets you say which symbols are close to each other, such as two similar sounds or two keys that are neighbours, so that they land in the same place. You need it when your sources often swap a symbol for a close one.

## Example

```python
from pyrover import ROVER, DistanceCost

near = {("a", "b"): 0.25, ("b", "a"): 0.25}
distance = lambda x, y: 0.0 if x == y else near.get((x, y), 1.0)
print(ROVER(cost=DistanceCost(distance))(["a c d", "b c d", "a c d"]))
```

```text
a c d
```

The cost of `b` against a slot `{a}` is 2 * 0.25 = 0.5, less than the 2 of an insertion with a deletion, so `b` shares the slot of `a` and loses the vote.

`b` is close to `a`, so the two share one place and `a` wins. Plain `ROVER()` gives the same text here. A distance changes which symbols share a place when two ways to line up the outputs are equal for plain `ROVER()`, as in the [example of g2p](../domains/g2p.md#example-with-an-invented-feature-table).

## When it helps

It helps when the sources make substitution errors to a close value, and the caller has a distance that says which values are close: phones that differ in one feature, keys that stand next to each other, labels that a confusion matrix links. The wrong value shares the slot of the right value, and the sources vote against each other in one slot.

It does not help when the errors are far from the truth, as for `CharCost`. See [costs](../costs.md). For the phone case and a measurement, see [g2p](../domains/g2p.md).

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `distance` | none | `distance(a, b)` takes two keys and returns a number from 0 to 1. `a` is the key of the token, and `b` a candidate. |
| `scale` | `2.0` | A finite number, 0 or more. `scale=0` makes every pair free. |

- The distance gets the keys themselves, not `str()` of them, so tuples and numbers work.
- A return value that is not an `int` or a `float` from 0 to 1 raises `ValueError`. NaN raises too. The text names both keys and the value.
- The distance must be pure: it gives the same value for the same pair on every call. The cost asks for each pair that it compares, and the same pair can come more than once. An expensive distance can use `functools.lru_cache`.
- `CharCost(scale)` is `DistanceCost` with the edit distance of `str(a)` and `str(b)`, divided by the longer length.

## Formula

`DistanceCost` is an alignment cost with a graded 1:1 move. A token costs `scale` times the distance to the closest candidate of the slot. The caller gives the distance, so one cost serves phones, key presses and labels. The cost is pyrover's own. It has no source.


A slot is one position of the vote, and the null is "no token here" ([glossary](../concepts.md#glossary)).

For a token with key `k` and a slot with the non-null candidates `C`:

```
match = 0                          when k is a key of the slot
match = scale * min(distance(k, c) for c in C)   with the minimum started at 1.0
match = scale                      when C is empty
```

The minimum starts at 1.0, so a token never costs more than `scale`. The other moves are those of `ZeroOne`: an insertion costs 1, a deletion costs 0 when the slot holds the null candidate, else 1. A merge of two or more tokens is not allowed, as for `CharCost`.

## Source

No source. The distance cost is pyrover's own. `CharCost` is its spelling case.

---
[← Alignment costs](../costs.md) · [Home](../index.md) · [Source order →](../order.md)
