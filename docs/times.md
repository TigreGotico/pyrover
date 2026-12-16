# Output times

Each output token can carry `start` and `end`. The rules for them are in the [contract](contract.md), section 6. This page shows each rule.

A token has times when it has `start` and `end`. In the examples, `T` is `pyrover.Token`.

## Flags

| Flag | Meaning |
| :--- | :--- |
| none | The tokens come from a supporter of the winner. Their times are the times of that source, or `None`. |
| `time_borrowed` | No supporter of the winner has times. The times come from a cell of another candidate in the same slot. |
| `time_interpolated` | No cell of the slot has times. The times fill the gap between the timed neighbours. |

## Rule 1: a supporter has times

The first supporter with times gives the tokens. A heavier source without times does not change them.

```python
from pyrover import ROVER, Token as T

result = ROVER().combine([[T("a", 1.0, 2.0)], [T("a")]], weights=[1, 3])
# a: start 1.0, end 2.0, no flag
```

## Rule 2: borrow from another candidate

The word comes from the winner. The times come from the timed cell with the largest weight.

```python
result = ROVER().combine([[T("a")], [T("a")], [T("b", 1.18, 1.60)]])
# a: start 1.18, end 1.6, flag time_borrowed
```

When the winner has k tokens, the borrowed span is split into k equal parts.

## Rule 3: interpolate

No cell of the slot has times. The slot takes equal parts of the gap between the end of the earlier timed decision and the start of the later one.

```python
a, c = T("a", 0.0, 1.0), T("c", 1.6, 2.0)
result = ROVER().combine([[a, T("b"), c]] * 2)
# b: start 1.0, end 1.6, flag time_interpolated
```

A run of untimed decisions shares the gap in equal parts, in order.

```python
result = ROVER().combine([[a, T("b"), T("x"), T("d", 1.6, 2.0)]] * 2)
# b: 1.0 to 1.3, x: 1.3 to 1.6, both flagged
```

An untimed decision at the start or the end of the output has one neighbour only. It keeps the times of its source token, `None` when that token has none, and it has no flag. The same holds when the earlier end is after the later start.

```python
result = ROVER().combine([[T("a"), T("b", 1.0, 2.0)]] * 2)
# a: None, None, no flag
```

## Rule 4: no times anywhere

```python
result = ROVER().combine(["a b", "a b"])
# every token has start None and end None, no flag
```

## Rule 5: null decision

A decision that votes for the null has no tokens and no times.

## Limits

The output starts do not always grow along the output. Rule 2 can copy the time of a cell that the alignment placed out of order with its neighbours. Sources with different clocks can give decreasing times through rule 1. Interpolation only reads the times from rules 1 and 2.
