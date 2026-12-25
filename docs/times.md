# Output times

**In short.** Some sources say when each word starts and ends. pyrover can then give times to the words of the result, and this page says where those times come from. You do not need this page if your sources are plain text.

New to this? Read [Use confidences](guide/confidence.md) first.

## A first example

```python
from pyrover import ROVER, Token

result = ROVER().combine([[Token("hello", 0.0, 0.4)], [Token("hello")]])
print(result.text, result.tokens[0].start, result.tokens[0].end)  # hello 0.0 0.4
```

Only the first source has times, so the word of the result has the times of the first source.

## The rules for times

Each output token can carry `start` and `end`. The rules for them are in the [contract](contract.md), section 6. This page shows each rule.

A token has times when it has `start` and `end`. In the examples, `T` is `pyrover.Token`.

## Flags

| Flag | Meaning |
| :--- | :--- |
| none | The tokens come from a supporter of the output form. Their times are the times of that source, or `None`. |
| `time_borrowed` | No supporter of the output form has times. The times come from another cell of the same slot: a cell of another candidate, or of another form of the winner. |
| `time_interpolated` | No cell of the slot has times. The times fill the gap between the timed neighbours. |

## Output form

With the default key, the winner has one form. The rest of this section is for a custom key.

With a custom network `key`, the supporters of the winner can write the word in different forms, for example `"120"` and `"centoventi"` under a key that maps both to one candidate. The output form is the form with the largest summed weight. The rules below pick the tokens and the times inside that form.

## The source of the times

`Decision.time_source` is the index of the source whose times the output tokens carry:

- the supporter of rule 1;
- the donor of rule 2;
- `None` for rule 3 and for a slot without times.

## Rule 1: a supporter has times

The first supporter with times gives the tokens. A heavier source without times does not change them.

```python
from pyrover import ROVER, Token as T

result = ROVER().combine([[T("a", 1.0, 2.0)], [T("a")]], weights=[1, 3])
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a 1.0 2.0
```

## Rule 2: borrow from another candidate

The word comes from the output form of the winner. The times come from the timed cell with the largest weight. A cell of another form of the winner can give them.

```python
result = ROVER().combine([[T("a")], [T("a")], [T("b", 1.18, 1.60)]])
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a 1.18 1.6 time_borrowed
```

When the winner has k tokens, the borrowed span is split into k equal parts.

## Rule 3: interpolate

No cell of the slot has times. The slot takes equal parts of the gap between the end of the earlier timed decision and the start of the later one.

```python
a, c = T("a", 0.0, 1.0), T("c", 1.6, 2.0)
result = ROVER().combine([[a, T("b"), c]] * 2)
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a 0.0 1.0
# b 1.0 1.6 time_interpolated
# c 1.6 2.0
```

A run of untimed decisions shares the gap in equal parts, in order.

```python
result = ROVER().combine([[a, T("b"), T("x"), T("d", 1.6, 2.0)]] * 2)
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a 0.0 1.0
# b 1.0 1.3 time_interpolated
# x 1.3 1.6 time_interpolated
# d 1.6 2.0
```

An untimed decision at the start or the end of the output has one neighbour only. It keeps the times of its source token, `None` when that token has none, and it has no flag. The same holds when the earlier end is after the later start.

```python
result = ROVER().combine([[T("a"), T("b", 1.0, 2.0)]] * 2)
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a None None
# b 1.0 2.0
```

## Rule 4: no times anywhere

```python
result = ROVER().combine(["a b", "a b"])
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a None None
# b None None
```

## Segment bounds

With `ROVER(segment_bounds=True)`, a run of untimed decisions that has one timed neighbour uses the segment span in place of the missing one. The mode is off by default.

The span is the smallest `meta["start"]` and the largest `meta["end"]` of the sources whose `Hypothesis.meta` has both keys as finite numbers. A `bool` is not a number. When no source has the keys, nothing changes.

```python
from pyrover import Hypothesis

meta = {"start": 0.0, "end": 3.0}
src = Hypothesis((T("a"), T("b", 1.0, 2.0), T("c")), meta=meta)
result = ROVER(segment_bounds=True).combine([src, src])
for t, d in zip(result.tokens, result.decisions):
    print(t.value, t.start, t.end, *sorted(d.flags))
# a 0.0 1.0 time_interpolated
# b 1.0 2.0
# c 2.0 3.0 time_interpolated
```

- A run without an earlier neighbour takes the span start as the earlier end.
- A run without a later neighbour takes the span end as the later start.
- A run with neither neighbour keeps no times and gets no flag, because no source has times (rule 4). The span alone is not a time for a token.
- The other parts of rule 3 hold. A gap with an earlier end after the later start leaves the times as they are.

## Rule 5: null decision

A decision that votes for the null has no tokens and no times.

## Limits

The output starts do not always grow along the output:

- Rule 2 can copy the time of a cell that the alignment placed out of order with its neighbours.
- Sources with different clocks can give decreasing times through rule 1.

Interpolation only reads the times from rules 1 and 2.

---
[← Member gaps](gaps.md) · [Home](index.md) · [Policies →](policies.md)
