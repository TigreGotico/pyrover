# Chunks

**In short.** `chunks` cuts one long result into short pieces, for example to make short audio clips. It cuts only between two positions where all sources agree. You do not need this page to use ROVER.

New to this? Read [Line up the words](guide/alignment.md) first.

## A first example

```python
from pyrover import ROVER

result = ROVER().combine(["we meet at nine", "we meet at nine", "we meet at five"])
print([chunk.text for chunk in result.chunks(2)])  # ['we meet', 'at nine']
```

Each piece has two words here. The sources disagree on the last word, so no cut falls next to it.

## Chunks of a timed result

`Result.chunks` cuts a result into shorter results. Each chunk is a full `Result`. A caller can cut audio clips or training segments from the chunks, one for each chunk.

```python
from pyrover import ROVER, Hypothesis, Token

def hyp(words, times):
    return Hypothesis.of([Token(w, s, e) for w, (s, e) in zip(words.split(), times)])

times = [(0.0, 0.4), (0.5, 0.9), (1.0, 1.4), (2.0, 2.4), (2.5, 2.9), (3.0, 3.4)]
sources = [
    hyp("the bus leaves at nine sharp", times),
    hyp("the bus leaves at nine sharp", times),
    hyp("the bus leaves at five sharp", times),
]
result = ROVER().combine(sources)

for chunk in result.chunks(1):
    print(chunk.span, chunk.text)
# (0, 1, 0.0, 0.4) the
# (1, 2, 0.5, 0.9) bus
# (2, 3, 1.0, 1.4) leaves
# (3, 6, 2.0, 3.4) at nine sharp

for chunk in result.chunks(1, min_gap=0.5):
    print(chunk.span, chunk.text)
# (0, 3, 0.0, 1.4) the bus leaves
# (3, 6, 2.0, 3.4) at nine sharp

for chunk in result.chunks(1.5, measure="seconds"):
    print(chunk.span, chunk.text)
# (0, 3, 0.0, 1.4) the bus leaves
# (3, 6, 2.0, 3.4) at nine sharp
```

The slot of `nine` and `five` is contested: the sources disagree there. Thus no cut lies at slot 4 or 5.

- In the first call, the last chunk has 3 tokens, more than `max_len=1`.
- In the second call, the pauses before `bus` and `leaves` are 0.1 s, so only the cut before `at` (a pause of 0.6 s) remains.
- In the third call, the first chunk is 1.4 s long, and the next boundary would not fit 1.5 s.

## Call

`result.chunks(max_len, *, min_gap=0.0, measure="tokens")` returns a list of `Result`. An empty result gives `[]`. A result that fits in one chunk gives a list of one chunk.

- `max_len` is a finite real number (`numbers.Real`, for example `int`, `float` or `Fraction`) greater than 0. A `bool` and a `Decimal` are refused.
- `min_gap` is a finite real number of at least 0, in seconds.
- `measure` is `"tokens"` or `"seconds"`.

Any other value raises `ValueError`.

## Allowed cut

A cut can lie only between two slots where all sources agree. A boundary `b` with `0 < b < n` is allowed when the slots `b - 1` and `b` are both agreed. Here `n` is the number of decisions. A slot is agreed when both of these hold:

- Its decision has exactly one candidate.
- The cells of all sources in the slot have one key. A null cell has the key `None`. A source that is silent in the slot (a member gap, see [Member gaps](gaps.md)) does not count.

Every other slot is contested. A contested slot is thus never next to an inner cut, and a run of contested slots stays in one chunk. A contested first or last slot of the result is at the edge of the first or last chunk.

### A cut at a pause

With `min_gap > 0`, the boundary needs a pause in the sources. The boundary is allowed when `next_start - last_end >= min_gap - tolerance`.

- `last_end` is the largest `end` of all timed source tokens in the slots before `b`. All sources of the network count, not only the output tokens.
- `next_start` is the smallest `start` of the timed source tokens in the slots from `b`.
- A side with no timed source token fails every `min_gap > 0`.
- A source token that runs over a pause blocks the cut there.

The tolerance is for float rounding: `0.5 - 0.4` counts as a pause of 0.1. It is 1e-9 seconds, or 4 times the float step (`math.ulp`) of the two times when that is larger. At epoch seconds (1.7e9) it is about 1e-6 seconds.

### One candidate, but contested

An agreed slot needs one candidate and one key (see [Allowed cut](#allowed-cut)). The condition of one key is for the classes that leave out candidates. In these three cases, a decision has one candidate, but the slot is contested:

- `LVROVER`: a source wrote a word that is off the path.
- `ISRIVote(reject=...)`: one source gave the reject character, and another source gave a different character. A slot where all sources gave the reject character is agreed.
- The subclasses of `pyrover.stacked.StackedROVER`, for example `TagPairROVER`: a source gave a tag that the model scores 0.

For `ConfusionNetworkCombination`, the condition of one candidate is enough, because each word of a bin with a posterior above 0 is a candidate.

## Greedy rule

Each chunk is as long as it can be. The cut starts at `s = 0` and repeats these steps:

1. The chunk ends at the largest allowed boundary `b > s` with `length(s, b) <= max_len`. The end of the result, `n`, always counts as an allowed end.
2. When no end fits, the chunk ends at the smallest allowed boundary after `s`. That chunk is longer than `max_len`.
3. Then `s = b`.

## Measures

`measure` says how the length of a chunk is counted.

- `"tokens"`: the number of output tokens of the decisions `[s, b)`.
- `"seconds"`: `t1 - t0`, where `t0` is the smallest `start` and `t1` the largest `end` of the timed output tokens of `[s, b)`. The value is 0 when there is none.

For `"seconds"`:

- Output times can be out of order (see [Output times](times.md)), so the bounds hold every output token of the chunk. The length does not decrease when `b` grows.
- A result with decisions and no timed output token raises `ValueError`.

## The chunk

A chunk is a new result of the same class as the parent:

- `network` is a new `Network` with the same `sources`, `key`, `order`, `approximate`, `dropped` and `reordered`. Its `slots` are `slots[s:b]` of the parent. The `Slot` objects are the same objects as in the parent.
- `decisions` are copies of the parent decisions `[s, b)`, with `index` reduced by `s`. The `flags`, `cells` and `candidates` are new objects. A policy that runs on a chunk does not change the parent.
- `gaps` are the parent gaps that overlap `[s, b)`, clipped to it and shifted by `-s`, in the same order.
- `dropped` and `detokenizer` are the values of the parent.
- `span` is `(s, b, t0, t1)`. `t0` is the smallest `start` and `t1` the largest `end` of the timed output tokens of the chunk, or `None` when it has none.

### The span

An audio clip from `t0` to `t1` holds every timed output token of the chunk. `span` is `None` on a result that is not a chunk.

The slots of `span` count from the start of the result that `chunks` was called on: a chunk of a chunk has slots relative to its own parent chunk.

The spans of the chunks tile `[0, n)` without gap and without overlap, so the decisions of all chunks, in order, are the decisions of the parent.

---
[← Policies](policies.md) · [Home](index.md) · [Calibration →](calibration.md)
