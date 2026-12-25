# OracleROVER

**In short.** This class is a measuring tool, not a way to combine outputs. You give it the correct text too, and it shows the best text that could be picked, place by place, from what the systems wrote.

New to this? Read [Did it help?](../guide/measuring.md) first.

## Example

```python
from pyrover import OracleROVER

result = OracleROVER().combine(["red car runs", "red cat runs", "tan car jumps"], "red cat jumps")
print(result.text)  # red cat jumps
print([d.key for d in result.decisions])  # ['red', 'cat', 'jumps']
```

No source wrote "red cat jumps", but each of its words is there at the right place, so this is the best that picking can give. `ROVER` has no correct text to go by, and it writes "red car runs".

## When to use it

- Use it when you want to know how much a better choice among the words that the sources wrote could still gain on your data.
- Do not use it to produce a result: it needs the correct text (use [`ROVER`](ROVER.md)).
- Do not use it to choose one whole source (use [`OracleSelect`](OracleSelect.md)).

**Label: special case.** `OracleROVER` needs the reference, so it is a bound and not a combiner ([bounds](../benchmark.md#bounds)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

- `combine(hyps, reference, weights=None)` returns a `Result`.
- `OracleROVER(...)(hyps, reference, weights=None)` returns the text.

The constructor takes the keyword arguments of `ROVER` except `policies` and `voter`: the output is not a vote. `voter` and `policies` raise `TypeError`.

## What it adds

`OracleROVER` returns the path through the network that has the fewest word errors against a reference. It is a tool for evaluation: it shows the best output that any choice of one word form per [slot](../concepts.md#glossary) can reach. It needs a reference, so it is not a combiner for use.

Three tools are close to each other:

- `pyrover.metrics.oracle_wer` of [metrics](../metrics.md) returns the error count and the chosen form of each slot.
- [OracleSelect](OracleSelect.md) chooses one whole source.
- `OracleROVER` returns the best path as a `Result`: the text, the decisions, and the times of the chosen words.

## Rule of each slot

1. The alignment is the alignment of `ROVER` with the same keyword arguments.
2. The reference passes the normaliser and the tokenizer of the class, as in `OracleSelect`.
3. The search of `oracle_wer` gives the form of each slot. A form is the tuple of the values of the own words of a cell (see [metrics](../metrics.md)).
4. The tokens of the decision are the own words of the first source in merge order whose cell has that form.
5. A [null](../concepts.md#glossary) form gives a decision with no tokens and the key `None`.
6. The `key` of the decision is the key of the chosen cell, and the decision has the flag `oracle`.

The error count of the output equals `oracle_wer(network, reference).errors`.

### What the decision keeps from the vote

The decision keeps `candidates`, `score`, `margin`, `agreement`, `weight` and `cells` of the vote, and the flags `tie`, `member_gap` and `single_support` that the vote set. These describe the vote, not the chosen cell.

### Joined words and tuples

- A joined token of `SplitMergeROVER` becomes its parts.
- A token that a `convention` table produced gets the flag `convention`. This is the rule of `Abstain(outcome="keep_anchor")` for the cell of the anchor.
- The class compares whole tuples, so a token whose value is a tuple and a form of several tokens stay apart.

### With a custom `key`

The vote groups cells by the key, but `oracle_wer` compares the surface values of the cells with `lower=False`. A source that wrote `Red` and a source that wrote `red` give two forms in one slot. The output tokens are the surface tokens of one cell, not the form of the key.

## Times

The tokens carry the times of the chosen cell, and `time_source` is the index of its source. When a time is missing (see [times](../times.md)):

- A chosen cell without times takes the span of the heaviest timed cell of the slot (flag `time_borrowed`).
- A run of decisions without times shares the gap between its timed neighbours (flag `time_interpolated`).

## Difference from SCTK

The SCTK `rover` manual describes the option `-m`:

> oracle   -> output the fully alternated transcript

SCTK writes every alternative of each slot and lets the scorer choose the best path. `OracleROVER` chooses the best path itself and does not write the alternated transcript.

## Limits

- It uses the reference, so it is not a combiner for use.
- It is a lower bound for every output that takes one cell form per slot. `Abstain(outcome="null")` and the mask token of `Abstain` and `Protect` can go below it. See [metrics](../metrics.md).
- Ties: see the tie rule of `oracle_wer`. The first form in the [first-support order](../contract.md#25-slot-pyrovernetworkpy) wins.

## Source

Key `sctk_rover`: the option `-m`, method `oracle`. See [sources](../sources.md).

---
[← LMSearchROVER](LMSearchROVER.md) · [Home](../index.md) · [BayesROVER →](BayesROVER.md)
