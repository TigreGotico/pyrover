# OracleROVER

**Label: special case.** `OracleROVER` needs the reference, so it is a bound and not a combiner ([bounds](../benchmark.md#bounds)). [The three labels](../labels.md).

`OracleROVER` returns the path through the network that has the fewest word errors against a reference. It is a tool for evaluation: it shows the best output that any choice of one word form per slot can reach. It needs a reference, so it is not a combiner for use.

## What it adds

- `pyrover.metrics.oracle_wer` of [metrics](../metrics.md) returns the error count and the chosen form of each slot.
- [OracleSelect](OracleSelect.md) chooses one whole source.
- `OracleROVER` returns the best path as a `Result`: the text, the decisions, and the times of the chosen words.

## Difference from SCTK

The SCTK `rover` manual describes the option `-m`:

> oracle   -> output the fully alternated transcript

SCTK writes every alternative of each slot and lets the scorer choose the best path. `OracleROVER` chooses the best path itself and does not write the alternated transcript.

## Rule of each slot

1. The alignment is the alignment of `ROVER` with the same keyword arguments.
2. The reference passes the normaliser and the tokenizer of the class, as in `OracleSelect`.
3. The search of `oracle_wer` gives the form of each slot. A form is the tuple of the values of the own words of a cell (see [metrics](../metrics.md)). The class compares whole tuples, so a token whose value is a tuple and a form of several tokens stay apart.
4. The tokens of the decision are the own words of the first source in merge order whose cell has that form. A joined token of `SplitMergeROVER` becomes its parts. A token that a `convention` table produced gets the flag `convention`. This is the rule of `Abstain(outcome="keep_anchor")` for the cell of the anchor.
5. A null form gives a decision with no tokens and the key `None`.
6. The decision keeps `candidates`, `score`, `margin`, `agreement`, `weight` and `cells` of the vote, and the flags `tie`, `member_gap` and `single_support` that the vote set. These describe the vote, not the chosen cell. Its `key` is the key of the chosen cell. It has the flag `oracle`.

With a custom `key`, the vote groups cells by the key, but `oracle_wer` compares the surface values of the cells with `lower=False`. A source that wrote `Red` and a source that wrote `red` give two forms in one slot. The output tokens are the surface tokens of one cell, not the form of the key. The error count of the output equals `oracle_wer(network, reference).errors`.

## Times

The tokens carry the times of the chosen cell, and `time_source` is the index of its source. A chosen cell without times takes the span of the heaviest timed cell of the slot (flag `time_borrowed`). A run of decisions without times shares the gap between its timed neighbours (flag `time_interpolated`). See [times](../times.md).

## Parameters

`combine(hyps, reference, weights=None)` returns a `Result`. `OracleROVER(...)(hyps, reference, weights=None)` returns the text. The constructor takes the keyword arguments of `ROVER` except `policies` and `voter`: the output is not a vote. `voter` and `policies` raise `TypeError`.

## Example

```python
from pyrover import OracleROVER

result = OracleROVER().combine(["red car runs", "red cat runs", "tan car jumps"], "red cat jumps")
print(result.text)  # red cat jumps
print([d.key for d in result.decisions])  # ['red', 'cat', 'jumps']
```

## Limits

- It uses the reference, so it is not a combiner for use.
- It is a lower bound for every output that takes one cell form per slot. `Abstain(outcome="null")` and the mask token of `Abstain` and `Protect` can go below it. See [metrics](../metrics.md).
- Ties: see the tie rule of `oracle_wer`. The first form in the [first-support order](../contract.md#25-slot-pyrovernetworkpy) wins.

## Source

Key `sctk_rover`: the option `-m`, method `oracle`. See [sources](../sources.md).

---
[← LMSearchROVER](LMSearchROVER.md) · [Home](../index.md) · [BayesROVER →](BayesROVER.md)
