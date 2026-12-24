# OracleSelect

**Label: special case.** `OracleSelect` needs the reference, so it is a bound and not a combiner ([bounds](../benchmark.md#bounds)). [The three labels](../labels.md).

`OracleSelect` returns the source with the fewest word errors against a reference. It is a tool for evaluation: it gives the best result that any choice of one whole source can reach. It cannot run without a reference.

## Algorithm

Matusov et al. (2006, section 3.5, pp. 37 and 38) compare their consensus with this choice: "for each sentence we simply selected the translation with the lowest WER from the original 4 MT system outputs."

```
score(W) = -(number of word errors of W against the reference)
```

The word errors are the substitutions, deletions and insertions of `edit_counts` on the token values. The source with the highest score is the output. Ties go to the higher weight, then to the first source in the order of the caller.

## Parameters

`combine(hyps, reference, weights=None)` and `OracleSelect()(hyps, reference, weights=None)`. The reference is a text or an iterable of values. The constructor takes `weights`, `tokenizer`, `detokenizer` and `normalizer`, as `MBRSelect`; the normalizer and the tokenizer apply to the reference too.

## Example

```python
from pyrover import OracleSelect

texts = ["turn on the light", "turn of the light", "play jazz"]
selection = OracleSelect().combine(texts, "turn on the light please")
print(selection.text, selection.index, selection.scores)
# turn on the light 0 (-1.0, -2.0, -5.0)
```

## Limits

- It uses the reference, so it is not a combiner for use.
- It is a bound for choice of a whole source only. `pyrover.metrics.oracle_wer` of [metrics](../metrics.md) is the bound for a choice per word.

## Source

Key `matusov2006`: Matusov et al. 2006, section 3.5, pp. 37 and 38. The paper has several references for a sentence, and the class takes one. The tie rule is a choice of pyrover. See [sources](../sources.md).

---
[← HybridSelect](HybridSelect.md) · [Home](../index.md) · [IntervalVote →](IntervalVote.md)
