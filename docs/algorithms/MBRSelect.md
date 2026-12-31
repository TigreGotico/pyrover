# MBRSelect

**In short.** You give it several versions of a text. It gives back the version that is closest to all the others: the one that needs the fewest word changes to turn into the rest. It never writes a new text.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import MBRSelect

texts = ["a b c", "a d x", "a d y"]
selection = MBRSelect().combine(texts, weights=[4, 3, 3])
print(selection.text, selection.index, selection.scores)
# a d x 1 (-1.2, -1.1, -1.1)
```

The weights say how much each text counts. "a d x" and "a d y" are equally close to the rest, with 1.1 expected word changes, and the first of them wins. Plain `ROVER()` with the same weights votes word by word, and gives "a d c", a text that no source wrote.

## When to use it

- Use it when the outputs are sentences that are rarely equal as a whole, and you want one of them as it is.
- Do not use it when you want to repair errors by mixing the outputs (use [ROVER](ROVER.md)).
- Do not use it when you want the published method that can also build a new text (use [MBRDecoding](MBRDecoding.md)).

**Label: special case.** On crowd transcripts, where whole answers rarely match, `MajoritySelect` had 6.66 to 9.56 points more errors than `ROVER()`, and `MBRSelect` had fewer errors than `ROVER()` on one of four splits and more on none (exploratory) ([crowd answers](../domains/crowd.md#results)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A source is one output that takes part in the vote, and the null is "no word here" ([glossary](../concepts.md#glossary)). An N-best list is the list of the N best outputs of one system.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `distance` | `None` | `distance(values_a, values_b)` for another distance. It is called once for each ordered pair of different sources, with W first. It can be asymmetric. `None` uses the word edit distance, computed once for each pair. |
| `weights` | `None` (all 1.0) | One weight for each source. `combine(weights=...)` wins over this value. |
| `tokenizer`, `detokenizer`, `normalizer` | as `ROVER` | Input and output of text. |

The weights can come from models that score each text: see [cross-scoring](../cross-scoring.md). In [its simulation](../cross-scoring.md#effect-in-a-simulation), such weights lowered the word error rate of `MBRSelect` only when the scores were strongly linked to the errors, by 0.56 to 1.55 points. They raised it when the scores were noise.

`combine` returns a `Selection`: `index` (the chosen source), `hypothesis`, `score`, `scores` (one for each source), `sources`, `text`, `tokens` and `values`. Calling the object returns the text.

The chosen tokens are the tokens of the source after the `normalizer`, with their times and `meta`.

## Algorithm

`MBRSelect` returns the source with the lowest expected edit distance to all sources. It is minimum Bayes risk decoding on an N-best list: the sources are the list, and the weights are the probabilities. It builds no network and changes no word.

The paper gives the rule on p. 3. Equation 3: "The Bayes Risk with respect to the Levenshtein distance may be written as: R(W) = sum over W' of P(W'|X) L(W, W')".

Equation 4: W* is the W with the lowest risk, "where the values of W and W' are generally constrained to a finite set covered by an N-best sentence list or a lattice."

In plain text:

```
P(W')    = weight(W') / sum of all weights
R(W)     = sum over all sources W' of P(W') * L(W, W')
score(W) = -R(W)
```

`L` is the word edit distance (insert, delete, substitute, cost 1) between the token values. `L(W, W) = 0`. The source with the highest score is the output.

### Ties and errors

These rules are the same for all `pyrover.selection.Select` classes:

- **Ties.** Ties go to the higher weight, then to the first source in the order of the caller.
- **Which scores are ties.** Scores within 1e-12 of the highest are ties (above 1, within 1e-12 times the score), because the rounding of a sum depends on the order of the sources.
- **A score that is not finite** raises `ValueError`.
- **No source** raises `ValueError`. The message is "no source to choose from", but a class can check another thing first: `WeightedWordVote` with a ranking reports the length of the ranking.

### The output is always one of the sources

The sum is over the sources only. In Figure 1 of the paper (p. 4), the sources and one other string have these expected word errors:

| String | Weight | Expected word errors |
| :--- | ---: | ---: |
| "A B C" | 0.4 | 1.2 |
| "A D X" | 0.3 | 1.1 |
| "A D Y" | 0.3 | 1.1 |
| "A D C" | in no source | 1.0 |

`MBRSelect` cannot return "A D C", because the chosen set is the set of the sources. [MBRDecoding](MBRDecoding.md) is the algorithm of the paper that builds such a string. `WeightedROVER` with the weights 4, 3, 3 also gives "A D C".

## Run on N-best lists

The data is the WSJ test file of HyPoradise, with 5 hypotheses of one recogniser for each item, and `bench/nbest_lists.py` makes these numbers. The method is in [Run on N-best lists](NBestROVER.md#run-on-n-best-lists).

| System | Kind | Word error rate, 95 % interval | Difference to the first hypothesis, 95 % interval |
| :--- | ---: | ---: | ---: |
| the first hypothesis | comparator | 6.03 [5.22, 6.89] | - |
| `MBRSelect` | exploratory | 6.10 [5.29, 6.96] | +0.071 [+0.000, +0.148] |
| best hypothesis of the list | bound, needs the reference | 4.56 [3.83, 5.36] | -1.469 [-1.752, -1.196] |

`MBRSelect` had 0.071 points more errors than the first hypothesis [+0.000, +0.148]. No difference is shown. This is not proof of equality. This comparison is exploratory.

`NBestROVER`, `MBRDecoding` and `MBRSelect` have the same word error rate, interval and difference. The file holds no outputs, so it does not show that they give the same output on each list.

The factor of the score is 50, the largest value of the grid. A wider grid can give another factor.

## Limits

- The cost grows with the square of the number of sources, times the product of their lengths.
- With a caller distance, the cost is one call for each ordered pair.
- The output is always one of the sources. [MBRDecoding](MBRDecoding.md) has no such limit.

## Source

Key `xu2011`: Xu et al. 2011, equations 3 and 4 (p. 3) and Figure 1 (p. 4). `goel2000` is the origin of the idea (hypothesis-level MBR); it is not read. See [sources](../sources.md).

---
[← WeightedAverageSelect](WeightedAverageSelect.md) · [Home](../index.md) · [ConfidenceSelect →](ConfidenceSelect.md)
