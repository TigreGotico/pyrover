# WeightedROVER

**In short.** This is `ROVER` where you say how much the vote of each system is worth. A system that you trust more can get, for example, three votes instead of one.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, WeightedROVER

texts = ["a", "a", "b"]
print(ROVER()(texts))                   # a
print(WeightedROVER([1, 1, 3])(texts))  # b
```

`ROVER` counts two votes against one. Here the third source has weight 3, which is more than the other two together.

## When to use it

- Use it when you know from a test on your own data that some systems are better than others.
- Do not use it when you have no reason for the weights (use [`ROVER`](ROVER.md)). On the six public speech sets, no 95 % interval shows that it beats `ROVER`.
- Do not use it for weights on the confidences only (use [`SystemWeightedConfidenceROVER`](SystemWeightedConfidenceROVER.md)).

**Label: alternative.** No difference shown: No 95 % interval of `WeightedROVER` against `ROVER()` excludes 0 on the six public speech sets (exploratory) ([benchmark](../benchmark.md#classes-against-rover)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | required | One weight for each source. Each weight is finite and greater than 0. `combine(weights=...)` wins over this value. |
| `null_penalty` | 1.0 | Factor on the score of the null candidate, finite and 0 or greater. |

Other keyword arguments go to `ROVER`.

## Formula

`WeightedROVER` is the frequency vote with one weight for each source. A source with a larger weight counts for more votes.

Matusov et al. (2006, section 2.3, p. 35) vote in this way: "We sum up the probabilities of the arcs which are labeled with the same word and have the same start and the same end state. These probabilities are the global probabilities assigned to the different MT systems."

```
score(k) = W(k) / W        times null_penalty when k is None
```

`W(k)` is the sum of the weights of the sources that support `k`, and `W` is the sum of all weights. `null_penalty` is an addition of pyrover. Its default changes nothing.

## Source

Key `matusov2006`: the vote with system weights. The alignment is that of [ROVER](ROVER.md), not that of the paper: [MultiSkeletonMT](MultiSkeletonMT.md) is the method of the paper for translations. `null_penalty` is original to pyrover.

### Weights on the confidences are another method

Hoffmeister et al. 2006 (`hoffmeister2006` in [sources](../sources.md), page 537, Eq. 2) weight only the confidence term of the Fiscus score, so at `alpha = 1` their system weights have no effect. [`SystemWeightedConfidenceROVER`](SystemWeightedConfidenceROVER.md) implements that scheme.

---
[← SCTKROVER](SCTKROVER.md) · [Home](../index.md) · [MinRiskROVER →](MinRiskROVER.md)
