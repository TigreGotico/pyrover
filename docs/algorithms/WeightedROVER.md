# WeightedROVER

`WeightedROVER` is the frequency vote with one weight for each source. A source with a larger weight counts for more votes.

## Formula

```
score(k) = W(k) / W        times null_penalty when k is None
```

`W(k)` is the sum of the weights of the sources that support `k`.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `weights` | required | One weight for each source. Each weight is finite and greater than 0. `combine(weights=...)` wins over this value. |
| `null_penalty` | 1.0 | Factor on the score of the null candidate, finite and 0 or greater. |

Other keyword arguments go to `ROVER`.

## Example

```python
from pyrover import WeightedROVER

print(WeightedROVER([1, 1, 3])(["a", "a", "b"]))  # b
```

## Source

Key `original`: original to pyrover. The weights multiply the votes. Hoffmeister et al. 2006 (`hoffmeister2006` in [sources](../sources.md), page 537, Eq. 2) weight only the confidence term of the Fiscus score, so at `alpha = 1` their system weights have no effect. [`SystemWeightedConfidenceROVER`](SystemWeightedConfidenceROVER.md) implements that scheme.
