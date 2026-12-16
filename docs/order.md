# Source order

Progressive alignment depends on the merge order. A merge order that comes from the content of the sources alone is the same for every order in which the caller gives the sources, so the output is also the same. The one exception is two sources that are equal in weight, tokens and name: they are interchangeable, so the output is the same.

## Orders

| `order` | Merge order |
| :--- | :--- |
| `"given"` | caller order. The default |
| `"weight"` | weight descending, then caller order |
| `"canonical"` | weight descending, token count descending, the tuple of `repr(value)` of the tokens ascending, source name ascending, the tuple of `repr((start, end, conf))` of the tokens ascending, then caller order |
| `"centroid"` | summed edit distance to all other sources ascending, then the `"canonical"` chain |

The edit distance of `"centroid"` is the number of substitutions, deletions and insertions of `edit_counts` on the token values. A source with a small sum is close to all other sources, so it seeds the network. `repr` gives a string order, so `10` comes before `9`.

Use `ROVER(order=...)` or `CrowdKitROVER(..., order=...)`. `ROVER` raises `ValueError` when it gets both `aligner` and an `order` other than `"given"`: put the order in the aligner then.

## Cost

`"canonical"` sorts the sources, which costs less than a millisecond for 5 sources of 2,000 tokens. `"centroid"` computes K * (K - 1) / 2 edit distances, each pair once, with the linear-memory `edit_counts`.

| Case | `"canonical"` order | `"centroid"` order | Full `build` with `"canonical"` |
| :--- | :--- | :--- | :--- |
| 5 sources of 2,000 tokens (10 distances) | 0.8 ms | 4.3 s | 2.6 s |
| 9 sources of 30 tokens (36 distances) | 0.02 ms | 3.2 ms | 3.5 ms |

The sources are noisy copies of one reference (10 % disagreement) from the `bench/speed.py` generator. Times come from one run on the machine of `docs/performance.md` for the long case and the best of 50 runs for the short case. For long sources the distances cost more than the alignment, so use `"canonical"` there.

## Example

```python
from pyrover import ROVER

sources = ["the red door", "the door", "a red door", "the red"]
for order in ("canonical", "centroid"):
    rover = ROVER(order=order)
    assert rover(sources) == rover(sources[::-1])
    print(order, rover(sources))
```
