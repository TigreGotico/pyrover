# Confidence intervals for the word error rate

`pyrover.bootstrap` gives the uncertainty of a word error rate (WER) and the significance of a difference between two systems. The method is the bootstrap of Bisani and Ney 2004 (source key `bisani2004`). The equation numbers below are the numbers of that paper. The example and the functions come first, then the method.

A segment on this page is one unit that the bootstrap draws again, for example one utterance. It is not a time range, as in [segment files](io.md#segment-files).

## Example

```python
from pyrover import bootstrap_wer, paired_bootstrap, segment_counts

refs = ["the cat sat on the mat", "a dog ran", "it is late here", "we eat at noon"]
hyps_a = ["the cat sat on a mat", "a dog ran", "it is late", "we eat at noon"]
hyps_b = ["the cat sat on a mat", "a log ran", "it is late here", "we eat noon"]

a = segment_counts(refs, hyps_a)
b = segment_counts(refs, hyps_b)
print(bootstrap_wer(a, B=2000, seed=1))
# WERInterval(wer=0.1176..., wer_boot=0.1149..., se_boot=0.0513..., low=0.0, high=0.2, B=2000, alpha=0.025, segments=4, redrawn=0)
print(paired_bootstrap(a, b, B=2000, seed=1))
# PairedInterval(delta=-0.0588..., delta_boot=-0.0631..., se_boot=0.1038..., low=-0.2857..., high=0.1333..., poi=0.6205, B=2000, alpha=0.025, segments=4, redrawn=0)
```

The first line is the WER of system A with its interval. The second line compares A with B: `delta` is the WER of A minus the WER of B, and `low` and `high` are its interval. The interval contains 0, so these four sentences do not show which system is better.

A combined result is one more list of hypotheses. Combine each item, then compare the texts with those of one system:

```python
from pyrover import ROVER

hyps_c = ["a cat sat on the mat", "a dog ran", "it is late here", "we eat at one"]
combined = [ROVER()(item) for item in zip(hyps_a, hyps_b, hyps_c)]
print(combined)
# ['the cat sat on a mat', 'a dog ran', 'it is late here', 'we eat at noon']
difference = paired_bootstrap(segment_counts(refs, combined), a, B=2000, seed=1)
print(round(difference.delta, 4), round(difference.low, 4), round(difference.high, 4))
# -0.0588 -0.1875 0.0
```

A delta below 0 means that the combined output has fewer errors. Here the interval reaches 0, so four sentences are too few to show an improvement.

## Functions

| Function | Result |
| :--- | :--- |
| `segment_counts(references, hypotheses, **kwargs)` | List of `(n_i, e_i)`. The keyword arguments (`lower`, `tokenizer`) go to `edit_counts`. |
| `bootstrap_wer(counts, *, B=1000, alpha=0.025, seed=0)` | `WERInterval`: `wer`, `wer_boot`, `se_boot`, `low`, `high`, `B`, `alpha`, `segments`, `redrawn` |
| `paired_bootstrap(counts_a, counts_b, *, B=1000, alpha=0.025, seed=0)` | `PairedInterval`: `delta`, `delta_boot`, `se_boot`, `low`, `high`, `poi`, `B`, `alpha`, `segments`, `redrawn` |
| `interval(replications, alpha)` | `(low, high)` by eq. 7 |
| `mean_and_se(replications)` | `(mean, se)` by eq. 5 and eq. 6, for at least 2 replications |

`B` is an integer of at least 2, and `alpha` is greater than 0 and less than 0.5. The counts are non-negative integers. The two systems of `paired_bootstrap` need the same number of segments and the same `n_i` for each segment. Each count is a pair `(n_i, e_i)`. Any other input raises `ValueError`.

The generator is `random.Random(seed)`. The same arguments give the same result on every run and for every `PYTHONHASHSEED`.

## What it measures

The WER of one test set is one number. A different test set gives a different number. The bootstrap makes many virtual test sets from the one set that you have, and it reads the spread of the WER over them.

- Data (eq. 2): `X = (n_1, e_1), ..., (n_s, e_s)`. `n_i` is the reference word count of segment `i`. `e_i` is its edit distance.
- WER (eq. 1): `W = sum(e_i) / sum(n_i)`.
- One replication (eq. 3, eq. 4): draw `s` pairs from `X` with replacement, then compute `W*b = sum(e*b) / sum(n*b)`.
- Mean (eq. 5): `W_boot` is the mean of the `W*b`. It can differ a little from `W`.
- Standard error (eq. 6): `se_boot = sqrt(sum((W*b - W_boot)^2) / (B - 1))`.
- Interval (eq. 7): `C_boot(W, alpha)` is the `alpha*B`-th smallest and the `alpha*B`-th largest `W*b`. It holds the true value with probability `1 - 2*alpha`.

## Paired comparison

Two systems A and B are tested on the same segments. Their errors on one segment correlate, so pyrover computes both on the same bootstrap samples.

- Difference (eq. 8): `Delta W = sum(e^A_i - e^B_i) / sum(n_i)`.
- Probability of improvement (eq. 9): `poi = (1/B) * count(Delta W*b < 0)`. A replication with `Delta W*b = 0` does not count, because the step function is 1 only for `x > 0`.
- The interval of `Delta W` follows the rule of eq. 7.

`Delta W` is `W_A - W_B`. A value below 0 means that A makes fewer errors. So `poi` is the share of samples in which A is better. The text under eq. 9 describes `poi` as the share of samples that "favor system B". Section 6 and the caption of figure 2 also call B the better system for a negative `Delta W`. So the text and eq. 8 do not agree on which system is A. pyrover follows the equations. To get the probability that a new system improves on a baseline, pass the new system as `counts_a`.

## The segment rule

The method needs segments with independent results. The paper (section 3) says that for speaker-independent recognition "it seems appropriate to to [sic] choose the set of all utterances of one speaker as a segment". Its tables (section 4) show that the intervals from sentence segments are "too optimistic".

The functions take the segments that the caller gives. To use one segment for each speaker, sum `n` and `e` over the utterances of each speaker:

```python no-run: speakers, refs and hyps are the reader's data
from collections import defaultdict

by_speaker = defaultdict(lambda: [0, 0])
for speaker, (n, e) in zip(speakers, segment_counts(refs, hyps)):
    by_speaker[speaker][0] += n
    by_speaker[speaker][1] += e
counts = [tuple(v) for v in by_speaker.values()]
```

Sort the speakers before you build `counts` when the order of the list must not depend on the input order. The result depends on the order of the segments, because the generator picks segments by position.

## The rule for the interval

Eq. 7 says: the `alpha*B`-th smallest and the `alpha*B`-th largest value. Footnote 2 says: "With B = 1000 and alpha = 0.05, we sort the list of W*b and use the values at position 50 and 950." Position 950 of 1000 is the 51st largest value, not the 50th. The footnote and the text of eq. 7 differ by one position.

pyrover follows the text of eq. 7. Let `r[1..B]` be the sorted replications and `k = alpha*B`. The interval is `(r[k], r[B - k + 1])`. For `B = 1000` and `alpha = 0.05` the values are at positions 50 and 951. When `alpha*B` is not an integer, `k = floor(alpha*B)`, and `k` is at least 1. The float product is rounded to 9 decimals before the floor. So 0.29 with `B = 100` gives `k = 29`, although the float product is 28.999999999999996. A product less than 5e-10 below an integer counts as that integer. The function `interval(replications, alpha)` applies this rule to any list.

`alpha` is cut from each tail, so the interval holds with probability `1 - 2*alpha`. The default of `bootstrap_wer` and `paired_bootstrap` is 0.025, which gives a 95 % interval. `alpha=0.05` gives a 90 % interval.

## Zero-length segments

A segment can have `n_i = 0` (an empty reference). A sample that contains only such segments has `sum(n*) = 0`, and its WER is not defined. The paper does not cover this case. pyrover draws such a sample again and counts the redraws in the field `redrawn`. The result is then the bootstrap distribution under the condition `sum(n*) > 0`. When `sum(n_i) = 0` over all segments, the functions raise `ValueError`.

## Speed

One replication is one call to `random.choices` and one `sum` over packed integers. The measurement used `B = 1000`, one thread, CPython, and invented counts:

| Segments | `bootstrap_wer` | `paired_bootstrap` |
| :--- | :--- | :--- |
| 1,000 | 0.06 s | 0.05 s |
| 10,000 | 0.57 s | 0.56 s |
