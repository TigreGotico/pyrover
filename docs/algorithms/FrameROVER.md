# FrameROVER

**In short.** This class is for outputs that say when each word was spoken. It does not line up words: it cuts time into very short pieces, and the systems vote on each piece. It works well only when the times are very exact.

New to this? Read [Count the votes](../guide/voting.md) first.

## Example

```python
from pyrover import ROVER, FrameROVER, Token

a = [Token("red", 0.0, 0.4)]  # word, start and end in seconds
b = [Token("car", 0.5, 1.0)]
c = [Token("red", 0.0, 0.4), Token("car", 0.5, 1.0)]
print(ROVER()([a, b, c]))       # car
print(FrameROVER()([a, b, c]))  # red car
```

The first two sources each have one word, at other times. `FrameROVER` uses the times and writes "red car". `ROVER` reads no times, puts "red" and "car" under each other, and writes "car".

## When to use it

- Use it when you have three or more sources, their word times come from the same audio, and the word boundaries are very exact (an error of about 10 ms or less).
- Do not use it when you do not know how good the times are, or the boundaries are wrong by 50 ms or more (use [`ROVER`](ROVER.md)).
- **Do not use it when no word may be lost or doubled** (use [`ROVER`](ROVER.md)): it can drop a word that all sources have, or write it two times. See [Limits](#limits).

**Label: special case.** In a simulation, `FrameROVER` had fewer errors than `ROVER` in 5 of 12 rows and more in 4 ([simulation](../algorithms/FrameROVER.md#simulation)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `alpha` | 0.05 | From 0 to 1: how much of the length of a word divides its cost. The value of the paper. |
| `frame` | 0.02 | The length of a frame in seconds, greater than 0. |
| `error` | `"hyp"` | The normalisation: `"hyp"` (equation 5), `"path"` or `"arc"` ([the two symmetric errors](#the-two-symmetric-errors)). |
| `gamma` | 0.5 | From 0 to 1, for `error="path"`: the part of the error by the words of the output. A larger value gives more deletions. |
| `weights` | `None` (all 1.0) | One weight for each source. `combine(weights=...)` wins over this value. |
| `tokenizer`, `detokenizer`, `normalizer` | as `ROVER` | Input and output of text. |

An `alpha` other than 0.05 needs `error="hyp"`, and a `gamma` other than 0.5 needs `error="path"`. Otherwise the class raises `TypeError`, because the equations do not have them.

Every token needs a `start` and an `end`. `FrameROVER` raises `ValueError` for a token without times, for a token that ends before it starts, for a token that starts before the token in front of it, and for a list with no source.

`combine` returns a `Selection`, the result type of the classes that make no [slots](../concepts.md#glossary):

- `text`, `tokens` and `values`: the output. Each token is a token of a source, with its own times and confidence.
- `score`: minus the cost of the output path, so 0 is the best value.
- `scores`: minus the cost of the path of each source. `score` is not below any of them.
- `index`: `None`, because the output can mix sources. `sources` holds the sources.

There are no slots, so there is no `Decision`, and policies do not apply.

Two neighbours of the output can come from different sources, so they can overlap. The overlap is about one frame in most cases, and more after words shorter than a frame. The starts can also decrease. `FrameROVER` refuses such an output as a source.

## Algorithm

`FrameROVER` combines sources with word times, and it aligns nothing:

1. Time is cut into frames of equal length.
2. In each frame, each source votes for the word that it has there, or for no word.
3. The output is the path from the first frame to the last that has the lowest frame word error. A path is made of the words of the sources.

### The rule of the paper

The paper is Hoffmeister, Klein, Schlüter and Ney 2006, p. 538. It replaces the word error by the "time frame word error (fWER)", which "takes the word boundary times of a word into account and calculates the cost based on the time frames covered".

It writes a path in this way: "[w; t] denotes a sequence of words together with their ending times, where t_0 = 0 and t_N = T".

Equation 5 is the decision rule. `p(w | t)` is the posterior of the word `w` in the frame `t`:

```
best path = argmin over [w; t] of  sum over n = 1..N of

    sum over the frames t' = t_(n-1) + 1 .. t_n of (1 - p(w_n | t'))
    ----------------------------------------------------------------
               1 + alpha * (t_n - t_(n-1) - 1)
```

Equation 6 mixes the systems, with one constant `lambda_l` for each system:

```
p(w | t) = sum over l = 1..L of  lambda_l * p(w | S_l, t)
```

The paper says about these parts:

- `alpha`: "α = 1 gives time frame-wise normalization, and α = 0 gives word-wise normalization of the error. For all tested corpora the best results were obtained with α = 0.05."
- `lambda`: "The system priors [...] are approximated by a system dependent constant λ_l."
- The paths: "The new evidence space is simply the time conditioned word graph derived from the union of all word graphs G_1, . . . , G_L."

The cost of a word does not depend on the other words of the path, so the search is a shortest path. Its time grows with the number of words of all sources, times the number of sources.

### The two symmetric errors

The class has two more errors, `error="path"` and `error="arc"`. Both are symmetric.

**Why they exist.** Equation 5 divides the wrong frames of a word of the output by the length of that word. The thesis of the first author calls it "hyp-nFE" and says that this normalisation "ignores deletions, while normalizing w.r.t. the reference ignores insertions" (p. 55).

**Where they come from.** The thesis defines them (`hoffmeister2011`, section 4.2.2, pp. 55 and 56). It takes the arc error from the thesis of Gibson (2008), who calls it SNFE, and the path error from a paper of Hoffmeister, Schlüter and Ney (2009).

In the formulas, `dur` is the length of an arc in frames, and `h(a, b)` is the number of frames that two arcs with the same word share.

#### The path error

`error="path"` is "path-nFE", Eq. 4.5 (p. 55). It is the weighted mean, with `gamma`, of the error by the words of the output and the error by the words of the source, for an output path a_1..a_L and a source path b_1..b_K:

```
gamma * sum over l of (dur(a_l) - sum over k of h(a_l, b_k)) / dur(a_l)
+ (1 - gamma) * sum over k of (dur(b_k) - sum over l of h(b_k, a_l)) / dur(b_k)
```

"The parameter γ allows to bias the error towards deletions or insertions; symmetry is achieved for γ = 0.5." There is no `alpha`: it "could be easily included", but "it turned out not to be necessary for optimal performance" (p. 56).

The thesis names a drawback: "Obviously, the error has a new bias: substitutions are penalized twice compared to insertions and deletions." It adds that the results "do not show a significantly increased fraction of insertions or deletions in the error rates" (p. 55).

#### The arc error

`error="arc"` is "arc-nFE", Eq. 4.4 (p. 55). It counts "the total number of frames at which two overlapping arcs differ, divided by the length of the shorter arc". The cost of an arc a is the sum over the arcs b of the sources that overlap it, each times the share of the weight of its source:

```
(max(end(a), end(b)) - min(beg(a), beg(b)) - h(a, b)) / min(dur(a), dur(b))
```

#### The two errors on one example

Figure 4.1 (p. 55) shows the bias. One path has the word "a", and the other has "b c" in the same frames:

| Output | Source | By the output | By the source | `"path"` | `"arc"` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| a | b c | 1 | 2 | 1.5 | 4 |
| b c | a | 2 | 1 | 1.5 | 4 |

The first two columns of numbers are those of the figure, for `gamma=1` and `gamma=0`.

#### Printing errors in the thesis

Two formulas of the thesis have a printing error, and pyrover follows the definition:

- Eq. 4.4 prints "beg(a), beg(a)" in the minimum. The text asks for the frames where two arcs differ, so the second is beg(b).
- The last line of Eq. 4.6 (p. 56) gives the second term a plus sign. The line above it has a minus, and so has Eq. 4.5.
- The last line of Eq. 4.6 also leaves out the constant gamma of each arc. The number of arcs is not the same in each path, so the constant is not free. pyrover computes the line above it.

#### Results in the thesis

In the thesis, the sources are word graphs of recognisers. For Chinese with three systems, the character error rates are (Table 4.1, p. 56):

- On eval07: 13.71 % for hyp, 14.09 % for arc and 13.64 % for path.
- On dev08: hyp and path are equal, with 12.22 %.

The thesis tuned alpha, gamma and the weights of the systems on dev07, so these are not results for `gamma=0.5`. No run of pyrover compares the three errors.

## What pyrover adds

The experiments of the paper use word graphs: "All experiments were done on word graphs" (p. 539). A word graph holds many outputs of one recogniser. `FrameROVER` takes one output from each source. The rules below are not in the paper.

The paper also has a step that removes alternative non-speech arcs from the word graphs (section 4.3). One output has no alternative arcs, so the step does not exist here.

### How one output votes

**One output is a graph with one path.** So `p(w | S_l, t)` is 1 in the frames of the word `w` of the source, and 0 for every other word.

The thesis of the first author (`hoffmeister2011`, p. 37) reads one output in this way for the slots of ROVER: "A single-best output can be interpreted as a CN with a single entry per slot". It does not say it for frames.

**Weights.** `lambda_l` is the weight of the source divided by the sum of all weights. The class does not read confidences.

**Gaps.** Take a frame between the first word and the last word of all sources. When a source has no word there, it votes for the empty word. Each gap of a source is one arc of the empty word, with the cost of the chosen `error`. In Eq. 4.5, such an arc counts as a word of the path.

### Where the path can change source

Two words of a path join only at a frame where a word or a gap of any source starts or ends.

Between each such boundary and the next one there is also an arc of the empty word. So a path can go from a word that ends early to a word of another source that starts later. It pays for the empty frames.

### How a time becomes a frame

A time `t` in seconds is the frame `round(t / frame)`, and Python rounds a half to the even number. A word has one frame or more.

When two words of a source share a frame after the rounding, the first word keeps it, and the second word starts after it. The rounding thus loses no word, but the start can move. In a run of words shorter than a frame, each word moves the next one further.

### Ties

Costs within 1e-12 of each other are a tie. The rule applies at each boundary of the path, from the start of the output: the word or the gap of the first source wins. The arcs of the empty word between two boundaries come last.

### The frame length

The frame length decides which words of two sources can join, because a path changes source only at a [boundary](#where-the-path-can-change-source). Four sources say "red car" with one error each, and two of them put the boundary 20 ms later:

```python
from pyrover import FrameROVER, Token as T

sources = [
    [T("bed", 0, 0.20), T("car", 0.20, 0.40)],
    [T("red", 0, 0.22), T("far", 0.22, 0.40)],
    [T("red", 0, 0.22), T("bar", 0.22, 0.40)],
    [T("led", 0, 0.20), T("car", 0.20, 0.40)],
]
print(FrameROVER()(sources))
print(FrameROVER(frame=0.05)(sources))
```

Output:

```text
red far
red car
```

With the default frame of 20 ms, "red" ends one frame after "car" starts. No path has both words, so the output stays with one source. With frames of 50 ms, the two boundaries are the same frame.

#### The costs of a long frame

A long frame has two costs:

- A word shorter than a frame pushes the next word. In a run of such words the shift adds up, and the words of the sources do not meet. Short tokens, such as phones, need a shorter frame than words.
  - In the simulation with three sources, words of 110 ms and exact times, `frame=0.1` has a WER of 8.68 %, and `frame=0.05` has 4.83 %.
- With two sources of the same text, the mean WER of the development draw grows with the frame, from 0.39 % at 0.01 s to 2.36 % at 0.1 s.

#### Other effects of the frame length

The output depends on the point where time 0 is, because a constant that is added to all times changes the frame of some boundaries. The example in [Limits](#limits) loses a word, and with 0.01 s added to each time it does not.

`alpha` counts frames, so the frame length also changes the normalisation. A word of 0.4 s has the divisor `1 + 0.05 * 19 = 1.95` with frames of 20 ms, and `1 + 0.05 * 39 = 2.95` with frames of 10 ms.

The paper does not give its frame length. The thesis gives "the standard frame shift for ASR systems of around 10ms" (`hoffmeister2011`, p. 5). The default of pyrover is 0.02. The simulation below chose it.

## A longer example

Three sources of 1 s. The example uses frames of 0.1 s, so that the counts are small:

```python
a = [T("the", 0.0, 0.4), T("cat", 0.4, 1.0)]
b = [T("a", 0.0, 0.3), T("cat", 0.3, 1.0)]
c = [T("the", 0.0, 0.4), T("hat", 0.4, 1.0)]
result = FrameROVER(frame=0.1).combine([a, b, c])
print(result.text, round(result.score, 3))
print([round(s, 3) for s in result.scores])
```

Output:

```text
the cat -2.759
[-2.759, -3.869, -4.359]
```

| Word | Frames | Sum of `p` | Cost |
| :--- | ---: | ---: | ---: |
| the, 0.0 to 0.4 | 4 | 3 * 2/3 + 2/3 = 2.667 | (4 - 2.667) / 1.15 = 1.159 |
| a, 0.0 to 0.3 | 3 | 3 * 1/3 = 1 | (3 - 1) / 1.10 = 1.818 |
| cat, 0.4 to 1.0 | 6 | 6 * 2/3 = 4 | (6 - 4) / 1.25 = 1.6 |
| cat, 0.3 to 1.0 | 7 | 1/3 + 6 * 2/3 = 4.333 | (7 - 4.333) / 1.30 = 2.051 |
| hat, 0.4 to 1.0 | 6 | 6 * 1/3 = 2 | (6 - 2) / 1.25 = 3.2 |

"the cat" costs 1.159 + 1.6 = 2.759, "a cat" costs 3.869 and "the hat" costs 4.359.

With `error="path"`, "the cat" costs (2/3 + 5/7) / 2:

- By the output, each of its two words has 1/3 of wrong frames.
- By the sources, the errors are 0 for the first, 1 + 1/7 for the second and 1 for the third, and their mean is 5/7.

```python
print(round(FrameROVER(frame=0.1, error="path").combine([a, b, c]).score, 3))  # -0.69
```

## Simulation

### What the simulation shows

Use `FrameROVER` when all of these hold:

- You have three or more sources.
- Their word times come from the same audio.
- The error of a word boundary is about 10 ms or less (standard deviation).

In this simulation, with words of 110 to 280 ms, its WER is then below that of [ROVER](ROVER.md), or not measurably different. More noise in the times changes this:

| Noise | `FrameROVER` against `ROVER` |
| :--- | :--- |
| 20 ms | no measurable difference for words of 170 ms or more, and worse for words of 110 ms |
| 50 ms | worse for each word length |

Use `ROVER` with a noise of 50 ms, and when you do not know how good the times are.

The simulation has three sources, and no words with a median below 110 ms. For shorter words and for more sources there is no result.

The output can drop a word that all sources have, or hold it two times, also with 10 ms of noise. This occurs with short words, for two or more sources: see [Limits](#limits).

### How the simulation works

`bench/frames.py` writes the numbers to `docs/data/frames.json` and prints the tables. The word times are simulated: pyrover has no public data with word times of several recognisers.

Each row has 200 cases of 30 words. The length of a word is lognormal, with the median of the row, and 15 % of the words follow a pause. The noise is the standard deviation of a normal error on each word boundary, drawn for each source.

There are two sets of sources:

- Three sources make their own errors: 10 % substitutions, 5 % deletions and 5 % insertions.
- Two sources have the text of the reference. So each error comes from `FrameROVER` itself, for example a word that it drops or writes two times.

### The choice of the default

The rule is the lowest mean WER over all 24 cells of a development draw: 3 word lengths, 4 noises and the 2 sets of sources. The mean WER in %:

| Frame | All cells | 3 sources, own errors | 2 sources, same text |
| ---: | ---: | ---: | ---: |
| 0.01 s | 4.91 | 9.43 | 0.39 |
| 0.02 s | 4.57 | 8.38 | 0.76 |
| 0.05 s | 4.68 | 7.48 | 1.87 |
| 0.1 s | 5.28 | 8.20 | 2.36 |

The rule gives 0.02. The two sets of sources disagree: the 3 sources alone would give 0.05, and the 2 sources alone would give 0.01. No frame length is good in every cell.

The mean of 0.02 is 0.11 points below the mean of 0.05, and this difference has no interval.

### Three sources with errors

All tables from here on are of another draw, the evaluation draw. WER in %, and two differences to `ROVER` in points with the 95 % interval of a paired bootstrap:

![With the default frame of 0.02 s and a noise of 20 ms or less, the 95 % interval of FrameROVER minus ROVER is below 0 in 5 of 9 cells. With a noise of 50 ms, no interval is below 0.](../img/frames.png)

`docs/img/plot_results.py` makes this figure from `docs/data/frames.json`, which has the intervals of all four frame lengths.

| Median word | Noise | `ROVER` | `TimeROVER` | frame 0.01 | frame 0.02 | frame 0.05 | frame 0.1 | frame 0.02 minus `ROVER` | `TimeROVER` minus `ROVER` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 280 ms | 0 ms | 6.93 | 5.88 | 7.28 | 6.15 | 5.03 | 4.67 | -0.78 [-1.35, -0.20] | -1.05 [-1.43, -0.63] |
| 280 ms | 10 ms | 7.20 | 6.50 | 7.98 | 6.75 | 5.37 | 4.85 | -0.45 [-0.98, +0.07] | -0.70 [-1.15, -0.27] |
| 280 ms | 20 ms | 6.88 | 6.10 | 7.80 | 6.77 | 5.38 | 4.82 | -0.12 [-0.70, +0.50] | -0.78 [-1.18, -0.40] |
| 280 ms | 50 ms | 7.33 | 8.28 | 10.88 | 9.87 | 8.48 | 7.78 | +2.53 [+1.85, +3.20] | +0.95 [+0.43, +1.47] |
| 170 ms | 0 ms | 7.67 | 6.35 | 7.12 | 6.10 | 5.50 | 5.87 | -1.57 [-2.03, -1.10] | -1.32 [-1.77, -0.90] |
| 170 ms | 10 ms | 6.67 | 6.27 | 7.33 | 5.92 | 5.15 | 5.75 | -0.75 [-1.28, -0.18] | -0.40 [-0.87, +0.10] |
| 170 ms | 20 ms | 6.90 | 6.47 | 7.97 | 7.00 | 6.17 | 6.52 | +0.10 [-0.48, +0.72] | -0.43 [-0.93, +0.08] |
| 170 ms | 50 ms | 7.52 | 13.08 | 14.85 | 13.77 | 12.97 | 11.62 | +6.25 [+5.47, +7.02] | +5.57 [+4.83, +6.28] |
| 110 ms | 0 ms | 7.08 | 5.67 | 5.83 | 5.23 | 4.83 | 8.68 | -1.85 [-2.30, -1.42] | -1.42 [-1.78, -1.07] |
| 110 ms | 10 ms | 7.18 | 6.45 | 7.23 | 6.30 | 5.47 | 10.38 | -0.88 [-1.45, -0.30] | -0.73 [-1.17, -0.25] |
| 110 ms | 20 ms | 6.35 | 7.25 | 9.83 | 8.60 | 7.10 | 10.38 | +2.25 [+1.58, +2.95] | +0.90 [+0.43, +1.40] |
| 110 ms | 50 ms | 6.67 | 21.28 | 17.60 | 17.63 | 16.72 | 16.15 | +10.97 [+10.07, +11.85] | +14.62 [+13.75, +15.50] |

- With the default, the interval is below 0 in 5 of the 12 rows, holds 0 in 3 rows, and is above 0 in 4 rows.
- With `frame=0.05` and a noise of 20 ms or less, the interval is below 0 in 8 of 9 rows. The exception is 110 ms with 20 ms of noise. So with three sources, try 0.05 on your own data.
- For `TimeROVER`, the interval is below 0 in 5 of the 6 rows with 10 ms of noise or less, and above 0 in all 3 rows with 50 ms.
- With a noise of 50 ms, no frame length has an interval below 0. `ROVER` reads no times, so the noise does not change it.

### Two sources with the same text

WER in %. It counts all errors together, dropped words and doubled words included. `ROVER` makes no error here:

| Median word | Noise | `ROVER` | `TimeROVER` | frame 0.01 | frame 0.02 | frame 0.05 | frame 0.1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 280 ms | 0 ms | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 280 ms | 10 ms | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.12 |
| 280 ms | 20 ms | 0.00 | 0.00 | 0.00 | 0.02 | 0.03 | 0.45 |
| 280 ms | 50 ms | 0.00 | 0.00 | 0.37 | 0.35 | 1.07 | 2.55 |
| 170 ms | 0 ms | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 170 ms | 10 ms | 0.00 | 0.00 | 0.00 | 0.02 | 0.27 | 1.13 |
| 170 ms | 20 ms | 0.00 | 0.00 | 0.07 | 0.22 | 0.83 | 2.38 |
| 170 ms | 50 ms | 0.00 | 0.00 | 1.38 | 2.22 | 4.77 | 7.23 |
| 110 ms | 0 ms | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 110 ms | 10 ms | 0.00 | 0.00 | 0.08 | 0.12 | 1.37 | 2.00 |
| 110 ms | 20 ms | 0.00 | 0.00 | 0.60 | 1.00 | 3.35 | 3.83 |
| 110 ms | 50 ms | 0.00 | 0.00 | 2.53 | 4.87 | 10.68 | 8.05 |

### Times of the output

With the default frame and three sources:

| Median word | Noise | Largest overlap | Outputs with a start that decreases |
| ---: | ---: | ---: | ---: |
| 280 ms | 0 ms | 0.00 s | 0 of 200 |
| 280 ms | 10 ms | 0.02 s | 0 of 200 |
| 280 ms | 20 ms | 0.02 s | 0 of 200 |
| 280 ms | 50 ms | 0.02 s | 1 of 200 |
| 170 ms | 0 ms | 0.00 s | 0 of 200 |
| 170 ms | 10 ms | 0.02 s | 0 of 200 |
| 170 ms | 20 ms | 0.02 s | 0 of 200 |
| 170 ms | 50 ms | 0.02 s | 0 of 200 |
| 110 ms | 0 ms | 0.00 s | 0 of 200 |
| 110 ms | 10 ms | 0.02 s | 1 of 200 |
| 110 ms | 20 ms | 0.02 s | 0 of 200 |
| 110 ms | 50 ms | 0.04 s | 7 of 200 |

### The result of the paper

The paper found no gain over ROVER on real recognisers: "For the first experiments presented we could not observe a significant difference in the performance of the new frame based system combination approach, CNC, and ROVER" (p. 540). It combined word graphs of systems of one laboratory.

The sources of the simulation make independent errors, and real recognisers share errors. So measure on your own data.

## Limits

### A word that all sources have can be lost

The path can take the word before it from one source and the word after it from another, and leave no frame for it. Here the short word is "a":

```python
a = [T("give", 0, 0.25), T("a", 0.25, 0.29), T("cat", 0.29, 0.70)]
b = [T("give", 0, 0.27), T("a", 0.27, 0.31), T("cat", 0.31, 0.70)]
print(FrameROVER()([a, b]))     # give cat
print(FrameROVER()([a, b, a]))  # give a cat
```

More sources do not prevent it: any number of sources can lose a short word when their times differ. Here five sources have one word, and no frame has the word in half of them:

```python
times = [(0.10, 0.12), (0.12, 0.15), (0.06, 0.10), (0.10, 0.13), (0.12, 0.13)]
print(repr(FrameROVER()([[T("cat", start, end)] for start, end in times])))  # ''
```

### A word can occur two times

The path can take a word from one source, and then the same word from another source that has it later:

```python
a, b, c = [T("cat", 0.10, 0.13)], [T("cat", 0.09, 0.16)], [T("cat", 0.11, 0.15)]
print(FrameROVER()([a, b, c]))  # cat cat
```

The path with the words of `a` and `c` costs 1.302. The path with the one word of `b` costs 1.449. So equation 5 gives the doubled word.

### In `HybridSelect`

- `HybridSelect(rover=FrameROVER())` raises `TypeError`, because `FrameROVER` gives no network.
- `HybridSelect(select=FrameROVER())` works with a `rover` on words.
- With `CharROVER` or `ISRIVote` as `rover`, each source must be a list of character tokens with their own times. The characters of a word have only [the times of the word](CharROVER.md#times), and `combine` raises `ValueError` for them.

### The rule prefers deletions

The cost has a bias to fewer and longer words. The thesis (`hoffmeister2011`, p. 55) says that the rule "causes a deletion bias", with "a high deletion ratio [...] which increases with larger α".

With two sources of equal weight, a gap across two words of the other source costs less than the two words, and wins. `error="path"` is symmetric with `gamma=0.5`, but it counts a substitution twice: see [the two symmetric errors](#the-two-symmetric-errors).

### Bad times

- **Shifted times.** A source with a constant offset votes for the wrong word in the frames near each boundary.
- **The vote is on equal words in equal frames.** A source with the right word at the wrong time gives it no support.

## Source

Key `hoffmeister2006`: equations 4, 5 and 6, p. 538. Key `hoffmeister2011`: the thesis of the first author, which calls the decoder "min.hyp-nFE", and Eq. 4.4 and 4.5 for the two symmetric errors. See [sources](../sources.md).

---
[← PriorityROVER](PriorityROVER.md) · [Home](../index.md) · [AcousticROVER →](AcousticROVER.md)
