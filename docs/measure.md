# Measure the result
<!-- agent-hint
covers: how to tell whether a combination is better than one source, from files and from Python
source: pyrover/cli.py:_score, pyrover/metrics.py:wer, pyrover/bootstrap.py:paired_bootstrap
generated: no
verify: .venv/bin/python -m pytest "tests/test_entry_pages.py::test_the_commands_of_a_page_run_as_written" "tests/test_examples.py::test_docs_examples[docs/measure.md]" -q
see: metrics.md
-->

**In short.** This page shows how to check that the combined text is better than your best single system. You need some items with the correct text. You do not need this page to use ROVER, but without it you do not know what the vote gained.

New to this? Read [Did it help?](guide/measuring.md) first.

```python
from pyrover import wer

print(round(wer(["the cat sat"], ["the cat sad"]), 2), wer(["the cat sat"], ["the cat sat"]))  # 0.33 0.0
```

`wer` is the word error rate: the number of wrong, missing and extra words, divided by the number of words in the correct text. The first text has one wrong word of three, and the second has none.

Compare the combined output with your best single source, on items that did not choose any setting. Give the difference with an interval, because a small test set can favour either one by chance.

## The reference

Give the reference the same case, punctuation and [Unicode form](design.md#text-is-compared-as-given) as the sources. No warning tells you when they differ, and the word error rate (WER) is then too high:

```python
from pyrover import wer

print(wer(["Turn on the light."], ["turn on the light"]))  # 0.5
print(wer(["Turn on the light."], ["turn on the light"], lower=True))  # 0.25
```

`lower=True`, and `pyrover score --lower`, remove the case difference only. The punctuation stays.

## With files

The comparison of two systems with one interval is in [Python only](#from-python). The `pyrover` command gives the WER of one file, and an interval of that WER.

```bash
printf 'the cat sat on the mat\na dog ran\nit is late here\nwe eat at noon\n' > ref.txt
printf 'the cat sat on a mat\na dog ran\nit is late\nwe eat at noon\n' > a.txt
printf 'the cat sat on a mat\na log ran\nit is late here\nwe eat noon\n' > b.txt
printf 'a cat sat on the mat\na dog ran\nit is late here\nwe eat at one\n' > c.txt
pyrover combine a.txt b.txt c.txt --output out.txt
pyrover score ref.txt a.txt
pyrover score ref.txt out.txt --interval
```

```text
hits                15
substitutions        1
deletions            1
insertions           0
reference words     17
WER (%)          11.76
hits               16
substitutions       1
deletions           0
insertions          0
reference words    17
WER (%)          5.88

95 % interval, low (%)    0.00
95 % interval, high (%)  13.64
groups                       4
```

The combined output has a WER of 5.88 %. `a.txt` has 11.76 % and is one of the two best single sources of this example. `c.txt` has the same WER.

- `--interval` adds an interval for one WER, from the [bootstrap](#from-python).
- `--groups` gives one group for each speaker or recording.
- `pyrover score` prints a percentage, and the Python function `wer` returns a fraction: 0.1176 for 11.76 %.

## Files with times

`--format ctm` tells `pyrover score` that the output is in [CTM form](io.md#ctm) (one timed word on each line). The reference is read in the same form, unless `--reference-format` gives another one. A CTM reference needs no option.

### A reference with keys

With `keyed`, each line of the reference has a key, `waveform:channel`, then the words:

```bash
printf 'rec 1 0.00 0.40 light 0.30\n' > a.ctm
printf 'rec 1 0.02 0.40 light 0.35\n' > b.ctm
printf 'rec 1 0.01 0.40 night 0.95\n' > c.ctm
pyrover combine a.ctm b.ctm c.ctm --format ctm --output out.ctm
printf 'rec:1 light\n' > keyed.txt
pyrover score keyed.txt out.ctm --format ctm --reference-format keyed
```

```text
hits                1
substitutions       0
deletions           0
insertions          0
reference words     1
WER (%)          0.00
```

### A reference with the words only

`--reference-format text` takes a reference with the words only. Line N is then the reference of item N in the sorted order of the keys, so read [a reference in text lines](cli.md#a-reference-in-text-lines) before you use it.

### Timed files in Python

`read_ctm` gives the words of each recording and channel, and `wer` takes them:

```python
from pyrover import wer
from pyrover.io import read_ctm

combined = read_ctm("out.ctm")
print(wer(["light"], [combined[("rec", "1")]]))  # 0.0
```

In Python, give one reference text for each recording, in the same order as the outputs.

### When the format is wrong

- Without `--format ctm`, a name that ends in `.ctm` is an error.
- With `--format text`, the command reads the CTM lines as text and prints a wrong number. A warning on stderr names the cause, but the command does not stop.

An example of a wrong number is a WER of 500.00 for the text reference `light` against the one line of `out.ctm`.

## From Python

To compare two systems, compute one interval for their difference. One interval for each WER does not compare them, because their errors on one item correlate.

The bootstrap draws the items again many times, with repeats, and reads the spread of the result from these draws. `paired_bootstrap` draws the same items for both systems, and gives the interval of the difference. `B` is the number of draws, and `seed` makes them the same on each run.

Run this in the folder of the files:

```python
from pathlib import Path

from pyrover import wer
from pyrover.bootstrap import paired_bootstrap, segment_counts

refs, a, combined = (Path(name).read_text(encoding="utf-8").splitlines() for name in ("ref.txt", "a.txt", "out.txt"))
print(round(wer(refs, a), 4), round(wer(refs, combined), 4))  # 0.1176 0.0588
difference = paired_bootstrap(segment_counts(refs, combined), segment_counts(refs, a), B=2000, seed=1)
print(round(difference.delta, 4), round(difference.low, 4), round(difference.high, 4))
# -0.0588 -0.1875 0.0
```

`delta` is the WER of the combined output minus the WER of `a.txt`. A value below 0 means that the combined output has fewer errors. The interval reaches 0, so four sentences are too few to show an improvement.

## Go further

| Page | What you get there |
| :--- | :--- |
| [Metrics](metrics.md) | The functions: edit counts, alignment, errors by class of word and the oracle |
| [Confidence intervals](evaluation.md) | The bootstrap method, the groups of items and the functions |
| [Translation edit rate](ter.md) | An error rate that counts a moved block of words as one edit |
| [Diagnostics](diagnostics.md) | Why a combination helps or does not: agreement and shared errors |
| [Shared errors](shared-errors.md) | When a vote loses to the best single source |

---
[← Tune](tune.md) · [Home](index.md) · [Add a part →](extend.md)
