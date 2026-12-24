# Quickstart
<!-- agent-hint
covers: the installation and the first combined result, from text files and from Python
source: pyrover/cli.py:main, pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_entry_pages.py::test_the_commands_of_a_page_run_as_written" "tests/test_examples.py::test_docs_examples[docs/quickstart.md]" -q
see: concepts.md
-->

**In short.** Install pyrover, give it several versions of the same text, and get one combined version. Start here if you want to try it. No knowledge of ROVER is necessary.

After [the installation](#install), this is the smallest use, in Python:

```python
from pyrover import ROVER

print(ROVER()(["the cat sad", "a cat sat", "the bat sat"]))  # the cat sat
```

Each of the three texts has one wrong word, and the result has none of them.

This page takes you from the installation to a combined result, first with files and then with Python. You need text that several systems or people wrote for the same input.

## Install

pyrover needs Python 3.11 or later and has no dependencies. Make an environment and install it:

```bash
python3 -m venv ~/pyrover-env
source ~/pyrover-env/bin/activate
pip install git+https://github.com/TigreGotico/pyrover
```

Keep the environment active. The `pyrover` command then works in every folder.

## Files

A text file holds the output of one system, with one utterance per line. Line 1 of each file is the same utterance, line 2 the next one. All files have the same number of lines.

Make an empty folder for the files:

```bash
mkdir ~/pyrover-demo
cd ~/pyrover-demo
```

Write three outputs for two spoken sentences, then combine them:

```bash
printf 'turn on the light please\nopen the door\n' > a.txt
printf 'turn on a light\nopen the door\n' > b.txt
printf 'turn the light\nopen a door\n' > c.txt
pyrover combine a.txt b.txt c.txt
```

```text
turn on the light
open the door
```

Each file has errors, and the output has none of them. Most sources must be right at each position: a vote cannot remove an error that most sources share.

With a reference file of correct text, `pyrover score` gives the word error rate (WER). Score one source, then the combined output:

```bash
printf 'turn on the light\nopen the door\n' > ref.txt
pyrover score ref.txt a.txt
pyrover combine a.txt b.txt c.txt --output out.txt
pyrover score ref.txt out.txt
```

```text
hits                 7
substitutions        0
deletions            0
insertions           1
reference words      7
WER (%)          14.29
hits                7
substitutions       0
deletions           0
insertions          0
reference words     7
WER (%)          0.00
```

`pyrover score` prints the WER as a percentage. The Python function `wer` returns a fraction: 0.1429 for 14.29 %.

## Files with times and confidences

A CTM file has one word on each line: recording, channel, start, duration, word and an optional confidence, by convention from 0 to 1. pyrover does not check that range. Add `--format ctm` to read such files. Here three systems heard one word:

```bash
printf 'rec 1 0.00 0.40 light 0.30\n' > a.ctm
printf 'rec 1 0.02 0.40 light 0.35\n' > b.ctm
printf 'rec 1 0.01 0.40 night 0.95\n' > c.ctm
pyrover combine a.ctm b.ctm c.ctm --format ctm
pyrover combine a.ctm b.ctm c.ctm --format ctm --class MaxConfidenceROVER --param alpha=0.2
```

```text
rec 1 0.000 0.400 light 0.3
rec 1 0.010 0.400 night 0.95
```

The first command counts votes, and `light` has two of three. The second also reads the confidences, and the sure `night` wins. The value 0.2 is for this example only: choose it on your data. `--format segments` reads files with a time for each segment. See [command line](cli.md) and [choose a class](choose.md).

## Python

The same three files, from Python. Run this in the folder that holds them:

```python
from pathlib import Path

from pyrover import ROVER, wer

a, b, c, refs = (Path(name).read_text(encoding="utf-8").splitlines() for name in ("a.txt", "b.txt", "c.txt", "ref.txt"))
combined = [ROVER()(sources) for sources in zip(a, b, c, strict=True)]
print(combined)  # ['turn on the light', 'open the door']
print(round(wer(refs, a), 4), wer(refs, combined))  # 0.1429 0.0
```

With no files, give `ROVER` one string for each source. `combine` returns the whole result, with the aligned sources:

```python
from pyrover import ROVER

result = ROVER().combine(["turn on the light please", "turn on a light", "turn the light"])
print(result.text)
print(result.network.pretty())
```

```text
turn on the light
turn on the light please
turn on a   light *
turn *  the light *
```

The first line is the output. Each other line is a source, each column is a position, and `*` marks a position where the source has no word.

## Before you use your own data

- Words are compared as they are written. `Cat,` and `cat` differ, and so do two Unicode forms of one letter. Give all sources **and the reference** the same case, punctuation and [Unicode form](design.md#text-is-compared-as-given). No warning tells you when they differ.
- An empty line is a source with no words, and it votes for no word. Two empty lines of three give an empty output line. In Python, [member gaps](gaps.md) can stop a silent source from voting.
- Use three sources or more. With two sources of equal weight and no confidences, each difference is a tie, and the first source wins it.
- To pick a class for confidences, times or other input, see [choose a class](choose.md).

A written reference against text with no capitals and no full stop gives a high WER, although each word is right:

```bash
printf 'Turn on the light.\n' > written.txt
printf 'turn on the light\n' > heard.txt
pyrover score written.txt heard.txt
pyrover score written.txt heard.txt --lower
```

```text
hits                 2
substitutions        2
deletions            0
insertions           0
reference words      4
WER (%)          50.00
hits                 3
substitutions        1
deletions            0
insertions           0
reference words      4
WER (%)          25.00
```

`--lower`, and `lower=True` in Python, remove the case difference only. `light.` and `light` still differ. Remove the punctuation from the files yourself.

---
[Home](index.md) · [Concepts →](concepts.md)
