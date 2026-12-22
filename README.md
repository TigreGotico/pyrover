# pyrover
<!-- agent-hint
covers: what pyrover does, the installation, one example and the links into docs/
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py tests/test_readme_links.py "tests/test_examples.py::test_docs_examples[README.md]" -q
see: docs/index.md
-->

pyrover combines several outputs for the same input into one. It aligns the outputs into slots, then votes slot by slot.

Use it when several speech recognisers, OCR engines, translators, taggers or people wrote the same content and their errors differ. pyrover implements ROVER (Fiscus 1997) and the methods that came from it. A token can be any hashable value except `None`, so one engine serves all of these fields. For speaker diarization, `DOVER` votes on labelled time intervals. The package has no dependencies.

On the Italian part of Common Voice 17, the word error rate (WER) is 3.19 % for the vote of 13 recognisers and 4.01 % for the best single one: a difference of -0.82 points, with a 95 % interval of [-0.94, -0.70]. The [benchmark](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) has the method and five more sets.

## Install

pyrover needs Python 3.11 or later. It is not on PyPI, and the name "pyrover" is provisional, so `pip install pyrover` does not install this package. Install it from a clone, into an active virtual environment:

```bash
git clone https://github.com/TigreGotico/pyrover
uv pip install ./pyrover
```

Without uv, `pip install ./pyrover` does the same.

## Quickstart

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

The first line is the output. The other lines are the aligned sources, one row for each source and one column for each slot. `*` marks a slot where a source has no word. Each source has one error, and the vote removes all three.

## Files, with no Python code

A text file holds the output of one system, with one utterance per line. Line 1 of each file is the same utterance. These commands write three small files and combine them:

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

With a reference, `pyrover score` gives the word error rate:

```bash
printf 'turn on the light\nopen the door\n' > ref.txt
pyrover score ref.txt a.txt
```

```text
hits                 7
substitutions        0
deletions            0
insertions           1
reference words      7
WER (%)          14.29
```

For CTM files, which have a time and an optional confidence for each word, add `--format ctm`: `pyrover combine a.ctm b.ctm c.ctm --format ctm`. Words are compared as they are written, so `Cat,` and `cat` differ. Give all files the same case and punctuation first.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Documentation index](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md) | All pages in reading order, and the class for each kind of input |
| [Concepts](https://github.com/TigreGotico/pyrover/blob/dev/docs/concepts.md) | The words of the docs, with one example from the sources to the output |
| [Command line](https://github.com/TigreGotico/pyrover/blob/dev/docs/cli.md) | Each command and each file format: text, segments and CTM |
| [Readers and joins](https://github.com/TigreGotico/pyrover/blob/dev/docs/io.md) | Read CTM, segments, Vosk JSON, RTTM and OCR files in Python, combine them and write a CTM |
| [API reference](https://github.com/TigreGotico/pyrover/blob/dev/docs/api.md) | Each public name, with one line and a link |
| [Benchmark](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) | The classes against the best single recogniser on six public speech sets |
| [Shared errors](https://github.com/TigreGotico/pyrover/blob/dev/docs/shared-errors.md) | When a vote loses to the best single source |
| [Architecture contract](https://github.com/TigreGotico/pyrover/blob/dev/docs/contract.md) | The exact rules of the data model, the alignment and the vote |

## Licence

Apache-2.0.
