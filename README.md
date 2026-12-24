# pyrover
<!-- agent-hint
covers: what pyrover does, the installation, one example and the links into docs/
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py tests/test_readme_links.py "tests/test_examples.py::test_docs_examples[README.md]" -q
see: docs/index.md
-->

pyrover combines several outputs for the same input into one. It aligns the outputs into slots, then votes slot by slot. A slot is one position: it holds the word, or the gap, of each output.

Use it when several speech recognisers, OCR engines, translators, taggers or people wrote the same content and their errors differ. pyrover implements ROVER (Fiscus 1997) and the methods that came from it. A token can be any hashable value except `None`, so one engine serves all of these fields. For speaker diarization, `DOVER` votes on labelled time intervals. The package has no dependencies.

On the Italian part of Common Voice 17, the word error rate (WER) is 3.19 % for the vote of 13 recognisers and 4.01 % for the best single one: a difference of -0.82 points, with a 95 % interval of [-0.94, -0.70]. The [benchmark](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) has the method and five more sets.

## Install

pyrover needs Python 3.11 or later. It is not on PyPI, so install it from a checkout:

```bash
git clone https://github.com/TigreGotico/pyrover
cd pyrover
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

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

The first line is the output. Each other line is a source, and `*` marks a position where it has no word. Words are compared as they are written, so give all sources, and the reference that you score against, the same case, punctuation and Unicode form. No warning tells you when they differ: the reference `Turn on the light.` against `turn on the light` gives a word error rate of 50 %. `pyrover score --lower` removes the case difference and leaves the punctuation, so the rate is then 25 %.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Quickstart](https://github.com/TigreGotico/pyrover/blob/dev/docs/quickstart.md) | Install, and a first result from text files and from Python |
| [Concepts](https://github.com/TigreGotico/pyrover/blob/dev/docs/concepts.md) | Sources, alignment, vote, policies and the result |
| [Choose a class](https://github.com/TigreGotico/pyrover/blob/dev/docs/choose.md) | The class to start with for your kind of input |
| [Tune](https://github.com/TigreGotico/pyrover/blob/dev/docs/tune.md) | Fit the sources and the parameters to your data |
| [Measure](https://github.com/TigreGotico/pyrover/blob/dev/docs/measure.md) | Whether the combination beats your best source |
| [Documentation index](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md) | All pages, and every class |
| [Command line](https://github.com/TigreGotico/pyrover/blob/dev/docs/cli.md) | Each command and file format: text, segments and CTM |
| [API reference](https://github.com/TigreGotico/pyrover/blob/dev/docs/api.md) | Each public name, with one line and a link |
| [Benchmark](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) | The classes against the best single recogniser on six public speech sets |
| [Design and promises](https://github.com/TigreGotico/pyrover/blob/dev/docs/design.md) | What you can rely on: values, order, ties and text comparison |
| [Architecture contract](https://github.com/TigreGotico/pyrover/blob/dev/docs/contract.md) | The exact rules of the data model, the alignment and the vote |

## Status and development

pyrover is alpha software: a class or a parameter can change between versions. To work on pyrover, see [AGENTS.md](https://github.com/TigreGotico/pyrover/blob/dev/AGENTS.md) for the layout, the tests and the rules. Report a problem in the [issues](https://github.com/TigreGotico/pyrover/issues).

## Licence

Apache-2.0.
