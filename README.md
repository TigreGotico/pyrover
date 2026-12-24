# pyrover
<!-- agent-hint
covers: what pyrover does, the installation, one example and the links into docs/
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py tests/test_readme_links.py "tests/test_examples.py::test_docs_examples[README.md]" -q
see: docs/index.md
-->


**Several systems gave you different answers for the same input. pyrover combines them into one better answer.**

```text
recogniser A   turn on the light please
recogniser B   turn on a   light
recogniser C   turn    the light
               ------------------------
pyrover        turn on the light
```

It lines the answers up word by word, then lets them vote at each position. Each answer above has a mistake, and the result has none. The method is called ROVER (Fiscus 1997). pyrover has it and the methods that grew out of it: 63 classes, one for each published algorithm or idea, behind one interface.

- **Not only speech.** Words, characters, tags, translations, whole answers and speaker turns.
- **No models and no training needed.** You bring the outputs. If you have reference answers, some classes learn which source to trust.
- **No dependencies.** Pure Python, 3.11 or later.

## Install

```bash
pip install git+https://github.com/TigreGotico/pyrover
```

## Use it

```python
from pyrover import ROVER, CharROVER, LabelROVER, MajoritySelect

# Speech recognisers, or people who typed what they heard
print(ROVER()(["turn on the light please", "turn on a light", "turn the light"]))

# OCR engines: vote on characters
print(CharROVER()(["he1lo world", "hello w0rld", "hello wor1d"]))

# Taggers: one label for each word
print(LabelROVER()(["DET NOUN VERB", "DET VERB VERB", "DET NOUN NOUN"]))

# Whole answers, for example several samples of a language model
print(MajoritySelect()(["42", "41", "42"]))
```

```text
turn on the light
hello world
DET NOUN VERB
42
```

`combine` returns the details: the alignment, the score of each word, and which sources agreed.

```python
from pyrover import ROVER

result = ROVER().combine(["turn on the light please", "turn on a light", "turn the light"])
print(result.network.pretty())
```

```text
turn on the light please
turn on a   light *
turn *  the light *
```

There is a command for files too: `pyrover combine a.txt b.txt c.txt`.

## Which class?

| You have | Start with |
| :--- | :--- |
| Text from three or more sources | [`ROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/ROVER.md) |
| Text with a confidence for each word | [`MaxConfidenceROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/MaxConfidenceROVER.md) |
| OCR text | [`CharROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/CharROVER.md) |
| Tags or other labels, one for each token | [`LabelROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/LabelROVER.md) |
| One whole answer from each source | [`MajoritySelect`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/MajoritySelect.md) |
| Translations | [`ConsensusMT`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/ConsensusMT.md) |
| Speaker turns | [`DOVERLap`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/DOVERLap.md) |
| Many crowd workers of different quality | [`OneCoinROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/OneCoinROVER.md) |

[Choose a class](https://github.com/TigreGotico/pyrover/blob/dev/docs/choose.md) has the full table, and the [index](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md) lists all 63.

## Does it help?

Often, when the sources are about equally good and make different mistakes. Results on public data:

| What was combined | Language | One source alone | Combined | Class |
| :--- | :--- | ---: | ---: | :--- |
| Transcripts of the same recording by crowd workers | English | 19.00 % word errors (average transcript) | 7.52 % | [`ROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/crowd.md) |
| Part-of-speech tags of 5 taggers | English | 3.16 % wrong tags (best tagger) | 2.77 % | [`LabelROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/LabelROVER.md) |
| Who spoke when in 16 meetings, 3 systems | English | 21.50 % diarization error (best system) | 19.84 % | [`DOVERLap`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/DOVER.md) |
| 13 speech recognisers | Italian | 4.01 % word errors (best recogniser) | 3.19 % | [`ROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) |

A vote cannot remove a mistake that most sources share, and weak sources can make the result worse than your best source. On the same meetings, the older method `DOVER` did worse than the best system: 24.56 %. So [measure](https://github.com/TigreGotico/pyrover/blob/dev/docs/measure.md) on your own data. The class pages give the data, the method and the intervals.

## Good to know

- Use three sources or more. With two, each difference is a tie, and the first source wins.
- Words are compared exactly as written. Give all sources the same case and punctuation first, or `Light.` and `light` count as different words.

## Documentation

- [Quickstart](https://github.com/TigreGotico/pyrover/blob/dev/docs/quickstart.md): a first result from files and from Python
- [Concepts](https://github.com/TigreGotico/pyrover/blob/dev/docs/concepts.md): alignment, vote and policies, with one example
- [Tune](https://github.com/TigreGotico/pyrover/blob/dev/docs/tune.md) and [measure](https://github.com/TigreGotico/pyrover/blob/dev/docs/measure.md): fit it to your data, and check that it helps
- [Command line](https://github.com/TigreGotico/pyrover/blob/dev/docs/cli.md) and [API reference](https://github.com/TigreGotico/pyrover/blob/dev/docs/api.md)
- [Add your own part](https://github.com/TigreGotico/pyrover/blob/dev/docs/extend.md): a voter, an aligner or a class
- [All pages](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md)

pyrover is alpha software: a class or a parameter can change between versions. To work on it, see [AGENTS.md](https://github.com/TigreGotico/pyrover/blob/dev/AGENTS.md). Report a problem in the [issues](https://github.com/TigreGotico/pyrover/issues).

## Licence

Apache-2.0.
