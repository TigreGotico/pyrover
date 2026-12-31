# pyrover
<!-- agent-hint
covers: what pyrover does, the installation, one example and the links into docs/
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py tests/test_readme_links.py "tests/test_examples.py::test_docs_examples[README.md]" -q
see: docs/index.md
-->


**pyrover combines the outputs of several speech recognisers, OCR engines, taggers, people or language model runs into one better answer.**

```text
recogniser A   turn on the light please
recogniser B   turn on a   light
recogniser C   turn    the light
               ------------------------
pyrover        turn on the light
```

The speaker said "turn on the light". Each recogniser made a mistake, and the combination has none. The method behind this is **ROVER**. It also works on OCR text, tags, crowd answers, translations, language model samples and speaker turns.

pyrover is a Python library with ROVER and its variants. It has no dependencies, and the basic vote needs no model and no training.

## What is ROVER?

ROVER (Recognizer Output Voting Error Reduction) comes from speech recognition, 1997. It has two steps:

1. **Align.** Put the same words of all answers under each other. `*` means "no word here".
2. **Vote.** In each column, keep what most answers have.

| | 1 | 2 | 3 | 4 | 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | turn | on | the | light | please |
| B | turn | on | a | light | * |
| C | turn | * | the | light | * |
| **Vote** | **turn** | **on** | **the** | **light** | * |

It works when the systems make different mistakes. A mistake that most of them share wins the vote.

## Install

```bash
pip install pyrover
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

`ROVER().combine(...)` also returns the alignment, the score of each word and which sources agreed. For files, there is a command: `pyrover combine a.txt b.txt c.txt`.

## Variants, for when plain ROVER is not enough

Later work changed each part of ROVER: how to align, how much a vote counts, and who decides. pyrover has 67 classes: 58 from published methods and programs, and 9 of its own. Each page names the source.

| Your situation | Idea | Start with |
| :--- | :--- | :--- |
| Your systems report a confidence for each word, and you have some correct answers to choose the settings | Confident votes count more | [`MaxConfidenceROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/MaxConfidenceROVER.md) |
| Some sources are better than others, for example crowd workers | Learn an accuracy for each source with `fit`, from correct answers (`BayesROVER`) or without them (`OneCoinROVER`). For crowd workers, pass `by="source"` | [`BayesROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/BayesROVER.md), [`OneCoinROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/OneCoinROVER.md) |
| You have a language model | It chooses where the vote is tied | [`LMROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/LMROVER.md) |
| Each system gives several guesses | All guesses vote | [`NBestROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/NBestROVER.md), [`ConfusionNetworkCombination`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/ConfusionNetworkCombination.md) |
| You know when each word was said | Align by time | [`TimeROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/TimeROVER.md) |
| OCR text | Vote on characters | [`CharROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/CharROVER.md) |
| Tags or labels, one for each token | Vote on labels, or learn from correct answers which taggers to trust for which tag | [`LabelROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/LabelROVER.md), [`WPDVROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/WPDVROVER.md) |
| Translations | Put the phrases in the same order first | [`ConsensusMT`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/ConsensusMT.md) |
| You want one whole answer, not a mix | Choose the source that the others support | [`MajoritySelect`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/MajoritySelect.md), [`MBRSelect`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/MBRSelect.md) |
| Who spoke when (diarization) | Match the speaker names, then vote on time | [`DOVERLap`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/DOVERLap.md) |

[The ROVER family](https://github.com/TigreGotico/pyrover/blob/dev/docs/variants.md) explains what each class changes, and [Choose a class](https://github.com/TigreGotico/pyrover/blob/dev/docs/choose.md) helps you decide. Recipes: [OCR](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/ocr.md), [crowd answers](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/crowd.md), [language model samples](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/llm.md) and [grapheme-to-phoneme](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/g2p.md).

## Does it help?

Often. In a [simulation](https://github.com/TigreGotico/pyrover/blob/dev/docs/shared-errors.md), the vote beat the best source when the sources shared few mistakes. It lost when they shared many and one source was clearly the best. Results on public data:

| What was combined | Language | One source alone | Combined | Difference in points, 95 % interval | Class |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Transcripts of the same recording by crowd workers | English | 19.00 % word errors (average transcript) | 7.52 % | no interval | [`ROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/domains/crowd.md) |
| Part-of-speech tags of 5 taggers | English | 3.16 % wrong tags (best tagger) | 2.77 % | -0.39 [-0.66, -0.14] | [`LabelROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/LabelROVER.md) |
| Who spoke when in 16 meetings, 3 systems | English | 21.50 % diarization error, the share of speaker time that is wrong (best system) | 19.84 % | -1.65 [-2.89, -0.57] | [`DOVERLap`](https://github.com/TigreGotico/pyrover/blob/dev/docs/algorithms/DOVER.md#run-on-ami) |
| 13 speech recognisers | Italian | 4.01 % word errors (best recogniser) | 3.19 % | -0.82 [-0.94, -0.70] | [`ROVER`](https://github.com/TigreGotico/pyrover/blob/dev/docs/benchmark.md) |

A difference below 0 means fewer errors. The brackets show how far chance could move the difference: when both ends are below 0, chance alone is an unlikely reason. Only the comparison of the 13 speech recognisers was planned before the first score. Take the other three as a hint and not as a proof. The docs give the data and the method.

A vote can also lose, and the class matters. On the same meetings, `DOVER` keeps only one speaker at a time, so it cannot follow overlapping speech. It did worse than the best system: 24.56 %, a difference of +3.06 points [+1.60, +4.76]. So [measure](https://github.com/TigreGotico/pyrover/blob/dev/docs/measure.md) on your own data.

## Good to know

- Use three sources or more. With two, and no weights or confidences, each difference is a tie, and the first source wins.
- Words are compared exactly as written. Give all sources the same case and punctuation first, or `Light.` and `light` count as different words.

## Documentation

- **[The guide](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md)**: from zero to your own classes, in short pages that build on each other. Start here
- [The ROVER family](https://github.com/TigreGotico/pyrover/blob/dev/docs/variants.md): what each variant changes, group by group
- [Tune](https://github.com/TigreGotico/pyrover/blob/dev/docs/tune.md) and [measure](https://github.com/TigreGotico/pyrover/blob/dev/docs/measure.md): fit it to your data, and check that it helps
- [Command line](https://github.com/TigreGotico/pyrover/blob/dev/docs/cli.md) and [API reference](https://github.com/TigreGotico/pyrover/blob/dev/docs/api.md)
- [Add your own part](https://github.com/TigreGotico/pyrover/blob/dev/docs/extend.md): a voter, an aligner or a class
- [All pages](https://github.com/TigreGotico/pyrover/blob/dev/docs/pages.md)

pyrover is alpha software: a class or a parameter can change between versions. To work on it, see [AGENTS.md](https://github.com/TigreGotico/pyrover/blob/dev/AGENTS.md). Report a problem in the [issues](https://github.com/TigreGotico/pyrover/issues).

## Licence

Apache-2.0.
