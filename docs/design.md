# Design and promises
<!-- agent-hint
covers: what a user can rely on when pyrover combines sources
source: pyrover/rover.py:ROVER, pyrover/tokens.py:Hypothesis, pyrover/voting.py:FrequencyVoter
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/design.md]" -q
see: contract.md
-->

**In short.** This page says what you can rely on when you use pyrover, and what you cannot. Read it when you need the same result each time, or when a result surprises you. You do not need this page to use ROVER.

New to this? Read [Inside ROVER](guide/inside.md) first.

The main facts:

- The same input gives the same output with the same version of pyrover.
- pyrover is alpha software, so another version can give another output.
- `ROVER` with its default settings writes only words that a source wrote.
- With only two sources of equal weight, the first source wins each difference.
- Words are compared exactly: "Cat" and "cat" are two words.
- The package needs only Python 3.11 or later and its standard library.

## The promises

The [contract](contract.md) has the full rules. The promises hold for one version. Pin the version when a result must stay the same.

## The pipeline

`ROVER` is a preset of four stages: input, alignment, vote and policies. See [Inside ROVER](guide/inside.md). You can replace the `voter`, the `aligner` and the `policies`, also with [parts of your own](extend.md).

### Classes that fix a stage

Other classes fix some of these stages, or have none: `MajoritySelect` and `IntervalVote` take no policy. The page of a class, or a page that it links for its parameters, says what it takes.

A class raises `TypeError` for a stage that it does not take. The [contract](contract.md) names the cases that raise `ValueError`.

### See the settings of an object

`describe(engine)` returns the settings of an object, with its voter and aligner when it has them.

## What does not change

- **Your values.** A token value can be any hashable value except `None`. The engine never changes it. A `normalizer` or a custom key, when you give one, is your code.
- **Words come from sources.** With `ROVER`, no policy and no `normalizer`, each output word is a word that a source wrote at that position. [Three things can change this](#when-a-word-does-not-come-from-a-source).
- **No dependencies.** The package imports only the standard library. It needs Python 3.11 or later.
- **Same input, same output.** The result does not depend on `PYTHONHASHSEED` or on the iteration order of a set.
- **Nothing on by default.** By default each source has the weight 1, and `ROVER` has no normalisation and no policy.

### When a word does not come from a source

- A policy can change the output: `Abstain` writes the mask `<?>` in a contested position.
- A `normalizer` changes the words before the vote, so the output holds the normalised words.
- Some other classes can build a word or an output that no source wrote. Their pages say so.

## Order decides ties

With `ROVER`, when two candidates have the same score and weight, the source that comes first decides. Give your best source first. With two sources of equal weight, each difference is a tie.

```python
from pyrover import ROVER

print(ROVER()(["cat", "hat"]), ROVER()(["hat", "cat"]))  # cat hat
```

`order="canonical"` makes the output independent of the order of the caller. See [source order](order.md). Two alignments can also have the same cost, and then a fixed rule decides: see [ties of the alignment](order.md#ties-of-the-alignment).

## Text is compared as given

A string is split at white space, and each part is compared exactly. There is no case folding, no removal of punctuation and no Unicode normalisation.

Unicode can write one letter in two forms. `é` is one code point in the composed form (NFC). In the decomposed form (NFD), it is `e` with a combining accent. The two look the same and are different words:

```python
import unicodedata

from pyrover import wer

composed = unicodedata.normalize("NFC", "café")
decomposed = unicodedata.normalize("NFD", "café")
print(composed == decomposed, wer([composed], [decomposed]))  # False 1.0
```

### Change the text to one form

Change all sources and all references to one form before you combine or score them. The `pyrover` command does not normalise either, so convert the files first.

In Python, a `normalizer` does it for a combination. It runs on each token, and the output holds the normalised words:

```python
from dataclasses import replace


def nfc(token):
    return replace(token, value=unicodedata.normalize("NFC", token.value))


out = ROVER(normalizer=nfc)([decomposed, "cafe", composed])
print(out == composed)  # True
```

### Empty lines and case

An empty line is a source with no words, and it votes for no word. See [member gaps](gaps.md).

`pyrover score --lower` and `lower=True` in [metrics](metrics.md) lowercase both sides for scoring only.

## What raises an error

| What you give | Error |
| :--- | :--- |
| a string where a list of sources belongs | `TypeError`, because each character would be one source |
| a token value `None` | `ValueError` |
| a token without a confidence, to a class that needs confidences, when `default_conf` is `None` | `ValueError` |

The classes that need confidences are `AvgConfidenceROVER`, `MaxConfidenceROVER`, `SystemWeightedConfidenceROVER` and `ConfidenceSelect`. `SCTKROVER` with `alpha` below 1 needs them too. `PriorityROVER` takes one confidence for each source and does not read those of the words. `IROVER` reads confidences as a feature and does not need them.

## What is not promised

- Word times in the output can go backwards when sources have different clocks. See [output times](contract.md#output-times).
- A vote can be worse than the best source, when most sources share an error. See [shared errors](shared-errors.md).

---
[← API reference](api.md) · [Home](index.md) · [Architecture contract →](contract.md)
