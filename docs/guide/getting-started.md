# Getting started
<!-- agent-hint
covers: Getting started
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/getting-started.md]" -q
see: ../index.md
-->

**In short.** pyrover takes several versions of the same text and makes one better version. This page explains the idea and gives you a first result in five minutes.

You run a smart home. A person says a command, and three speech recognisers write down what they heard. We call them Ann, Bob and Cleo.

| | What it wrote |
| :--- | :--- |
| Ann | turn on the light please |
| Bob | turn on a light |
| Cleo | turn the light |

The person said "turn on the light". So **all three are wrong**. Can you still find the right command?

You can. Ann added a word, Bob changed one, and Cleo lost one. Each mistake was made by one recogniser only, so the other two outvote it.

That is the whole idea of pyrover: **different systems make different mistakes, and a vote removes them.**

## Do it with Python

You need Python 3.11 or later. Install pyrover:

```bash
pip install git+https://github.com/TigreGotico/pyrover
```

Then give it the three texts:

```python
from pyrover import ROVER

vote = ROVER()
print(vote(["turn on the light please", "turn on a light", "turn the light"]))
```

```text
turn on the light
```

`ROVER` is the name of the method, from 1997: *Recognizer Output Voting Error Reduction*. Each text that votes is called a **source**.

## Get the example data

Ann, Bob and Cleo heard eight commands. One small file has all of them, and the next pages use it. Make a folder and download the file there:

```bash
mkdir pyrover-example
cd pyrover-example
curl -O https://raw.githubusercontent.com/TigreGotico/pyrover/dev/docs/guide/example.py
```

Start Python in this folder. `said` has the correct commands, and `ann`, `bob` and `cleo` have what each recogniser wrote:

```python
from example import ann, bob, cleo, said

for texts in zip(ann, bob, cleo):
    print(vote(texts))
```

```text
turn on the light
turn off the kitchen light
open the front door
close the back door
set the timer to ten minutes
play some music in the kitchen
what is the weather today
lock the front door
```

Compare this with `said`: all eight commands are right.

## Summary

- A **source** is one version of the text.
- A vote removes a mistake when most sources do not make it.

One thing should bother you. The third word is "the" for Ann, "a" for Bob and "light" for Cleo. How does pyrover know which words to compare?

**Next:** [Line up the words](alignment.md)

---
[Home](../index.md) · [Line up the words →](alignment.md)
