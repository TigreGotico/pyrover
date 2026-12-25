# pyrover documentation
<!-- agent-hint
covers: the guide in reading order, and the way to the other pages
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py "tests/test_examples.py::test_docs_examples[docs/index.md]" -q
see: guide/getting-started.md
-->

**In short.** pyrover takes several versions of the same text and makes one better version. Read the guide below from top to bottom if ROVER is new to you: each page needs only the pages before it. If you know what you want, go to [the reference](#go-straight-to).

```python
from pyrover import ROVER

print(ROVER()(["turn on the light please", "turn on a light", "turn the light"]))  # turn on the light
```

You need a little Python, and no knowledge of speech recognition or statistics. One example runs through the guide: a smart home, and three recognisers that never hear quite the same thing.

## The basics

Combine your own files, and find out if it helped.

| Page | What it answers |
| :--- | :--- |
| [Getting started](guide/getting-started.md) | Can three wrong texts give one right text? |
| [Line up the words](guide/alignment.md) | Which words belong together? |
| [Count the votes](guide/voting.md) | Who wins each word, and how clearly? |
| [When a vote fails](guide/limits.md) | When should you not trust the vote? |
| [Use your own files](guide/files.md) | How do you use it on your own data? |
| [Did it help?](guide/measuring.md) | Is the vote better than your best system, or was it luck? |

## Better results

Get the most from systems of different quality.

| Page | What it answers |
| :--- | :--- |
| [Use confidences](guide/confidence.md) | A system is unsure of a word. Can the vote use that? |
| [Trust some sources more](guide/weights.md) | One system is better than the others. How does pyrover find out? |
| [Choose sources and settings](guide/choosing.md) | Which systems should vote, and what result can you promise? |

## Other data, and your own rules

Use pyrover for more than words, and change how it works.

| Page | What it answers |
| :--- | :--- |
| [Letters, labels, answers and speakers](guide/other-data.md) | What if your data is letters, labels, answers or speakers? |
| [Inside ROVER](guide/inside.md) | The result is wrong. Which part caused it? |
| [Write your own part](guide/custom-parts.md) | How do you teach pyrover a rule of your own? |
| [A full example](guide/full-example.md) | How does it all fit together? |

## Go straight to

| You want | Go to |
| :--- | :--- |
| The class for your data | [Choose a class](choose.md) |
| An overview of all classes, group by group | [The ROVER family](variants.md) |
| The command line | [Command line](cli.md) |
| A name of the package | [API reference](api.md) |
| Results on real speech | [Benchmark](benchmark.md) |
| The exact rules | [Architecture contract](contract.md) |
| A word that you do not know | [Glossary](concepts.md) |
| Everything else | [All pages](pages.md) |
