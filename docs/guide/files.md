# Use your own files
<!-- agent-hint
covers: Use your own files
source: pyrover/rover.py:ROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/files.md]" -q
see: ../index.md
-->

**In short.** One command combines text files. This page shows it, and the mistake that most beginners make: texts that are not clean.

The pages before this one had the texts in Python. Your own systems write files. The usual form is simple: one file for each system, and one line for each recording.

Go to the folder with `example.py` and let it write such files:

```bash
python example.py
```

```text
said.txt, ann.txt, bob.txt and cleo.txt are ready
```

Line 1 of each file is about the same recording, line 2 about the next one. Combine them:

```bash
pyrover combine ann.txt bob.txt cleo.txt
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

To keep the result, add `--output combined.txt`. To look inside one command, as in [Line up the words](alignment.md), use `inspect` with the line number:

```bash
pyrover inspect ann.txt bob.txt cleo.txt --item 1
```

```text
turn on the light please
turn on a   light *
turn *  the light *
slot 0: turn  score 1  flags -
slot 1: on  score 0.666667  flags -
slot 2: the  score 0.666667  flags -
slot 3: light  score 1  flags -
slot 4: *  score 0.666667  flags -
```

You see the alignment, then the winner of each slot. The flags mark special cases such as a tie, and `-` means none.

## The beginner's mistake

pyrover compares words exactly as they are written. For a computer, `Light.` and `light` are different words:

```python
from pyrover import ROVER

print(ROVER()(["Turn on the light.", "turn on the light", "TURN ON THE LIGHT"]))
```

```text
Turn on the light.
```

All three sources agree, and the vote sees three different texts. No error tells you this. So **clean the texts first**, all in the same way:

```python
def clean(text):
    return "".join(c for c in text.lower() if c not in ".,!?")

sources = ["Turn on the light.", "turn on the light", "TURN ON THE LIGHT"]
print(ROVER()([clean(text) for text in sources]))
```

```text
turn on the light
```

Numbers have the same problem: "ten" and "10" are different words. Decide on one form before you vote.

## Summary

- `pyrover combine` votes on files, line by line. `pyrover inspect` shows one line in detail.
- Clean all texts in the same way before the vote.

For other kinds of files, with word times for example, see [the command line](../cli.md). The result looks good. But "looks good" is not a number.

**Next:** [Did it help?](measuring.md)

---
[← When a vote fails](limits.md) · [Home](../index.md) · [Did it help? →](measuring.md)
