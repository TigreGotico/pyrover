# Use your own files
<!-- agent-hint
covers: Use your own files
source: pyrover/cli.py:main
generated: no
verify: .venv/bin/python -m pytest "tests/test_entry_pages.py::test_the_commands_of_a_page_run_as_written" "tests/test_examples.py::test_docs_examples[docs/guide/files.md]" -q
see: ../index.md
-->

**In short.** One command combines text files. This page shows it, and how to clean the texts first.

Your own systems write files. The usual form is simple: one file for each system, and one line for each recording.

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

You see the alignment, then the winner of each slot. For `ROVER`, the score is the agreement: 0.666667 is two votes of three. The flags mark special cases such as a tie, and `-` means none.

## Clean the texts first

pyrover compares words exactly as they are written. For a computer, `Light.` and `light` are different words:

```python
from pyrover import ROVER

print(ROVER()(["Turn on the light.", "turn on the light", "TURN ON THE LIGHT"]))
```

```text
Turn on the light.
```

All three sources agree, and the vote sees three different texts. No error tells you this. So bring all texts into one form before the vote. This function makes small letters and removes the punctuation around each word:

```python
def clean(text):
    return " ".join(word.strip(".,!?") for word in text.lower().split())

sources = ["Turn on the light.", "turn on the light", "TURN ON THE LIGHT"]
print(ROVER()([clean(text) for text in sources]))
```

```text
turn on the light
```

It keeps the point in "21.5", because that point is inside the word. Numbers need one form too: "ten" and "10" are different words.

## The same with files

This program is complete. It writes a clean copy of each file, votes, and writes the result:

```python
from pathlib import Path
from pyrover import ROVER

def clean(text):
    return " ".join(word.strip(".,!?") for word in text.lower().split())

def read(name):
    return [clean(line) for line in Path(name).read_text(encoding="utf-8").splitlines()]

def write(name, lines):
    Path(name).write_text("\n".join(lines) + "\n", encoding="utf-8")

for name in ("said.txt", "ann.txt", "bob.txt", "cleo.txt"):
    write("clean-" + name, read(name))

files = [read(name) for name in ("ann.txt", "bob.txt", "cleo.txt")]
combined = [ROVER()(texts) for texts in zip(*files, strict=True)]
write("combined.txt", combined)
print(combined[0])
```

```text
turn on the light
```

Put the names of your own files in it. `said.txt` is the correct text, which the next page needs. Leave it out if you have none. `strict=True` gives an error when the files do not have the same number of lines.

For other kinds of files, with word times for example, see [the command line](../cli.md). The next page measures how good the result is.

**Next:** [Did it help?](measuring.md)

---
[← When a vote fails](limits.md) · [Home](../index.md) · [Did it help? →](measuring.md)
