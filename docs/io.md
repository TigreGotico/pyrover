# Readers and joins

`pyrover.io` reads the output of recognisers and joins or cuts hypotheses by time. It uses only the standard library. The package exports all five functions.

## Segment files

A segment file holds the segments of one system. Each segment has a name (the recording), a start and an end in seconds, and a text.

Tab form, one segment on each line, no header:

```text
kitchen	0.50	2.00	put the red cup here
kitchen	3.00	4.20	it's on the table
garden	0.00	1.50	the "big" tree
garden	2.00	3.00	
```

The fields are `name`, `start`, `end` and `text`, separated by tabs. The reader splits each line on the first three tabs. The text can hold any other character, quotes included. The text can be empty. A blank line is skipped.

Space form, for one recording. The name is the file stem, so `kitchen.txt` has the name `kitchen`:

```text
0.50 2.00 put the red cup here
3.00 4.20 it's on the table
```

The fields are `start`, `end` and `text`, separated by spaces. The reader splits each line on the first two spaces.

### `read_segments(path, *, sep="\t", spread_times=False)`

Returns `{(name, start): Hypothesis}`. One file is one system. Use `sep=" "` for the space form.

- `Hypothesis.source` is the name. `Hypothesis.meta` is `{"start": start, "end": end}`.
- Words are the parts of the text between single spaces.
- A time that is not a number, is not finite or has `start > end` raises `ValueError` with the line number.
- A repeated `(name, start)` raises `ValueError` with the line number. A line with a wrong number of fields raises `ValueError` with the line number.
- By default the tokens have no times. With `spread_times=True`, each word gets an equal part of `[start, end]`, in order. The last end is exactly `end`. Each token has `meta={"time": "segment", "segment": (name, start)}`, so a time rule can tell a spread time from a measured time.

### `union_segments(files)`

Takes a list of `read_segments` results, one for each system. Returns `{(name, start): [Hypothesis, ...]}` with the keys of all files, sorted by name and start. Each list has one `Hypothesis` for each file, in the order of the files. A file with no line for a key gives an empty `Hypothesis` with the name as its source.

## Vosk JSON

`read_vosk(path)` reads the JSON of one recording and returns one `Hypothesis`. Each token has the word, the measured start and end, and the confidence.

One object with `words`:

```json
{"uid": "kitchen", "audio_s": 4.2, "decode_s": 0.8,
 "words": [{"word": "red", "start": 0.5, "end": 0.9, "conf": 0.95},
           {"word": "cup", "start": 1.0, "end": 1.4, "conf": 0.88}]}
```

The source is `uid`. The `meta` holds `audio_s` and `decode_s` when they are present.

Final results with `result`. The file holds JSON lines (one result on each line), one JSON array of results, or one result:

```json
{"result": [{"conf": 0.95, "end": 0.9, "start": 0.5, "word": "red"}], "text": "red"}
{"text": ""}
{"result": [{"conf": 0.88, "end": 4.4, "start": 4.0, "word": "cup"}], "text": "cup"}
```

A result with no speech is `{"text": ""}` and has no `result` key. The reader skips it. A result with a non-empty `text` and no `result` key has no word times: the reader raises `ValueError`, so run the recogniser with word times. The source is the file stem and `meta` is `None`.

The reader joins the results in file order. The start times must not decrease. If one does, the reader raises `ValueError` with the index of the word. A result with an `alternatives` key raises `ValueError`. Any other shape raises `ValueError` that names the keys it found.

The reader checks each word in file order, and the first bad word raises `ValueError` with the path and the word index. The index counts the words of the whole file, across all results. A word is bad when it is not an object, when it has no `word`, `start` or `end` key, when `word` is not a string, or when a `start`, `end` or `conf` is not a finite number. A bool, `null`, NaN, infinity and an integer too large for a float are not finite numbers. A missing `conf` gives `None`.

## Joins and cuts

### `join_segments(segments, name)`

Returns one `Hypothesis` for the recording `name`. The segments are in start order. Each token keeps its old `meta` keys and gets `"segment": (name, start)`. The segment dict is the result of `read_segments` with `spread_times=True` when the tokens need times.

### `cut(hypothesis, start, end)`

Returns the tokens whose midpoint `(token.start + token.end) / 2` is in `[start, end)`. The range is half-open: a token with its midpoint at `end` is out. A token without times raises `ValueError`. The result keeps `source` and `weight`. It keeps `meta` as a copy, and a numeric `meta["start"]` or `meta["end"]` is limited to the window: the new start is the larger of the old start and `start`, and the new end is the smaller of the old end and `end`. A `meta` value that is not a finite number stays as it is.

## Example

Three systems write the segments of one recording. For each segment, `ROVER` combines the hypotheses of the systems. The third system has no line for the second segment, so it gives an empty hypothesis.

```python
import tempfile
from pathlib import Path

from pyrover import ROVER, read_segments, union_segments

files = {
    "one.tsv": "kitchen\t0.5\t2.0\tput the red cup\nkitchen\t3.0\t4.0\tit is on the table\n",
    "two.tsv": "kitchen\t0.5\t2.0\tput the red cap\nkitchen\t3.0\t4.0\tit is on the table\n",
    "three.tsv": "kitchen\t0.5\t2.0\tput the red cup\n",
}
with tempfile.TemporaryDirectory() as folder:
    systems = []
    for name, text in files.items():
        path = Path(folder, name)
        path.write_text(text, encoding="utf-8")
        systems.append(read_segments(path))

rover = ROVER()
for key, hypotheses in union_segments(systems).items():
    print(key, rover.combine(hypotheses).text)
```

Output:

```text
('kitchen', 0.5) put the red cup
('kitchen', 3.0) it is on the table
```
