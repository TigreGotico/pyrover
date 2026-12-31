# Readers and joins

**In short.** `pyrover.io` reads files that speech recognisers, OCR programs (programs that read text from images) and crowd workers make, and puts the words in the form that pyrover combines. It can also write some of these formats. You do not need this page to use ROVER.

New to this? Read [Use your own files](guide/files.md) first.

## A first example

```python
from pyrover import ROVER
from pyrover.io import read_crowd

text = (
    "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"
    "clip1\tthe red cup\tw1\n"
    "clip1\tthe red cap\tw2\n"
    "clip1\tthe red cup\tw3\n"
)
print(ROVER()(read_crowd(text)["clip1"]))  # the red cup
```

The table has the answers of three people for one recording. Two of them wrote "cup", so the result has "cup".

## Common tasks

- I want to read a table of answers from many people -> [Crowd answers](#crowd-answers)
- I want to read a list of words from JSON -> [Word lists](#word-lists)
- I want to read the output of Vosk -> [Vosk JSON](#vosk-json)
- I want to combine segments with start and end times -> [Segment files](#segment-files) for the format, then [Example](#example)
- I want to read and write CTM files (one word and its time on each line) -> [CTM](#ctm)
- I want to read OCR files -> [hOCR and ALTO](#hocr-and-alto)
- I want to read and write RTTM files (who speaks when) -> [RTTM files](#rttm-files)
- I want to join or cut a recording by time -> [Joins and cuts](#joins-and-cuts)

## The module

`pyrover.io` reads the output of recognisers, reads hOCR and ALTO files, writes CTM and RTTM files, and joins or cuts hypotheses by time. It uses only the standard library. Import its functions from `pyrover.io`.

A file that is not valid in its encoding raises `ValueError` with the path and the line number.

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
- By default the tokens have no times.
- With `spread_times=True`, each word gets an equal part of `[start, end]`, in order. The last end is exactly `end`.
- With `spread_times=True`, each token has `meta={"time": "segment", "segment": (name, start)}`, so a time rule can tell a spread time from a measured time.

### `union_segments(files)`

Collects the hypotheses of all systems for each segment. It takes a list of `read_segments` results or of `read_ctm` results, one for each system. It returns `{key: [Hypothesis, ...]}` with the keys of all files, sorted.

- A key is `(name, start)` for segments and `(waveform, channel)` for CTM.
- Each list has one `Hypothesis` for each file, in the order of the files.
- A file with no entry for a key gives an empty `Hypothesis`. The source of that hypothesis is the first part of the key, the name or the waveform, and not the name of the system.

## Vosk JSON

`read_vosk(path)` reads the JSON of one recording and returns one `Hypothesis`. Each token has the word, the measured start and end, and the confidence. The file has one of two forms.

### One object with `words`

The object holds all words of the recording:

```json
{"uid": "kitchen", "audio_s": 4.2, "decode_s": 0.8,
 "words": [{"word": "red", "start": 0.5, "end": 0.9, "conf": 0.95},
           {"word": "cup", "start": 1.0, "end": 1.4, "conf": 0.88}]}
```

The source is `uid`. The `meta` holds `audio_s` and `decode_s` when they are present.

### Final results with `result`

The file holds JSON lines (one result on each line), one JSON array of results, or one result:

```json
{"result": [{"conf": 0.95, "end": 0.9, "start": 0.5, "word": "red"}], "text": "red"}
{"text": ""}
{"result": [{"conf": 0.88, "end": 4.4, "start": 4.0, "word": "cup"}], "text": "cup"}
```

- The source is the file stem and `meta` is `None`.
- A result with no speech is `{"text": ""}` and has no `result` key. The reader skips it.
- A result with a non-empty `text` and no `result` key has no word times: the reader raises `ValueError`, so run the recogniser with word times.
- The reader joins the results in file order. The start times must not decrease.

### Errors

Each of these cases raises `ValueError`:

| Case | The message has |
| :--- | :--- |
| A start time is smaller than the one before it | The index of the word |
| A result has an `alternatives` key | - |
| The text is not JSON | The path, the line and the column |
| The JSON has any other shape | The keys that the reader found |
| A word is bad | The path and the word index |

The reader checks each word in file order, and the first bad word raises the error. The index counts the words of the whole file, across all results. A word is bad in these cases:

- It is not an object.
- It has no `word`, `start` or `end` key.
- Its `word` is not a string.
- Its `start`, `end` or `conf` is not a finite number. A bool, `null`, NaN, infinity and an integer too large for a float are not finite numbers.
- Its `start` is greater than its `end`.

A missing `conf` is not an error: it gives `None`.

## Word lists

`read_words(path, *, value="word", start="start", end="end", conf="conf", kind=None)` reads a JSON file of word objects and returns one `Hypothesis`. The source is the file stem.

The file holds one object with a `words` list, or a bare list of word objects. With the defaults, the `words` object of Vosk JSON gives the same tokens as `read_vosk`.

- `value`, `start`, `end` and `conf` name the keys of a word object. With `conf=None`, no confidence is read and each token has `conf=None`.
- `kind=(key, wanted)` keeps the objects with `item[key] == wanted`. The other objects are skipped, and their keys are not checked.
- A kept object must have the keys `value`, `start` and `end`. Its `value` is a string. The time and order rules are those of `read_vosk`. The order rule compares each kept object with the kept object before it.
- Text that is not JSON raises `ValueError` with the path, the line and the column.
- A `ValueError` for an object names the path and the index of the object in the list. The index counts the skipped objects too.
- A file with no kept object gives an empty `Hypothesis`.

Example. The spacing object has no word, so the filter drops it:

```python
import tempfile
from pathlib import Path

from pyrover.io import read_words

words = """{"words": [{"type": "word", "text": "red", "start": 0.5, "end": 0.9},
           {"type": "spacing", "text": " ", "start": 0.9, "end": 1.0},
           {"type": "word", "text": "cup", "start": 1.0, "end": 1.4}]}"""
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder, "kitchen.json")
    path.write_text(words, encoding="utf-8")
    print(read_words(path, value="text", kind=("type", "word"), conf=None).tokens)
```

Output:

```text
(Token(value='red', start=0.5, end=0.9, conf=None, meta=None), Token(value='cup', start=1.0, end=1.4, conf=None, meta=None))
```

## CTM

The CTM format is the time-marked input of the SCTK programs `sclite` and `rover`. Key `sctk_ctm` in [sources](sources.md). A file holds one record on each line:

```text
<F> <C> <BT> <DUR> <WORD> [<CONF>]
```

| Field | Meaning |
| :--- | :--- |
| `F` | The waveform name |
| `C` | The channel |
| `BT` | The begin time in seconds |
| `DUR` | The duration in seconds |
| `WORD` | The word |
| `CONF` | An optional confidence |

- The fields are separated by ASCII white space: space, tab, line feed, carriage return, form feed and vertical tab. Every other character is part of a field, so `10\u00a0000` (with a no-break space) is one word.
- The file is sorted by `F`, then `C`, then `BT`.
- A line that begins with `;;` is a comment. Blank lines are ignored.

Example:

```text
;; two channels of waveform 7654
7654 A 11.34 0.2  YES -6.763
7654 A 12.00 0.34 YOU -12.384530
7654 B 1.34 0.2  I -6.763
```

### `read_ctm(path, *, encoding="utf-8-sig")`

Returns `{(waveform, channel): Hypothesis}`, with one hypothesis for each pair, in the order of first appearance in the file. The source of each hypothesis is the file stem.

- A token has `value=WORD`, `start=BT`, `end=BT + DUR` and `conf=CONF`. A record with 5 fields gives `conf=None`.
- The end is the sum of the two decimal numbers in the file, so `0.1` and `0.2` give `0.3` and not `0.30000000000000004`.
- The alternation tags `<ALT_BEGIN>`, `<ALT>` and `<ALT_END>` mark alternative transcripts in reference files. The reader refuses them with `ValueError`.

Each of these cases raises `ValueError` with the path and the line number:

- A line has not 5 or 6 fields.
- A begin time, a duration or a confidence is not a finite number, or is too large for a float (for example `1e400`).
- A begin time plus a duration is too large for a float (for example `1e308 1e308`).
- A duration is negative.
- A begin time is smaller than the begin time of the previous record of the same waveform and channel.

### `write_ctm(path, items, *, decimals=3)`

Writes one record for each token, in the order of `items`. `items` maps `(waveform, channel)` to a `Result`, a `Hypothesis` or a sequence of `Token`.

- The file is UTF-8, and each line ends with `\n`.
- The begin time and the end are rounded to `decimals` decimals. The duration is the difference of the two rounded values, written with `decimals` decimals.
- The confidence is written as `repr(float(conf))`.
- The writer does not sort. Give the tokens of each pair in the order of their begin times, or `read_ctm` refuses the file.
- `read_ctm` of the written file gives the same tokens when all times have at most `decimals` decimals. Other times come back within half a unit of the last decimal: a token from `0.0004` to `0.0006` with `decimals=3` is written as `0.000 0.001`.

Each of these cases raises `ValueError`:

- A token has no times, or ends before it starts. A `Token` cannot hold a time that is not finite.
- A word, waveform or channel is empty or has ASCII white space.
- A confidence is not a finite real number (a `bool` is not one).
- A waveform or channel starts with `;;`.
- A word is an alternation tag (`<ALT_BEGIN>`, `<ALT>`, `<ALT_END>`).

### Combine CTM files

Three systems write one CTM file each. `union_segments` collects the hypotheses of each waveform and channel, `ROVER` combines them, and `write_ctm` writes the results. The third system has no word for `utt02`, so it votes for the null there.

```python
import tempfile
from pathlib import Path

from pyrover import ROVER
from pyrover.io import read_ctm, union_segments, write_ctm

files = {
    "one.ctm": "utt01 1 0.00 0.30 the 0.9\nutt01 1 0.30 0.30 cat 0.8\nutt02 1 0.10 0.40 stop 0.7\n",
    "two.ctm": "utt01 1 0.00 0.30 the 0.8\nutt01 1 0.30 0.30 hat 0.4\nutt02 1 0.10 0.40 stop 0.9\n",
    "three.ctm": "utt01 1 0.00 0.20 a 0.5\nutt01 1 0.30 0.30 cat 0.6\n",
}
with tempfile.TemporaryDirectory() as folder:
    systems = []
    for name, text in files.items():
        path = Path(folder, name)
        path.write_text(text, encoding="utf-8")
        systems.append(read_ctm(path))

    rover = ROVER()
    results = {key: rover.combine(hypotheses) for key, hypotheses in union_segments(systems).items()}
    write_ctm(Path(folder, "combined.ctm"), results)
    print(Path(folder, "combined.ctm").read_text(encoding="utf-8"), end="")
```

Output:

```text
utt01 1 0.000 0.300 the 0.9
utt01 1 0.300 0.300 cat 0.8
utt02 1 0.100 0.400 stop 0.7
```

The sources have equal weights here, so each word keeps the times and the confidence of the first file that has it. To use the confidences in the vote, put `MaxConfidenceROVER()` in place of `ROVER()`. To print the slots where the systems disagree, see [Diagnostics](diagnostics.md#print-the-slots-where-the-sources-disagree).

## Joins and cuts

### `join_segments(segments, name)`

Returns one `Hypothesis` for the recording `name`. The segments are in start order. Each token keeps its old `meta` keys and gets `"segment": (name, start)`. The segment dict is the result of `read_segments` with `spread_times=True` when the tokens need times.

### `cut(hypothesis, start, end)`

Returns the tokens whose midpoint `(token.start + token.end) / 2` is in `[start, end)`. The range is half-open: a token with its midpoint at `end` is out. A token without times raises `ValueError`.

- The result keeps `source` and `weight`. It keeps `meta` as a copy.
- A numeric `meta["start"]` or `meta["end"]` is limited to the window: the new start is the larger of the old start and `start`, and the new end is the smaller of the old end and `end`.
- A `meta` value that is not a finite number stays as it is.

## Example

Three systems write the segments of one recording. For each segment, `ROVER` combines the hypotheses of the systems. The third system has no line for the second segment, so it gives an empty hypothesis.

```python
import tempfile
from pathlib import Path

from pyrover import ROVER
from pyrover.io import read_segments, union_segments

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

## RTTM files

An RTTM file has one record on each line. The reader uses the `SPEAKER` records:

```text
SPEAKER meeting1 1 0.500 2.250 <NA> <NA> alice <NA> <NA>
```

The fields are the record type, the file id, the channel, the onset, the duration, the orthography, the subtype, the speaker name, the confidence and the latency. The layout is Appendix A of the NIST RT-09 plan (key `nist_rt09_plan`, see [sources](sources.md)). The reader uses the fields up to the speaker name.

### `read_rttm(source, *, encoding="utf-8-sig")`

Returns `{file_id: [Interval]}` in file order. `source` is a path or an iterable of lines.

- The label of an interval is the speaker name. The end is the onset plus the duration, added as decimals.
- The fields are separated by ASCII white space, as in CTM.
- One BOM at the start of the first line is not part of the record type. A BOM is an invisible mark that some programs put at the start of a file.
- Other record types, comment lines (`;;`) and blank lines are skipped.
- A line with fewer than 8 fields, a number that is not finite, or a duration of 0 or less raises `ValueError` with the line number.
- A file id with two channels raises `ValueError`.
- The reader does not keep the channel. `write_rttm` writes the channel that it is given, `"1"` by default.
- A speaker name `<NA>` is a label like any other, so all `<NA>` records of one file have the same label. In the plan, `<NA>` makes no claim about the identity of the speaker.

**Use the intervals as a source.** Build a source with `Labelling.of(read_rttm(path)["meeting1"], source="system1", overlap=True)`. An RTTM file can hold overlapping speech, and `overlap` says what `Labelling` does with it:

- Without `overlap=True`, overlapping speech raises `ValueError`.
- With `overlap=True`, intervals of different speakers can overlap, and intervals that touch and have one speaker are joined. Two intervals of one speaker that overlap raise `ValueError`.

[DOVERLap](algorithms/DOVERLap.md) and `pyrover.intervals.interval_error` take a source with `overlap=True`.

### `write_rttm(path, items, *, decimals=3, channel="1")`

`items` maps a file id to a `Labelling` or an iterable of `Interval`. Times have `decimals` decimals: the onset and the end are rounded, and the duration is their difference.

A name with ASCII white space, or an interval that rounds to no duration, raises `ValueError`.

The result of a diarization vote is not such an iterable: give `result.intervals`. The next example reads three RTTM files, combines them and writes one RTTM file.

```python
import tempfile
from pathlib import Path

from pyrover import DOVER, Labelling
from pyrover.io import read_rttm, write_rttm

def rttm(*turns):
    return "".join(f"SPEAKER meeting1 1 {start} {length} <NA> <NA> {name} <NA> <NA>\n" for start, length, name in turns)

folder = Path(tempfile.mkdtemp())
files = [rttm((0, 4, "A"), (4, 3, "B")), rttm((0, 4, "x"), (4, 3, "y")), rttm((0, 5, "s1"), (5, 2, "s2"))]
for i, text in enumerate(files):
    (folder / f"system{i}.rttm").write_text(text)

sources = [Labelling.of(read_rttm(folder / f"system{i}.rttm")["meeting1"], source=f"system{i}") for i in range(3)]
result = DOVER().combine(sources)
write_rttm(folder / "combined.rttm", {"meeting1": result.intervals})
print((folder / "combined.rttm").read_text())
```

Output:

```text
SPEAKER meeting1 1 0.000 4.000 <NA> <NA> 0:A <NA> <NA>
SPEAKER meeting1 1 4.000 3.000 <NA> <NA> 0:B <NA> <NA>
```

## hOCR and ALTO

`read_hocr` and `read_alto` give one `Hypothesis` for each line or for each page of an OCR file. They read the text of the file, not a path. A token is a word.

| Part | What it holds |
| :--- | :--- |
| `value` of a token | The word |
| `conf` of a token | The confidence of the engine, scaled to 0 to 1, or `None` when the file has none |
| `meta` of a token | A dict with `bbox` and the indexes `page` and `line`, both from 0 |
| `meta` of a `Hypothesis` | `{"page": p, "line": n}` for a line and `{"page": p}` for a page |
| `source` of a `Hypothesis` | Empty: give it with `Hypothesis.of(h, source="engine A")` |

Sources: hOCR 1.2, <https://kba.github.io/hocr-spec/1.2/>, and ALTO 4.4, <https://www.loc.gov/standards/alto/v4/alto-4-4.xsd>. Keys `hocr_1_2` and `alto_4_4` in [sources](sources.md). Not an algorithm: the readers only move data into `Token`.

`unit="line"` is the default. `unit="page"` gives one `Hypothesis` for each page, with the words of all its lines in document order. Each token keeps its own `line`. A `unit` that is not `"line"` or `"page"` raises `ValueError`.

### `read_hocr(text, unit="line")`

```python
from pyrover.io import read_hocr

text = """<div class='ocr_page'>
  <span class='ocr_line' title='bbox 10 10 130 40'>
    <span class='ocrx_word' title='bbox 10 10 60 40; x_wconf 96'>The</span>
    <span class='ocrx_word' title='bbox 70 10 130 40; x_wconf 71'>quick</span>
  </span>
</div>"""
line = read_hocr(text)[0]
print([(t.value, t.conf, t.meta["bbox"]) for t in line.tokens])
# [('The', 0.96, (10, 10, 60, 40)), ('quick', 0.71, (70, 10, 130, 40))]
```

The reader uses `html.parser` of the standard library, so it accepts XHTML and loose HTML. That parser makes no safety claim for untrusted input, and the reader adds no limit: bound the size of an untrusted file.

#### Which elements count

- An hOCR element has exactly one class name that starts with `ocr_` or `ocrx_` (section 2.2.1). An element with two such names is not an hOCR element for the reader.
- A line is an element with the class `ocr_line`, `ocrx_line`, `ocr_header`, `ocr_footer`, `ocr_caption` or `ocr_textfloat`. A line with no words is an empty `Hypothesis` and keeps its index.
- A word is an element with the class `ocrx_word`.
- A page is an element with the class `ocr_page`. A file with no `ocr_page` is one page.
- Text with no page, line or word raises `ValueError`, such as an empty text or a path.

#### The word, its box and its confidence

- The text of a word is all the text inside its element, nested elements included, with white space at both ends removed. A word with empty text gives no token.
- Character references are decoded, and the text of a `<![CDATA[...]]>` section is word text. The body of a `<script>` or `<style>` element inside a word is also word text.
- The `title` follows section 2.4: properties are separated by `;`, a key and its value by white space, and a double-quoted string can hold `;`. An unclosed quote raises `ValueError`.
- `bbox` is four non-negative integers (section 4.2). A malformed `bbox`, or a `bbox` or `x_wconf` that appears twice in one title, raises `ValueError`. A word with no `bbox` has `meta["bbox"]` equal to `None`.
- `conf` is `x_wconf / 100`. Section 4.21 sets no range for `x_wconf`. pyrover refuses a value outside 0 to 100, and a value that is not a number, with a `ValueError` that names the word and the value.

#### Rare cases

- Lines or words before the first `ocr_page` form an extra page, page 0, and the first `ocr_page` is then page 1.
- An `ocr_page` closes every open line: the words after it belong to the new page.
- A line that holds other lines, and has no word of its own, is no line.
- A word outside every line is its own line, in document order. With `unit="line"` it gives one `Hypothesis` with one token.

### `read_alto(text, unit="line", hyphen="keep")`

```python
from pyrover.io import read_alto

text = """<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Description><MeasurementUnit>pixel</MeasurementUnit></Description>
  <Layout><Page><PrintSpace><TextBlock><TextLine>
    <String CONTENT="inter-" SUBS_TYPE="HypPart1" SUBS_CONTENT="international"
            HPOS="10" VPOS="10" WIDTH="60" HEIGHT="30" WC="0.9"/>
  </TextLine><TextLine>
    <String CONTENT="national" SUBS_TYPE="HypPart2" SUBS_CONTENT="international" WC="0.8"/>
  </TextLine></TextBlock></PrintSpace></Page></Layout>
</alto>"""
print([t.value for h in read_alto(text) for t in h.tokens])                   # ['inter-', 'national']
print([t.value for h in read_alto(text, hyphen="join") for t in h.tokens])    # ['international']
```

The reader uses `xml.etree.ElementTree`. For a file that you do not trust, read [Safety of the XML parser](#safety-of-the-xml-parser) first.

#### Lines and words

- The root is `alto` in the namespace of v2, v3 or v4 (`http://www.loc.gov/standards/alto/ns-v2#`, `ns-v3#`, `ns-v4#`), or in no namespace. Any other root, and text that is not well-formed XML, raises `ValueError`.
- A line is a `TextLine`, found at any depth of a `Page`. A line with no token is an empty `Hypothesis` and keeps its index.
- A word is a `String`. `SP` and `HYP` give no token.
- A `String` with no `CONTENT` raises `ValueError`. A `String` with empty `CONTENT` gives no token.
- `conf` is `WC`, which is 0 (unsure) to 1 (sure). A `WC` outside 0 to 1, or not a number, raises `ValueError` that names the word and the value. `CC` is not read.
- `meta["bbox"]` is `(HPOS, VPOS, HPOS + WIDTH, VPOS + HEIGHT)` as floats, and `None` when one of the four is missing. The sum is exact in decimals, so `0.1 + 0.2` gives `0.3`. A value that is not a number raises `ValueError`.
- A position can be negative: ALTO positions are `xsd:float`, so `HPOS="-5"` is accepted and gives a negative box value.
- `meta["unit"]` is the `MeasurementUnit` of the `Description` (`pixel`, `mm10` or `inch1200`), or `None`. pyrover does not convert units.

#### Hyphenated words

In ALTO, a word that a line break cuts is two `String` elements, `HypPart1` and `HypPart2`. `SUBS_CONTENT` is the complete word of such a pair. `hyphen` says what the reader does with the pair:

- `hyphen="keep"` gives each part of a hyphenated word as written.
- `hyphen="join"` joins the pair: a `String` with `SUBS_TYPE="HypPart1"` gives one token with the value of its `SUBS_CONTENT`, in the line of part 1. The token keeps the `conf`, `bbox` and `unit` of part 1.
- Any other `hyphen` raises `ValueError`.

The exact rules of `hyphen="join"`:

- The `String` with `SUBS_TYPE="HypPart2"` that is the next `String` to give a token after part 1, also on another page, gives no token.
- A `String` with empty `CONTENT` between the two parts does not count. A `String` that gives a token between them cancels the drop.
- The joined token exists also when the `CONTENT` of part 1 is empty.
- A `HypPart1` with no `SUBS_CONTENT`, or with an empty one, raises `ValueError`.
- A `HypPart2` with no `HypPart1` before it stays as written.

`Abbreviation` strings stay as written in both modes.

#### Safety of the XML parser

Do not read an ALTO file from an untrusted source without your own limit on its size. The reader adds no limit on the size of the text or on the depth of the elements.

`read_alto` uses `xml.etree.ElementTree`, which parses with Expat. The Python documentation (<https://docs.python.org/3/library/xml.html>, section "XML security") says:

- "Expat versions lower than 2.7.2 may be vulnerable to the "billion laughs", "quadratic blowup" and "large tokens" vulnerabilities, or to disproportional use of dynamic memory."
- "Python may be vulnerable if it uses such older versions of Expat. Check `pyexpat.EXPAT_VERSION`."
- "By default, Expat itself does not access local files or create network connections."

## Crowd answers

A crowd file holds the answers of many workers to the same items. It is a tab-separated file with a header line. Each later line is one answer: an item, a text and a worker.

```text
INPUT:audio	OUTPUT:transcription	ASSIGNMENT:worker_id
clip1	the red cup	w1
clip1	the red cap	w2
clip2	it's on the table	w1
clip2	it is on the table	w3
```

### `read_crowd(text, item="INPUT:audio", answer="OUTPUT:transcription", worker="ASSIGNMENT:worker_id", tokenizer=str.split)`

Takes the text of the file, not a path. Returns `{item: [Hypothesis, ...]}`.

#### The result

- The items are in order of first appearance. The answers of an item are in file order.
- `Hypothesis.source` is the worker. The reader does not change a token: normalise in `tokenizer`.
- A worker who answers an item twice gives two `Hypothesis` objects with the same source.
- An empty answer is an empty `Hypothesis`.

#### The header and the lines

- The three column names select columns of the header, in any order. A name that the header lacks raises `ValueError` that names it. Text with no header line raises `ValueError`.
- A line with another number of fields than the header raises `ValueError` with the line number. A blank line is skipped.
- A line with only spaces is a row with one field, so it raises like any row with the wrong field count.
- One leading BOM (`\ufeff`) is not part of the first column name. A column name that the header holds more than once raises `ValueError`.

#### Quotes

- The reader follows the CSV rules for quotes, with a tab as the separator. A field in quotes can hold a quote (written twice), a tab or a line break. A quote inside a field that does not start with a quote is text.
- A CSV error, such as a bare carriage return in an unquoted field, or a closing quote followed by text, raises `ValueError` with the line number.
- A stray opening quote joins the following lines into one field, as the CSV rules say. The field count may not catch it.
- A quote that is open at the end of the file raises `ValueError`. The line number is the last line of the file.

```python
from pyrover import ROVER
from pyrover.io import read_crowd

text = (
    "INPUT:audio\tOUTPUT:transcription\tASSIGNMENT:worker_id\n"
    "clip1\tthe red cup\tw1\n"
    "clip1\tthe red cap\tw2\n"
    "clip1\tthe bed cup\tw3\n"
    'clip2\t"say ""hi"" to you"\tw1\n'
)
answers = read_crowd(text)
print(list(answers))                                  # ['clip1', 'clip2']
print([h.source for h in answers["clip1"]])           # ['w1', 'w2', 'w3']
print(ROVER()(answers["clip1"]))                      # the red cup
print([t.value for t in answers["clip2"][0].tokens])  # ['say', '"hi"', 'to', 'you']
```

The recipe for CrowdSpeech is in [Crowd answers](domains/crowd.md).

---
[← Command line](cli.md) · [Home](index.md) · [OCR →](domains/ocr.md)
