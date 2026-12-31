# Command line

**In short.** The `pyrover` command makes one text from the text files of several systems, and you write no Python code. It is for people whose outputs are already in files. You do not need this page to use ROVER.

New to this? Read [Use your own files](guide/files.md) first.

## A first example

```bash
printf 'the cat sat\n' > a.txt
printf 'the cat sad\n' > b.txt
printf 'a cat sat\n' > c.txt
pyrover combine a.txt b.txt c.txt
```

```text
the cat sat
```

Two of the files have one wrong word each, at different places. At each place most files have the right word, and the command keeps it.

## Common tasks

- I want to combine files into one -> [combine](#combine)
- I want to know how many errors an output has -> [score](#score)
- I want to see the vote word by word -> [inspect](#inspect)
- I want to use files that have word times or segment times -> [Formats](#formats)
- I want to compare the systems with each other -> [diagnose](#diagnose)
- I want to see which classes the command can run -> [classes](#classes)
- I want to choose the systems and the settings -> [tune](#tune)

## What the command does

The command uses only the standard library. `python -m pyrover` does the same as `pyrover`.

```text
pyrover combine FILE... [--class CLASS] [--param NAME=VALUE]... [--weights W,W,...] [--names N,N,... | --name NAME...] [--format F] [--output PATH]
pyrover score REF HYP [--format F] [--reference-format R] [--lower] [--per-item] [--interval] [--groups FILE]
pyrover inspect FILE... --item KEY [--class CLASS] [--param NAME=VALUE]... [--names N,N,... | --name NAME...] [--format F]
pyrover diagnose FILE FILE... [--ref REF] [--reference-format R] [--names N,N,... | --name NAME...] [--format F]
pyrover tune FILE FILE... --ref REF [--reference-format R] [--class CLASS] [--names N,N,... | --name NAME...] [--format F] [--groups FILE] [--folds N] [--ks K,K,...] [--subsets prefix|all] [--param NAME=VALUE]... [--grid NAME=V,V,...]...
pyrover classes [--format F]
pyrover --version
```

`pyrover --version` prints `pyrover` and the version of the package.

### Output, warnings and errors

| What happens | What the command prints | Exit code |
| :--- | :--- | :--- |
| A run with no error | the result, on the standard output or in the file of `--output` | 0 |
| A warning | one line, `pyrover: warning: ...`, on the standard error | not changed, and the output is not changed |
| An error in a file or in an option | one line, `pyrover: error: ...`, on the standard error | 2 |
| Ctrl-C | the line `pyrover: interrupted` | 130 in the shell |

The standard output and the file of `--output` are UTF-8, whatever the locale. A character that UTF-8 cannot hold, such as a byte of a file name that is not UTF-8, is written as a backslash escape.

Ctrl-C ends the command by the signal SIGINT, so a shell loop around it stops too.

### Rare cases of the output

- While Python loads the package, before the command starts, Ctrl-C prints a Python traceback instead.
- `pyrover.cli.main` in a Python program lets the `KeyboardInterrupt` through.
- A Python program that calls `pyrover.cli.main` finds its `sys.stdout` in UTF-8, with the backslash escapes, after the call.

## Formats

`--format` tells how to read the files. The default is `text`. Every file of one run has the same format, except a reference with [`--reference-format`](#a-reference-in-text-lines).

A run without `--format` refuses a file whose name ends in `.ctm`, `.rttm` or `.stm`, because its lines are not one item each. The error names the file and the option. What to do:

- For a CTM file, give `--format ctm`.
- No format of the command reads an RTTM or STM file: read RTTM from Python with `read_rttm`.
- If each line of the file is one item, give `--format text`.

| Format | One file holds | Items | Missing item |
| :--- | :--- | :--- | :--- |
| `text` | one item on each line | the line number, from 1 | Every file needs the same number of lines. |
| `segments` | the tab form of `read_segments` | the keys `(name, start)` of all files, sorted | The system has an empty output for that key. |
| `ctm` | the CTM form of `read_ctm` | the pairs (waveform, channel) of all files, sorted | The system has an empty output for that item. |

In a `text` file, a blank line is an item with no words. A different number of lines is an error that names the files and their counts:

- When the lines look like CTM records, the error also names `--format ctm`.
- When the counts differ by one and the longer files end with a blank line, the error says so.

Every file of one command has the one format of `--format`, the reference of `score`, `diagnose` and `tune` too, unless [`--reference-format`](#a-reference-in-text-lines) says that the reference has another form.

### Names of the systems

The name of a system is the stem of its file. When two files have the same stem, the name of each of them is its path as you gave it. The names always differ: a path that you give again gets `#2`, then `#3`.

Use one of these two options to set the names, not both:

| Option | How it gives the names |
| :--- | :--- |
| `--names a,b,c` | All names in one value. The value is split at each comma. |
| `--name NAME` | One name, which can hold a comma. Repeat it once for each file, in the order of the files, for example `--name 'Smith, J.' --name b --name c`. |

Either option needs one name for each file. The names must differ, and none is empty. Write `--name=-x` for a name that starts with a dash.

`combine`, `inspect` and `tune` give a warning when one file is there twice, because that system then votes twice. To give a system more weight, use `combine --weights`. `inspect` and `tune` have no such option.

### Text files that look like another format

A run that reads files as `text` warns when their lines look like records of another format.

| The warning names | When a line looks like such a record |
| :--- | :--- |
| `--format segments` | The line has 4 tab-separated fields or more, and the second and the third are numbers. |
| `--format ctm` | The line has 5 or 6 fields, and the third, the fourth and the sixth are numbers. |

The warning says which option to give if the file has that format. If the files are text, ignore it. A text such as `meeting at 10 30 tomorrow` looks like a CTM record.

The exact rules:

- For `segments`, every line that has words must look like a segment record.
- For `ctm`, every line must look like a CTM record. An empty line or a comment does not look like a record.
- One such file is enough when another file has no such line: for example a CTM output that `score` reads against a text reference. The warning then names the file.
- The CTM warning is for files whose names do not end in `.ctm`, `.rttm` or `.stm`, and for a run with `--format text`.

### Items that do not match

For `segments` and `ctm`, the files must use the same keys. Two systems that write `utt01` and `utt01.wav`, or the segment starts 0.48 and 0.5, share no item. Each system then has an empty output for the items of the other files, so words disappear.

`pyrover` prints one warning when, in at least one file, more than half of the items are in no other file. In this example, `m1` and `m1.wav` do not match, and the warning gives the counts and one key for each file. The output has no `m1.wav`: its word and the empty output tie, and the first file wins.

```text
# file: x.ctm
m1 1 0.00 0.30 the
m1 1 0.30 0.30 cat
```

```text
# file: n.ctm
m1.wav 1 0.00 0.30 the
m1.wav 1 0.30 0.30 cat
```

```text
$ pyrover combine x.ctm n.ctm --format ctm
m1 1 0.000 0.300 the
m1 1 0.300 0.300 cat
```

```text
pyrover: warning: 2 of 2 items are in one file only, and every other system has an empty output there: x.ctm 1 of 1 (a key: 'm1:1'); n.ctm 1 of 1 (a key: 'm1.wav:1')
```

The rule counts the files of the systems and not the reference. It does not find every mismatch:

- Single missing items give no warning, and one file alone gives none.
- There is no warning when exactly half of the items of a file match nothing.
- There is no warning when each key is in two files or more, for example two files with `u1` against two files with `u1.wav`.
- Files that hold different parts of the data on purpose do give the warning.

### Files with no items

A `segments` or `ctm` file with no items is not an error, because a missing item is an empty output. It gives one warning that names the file, also for the only file and for the reference. An empty `text` file has no lines, so next to a file with lines it is an error.

### The key of one item

`inspect` takes a key that names one item. The same keys label the rows of `score --per-item`.

| Format | Key | Example |
| :--- | :--- | :--- |
| `text` | the line number | `1` |
| `segments` | `name@start` | `kitchen@0.5` |
| `ctm` | `waveform:channel` | `m1:1` |

### A reference in text lines

`score`, `diagnose` and `tune` take `--reference-format`. It gives the form of the reference only, for example a text reference for CTM outputs. Without the option, the reference has the format of `--format`.

| `--reference-format` | One line of the reference | Which item a line is for |
| :--- | :--- | :--- |
| `text` | the words of one item | Line N is item N of the sorted keys. |
| `keyed` | a key, white space, then the words | the item with that key |

#### The order of the sorted keys

The sorted keys are the keys of all files of the systems, in the order of the rows of `score --per-item`:

- A `segments` key sorts by the name, then by the start as a number.
- A `ctm` key sorts by the waveform, then by the channel.
- Names sort as text, so `rec10` comes before `rec2`.

#### A `text` reference

A `text` reference needs one line for each item. A different number is an error that gives the number of lines and the number of items. A blank line is an item with no words.

**The command cannot know whether your lines are in the sorted order.** A reference in another order with the correct number of lines gives a wrong score. A warning names each file of the systems that does not hold its own items in the sorted order. Use `keyed` when you are not sure of the order.

A `ctm` file has no record for an empty output. An item that is empty in every file of the systems is thus not an item, and a `text` reference then has one line too many. Use `keyed` for such files.

#### A `keyed` reference

A `keyed` reference applies to `segments` and `ctm`. The key has the form of the rows of `score --per-item`: `name@start` for `segments` and `waveform:channel` for `ctm`. The start is read as a number, so `0.50` is the key `0.5`. The lines can be in any order.

| Case | What happens |
| :--- | :--- |
| a blank line | It is skipped. |
| a repeated key | An error. |
| an item of a system that the reference does not have | An error. |
| an item of the reference that no system has | It is an empty output, so all its words are deletions. |
| a segment name or a CTM waveform name that holds white space | It cannot be written in this form. Give a `segments` (or `ctm`) reference for such files. |

#### Spaces in a word

The words of a reference in either form are those of the `text` format. So a no-break space separates two words in the reference, but not in a `segments` or `ctm` file. Before you score, replace it in both files with a character that is not white space, for example `_`.

A plain space in a word of a `ctm` file splits the record.

#### Example of the two forms

In this example the lines of `words.txt` are in the sorted order: `rec10:1`, then `rec2:1`.

```text
# file: out.ctm
rec2 1 0.00 0.50 turn
rec2 1 0.50 0.30 on
rec10 1 0.00 0.40 stop
```

```text
# file: words.txt
stop
turn off
```

```text
# file: keyed.txt
rec2:1 turn off
rec10:1 stop
```

```text
$ pyrover score words.txt out.ctm --format ctm --reference-format text --per-item
item     hits  sub  del  ins  words   WER%
rec10:1     1    0    0    0      1   0.00
rec2:1      1    1    0    0      2  50.00
total       2    1    0    0      3  33.33
```

```text
pyrover: warning: the items of out.ctm are not in the sorted order of their keys, and line N of words.txt is the reference of item N in the sorted order (line 1: rec10:1); --reference-format keyed names each item
```

```text
$ pyrover score keyed.txt out.ctm --format ctm --reference-format keyed
hits                 2
substitutions        1
deletions            0
insertions           0
reference words      3
WER (%)          33.33
```

## combine

`pyrover combine FILE...` combines each item with a class, and writes the outputs in the format of the input. It writes to the standard output, or to `--output PATH`.

One file is enough. The output then has the words of that file. `ROVER` breaks ties by the order of the files, so give the best system first.

| Option | What it gives |
| :--- | :--- |
| `--class` | The name of the class. The default is `ROVER`. |
| `--param NAME=VALUE` | One parameter of the class. Repeat it for more parameters. |
| `--weights` | One weight for each file, separated by commas. |
| `--output PATH` | The file to write. |

### Which classes `combine` accepts

`pyrover classes --format F` lists the accepted names. A class is accepted when the files meet all its needs:

- `text` and `segments`: the class has no needs.
- `ctm`: the class needs only confidences or times, or nothing, and the output must also be writable as a CTM.

Any other class, such as `IROVER`, is an error that names what the class needs. See [classes](#classes) for the lists.

A class that reads confidences stops at a word without one. The message names the file and the system. Give such words a confidence with `--param default_conf=VALUE`.

### Parameters and weights

The value of `--param` is read as JSON, so `0.5`, `true` and `null` work. A value that is not JSON is plain text, for example `centroid`. [tune](#tune) prints the parameters that it chose in this form.

These parameters are errors:

- A text for a parameter that takes a Python object, such as `voter`. Use the class from Python.
- A name that the class does not take. The error names the parameters that the class has, and a close one if there is one.

A weight is a finite number greater than 0. A count that is not the number of files is an error. `--weights` together with `--param weights=...` is an error.

### What the output holds

| Format | One output record | An item with an empty output |
| :--- | :--- | :--- |
| `text` | one line for each item, in order | an empty line |
| `segments` | `name`, `start`, `end` and the text, separated by tabs | It keeps its row, with an empty text. |
| `ctm` | the records of `write_ctm` | It has no record. |

- In `text`, a word is a part of the line between white space, a no-break space included.
- In `segments`, a word is a part of the text between spaces. The start is the start of the key. The end is the largest end of the systems that have the key.

### Rare cases of `combine`

- **The write to `PATH` stops early**, for example on a full disk. No file stays there, and the content of an older file at `PATH` is lost.
- **`PATH` is one of the input files**, also through another path or a link. This is an error, and nothing is written.

With the format `ctm`, any class can write records whose begin times are out of order, when the times of the sources cross. The words keep the order of the vote. [contract](contract.md) allows this, but `read_ctm` refuses such a file. The command writes it and gives one warning, which names the output and the first line out of order.

`--class TimeROVER` aligns by the word times. It does not guarantee the time order, and the words can change with it: see [TimeROVER](algorithms/TimeROVER.md).

### Example with text files

Example files:

```text
# file: a.txt
the cat sat
hello world
```

```text
# file: b.txt
the cat sad
hello word
```

```text
# file: c.txt
a cat sat
hello world
```

In each item, 2 of the 3 systems agree on each word.

```text
$ pyrover combine a.txt b.txt c.txt
the cat sat
hello world
```

### Example with segment files

Segment files, with a tab between the fields. The system `s3` has no line for `garden`, so its output for that key is empty.

```text
# file: s1.tsv
kitchen	0.5	2.0	put the red cup
garden	0.0	1.5	big tree
```

```text
# file: s2.tsv
kitchen	0.5	2.1	put the red cap
garden	0.0	1.5	big tree
```

```text
# file: s3.tsv
kitchen	0.5	2.0	put a red cup
```

```text
$ pyrover combine s1.tsv s2.tsv s3.tsv --format segments
garden	0.0	1.5	big tree
kitchen	0.5	2.1	put the red cup
```

### Examples with CTM files

CTM files. The words `the` and `cat` win with 2 votes each, and keep their times.

```text
# file: x.ctm
m1 1 0.00 0.30 the
m1 1 0.30 0.30 cat
```

```text
# file: y.ctm
m1 1 0.00 0.30 the
m1 1 0.30 0.30 hat
```

```text
# file: z.ctm
m1 1 0.00 0.25 a
m1 1 0.30 0.30 cat
```

```text
$ pyrover combine x.ctm y.ctm z.ctm --format ctm
m1 1 0.000 0.300 the
m1 1 0.300 0.300 cat
```

A CTM run with confidences. The two systems disagree on the second word with the same vote share, so the higher confidence wins. `ROVER` takes the word of the first file, `hat`.

```text
# file: p.ctm
m1 1 0.00 0.30 the 0.50
m1 1 0.30 0.30 hat 0.20
```

```text
# file: q.ctm
m1 1 0.00 0.30 the 0.50
m1 1 0.30 0.30 cat 0.90
```

```text
$ pyrover combine p.ctm q.ctm --format ctm --class MaxConfidenceROVER
m1 1 0.000 0.300 the 0.5
m1 1 0.300 0.300 cat 0.9
```

## score

`pyrover score REF HYP` counts the edits of HYP against REF, summed over the items. A word is as `combine` defines it for the format: in `text`, a no-break space also separates words.

| Option | What it does |
| :--- | :--- |
| `--lower` | It compares in lower case. |
| `--per-item` | It prints one row for each item, and a last row with the total. |
| `--interval` | It adds a table with the 95 % bootstrap interval of the WER. |
| `--groups FILE` | It gives one group label for each line of REF, for example the speaker. It applies to `text` and needs `--interval`. |

An item of HYP that REF does not have is an error. An item of REF that HYP does not have is an empty output: all its words are deletions.

The WER is a percentage with 2 decimals. A reference with no words and at least one inserted word has the WER `inf`, as `pyrover.metrics.wer` does. A reference and a hypothesis with no words have 0.00.

```text
$ pyrover score a.txt b.txt
hits                 3
substitutions        2
deletions            0
insertions           0
reference words      5
WER (%)          40.00
```

```text
$ pyrover score a.txt b.txt --per-item
item   hits  sub  del  ins  words   WER%
1         2    1    0    0      3  33.33
2         1    1    0    0      2  50.00
total     3    2    0    0      5  40.00
```

### The interval

`--interval` runs `bootstrap_wer` with its defaults. See [Evaluation](evaluation.md). The groups are drawn as a whole. They are the groups of [tune](#tune): the lines of a `text` file, or the recordings of `segments` and `ctm`.

Give `--groups` when one speaker has several lines. Lines of one speaker are not independent, and an interval that treats them as independent is too narrow.

A run with fewer than 2 groups is an error. A reference with no words is an error too, because no sample has a WER.

With 2 lines, a sample holds line 1 twice, line 2 twice, or both. The interval goes from the WER of line 1 to the WER of line 2.

```text
$ pyrover score a.txt b.txt --interval
hits                 3
substitutions        2
deletions            0
insertions           0
reference words      5
WER (%)          40.00

95 % interval, low (%)   33.33
95 % interval, high (%)  50.00
groups                       2
```

## inspect

`pyrover inspect FILE... --item KEY` prints the network of one item (`Network.pretty`), then one line for each slot: the winner (`*` for a null), its score and its flags (`-` for none).

- `--param` works as for `combine`.
- A key that the files do not have is an error. It names the nearest keys, or the first keys when none is near.
- The class must make a network. The classes that choose a whole source, such as `MBRSelect`, and `FrameROVER` make none, so they are an error with every format.

```text
$ pyrover inspect a.txt b.txt c.txt --item 1
the cat sat
the cat sad
a   cat sat
slot 0: the  score 0.666667  flags -
slot 1: cat  score 1  flags -
slot 2: sat  score 0.666667  flags -
```

## diagnose

`pyrover diagnose FILE FILE...` needs 2 files or more, because it compares pairs. It prints the `agreement` of each pair of systems: the matched words, the words of each system, and the agreement. See [Diagnostics](diagnostics.md).

With `--ref REF`, it also prints the `error_overlap` of each pair. The reference sets the items: a system with an item that the reference does not have is an error.

```text
$ pyrover diagnose a.txt b.txt c.txt
a  b  hits  tokens a  tokens b  agreement
a  b     3         5         5     0.6000
a  c     4         5         5     0.8000
b  c     2         5         5     0.4000
```

```text
$ pyrover diagnose b.txt c.txt --ref a.txt
a  b  hits  tokens a  tokens b  agreement
b  c     2         5         5     0.4000

a  b  words  wrong a  wrong b  both  same  a only  b only  same share  joint ratio
b  c      5        2        1     0     0       2       1           -       0.0000
```

A dash stands for a ratio that has no value.

## tune

`pyrover tune FILE FILE... --ref REF` chooses which systems vote, how many of them vote and the parameters of the vote. The files are the systems. It needs 2 files or more, because it compares systems. It runs `tune.select` on the files. See [Tune](tune.md) for the procedure.

The reference sets the items, as for `diagnose --ref`: a system with an item that the reference does not have is an error, and a reference item that a system lacks is an empty output of that system.

### Options of `tune`

| Option | What it gives | Default |
| :--- | :--- | :--- |
| `--class` | the class to tune | `ROVER` |
| `--ks K,K,...` | the numbers of systems to try, each from 2 to the number of files | every number from 3 up to the number of files, so a run with 2 files needs `--ks 2` |
| `--subsets prefix\|all` | `prefix` tries the best systems of each size. `all` tries every subset of each size, with at most 12 systems. | `prefix` |
| `--grid NAME=V1,V2,...` | the values of one parameter of the class to try | none |
| `--param NAME=VALUE` | one parameter of the class for every run, as for `combine` | none |
| `--groups FILE` | one group label for each line of the reference, for `text` only | see [Groups](#groups-of-tune) |
| `--folds N` | N folds of groups, with `N` of 2 or more | one fold for each group (leave one group out) |

### Values to try with `--grid`

Repeat `--grid` for more parameters: every combination is tried. A value is read as JSON, so `0.5`, `3`, `true` and `null` work. A value that is not JSON is plain text, for example `centroid`.

These are errors:

- a name that is repeated, a name with no values, and a name that the class does not take
- a value that makes the class fail, for example `gaps=x`. The error names the `--grid` values.

### Fixed values with `--param`

`--param` sets one parameter for every run. The final parameters and the printed `combine` command have it too. A name can be in `--param` or in `--grid`, not in both.

`tune` orders the systems by their error rate, and that order can change between the folds. A value that depends on the position of a system is thus an error. Use it from Python, or with `combine` when `combine` takes the class. These values are errors:

- `weights`
- `accuracies`, `confidences`, `ranking` or `system_weights`, as a list with one value for each system
- `skeleton`, as a number. `--grid skeleton=0` is not an error: it counts in the order of `tune`, from the best system.

The parameter `confidences` belongs to `PriorityROVER`. The confidences of the words in a CTM file are not a parameter, and `tune` reads them.

### Which words are counted

The errors are counted in the words of the files. The words of an output are the parts of its text between spaces, also for `CharROVER`, `ISRIVote`, `CharVote` and `WeightedCharVote`, which vote on characters.

### Groups of `tune`

The groups of the items are:

| Format | Group of an item |
| :--- | :--- |
| `text` | the line, or the label of that line in `--groups`. Each label is one group. |
| `segments` | the recording name: the part of the key before `@`. |
| `ctm` | the waveform name. |

`--groups` applies to `text` only, and the number of its lines must equal the number of reference lines. Other formats use the recording.

A run with fewer than 2 groups is an error. One recording is one group, so a `segments` or `ctm` run needs 2 recordings or more.

### Classes that `tune` takes

`tune` takes two kinds of classes:

1. The classes that `combine` accepts. For these, `tune` runs no fit.
2. The classes whose only other need is a `fit` with references. Such a class is fitted on the training part of each fold.

Any other class is an error that names the reason, for example `OneCoinROVER`, whose `fit` takes no references.

The classes of the second kind, for `text`, `segments` and `ctm`:

| Classes | Condition |
| :--- | :--- |
| `BayesROVER`, `IROVER`, `NaiveBayesROVER`, `BAYCOM` | — |
| `MemoryBasedROVER`, `PrecisionRecallROVER`, `TagPairROVER`, `TagPrecisionROVER`, `TotPrecisionROVER`, `WPDVContextROVER`, `WPDVROVER` | They need label files in which each item has the same number of labels in every system |
| `WeightedWordVote`, `WeightedCharVote` (not for `ctm`) | Use at least four systems, for example `--ks 4,5` |

With three systems, the output of `WeightedWordVote` and `WeightedCharVote` is always that of the best system ([WeightedWordVote](algorithms/WeightedWordVote.md#limits)).

### Output of `tune`

The output is a table with one row for each fold, then a table with the summary, then a `combine` command. The columns of the first table are:

| Column | Meaning |
| :--- | :--- |
| held-out groups | the groups of the fold, joined with commas and cut to 40 characters |
| sources | the chosen systems, best first |
| parameters | `name=value` pairs, or `-` for none |
| train WER (%) | the WER of the choice on the training part |
| held-out WER (%) | the WER of the choice on the held-out groups |

The summary has these rows:

- the held-out WER and the in-sample WER
- the held-out WER of the best single system
- the name of the system with the fewest errors over all items
- the final systems and the final parameters

The table separates the names of the systems with commas, and puts a name that holds a comma in quotes. All WER values are percentages with 2 decimals. A WER of `inf` prints as `inf`.

### The printed `combine` command

The last line is the `combine` command of the choice: the class, the parameters, and the files in the order of `final sources`. The order matters, because it decides ties.

The command names the files of the `tune` run. To combine other files, for example a test set, replace each file with the file of the same system, and keep the order.

A class that is fitted, for example `BayesROVER`, has no such command, because `combine` runs no fit. The last line says so.

The command has `--names` when `combine` would give the chosen files other names than `tune`. A name can order two systems with the same words, and so choose the times. When a name holds a comma, the command has one `--name` for each file instead.

### Example of `tune`

The example has 3 systems, 4 lines, and 4 groups. On a line where the 3 systems all differ, `order=given` takes the word of the best system, and `order=centroid` takes the word that sorts first.

```text
# file: hyp1.txt
y
x
z
m
```

```text
# file: hyp2.txt
x
z
y
n
```

```text
# file: hyp3.txt
z
y
x
o
```

```text
# file: ref.txt
x
x
x
n
```

```text
# file: groups.txt
g1
g2
g3
g4
```

```text
$ pyrover tune hyp1.txt hyp2.txt hyp3.txt --ref ref.txt --groups groups.txt --grid order=given,centroid
held-out groups         sources      parameters  train WER (%)  held-out WER (%)
g3               hyp2,hyp1,hyp3     order=given          33.33            100.00
g4               hyp1,hyp2,hyp3  order=centroid           0.00            100.00
g1               hyp1,hyp2,hyp3  order=centroid          33.33              0.00
g2               hyp2,hyp3,hyp1     order=given          33.33            100.00

held-out WER (%)                        75.00
in-sample WER (%)                       25.00
best single, held-out WER (%)          100.00
best single system                       hyp2
final sources                  hyp2,hyp1,hyp3
final parameters               order=centroid

pyrover combine --class ROVER --param order=centroid -- hyp2.txt hyp1.txt hyp3.txt
```

The printed command gives the output of the choice. The reference has `x`, `x`, `x` and `n`, so one of the 4 words is wrong.

```text
$ pyrover combine --class ROVER --param order=centroid -- hyp2.txt hyp1.txt hyp3.txt
x
x
x
m
```

## classes

`pyrover classes` prints every algorithm class under its family, with its source key in [Sources](sources.md) and its needs. The groups are those of the [list of all pages](pages.md#classes-by-family).

### All classes

```text
$ pyrover classes
Vote on words
  ROVER                          fiscus1997
  SCTKROVER                      sctk_rover
  WeightedROVER                  matusov2006         weights
  MinRiskROVER                   original
  CrowdKitROVER                  pavlichenko2021
  SplitMergeROVER                original
  LVROVER                        stuner2017

Vote on another alignment
  StarROVER                      shamir_lec05
  IterativeROVER                 barton1987
  POAROVER                       lee2002
  TimeROVER                      sctk_time_distance  times

Vote with confidences, scores or time frames
  AvgConfidenceROVER             fiscus1997          confidences
  MaxConfidenceROVER             fiscus1997          confidences
  SystemWeightedConfidenceROVER  hoffmeister2006     confidences, system_weights
  PriorityROVER                  kheang2015
  FrameROVER                     hoffmeister2006     times
  AcousticROVER                  original            scorer

Networks, N-best lists and language models
  ConfusionNetworkCombination    hoffmeister2006
  MaxPosteriorCombination        original
  NBestROVER                     stolcke2000         nbest
  MBRDecoding                    xu2011
  LMROVER                        schwenk2000         lm
  LMNetworkROVER                 schwenk2000         lm
  LMSearchROVER                  original            lm
  OracleROVER                    sctk_rover          reference

Learn how good each source is
  BayesROVER                     original            fit
  ClassAwareROVER                original            classes, fit
  NaiveBayesROVER                boschetti2009       fit
  IROVER                         hillard2007         fit
  AgreementROVER                 original            fit-unlabelled
  OneCoinROVER                   zhang2016           fit-unlabelled
  DawidSkeneROVER                dawid1979           fit-unlabelled
  CATD                           li2014              fit-unlabelled

Label sequences
  LabelROVER                     vanhalteren2001
  TotPrecisionROVER              vanhalteren2001     fit
  TagPrecisionROVER              vanhalteren2001     fit
  PrecisionRecallROVER           vanhalteren2001     fit
  TagPairROVER                   vanhalteren2001     fit
  WPDVROVER                      vanhalteren2001     fit
  WPDVWordROVER                  vanhalteren2001     fit, words
  WPDVContextROVER               vanhalteren2001     fit
  MemoryBasedROVER               vanhalteren2001     fit

Characters
  CharROVER                      wemhoener2013
  ISRIVote                       rice1996
  CharVote                       preiss2022
  WeightedCharVote               preiss2022          fit
  TwoLevelROVER                  correia2022

Translations
  ConsensusMT                    rosti2007
  MultiSkeletonMT                matusov2006

Choose one whole source
  MajoritySelect                 wang2022
  WeightedSumSelect              wang2022
  WeightedAverageSelect          wang2022
  MBRSelect                      xu2011
  ConfidenceSelect               preiss2022          confidences
  WeightedWordVote               preiss2022          fit
  BAYCOM                         lecouteux2008       fit
  SequenceMajorityVoting         li2019              embed
  SequenceMaximumSimilarity      li2019              embed
  RASA                           li2019              embed, fit-unlabelled
  HRRASA                         li2020              embed, fit-unlabelled
  HybridSelect                   original
  OracleSelect                   matusov2006         reference

Labelled intervals
  IntervalVote                   stolcke2019         intervals
  DOVER                          stolcke2019         intervals
  MultiAnchorDOVER               stolcke2019         intervals
  GlobalMappingDOVER             raj2021             intervals
  DOVERLap                       raj2021             intervals
```

### Needs of the classes

The needs are:

| Need | What the class cannot work without |
| :--- | :--- |
| `confidences` | a confidence on each token |
| `times` | a start and an end on each token |
| `nbest` | N-best lists as sources |
| `intervals` | labelled intervals as sources |
| `weights` | one weight for each source |
| `system_weights` | the system weights, alpha and null_conf |
| `classes` | a definition of the token classes |
| `lm` | a language model |
| `embed` | an embedding function |
| `scorer` | a function that scores the candidates |
| `fit` | a fit on items with references |
| `fit-unlabelled` | a fit on items without references |
| `reference` | the reference of each item |
| `words` | the words of each item, one for each label |

### Which command takes a class

The needs tell which command takes a class:

- `combine`: a class with no needs. With `--format ctm`, also a class that needs only `confidences` or `times`. A CTM file with no confidence column makes the confidence classes fail with an error.
- `inspect`: the classes of `combine` that make a network. So it does not take `MajoritySelect`, `WeightedSumSelect`, `WeightedAverageSelect`, `MBRSelect`, `ConfidenceSelect`, `HybridSelect`, `CharVote` and `FrameROVER`.
- `tune`: the classes of `combine`, and a class that needs only `fit`.
- No command: every other class. Use it from Python.

`CharROVER`, `ISRIVote`, `CharVote` and `WeightedCharVote` are refused for `ctm`: their output holds the space between two words as a token, and a CTM record cannot hold white space.

### Classes for one format

`pyrover classes --format F` prints only the classes that `combine` accepts for the format, one on each line, with the source key. `text` and `segments` have the same list.

```text
$ pyrover classes --format text
ROVER                        fiscus1997
SCTKROVER                    sctk_rover
MinRiskROVER                 original
CrowdKitROVER                pavlichenko2021
SplitMergeROVER              original
LVROVER                      stuner2017
StarROVER                    shamir_lec05
IterativeROVER               barton1987
POAROVER                     lee2002
PriorityROVER                kheang2015
ConfusionNetworkCombination  hoffmeister2006
MaxPosteriorCombination      original
MBRDecoding                  xu2011
LabelROVER                   vanhalteren2001
CharROVER                    wemhoener2013
ISRIVote                     rice1996
CharVote                     preiss2022
TwoLevelROVER                correia2022
ConsensusMT                  rosti2007
MultiSkeletonMT              matusov2006
MajoritySelect               wang2022
WeightedSumSelect            wang2022
WeightedAverageSelect        wang2022
MBRSelect                    xu2011
HybridSelect                 original
```

```text
$ pyrover classes --format ctm
ROVER                        fiscus1997
SCTKROVER                    sctk_rover
MinRiskROVER                 original
CrowdKitROVER                pavlichenko2021
SplitMergeROVER              original
LVROVER                      stuner2017
StarROVER                    shamir_lec05
IterativeROVER               barton1987
POAROVER                     lee2002
TimeROVER                    sctk_time_distance
AvgConfidenceROVER           fiscus1997
MaxConfidenceROVER           fiscus1997
PriorityROVER                kheang2015
FrameROVER                   hoffmeister2006
ConfusionNetworkCombination  hoffmeister2006
MaxPosteriorCombination      original
MBRDecoding                  xu2011
LabelROVER                   vanhalteren2001
TwoLevelROVER                correia2022
ConsensusMT                  rosti2007
MultiSkeletonMT              matusov2006
MajoritySelect               wang2022
WeightedSumSelect            wang2022
WeightedAverageSelect        wang2022
MBRSelect                    xu2011
ConfidenceSelect             preiss2022
HybridSelect                 original
```

Notes on the classes of the lists:

- `LabelROVER` is the majority vote. Its weighted subclasses need a fit, so only `tune` runs them.
- For `LabelROVER`, each system must have every item, and the items must have the same number of words in every system.
- `LabelROVER`, `MajoritySelect` and `CharVote` take no `--weights`. `WeightedSumSelect` is the majority vote with weights.

An error for a refused class names its needs and lists the accepted classes. The error for a class name that does not exist names the closest class, when one is close.

---
[← Add a part](extend.md) · [Home](index.md) · [Readers and joins →](io.md)
