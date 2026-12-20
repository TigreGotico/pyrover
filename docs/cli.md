# Command line

The `pyrover` command combines the outputs of several systems that are in files. It needs no Python code. It uses only the standard library. `python -m pyrover` does the same as `pyrover`.

```text
pyrover combine FILE FILE... [--class CLASS] [--weights W,W,...] [--names N,N,...] [--format F] [--output PATH]
pyrover score REF HYP [--format F] [--lower] [--per-item]
pyrover inspect FILE FILE... --item KEY [--class CLASS] [--names N,N,...] [--format F]
pyrover diagnose FILE FILE... [--ref REF] [--names N,N,...] [--format F]
pyrover classes
pyrover --version
```

`pyrover --version` prints `pyrover` and the version of the package.

An error in a file or in an option prints one line, `pyrover: error: ...`, on the standard error. The exit code is 2. A run with no error has exit code 0.

## Formats

`--format` tells how to read the files. The default is `text`. Every file of one run has the same format.

| Format | One file holds | Items | Missing item |
| :--- | :--- | :--- | :--- |
| `text` | one item on each line | the line number, from 1 | Every file needs the same number of lines. A different number is an error that names the files and their counts. |
| `segments` | the tab form of `read_segments` | the keys `(name, start)` of all files, sorted | The system has an empty output for that key. |
| `ctm` | the CTM form of `read_ctm` | the pairs (waveform, channel) of all files, sorted | The system has an empty output for that item. |

The name of a system is the stem of its file. `--names a,b,c` sets the names. It needs one name for each file. The names must differ, and none is empty.

A key to name one item, for `inspect`, is the line number for `text`, `name@start` for `segments` (for example `kitchen@0.5`), and `waveform:channel` for `ctm`. The same keys label the rows of `score --per-item`.

## combine

`pyrover combine FILE FILE...` combines each item with a class, and writes the outputs in the format of the input. It writes to the standard output, or to `--output PATH`.

- `--class` is the name of the class. The default is `ROVER`. `pyrover classes` lists the accepted names. A class is accepted when it builds with no argument and combines two short hypotheses with no `fit`. The test uses plain texts for `text` and `segments`, and tokens with times and confidences for `ctm`. A class that fails the test, such as `IROVER`, is an error. The message names the reason. See [classes](#classes) for the lists.
- `--weights` is one weight for each file, separated by commas. A weight is a finite number greater than 0. A count that is not the number of files is an error.
- `text`: one output line for each item, in order. A word is a part of the line between white space.
- `segments`: `name`, `start`, `end` and the text, separated by tabs. A word is a part of the text between spaces. The start is the start of the key. The end is the largest end of the systems that have the key. An item with an empty output keeps its row, with an empty text.
- `ctm`: the records of `write_ctm`. An item with an empty output has no record.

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

`pyrover score REF HYP` counts the edits of HYP against REF, summed over the items. Words are the parts of a text between spaces.

- `--lower` compares in lower case.
- `--per-item` prints one row for each item, and a last row with the total.
- An item of HYP that REF does not have is an error. An item of REF that HYP does not have is an empty output: all its words are deletions.
- The WER is a percentage with 2 decimals. A reference with no words and at least one inserted word has the WER `inf`, as `pyrover.metrics.wer` does. A reference and a hypothesis with no words have 0.00.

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

## inspect

`pyrover inspect FILE FILE... --item KEY` prints the network of one item (`Network.pretty`), then one line for each slot: the winner (`*` for a null), its score and its flags (`-` for none). The class must make a network, so a class of selection, such as `MBRSelect`, is an error.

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

`pyrover diagnose FILE FILE...` needs 2 files or more. It prints the `agreement` of each pair of systems: the matched words, the words of each system, and the agreement. See [Diagnostics](diagnostics.md).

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

## classes

`pyrover classes [--format F]` prints the accepted class names for `combine`, each with its source key in [Sources](sources.md). The list depends on the format, because some classes need confidences or times in the input.

For `text` and `segments`:

```text
$ pyrover classes
ROVER                        fiscus1997
SCTKROVER                    sctk_rover
MinRiskROVER                 original
CrowdKitROVER                pavlichenko2021
SplitMergeROVER              original
LVROVER                      stuner2017
ConfusionNetworkCombination  hoffmeister2006
LabelROVER                   vanhalteren2001
MBRSelect                    xu2011
MajoritySelect               wang2022
HybridSelect                 original
```

For `ctm`, the list adds `AvgConfidenceROVER`, `MaxConfidenceROVER`, `TimeROVER` and `ConfidenceSelect`. They need a confidence on each token, or times. A CTM file with no confidence column makes the confidence classes fail with an error.

```text
$ pyrover classes --format ctm
ROVER                        fiscus1997
AvgConfidenceROVER           fiscus1997
MaxConfidenceROVER           fiscus1997
SCTKROVER                    sctk_rover
TimeROVER                    sctk_time_distance
MinRiskROVER                 original
CrowdKitROVER                pavlichenko2021
SplitMergeROVER              original
LVROVER                      stuner2017
ConfusionNetworkCombination  hoffmeister2006
LabelROVER                   vanhalteren2001
MBRSelect                    xu2011
ConfidenceSelect             original
MajoritySelect               wang2022
HybridSelect                 original
```

`LabelROVER` takes the `majority` scheme there. Each system must have every item, and the items must have the same number of words in every system. `LabelROVER` takes no `--weights`. The classes with a fit (`BayesROVER`, `IROVER`), a required argument (`WeightedROVER`, `LMROVER`) or a reference (`OracleROVER`) need Python code.
