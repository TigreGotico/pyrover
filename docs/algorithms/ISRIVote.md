# ISRIVote

**In short.** This class is for text read from pictures of pages (OCR). It compares the readings letter by letter, and where they differ, the letters are voted on one at a time. It follows a program of a university lab (ISRI).

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

Three sources. Each has one wrong character, in another place. No source has the word:

```python
from pyrover import ISRIVote

sources = ["it was wxnderful", "it was wonderfal", "it was wondertul"]
print(ISRIVote()(sources))
```

```text
it was wonderful
```

Plain `ROVER` takes the first source here. [CharROVER](CharROVER.md) also gives "it was wonderful".

## When to use it

- Use it when you want the vote of the ISRI `vote` program. It helps when the sources make independent character errors, and the errors of two sources are rarely in the same place.
- Do not use it when sources share an error: it can hurt. The simulation of [CharROVER](CharROVER.md#when-it-helps) measures both cases for the two classes.
- Do not use it as your first choice for characters (use [`CharROVER`](CharROVER.md)): in a simulation with independent errors it made more errors.

**Label: alternative.** Higher error (simulation): In a simulation with independent errors, `ISRIVote` had more character errors than `CharROVER`, by +0.024 [+0.009, +0.039] points on single words and +0.033 [+0.018, +0.049] on lines. With shared errors no difference is shown ([run on simulated data](../algorithms/ISRIVote.md#run-on-simulated-data)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `reject` | `None` | One character that gives no vote, compared with the character that the source wrote and not with a key. The ISRI tools use `~` (user guide, section 1.2). |
| `suspect` | `None` | The marker in front of a suspect character of a source, one character other than `reject`. The ISRI tools use `^`. |
| `suspect_weight` | 1.0 | The fraction of a vote of a suspect character, from 0 to 1. Another value than 1 needs `suspect`. |
| `suspect_limit` | `None` | From 0 to 1. A character of the output with no more than this share of the votes gets the flag `suspect`. |
| `nearest` | `None` | How many texts vote, an integer of at least 1. `None` lets all vote. The ISRI program has 3. |
| `word_conf` | `True` | A character takes the confidence of its word. |

Other keyword arguments go to `ROVER`, for example `order`, `cost`, `aligner`, `policies` and `weights`. `ISRIVote` sets `tokenizer`, `detokenizer` and `voter` itself.

| Error | When |
| :--- | :--- |
| `TypeError` | You give `tokenizer`, `detokenizer`, `voter` or `gaps`. |
| `ValueError` | A `reject` or a `suspect` is not one character, or one character is in both. |

`TimeCost` needs characters with [their own times](CharROVER.md#times).

## Characters

`ISRIVote` is the region vote of the ISRI `vote` program, for OCR text. The tokens are the characters of the sources, the space included. The sources are aligned, and inside each region of disagreement they vote round by round from the left.

The vote follows `place_vote`, `winner` and `perform_vote` in the ISRI `vote` program (`isri_vote`, lines 246 to 307). Rice and Nartker (1996, section 2.8) describe it as: "The input files are first aligned so that agreements and disagreements among the page readers are evident. Then a majority vote is taken to resolve the disagreements."

The sources become characters as in [CharROVER](CharROVER.md#characters). With `word_conf=True`, a character of a word takes the `conf` of its word. Hieronymus et al. (2009) write: "The confidence score of each word is assigned to each character it contains."

The vote counts source weights, so the confidences do not change the winner. They stay on the output tokens.

## Regions

A region is a part of the text where the sources differ. The vote handles each region alone.

The regions of pyrover come from the aligned network:

- An agreement [slot](../concepts.md#glossary) is a slot where every source has the same non-null token. Its token is the output.
- A disagreement region is the run of slots between two agreement slots (or the ends of the text).

The text of a source in a region is the concatenation of its tokens in the slots of the region.

These regions are a choice of pyrover. The ISRI tool finds its synchronisation regions with its own `synchronize` step, and that step is not in the source file that was read.

## Rounds

Inside a disagreement region, the vote goes round by round from the left:

1. Each source gives the next character of its text of the region, or "no character" (the [null](../concepts.md#glossary) candidate) when its text is exhausted.
2. A reject character gives no vote.
3. The candidate with the most votes wins. A tie goes to the candidate that the first source in merge order placed.
4. When the null candidate wins, the region ends. The characters that remain in the longer texts are cut.

A source keeps its place in its own text. Thus the vote is left-aligned inside the region and does not follow the slots of the network. The same region can give another output than [CharROVER](CharROVER.md).

The votes use the source weights. ISRI counts 1 for each vote (or `suspect_weight` for a suspect character). See [suspect characters](#suspect-characters), and [the nearest texts](#the-nearest-texts) for the choice of the voters, `-O`.

With `reject` set, a source that gives the reject character in a round gives no vote. When every source gives the reject character in one round, the output is the reject character, as `winner()` does when `num_candidates` is 0.

## Suspect characters

An OCR program can mark a character that it is not sure of. The user guide (section 1.2, p. 1) says: "A circumflex (^) is interpreted as a suspect marker and serves to mark the following character as suspect. For example, in Ne^vada, the v is marked as suspect."

Two options of the ISRI program read or write such marks (section 2.8, p. 15):

- `-w`: "indicates the fraction of a vote that each input character receives if it is marked as suspect". Here it is `suspect_weight`, with the marker in `suspect`.
- `-s`: "An output character is marked as suspect if it receives no more than the fraction of votes specified". Here it is `suspect_limit`.

The base of that fraction is "the possible number of votes", which is the summed weight of the sources. The share of the winner is `Decision.agreement`.

With `suspect` set, the markers leave the text before the alignment. The character after a marker votes with the weight of its source times `suspect_weight`. This rule also applies where all sources agree. The winner does not change there, but its share does.

### Rare cases

The guide does not say what these cases do, so the rules are pyrover's:

- A marker with no character after it is dropped.
- The markers are read after the `normalizer`.
- A reject character of the output has no flag, as in the ISRI program (`isri_vote`, line 278).
- The output has no markers. A decision under the limit has the flag `suspect`, and a policy that replaces the character removes it. The second example shows how to write the markers.

### Examples with suspect characters

The votes are floats. With int weights and a `Fraction` as `suspect_weight`, ties are exact.

Two sources of three mark their "v", and the third reads "w". With a full vote for each, "v" wins. With a third of a vote, "v" has 2/3 of a vote and "w" has 1:

```python
from fractions import Fraction
from pyrover import ISRIVote

sources = ["Ne^vada", "Ne^vada", "Newada"]
print(ISRIVote(suspect="^")(sources))
print(ISRIVote(suspect="^", suspect_weight=Fraction(1, 3))(sources))
```

```text
Nevada
Newada
```

The "w" has one of the three possible votes, so the limit 1/3 marks it:

```python
vote = ISRIVote(suspect="^", suspect_weight=Fraction(1, 3), suspect_limit=Fraction(1, 3))
result = vote.combine(sources)
print("".join("^" * ("suspect" in d.flags) + t.value for d in result.decisions for t in d.tokens))
```

```text
Ne^wada
```

## The nearest texts

With many texts, bad ones can win a vote. `nearest=3` lets only the three most typical texts vote.

This is the option `-O` of the ISRI program. The user guide says only that it "enables some important optimizations and should be specified to get the best results" (section 2.8, p. 15). It does not state the rule or the number of texts. The program does (`isri_vote`, lines 130 to 243):

1. In each text, count each pair of neighbouring characters. The suspect markers are not counted.
2. For each pair, take the median of its counts over all texts. A pair with a reject character has the median 0. With an even number of texts, the median is the mean of the two middle counts.
3. The distance of a text is the sum over the pairs of the difference between its count and the median.
4. Sort the texts by distance. Equal distances keep the order of the caller.
5. Only the first three texts are aligned, the nearest first, and only they vote. The nearest text wins a tie.

### Rules of `nearest`

- The program has the fixed number 3, and `nearest` takes any number from 1.
- When there are no more texts than that, all of them vote, and only the order changes.
- For `suspect_limit`, the possible votes are those of the voting texts.
- The weights of the sources have no part in the distance. This rule is pyrover's: the program has no weights.

`Result.network` holds the voting texts in the order of their distance, and `Result.dropped` holds the others in the order of the caller. The order of the distance is also the merge order. With `order=` or an aligner that sets its own order, that order decides the ties.

### Example with five texts

Two of these five texts are bad, but they start like the first one. So "1" has three votes of five:

```python
texts = ["1bcd", "1xxxx", "2bcd", "1yyyy", "2bcd"]
print(ISRIVote()(texts)[0])
print(ISRIVote(nearest=3)(texts))
```

```text
1
2bcd
```

The pairs "bc" and "cd" have the median 1, and each other pair has 0. The distance of the three good texts is 1, and that of the two bad ones is 6.

No run of pyrover measures `nearest` or the suspect options.

## Decisions

Each output character is one `Decision`, and `Decision.cells` maps it to the characters that the sources gave in that round.

`ISRIVote` builds its own network. `Result.network` holds the agreement slots of the aligned network and one slot for each round of each region. A slot of a round holds, for each source, the token of that round, or no token.

- The `candidates` of a round are the characters that voted, and the null candidate when a source has no character. The winner is first. Candidates with equal votes stay in the order of first placement.
- A reject character is a cell of its source but is not a candidate. When every source rejected, the one candidate is the reject character.
- The round where the null candidate wins is a null decision. The later rounds of the region are not in the network.
- `Decision.index` is the index in the new network. The policies work on the new network.

`ISRIVote` sets its own voter (`pyrover.voting.FrequencyVoter`). It takes no `voter`, and it takes no `gaps`.

## Output that no source has

Each output character is a character that a source proposed in that round. The output string can still be a string that no source wrote, because the rounds take characters from different sources.

## A longer example

The same regions can give another output than `CharROVER`. Take the sources of the code below. In the network, the second slot holds `p` of the first source alone, and the third slot holds `q`, `q` and `r`.

- **The aligned vote** gives the null candidate (2 votes) in slot 2 and `q` in slot 3.
- **The region vote** has the texts `pq`, `q` and `r`. In round 0, `p`, `q` and `r` tie and the first source wins. In round 1, two sources have no character, so the null candidate wins and the region ends.

```python
from pyrover import CharROVER

sources = ["apqz", "aqz", "arz"]
print(CharROVER()(sources))
print(ISRIVote()(sources))
```

```text
aqz
apz
```

The null candidate cuts the longer text. The weights change the votes:

```python
sources = ["aBz", "aCz", "aDEFz"]
print(ISRIVote()(sources))
print(ISRIVote()(sources, [1, 1, 3]))
```

In the first vote, `B`, `C` and `D` tie in round 0 and `B` wins. In round 1, the null candidate has 2 votes against 1 for `E`, so the region ends. With the weight 3 for the third source, `D`, `E` and `F` win their rounds.

```text
aBz
aDEFz
```

## Run on simulated data

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

The comparator is `ROVER` with a character tokenizer. For text strings, it gives the output of [CharROVER](CharROVER.md).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data favours the classes that align, such as `CharROVER`.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `ISRIVote` | character error rate | 0.77 [0.72, 0.81] | +0.024 [+0.009, +0.039] to `ROVER` | -4.114 [-4.305, -3.953] |
| single words, independent errors | `ROVER` | character error rate | 0.74 [0.70, 0.79] | - | -4.138 [-4.331, -3.977] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `ISRIVote` | character error rate | 1.50 [1.44, 1.57] | +0.008 [-0.011, +0.028] to `ROVER` | -3.270 [-3.333, -3.207] |
| single words, shared confusion | `ROVER` | character error rate | 1.49 [1.43, 1.56] | - | -3.277 [-3.341, -3.211] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |
| lines, independent errors | `ISRIVote` | character error rate | 0.66 [0.62, 0.70] | +0.033 [+0.018, +0.049] to `ROVER` | -3.647 [-3.714, -3.581] |
| lines, independent errors | `ROVER` | character error rate | 0.63 [0.59, 0.66] | - | -3.680 [-3.756, -3.606] |
| lines, independent errors | best source | character error rate | 4.31 [4.23, 4.38] | +3.680 [+3.606, +3.756] to `ROVER` | - |
| lines, shared confusion | `ISRIVote` | character error rate | 1.25 [1.19, 1.31] | +0.002 [-0.013, +0.018] to `ROVER` | -3.017 [-3.148, -2.898] |
| lines, shared confusion | `ROVER` | character error rate | 1.25 [1.19, 1.31] | - | -3.019 [-3.149, -2.902] |
| lines, shared confusion | best source | character error rate | 4.27 [4.14, 4.41] | +3.019 [+2.902, +3.149] to `ROVER` | - |

A second simulation gave `ISRIVote` a higher mean word error rate than `CharROVER` in all five seeds with independent errors, and a lower one with shared errors. It has no interval between them ([when it helps](CharROVER.md#when-it-helps)).

## Source

Keys `rice1996` and `isri_vote` (the region vote, the suspect characters and the nearest texts), and `hieronymus2009` (the confidence of a word for its characters). See [sources](../sources.md).

---
[← CharROVER](CharROVER.md) · [Home](../index.md) · [CharVote →](CharVote.md)
