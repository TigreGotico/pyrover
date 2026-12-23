# CharVote

`CharVote` votes on each character position of the texts. There is no alignment: position i of one text votes with position i of every other text. Each source has one vote.

## Algorithm

Preiß (2022), section 4.3.3, printed p. 15: "In the implementation, all predictions are first brought to the same length by appending spaces. Now for each position i it is checked which letter was predicted the most. This letter is then at position i of the output. Therefore a voting takes place for each position of the character level. Finally, the excess blanks are truncated."

In plain text:

```
n        = the length of the longest text
text'(W) = text(W), with blanks at the end up to length n
out[i]   = the character that most sources have at position i of text'
output   = out without the blanks at its end
```

A blank that fills a short text and a space of a text are the same character. A character is one Unicode code point.

### Ties

The thesis (p. 15) says of a tie: "the first found maximum is then chosen as the output. This is also the case for the other methods." pyrover searches in the order of the caller, so a tie goes to the character of the first source among the tied ones.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `normalizer` | `None` | A function from a `Token` to a `Token`. It gets one character at a time. |

The class sets its own tokenizer and detokenizer: giving one raises `ValueError`. It takes no `weights`: "each source has one vote". The weight of a `Hypothesis` has no effect. For votes with points, use [WeightedCharVote](WeightedCharVote.md).

A `Hypothesis` of words gives the characters of its words, with one blank between two words. The output has no confidences and no times.

## Result

A `Selection` with `index` `None` and `scores` `()`, because the vote makes the output. `score` is the share of the votes that the winners have, over all positions. It is 1.0 when all texts are equal.

## Example

```python
from pyrover import CharVote

print(CharVote()(["118", "116", "716"]))           # 116
print(CharVote()(["cot", "cap", "bat"]))           # cat
print(CharVote()(["the road", "he road", "th road"]))
```

```text
116
cat
th road
```

In the second line, no source has the output. In the third line, a missing character moves all the later ones to another position.

## Measurement

On the six Italian speech sets of the [benchmark](../benchmark.md), the development part chooses the number of sources. WER in percent on the test part, differences in points.

| Set | Sources | WER | Sources of `ROVER()` | `ROVER()` WER | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 17 | 3 | 4.23 | 13 | 3.19 | +1.05 [+0.91, +1.19] |
| FLEURS | 3 | 2.81 | 5 | 1.53 | +1.28 [+0.77, +1.84] |
| MINDS-14 | 3 | 17.24 | 3 | 10.15 | +7.09 [+5.46, +8.76] |
| MLS | 3 | 13.65 | 9 | 8.97 | +4.68 [+2.60, +7.10] |
| mTEDx | 3 | 11.62 | 3 | 9.05 | +2.57 [+0.94, +3.83] |
| VoxPopuli | 3 | 27.91 | 3 | 15.43 | +12.48 [+10.39, +14.73] |

The intervals of MLS and mTEDx are weak: their test parts have 5 speakers and 4 talks.

On CrowdSpeech, each recording has the answers of seven workers. The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other. The group of an interval is a block of 100 consecutive recording numbers, not a speaker. The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `CharVote` | exploratory | default | 42.35 | 51.85 | 47.09 [44.73, 49.40] | +37.64 [+35.97, +39.25] |

The class has more errors than `ROVER()` on every set, with every interval above 0: from +1.05 points on Common Voice to +12.48 on VoxPopuli, and +37.64 on crowd transcripts. These comparisons are exploratory. Do not use it for sentences.

## Limits

- The thesis compares its methods on two sets of handwriting, and concludes (printed p. 36): "it became clear that Partitioning, Charvote, WeightedCharVote and AvgProb do not bring any recommendable added value".
- One missing or added character moves the rest of a text. [CharROVER](CharROVER.md) aligns the characters first, and gives "the road" in the last line of the example.
- A letter with a combining mark can be one code point (NFC) or two (NFD). Texts in the two forms do not have the same positions. Bring all texts to one form first, for example with `unicodedata.normalize("NFC", text)`. A `normalizer` cannot do it, because it gets one character at a time.

## Source

Key `preiss2022`: Preiß 2022, section 4.3.3, printed p. 15 (PDF p. 29), and section 6.2.4, printed p. 36 (PDF p. 50). See [sources](../sources.md).
