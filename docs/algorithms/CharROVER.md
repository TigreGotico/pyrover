# CharROVER

**In short.** `CharROVER` takes several versions of a text and votes letter by letter, not word by word. So it can write a word correctly even when no version has it right.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

Three sources. Each has one wrong character, in another place. No source has the word:

```python
from pyrover import CharROVER, ROVER

sources = ["it was wxnderful", "it was wonderfal", "it was wondertul"]
print(ROVER()(sources))      # it was wxnderful
print(CharROVER()(sources))  # it was wonderful
```

Plain `ROVER` sees three different words and takes the first one. `CharROVER` takes the majority letter at each place and gets `wonderful`, which no source wrote.

## When to use it

- Use it when the sources make separate spelling mistakes, as different OCR engines can.
- Do not use it when the sources often share the same mistake (use [ROVER](ROVER.md)).
- Do not use it when the sources are speech transcripts from crowd workers: the class had more word errors than `ROVER` there.

**Label: recommended.** In a simulation, `CharROVER` had 3.0 to 4.1 points fewer character errors than the best source in four settings (exploratory) ([simulated data](../algorithms/CharROVER.md#run-on-simulated-data)). On crowd speech transcripts, it had 1.16 to 2.53 points more word errors than `ROVER()` on all four splits (exploratory) ([crowd answers](../domains/crowd.md#results)). In a simulation, `CharVote` had higher error than it ([CharVote](../algorithms/CharVote.md#run-on-simulated-data)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A token here is one character. A slot is one position after the texts are lined up, and the null is the answer that a position is empty. Other words are in the [glossary](../concepts.md#glossary).

`CharROVER` votes on characters. The tokens are the characters of the sources, the space included. A text that no source wrote can win, because each character is a decision. The output word can differ from every source.

This is the use for OCR: Wemhoener, Yalniz and Manmatha (2013) write that "it is not necessary for a word to be correct in any of the sequences".

The class is `ROVER` on character tokens: it aligns the characters, then votes in each slot. Any voter works. [ISRIVote](ISRIVote.md) is the region vote of the ISRI `vote` program on the same characters.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `word_conf` | `True` | A character takes the confidence of its word. |

Other keyword arguments go to `ROVER`, for example `voter`, `order`, `cost`, `policies` and `weights`. `CharROVER` sets `tokenizer` and `detokenizer` itself, and a value for them raises `TypeError`.

## Characters

A `str` source is split with `list`. The detokenizer is `"".join`. A source that is a list of `Token` objects or strings is taken as character tokens, as given.

A `Hypothesis` of word tokens becomes a `Hypothesis` of character tokens. The source name, the weight and the `meta` of the hypothesis stay. The characters get their values as follows:

| Part | Value |
| :--- | :--- |
| A character of a word | The `conf` of its word when `word_conf=True` (Hieronymus et al. 2009: "The confidence score of each word is assigned to each character it contains."). `None` when `word_conf=False`. The `start` and `end` of its word. |
| The space between two words | A choice of pyrover: the `conf` of the word before it (`None` when `word_conf=False`), and the `end` of the word before it as `start` and as `end`. |
| `Token.meta` | Not copied. |

The string form of the word value gives the characters.

### Times

A character of a word has the `start` and `end` of the word. They are not the times of the character, so `Token.own_times` is `False`, and a cost or a vote on times does not read them.

A source that is a list of `Token` objects gives the characters with their own times, and `TimeCost` reads them.

#### Costs that read times

- `CharROVER(cost=TimeCost())` raises `ValueError` for a `Hypothesis` of timed words, for example `source 1, token 0 ('d') is a character with only the times of its word`.
- `TimeCost(untimed=s)` takes these characters as tokens without times.

The same holds for `ISRIVote`, and for `FrameROVER` in a [HybridSelect](HybridSelect.md).

#### Where the mark stays and where it is lost

- A `normalizer` that changes the times does not make them the times of the character.
- An output token with times from such a character has `own_times=False` too. This includes a borrowed or an interpolated time and the mask of `Abstain`.
- A file does not hold this mark: do not read the characters back from a file for a cost on times.

## Vote

The aligner builds a network of characters. Each slot votes alone, as in [ROVER](ROVER.md).

With `order="centroid"`, the method is close to the pivot method of Wemhoener et al. (2013). It is not the same:

- Their method aligns each text with one pivot text (a centre-star alignment).
- The aligner of pyrover merges the sources one by one into the network (a progressive alignment).

A slot where the winner is the null candidate gives no character. A character that only one source has, for example an inserted character, loses to the null candidate when most of the other sources have no character in that slot.

## When it helps

It helps when the sources make independent character errors, and the errors of two sources are rarely in the same place. Then each character column has a correct majority even when no source has the whole word correct.

It can hurt when sources share an error. The character vote then keeps the shared character, and the null candidate removes characters that the word vote would keep. `TwoLevelROVER` limits the character vote to the slots that the word vote leaves open.

### A simulation of both cases

`bench/chars.py` runs a simulation and writes `docs/data/chars.json`. The generator is in `bench/chars.py`. Five sources write 150 lines of 5 words from a list of 36 words. "The best source" is the source with the lowest mean over the seeds.

- In "independent", each source changes each character alone (5 % substitution, 2 % deletion, 2 % insertion).
- In "shared", sources 0, 1 and 2 write the same wrong character in a quarter of the words, and each source adds light noise.

The mean word error and character error (in percent) over 5 seeds:

![With independent errors, every character vote has a word error rate of at most 1.73 %, against 10.21 % for ROVER. With shared errors, only TwoLevelROVER with contested="tie" has a lower word error rate than ROVER, 22.00 % against 23.36 %, and its 95 % interval is below 0 in 5 of 5 seeds.](../img/chars.png)

`docs/img/plot_results.py` makes this figure from `docs/data/chars.json`.

| System | Independent: word | Independent: char | Shared: word | Shared: char |
| :--- | ---: | ---: | ---: | ---: |
| The best source | 42.59 | 7.60 | 25.65 | 4.15 |
| `ROVER` | 10.21 | 1.80 | 23.36 | 3.56 |
| `CharROVER` | 1.12 | 0.17 | 24.51 | 3.55 |
| `ISRIVote` | 1.73 | 0.26 | 24.40 | 3.55 |

A paired bootstrap against `ROVER` (B = 2000, two-sided 95 %) gives this:

- **Independent errors.** It puts every interval of "independent" below 0, on both measures and on every seed.
- **Shared errors.** In "shared", the word error of `CharROVER` is above that of `ROVER` on every seed, with an interval above 0 on 3 of 5 seeds.
- **`ISRIVote` with shared errors.** The word error of `ISRIVote` is not below that of `ROVER` on any seed, with an interval above 0 on 2 of 5 seeds.

## Run on simulated data

The only run on real data is on crowd transcripts of speech, in [crowd answers](../domains/crowd.md#results). No run uses real OCR text.

The method of `bench/simulations.py` is in [Run on simulated data](CharVote.md#run-on-simulated-data).

On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not the size of a gain on real data.

All rows of this section are exploratory.

The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data favours the classes that align, such as `CharROVER`.

In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does.

| Data | System | Rate | Percent, 95 % interval | Difference in points to the comparator, 95 % interval | Difference to the best source, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| single words, independent errors | `CharROVER` | character error rate | 0.74 [0.70, 0.79] | +0.000 [+0.000, +0.000] to `ROVER` | -4.138 [-4.331, -3.977] |
| single words, independent errors | `ROVER` | character error rate | 0.74 [0.70, 0.79] | - | -4.138 [-4.331, -3.977] |
| single words, independent errors | best source | character error rate | 4.88 [4.71, 5.08] | +4.138 [+3.977, +4.331] to `ROVER` | - |
| single words, shared confusion | `CharROVER` | character error rate | 1.49 [1.43, 1.56] | +0.000 [+0.000, +0.000] to `ROVER` | -3.277 [-3.341, -3.211] |
| single words, shared confusion | `ROVER` | character error rate | 1.49 [1.43, 1.56] | - | -3.277 [-3.341, -3.211] |
| single words, shared confusion | best source | character error rate | 4.77 [4.68, 4.87] | +3.277 [+3.211, +3.341] to `ROVER` | - |
| lines, independent errors | `CharROVER` | character error rate | 0.63 [0.59, 0.66] | +0.000 [+0.000, +0.000] to `ROVER` | -3.680 [-3.756, -3.606] |
| lines, independent errors | `ROVER` | character error rate | 0.63 [0.59, 0.66] | - | -3.680 [-3.756, -3.606] |
| lines, independent errors | best source | character error rate | 4.31 [4.23, 4.38] | +3.680 [+3.606, +3.756] to `ROVER` | - |
| lines, shared confusion | `CharROVER` | character error rate | 1.25 [1.19, 1.31] | +0.000 [+0.000, +0.000] to `ROVER` | -3.019 [-3.149, -2.902] |
| lines, shared confusion | `ROVER` | character error rate | 1.25 [1.19, 1.31] | - | -3.019 [-3.149, -2.902] |
| lines, shared confusion | best source | character error rate | 4.27 [4.14, 4.41] | +3.019 [+2.902, +3.149] to `ROVER` | - |

## Source

Keys `wemhoener2013` (pivot alignment and a majority vote for each character) and `hieronymus2009` (the confidence of a word for its characters). See [sources](../sources.md).

---
[← MemoryBasedROVER](MemoryBasedROVER.md) · [Home](../index.md) · [ISRIVote →](ISRIVote.md)
