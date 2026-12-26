# Grapheme-to-phoneme combination

**In short.** A grapheme-to-phoneme (g2p) program turns a written word into the sounds that you say. If you have several such programs, pyrover can combine their sounds into one answer. This page is for people who build speech software.

New to this? Read [Letters, labels, answers and speakers](../guide/other-data.md) first.

## Example

```python
from pyrover import ROVER

print(ROVER()(["tʃ a w", "tʃ a", "dʒ a w"]))   # tʃ a w
```

Three programs give the sounds of one word, with a space between sounds. Each sound is voted on.

## Common tasks

- Say which sounds are close to each other: [Alignment](#alignment).
- Let the vote use the same closeness: [The vote by the same distance](#the-vote-by-the-same-distance).
- See what was measured: [Measurement](#measurement).

## How it works

Several systems can give different sounds (phones) for one word. `ROVER` with `DistanceCost` aligns the phone strings and votes on each phone. With `MinRiskVoter`, the vote can use the phone distance too.

## Tokens

A token is one phone. The caller splits the phone string. `ROVER` splits text on white space, so space-separated phones need no code:

```python
"tʃ a w".split()  # ['tʃ', 'a', 'w']
```

A phone of two characters, such as `tʃ`, is one token. Give each system as a string of phones with spaces, or as a list of phones to `Hypothesis.of` when another splitter makes the phones.

## Alignment

`ZeroOne`, the default cost, treats all unequal phones as equal: /b/ against /p/ costs the same as /b/ against /t/. When the alignment has a tie, this can pair /b/ with the wrong phone. `DistanceCost` makes the cost of a pair the phone distance times `scale`, so a close phone pairs first.

```python no-run: phone_distance is the reader's function
from pyrover import ROVER, DistanceCost

ROVER(cost=DistanceCost(phone_distance))
```

`phone_distance(a, b)` is any function from two phones to a number from 0 to 1. A value outside that range raises `ValueError`.

### A distance from the library orthography2ipa

The function `orthography2ipa.distance.segment_distance` of [orthography2ipa](https://pypi.org/project/orthography2ipa/) is one such function. Its docstring says: it returns the phonetic distance of two IPA segments, normalised to 0.0 to 1.0.

- The feature distance weighs the major-class features (syllabic, sonorant, consonantal) more than the minor ones (strident, distributed, long).
- A vowel against a consonant always returns 1.0.
- With `strict=True`, a segment of unknown features raises `ValueError`. The default degrades gracefully.

The same function goes to the cost of the alignment and to the voter. For "no phone" against a phone, it returns 1.0.

pyrover does not depend on that library, so the docs test does not run this block:

```python no-run: needs orthography2ipa
from orthography2ipa.distance import segment_distance
from pyrover import ROVER, DistanceCost
from pyrover.voting import MinRiskVoter

rover = ROVER(cost=DistanceCost(segment_distance), voter=MinRiskVoter(distance=segment_distance))
print(rover(["tʃ a w", "tʃ a", "dʒ a w"]))
```

## Example with an invented feature table

The table has four consonants. Each has a voice value and a place value. The distance of two consonants is half the voice difference plus half the place difference. A vowel is 1.0 from every consonant.

```python
from pyrover import ROVER, DistanceCost, Hypothesis, ProgressiveAligner

FEATURES = {"p": (0, 0), "b": (1, 0), "t": (0, 1), "d": (1, 1)}  # (voice, place)


def phone_distance(a, b):
    if a == b:
        return 0.0
    if a not in FEATURES or b not in FEATURES:
        return 1.0
    return 0.5 * abs(FEATURES[a][0] - FEATURES[b][0]) + 0.5 * abs(FEATURES[a][1] - FEATURES[b][1])


systems = ["p t a", "b a", "b a"]
for cost in (None, DistanceCost(phone_distance)):
    print(ProgressiveAligner(cost=cost).build([Hypothesis.of(s) for s in systems]).pretty())
    print("--")
print(ROVER(cost=DistanceCost(phone_distance))(systems))
```

```text
p t a
* b a
* b a
--
p t a
b * a
b * a
--
b a
```

Each line is one system, and `*` is no phone. The first system has three phones, and the other two have two.

- With `ZeroOne`, "b a" aligns against "p t a" in two ways of equal cost 2. The pair move wins the tie, so /b/ shares a slot with /t/ and /p/ is deleted.
- With `DistanceCost` and `scale=2.0`, /b/ shares a slot with /p/, and /t/ is deleted.

The second result comes from these costs: /b/ against /p/ costs 2 * 0.5 = 1, and /b/ against /t/ costs 2 * 1.0 = 2. The path that pairs /b/ with /p/ costs 1 + 1 + 0 = 2, and the other path costs 1 + 2 + 0 = 3.

Both alignments give the output "b a" here. The slots differ, and so do the votes in other cases.

## The vote by the same distance

The alignment only says which phones share a slot. The vote of `ROVER` then counts equal phones, and all unequal phones are equal to it. `MinRiskVoter` votes by risk: the candidate with the lowest expected distance to the other candidates of the slot wins. Give it the same function:

```python
from pyrover.voting import MinRiskVoter

systems = ["p a", "b a", "d a"]
cost = DistanceCost(phone_distance)
print(ROVER(cost=cost)(systems))
print(ROVER(cost=cost, voter=MinRiskVoter(distance=phone_distance))(systems))
```

```text
p a
b a
```

This is the full recipe: `ROVER(cost=DistanceCost(phone_distance), voter=MinRiskVoter(distance=phone_distance))`.

In the first slot, each of /p/, /b/ and /d/ has one vote. The majority vote has a tie, and the first system wins it.

The vote by risk looks at the distances: 0.5 for /p/ and /b/, 0.5 for /b/ and /d/, and 1.0 for /p/ and /d/. With the default `mbr=0.5`, each other candidate adds 0.5 + 0.5 x distance to the risk, times its votes:

- risk of /p/ = 0.75 + 1.00 = 1.75
- risk of /b/ = 0.75 + 0.75 = 1.50, the lowest
- risk of /d/ = 1.00 + 0.75 = 1.75

The vote by risk writes only a phone that a system wrote in that slot.

The choice is worse when most of the votes are for the two phones at the ends and one of them is right: the phone in the middle can still win. Here two of the three systems did not write /b/, and if the first system is right, the output is wrong.

### Exact rules of the vote by risk

For "no phone", the voter gives an empty string to the distance. The function above returns 1.0 for it. The votes of "no phone" count times `null_penalty`, which is 0.8 by default.

When two risks are equal, the candidate with more of these votes wins, then the longer phone, then the first by code point. The order of the systems does not count. To give such a tie to the first system, give `tie_break=("score", "vote_weight", "order")`:

```python
systems = ["p a", "d a"]
first = MinRiskVoter(distance=phone_distance, tie_break=("score", "vote_weight", "order"))
print(ROVER(cost=cost)(systems))
print(ROVER(cost=cost, voter=MinRiskVoter(distance=phone_distance))(systems))
print(ROVER(cost=cost, voter=first)(systems))
```

```text
p a
d a
p a
```

[MinRiskROVER](../algorithms/MinRiskROVER.md) is not the class for this recipe. It sets its own voter, which compares the characters of the phones, and it takes no distance. It is original to pyrover and is not the method of a paper. The vote by risk is not measured on phones.

## Some systems are better than others

Do you know which of your systems are the best? [PriorityROVER](../algorithms/PriorityROVER.md) comes from a paper on G2P. When the best systems agree on a phone, it wins. In the other slots, all systems vote. Put the best systems first:

```python
from pyrover import PriorityROVER

systems = ["b a t", "b a t", "p a t", "p a t", "p a t"]
print(ROVER(cost=cost)(systems))
print(PriorityROVER(best=2, cost=cost)(systems))
```

```text
p a t
b a t
```

It takes the same `cost` as `ROVER`. The paper uses a cost from the features of the phones too.

## Measurement

On simulated data, `DistanceCost` gives a lower phone error rate (PER) than `ROVER()`, and the gain is clear in 3 of 5 seeds. The script is `bench/g2p.py`.

### The simulated data

The data are 200 invented words of 3 to 8 phones. The invented inventory has 25 phones: 16 consonants with a voice, a manner and a place, and 9 vowels with a height and a backness. The feature distance is the weighted sum of the feature differences, and a vowel is 1.0 from a consonant.

The sources are 5 simulated systems. A system makes these errors:

| Error | Rate |
| :--- | ---: |
| It deletes a phone. | 3 % |
| It replaces a phone with a phone at distance 0.3 or less, chosen at random. | 12 % |
| It inserts a random phone. | 3 % |

The limit 0.3 is a choice of the script. Each seed makes new words and new systems.

### The result

The table gives the PER and the paired bootstrap against `ROVER()`. `delta` is the PER of the cost minus the PER of `ROVER()`. The bootstrap has B = 2000 and 0.025 in each tail, which is a two-sided 95 % interval.

![DistanceCost has a lower phone error rate than ROVER() in all 5 seeds, by 0.19 to 1.02 points. The 95 % interval is below 0 in 3 of them.](../img/g2p.png)

`docs/img/plot_results.py` makes this figure from `docs/data/g2p.json`.

| Seed | `ROVER()` | `CharCost` | `DistanceCost` | `delta` of `DistanceCost` | Interval |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 0.0195 | 0.0213 | 0.0148 | -0.0046 | [-0.0091, -0.0009] |
| 1 | 0.0223 | 0.0214 | 0.0121 | -0.0102 | [-0.0172, -0.0045] |
| 2 | 0.0136 | 0.0154 | 0.0054 | -0.0082 | [-0.0135, -0.0036] |
| 3 | 0.0186 | 0.0241 | 0.0139 | -0.0046 | [-0.0095, +0.0000] |
| 4 | 0.0140 | 0.0206 | 0.0122 | -0.0019 | [-0.0065, +0.0028] |

**`DistanceCost` gives a lower PER than `ROVER()` in all 5 seeds.** The interval excludes 0 in seeds 0, 1 and 2. In seed 3 the upper end is exactly 0, and in seed 4 the interval holds 0. So the gain is clear in 3 of 5 seeds and not proven in the other 2.

**`CharCost` is not better than `ROVER()`.** Its delta is positive in seeds 0, 2, 3 and 4. Its interval excludes 0 in seed 4 only (in seed 3 the lower end is exactly 0). For single-character phones the spelling distance is 0 or 1, and `CharCost` has no phone knowledge.

**The data are simulated.** The gain depends on the share of close substitutions: the systems here replace phones only with close phones.

## Source

The distance cost is pyrover's own. It has no source. The class `PriorityROVER` follows `kheang2015`. See [sources](../sources.md).

---
[← OCR](ocr.md) · [Home](../index.md) · [Language model samples →](llm.md)
