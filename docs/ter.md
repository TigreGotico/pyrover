# Translation edit rate

`ter(hypothesis, references)` counts the edits that change a hypothesis into the closest reference, and divides them by the average length of the references (Snover et al. 2006, `snover2006`). An edit is the insertion, deletion or substitution of one word, or the shift of a block of words. Snover et al. write: "All edits, including shifts of any number of words, by any distance, have equal cost." TER is the tool that [ConsensusMT](algorithms/ConsensusMT.md) uses to reorder translations. Punctuation marks are words, and a different case is an edit, unless `key` maps them to one value.

```python
from pyrover import ter

r = ter(
    "this week the saudis denied information published in the new york times",
    "saudi arabia denied this week information published in the american new york times",
)
print(r.edits, r.words, round(r.score, 4))  # 4 13.0 0.3077
print(r.shifts)  # (Shift(start=0, length=2, to=3),)
print(" ".join(r.shifted))
```

```text
4 13.0 0.3077
(Shift(start=0, length=2, to=3),)
the saudis denied this week information published in the new york times
```

This is the example of Snover et al. (printed page 225). The 4 edits are 1 shift ("this week" moves behind "denied"), 2 substitutions ("the saudis" for "saudi arabia") and 1 insertion ("american"). The score is 4/13.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `hypothesis` | | A `str` (split on white space), or a sequence of values. |
| `references` | | One reference or a list of references. With a `str` hypothesis: a `str` or a list of `str`. With another hypothesis: one sequence of values, or a list or tuple whose items are all lists or tuples, one for each reference. |
| `max_shift` | 10 | The longest block that moves. |
| `max_distance` | 50 | The largest `abs(to - start)` of a shift. |
| `key` | the value | Maps a value to the key that is compared. `shifted` keeps the original values. |

`max_shift` and `max_distance` must be integers of at least 0, else `ValueError`. The defaults are the defaults of the code of tercom (`MAX_SHIFT_SIZE` and `MAX_SHIFT_DIST` in `TerScorer.java`), not of the paper. A reference with tokens that are tuples is read as several references when every item of `references` is a tuple or a list. Use a list of references to avoid this.

## Result

`TER` is a frozen dataclass.

| Field | Meaning |
| :--- | :--- |
| `edits` | The shifts plus the final edit distance, against the closest reference. |
| `words` | The average length of all the references. |
| `score` | `edits / words`. For 0 words: `inf` when there are edits, else `0.0`. |
| `shifts` | A tuple of `Shift(start, length, to)`, in the order applied. `start` and `to` index the hypothesis as it was before that shift. |
| `shifted` | The hypothesis after all shifts, as the original values. |
| `reference` | The index of the closest reference. |

A shift moves `hyp[start:start + length]` so that it begins at position `to` of the hypothesis without that block.

## Algorithm

The paper gives a greedy search: "A greedy search is used to find the set of shifts, by repeatedly selecting the shift that most reduces the number of insertions, deletions and substitutions, until no more beneficial shifts remain." For each reference:

1. Compute the edit distance (insertions, deletions, substitutions, cost 1 each) by dynamic programming.
2. Find every shift that keeps the three constraints and the limits. Take the shift that reduces the distance most. Apply it when it reduces the distance by at least 1.
3. Repeat step 2 on the shifted hypothesis. Stop when no shift reduces the distance.
4. `edits` is the number of shifts plus the final distance.

A shift costs 1 edit. A shift that reduces the distance by exactly 1 has no net gain, but the paper takes it: "we still adopt the shift, because we find that the alignment is more correct subjectively and often results in slightly lower edit distance later on." For example `ter("b d d a", "d a d b")` has 2 edits. The first shift ("d a" to the front) reduces the distance from 3 to 2, and the second reaches 0. Without it, the edits would be 3.

With several references, the reference with the fewest edits wins ("the closest one counts"). A tie goes to the first reference.

### The constraints

The paper keeps the search small with three constraints:

1. "The shifted words must match the reference words in the destination position exactly."
2. "The word sequence of the hypothesis in the original position and the corresponding reference words must not exactly match."
3. "The word sequence of the reference that corresponds to the destination position must be misaligned before the shift."

pyrover reads them as follows. These readings are choices of pyrover.

- One optimal alignment of the hypothesis to the reference gives the status of each word. This is `alignment` of [Metrics](metrics.md): the lowest cost, then the most hits, then the pair, the deletion and the insertion in this order of preference from the end.
- A block is in place when its words are exact matches in that alignment, with reference words that are next to each other. Constraint 2 refuses a block that is in place.
- A reference stretch is matched when its words are exact matches of hypothesis words that are next to each other. Constraint 3 refuses a destination that is matched.
- Constraint 1 limits the destinations to the places where the reference has the block, word for word.

### The destination and the tie rule

The paper does not say where in the hypothesis the block goes. In pyrover, the destination for a block and a reference position `d` (where the reference has the block, word for word) is a position `to` in the hypothesis without the block. The cost of `to` is the edit distance of the words before `to` to the reference before `d`, plus that of the words after `to` to the reference after the block. Every `to` with the lowest cost is a candidate, within `abs(to - start) <= max_distance`.

The shift keeps constraint 1 after the move. The cost above is the lowest distance of a sentence in which the block is matched to `ref[d:d + length]`. pyrover keeps the candidate only when the distance of the shifted hypothesis equals that cost. Then an optimal alignment of the shifted hypothesis matches the block to those reference words. When the distance is lower, no such alignment is optimal, and the shift is refused although it can reduce the distance. For example `ter("a a b b b b b", "a b c a")` moves the single "a" behind "a b b" (5 edits). The block "a b" gives the same sentence, but its words do not match "a b" of the reference there, so that shift is refused.

Among the shifts that reduce the distance equally, pyrover takes the longest shift first (tercom tries longer shifts first, `TerScorer.java` line 332), then the smallest `start`, then the smallest `to`. This rule is a choice of pyrover. The paper does not define it.

### Cost

pyrover uses exact dynamic programming. The paper uses a beam search for the edit distance, to keep the cost linear in the length. The cost grows as the product of the two lengths, for each candidate shift. One call on a shuffled sentence of 100 words over 8 distinct words (51 edits, 40 shifts) took 3 s on the machine of [performance](performance.md). Sentences of 8 to 14 words take milliseconds.

The search compares integer keys, one for each distinct key of the call. It keeps the distance tables of the hypothesis from the front and from the back, and it computes only the words between the two ends of a shift again. It skips a shift whose best distance is not below the current distance, because the search never takes it. These steps do not change a result. `ConsensusMT` computes the TER of each ordered pair of sources once for each network.

## Source of the limits

The code of tercom (`jhclark_tercom_e413d07_TerScorer.java`, LGPL-2.1) limits a shift to 10 words (`MAX_SHIFT_SIZE`, line 717) and to 50 positions (`MAX_SHIFT_DIST`, line 718). pyrover takes these two numbers as defaults and nothing else from that file. The code of pyrover is not a copy.
