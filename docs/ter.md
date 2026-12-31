# Translation edit rate

**In short.** Translation edit rate (TER) counts how many changes turn one sentence into the correct one, and moving a group of words counts as one change. Use it to score translations. You do not need this page to use ROVER.

New to this? Read [Did it help?](guide/measuring.md) first.

## Quick example

```python
from pyrover.mt import ter

r = ter("today it rains", "it rains today")
print(r.edits, round(r.score, 2))  # 1 0.33
```

One move of "today" to the end fixes the sentence, so there is 1 edit for 3 words.

## Common tasks

- I want to know which settings exist: [parameters](#parameters).
- I want to read the output fields: [result](#result).
- I want to know how the search works: [algorithm](#algorithm).
- I want to compare with the tercom program: [agreement with tercom](#agreement-with-tercom).

## What TER counts

`ter(hypothesis, references)` counts the edits that change a hypothesis into the closest reference. It divides them by the average length of the references (Snover et al. 2006, `snover2006`).

An edit is one of these:

- the insertion, deletion or substitution of one word
- the shift of a block of words.

Snover et al. write: "All edits, including shifts of any number of words, by any distance, have equal cost."

A punctuation mark is a word of its own only when white space separates it, because a text is split on white space. A different case is an edit, unless `key` maps both forms to one value.

[ConsensusMT](algorithms/ConsensusMT.md) and [MultiSkeletonMT](algorithms/MultiSkeletonMT.md) use TER to reorder translations.

### The example of the paper

```python
from pyrover.mt import ter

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

This is the example of Snover et al. (printed page 225). The score is 4/13. The 4 edits are:

- 1 shift: "this week" moves behind "denied"
- 2 substitutions: "the saudis" for "saudi arabia"
- 1 insertion: "american".

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `hypothesis` | | A `str` (split on white space), a sequence of values or of tokens, or a `Hypothesis`. |
| `references` | | One reference or a list of references. See [How to give the references](#how-to-give-the-references). |
| `max_shift` | 10 | The longest block that moves. |
| `max_distance` | 50 | The largest distance, in hypothesis words, between the start of a block and the place of its target word. The block can land farther away. See [What `max_distance` tests](#what-max_distance-tests). |
| `key` | the value | Maps an item to the key that is compared. The default compares a `Token` by its value. `shifted` keeps the original items. |

`max_shift` and `max_distance` must be integers of at least 0, else `ValueError`. The defaults are the defaults of the code of tercom (`MAX_SHIFT_SIZE` and `MAX_SHIFT_DIST` in `TerScorer.java`), not of the paper.

### How to give the references

- With a `str` hypothesis: a `str` or a list of `str`.
- With another hypothesis: one sequence of values, or a list or tuple whose items are all lists, tuples or `Hypothesis` objects, one for each reference.

A reference with tokens that are tuples is read as several references when every item of `references` is a tuple or a list. Use a list of references to avoid this.

### What `max_distance` tests

`max_distance` limits the distance between two places in the hypothesis:

- the start of the block
- the position that the alignment gives to the target reference word, which is the first word of the match in the reference.

Only the target word is tested. The block lands behind the word that the alignment gives to the target position plus an offset, and that word can be farther away.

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

The paper gives a greedy search: "A greedy search is used to find the set of shifts, by repeatedly selecting the shift that most reduces the number of insertions, deletions and substitutions, until no more beneficial shifts remain."

The paper keeps the search small with three constraints on a shift:

- The shifted words match the reference words at the destination exactly.
- The words are not already in place.
- The destination is misaligned.

tercom enforces them through the marks of one alignment (the rules below). pyrover follows the rules of the code of tercom (`TerScorer.java`, see [Source](#source)) for everything that the paper leaves open.

### The steps

For each reference:

1. Compute the edit distance (insertions, deletions, substitutions, cost 1 each) by dynamic programming, and one alignment that reaches it.
2. Collect the shifts that tercom tries (see below). Take the one with the lowest distance after it, and apply it when the distance falls by at least 1.
3. Repeat step 2 on the shifted hypothesis, with a new alignment. Stop when no shift reduces the distance.
4. `edits` is the number of shifts plus the final distance.

### A shift with no net gain

A shift costs 1 edit. A shift that reduces the distance by exactly 1 has no net gain, but the paper takes it: "we still adopt the shift, because we find that the alignment is more correct subjectively and often results in slightly lower edit distance later on."

For example `ter("b d d a", "d a d b")` has 2 edits. The first shift ("d a" to the front) reduces the distance from 3 to 2, and the second reaches 0. Without it, the edits would be 3.

### Several references

The reference with the fewest edits wins: "we only measure the number of edits to the closest reference" (Snover et al. 2006, p. 225). A tie goes to the first reference (`TER.java` line 391, strict comparison). `words` is the mean length of the references (line 398).

### Rules that pyrover takes from tercom

The paper does not say which alignment marks the words as errors, or where a block goes. These rules decide the result. pyrover follows each of them, and the line numbers name the code of tercom where the rule is.

Terms of the rules:

- "Hypothesis" and "reference" mean the current hypothesis (after the shifts so far) and one reference.
- Positions count from 0.
- `n` and `m` are the lengths of the hypothesis and the reference.

**1. The distance table.** `D[i][k]` is the edit distance of the first `i` hypothesis words and the first `k` reference words. The distance is `D[n][m]`.

| Step | Meaning | Cost |
| :--- | :--- | ---: |
| match | The two words are equal. | 0 |
| substitution | The two words differ. | 1 |
| insertion | a hypothesis word with no partner | 1 |
| deletion | a reference word with no partner | 1 |

tercom computes the table with a beam of 20 (line 713), and pyrover computes all of it (see [the beam](#the-beam-and-the-early-stop)).

**2. The alignment.** The alignment is traced back from `(n, m)` to `(0, 0)` (`MinEditDist`, lines 651-682). At a cell `(i, k)`, the step is the first of these whose cost equals `D[i][k]`:

1. A pair of hypothesis word `i - 1` and reference word `k - 1`, from `(i - 1, k - 1)`. It is a match when the words are equal, else a substitution. This needs `i > 0` and `k > 0`.
2. An insertion of hypothesis word `i - 1`, from `(i - 1, k)`. This needs `i > 0`.
3. A deletion of reference word `k - 1`, from `(i, k - 1)`.

The order is the order of the writes into the pointer table (lines 606, 617, 633 and 643): a later write replaces an earlier one only with a lower cost.

**3. The marks** (`FindAlignErr`, lines 262-290). Read the alignment from the start.

| Step | The word that it marks as wrong | `ref_pos` of its reference word |
| :--- | :--- | :--- |
| match | none | the position of its hypothesis word |
| substitution | its hypothesis word and its reference word | the position of its hypothesis word |
| insertion | its hypothesis word | (no reference word) |
| deletion | its reference word | the position of the last hypothesis word before it, or -1 when there is none |

`ref_pos[k]` is the hypothesis position that the alignment gives to reference word `k`.

**4. The reference stretches** (`BuildWordMatches`, lines 224-258). A stretch is a run of consecutive reference words in which every word occurs in the hypothesis.

tercom stores each stretch of up to 11 words (line 244) with the list of its start positions, ascending. Only stretches of up to `max_shift` words (10 by default) are looked up, so pyrover stores no longer ones.

**5. The candidates** (`GatherAllPossShifts`, lines 394-490). Nothing is a candidate when `max_shift` or `max_distance` is 0 or less (line 399).

Otherwise, take each hypothesis position `start` from 0 up, and each `last` from `start` up to `start + max_shift - 1` (and at most `n - 1`). Let the block be `hyp[start..last]`:

1. If the block is not a reference stretch, stop growing at this `start` (lines 429-431).
2. If no word of the block is wrong, skip this `last` and go on with the next (lines 433-441).
3. For each start position `target` of the stretch, ascending (line 443):
   - Skip `target` when `ref_pos[target]` is `start`, or is inside `start..last`, or is more than `max_distance` before or after `start` (lines 446-450). Only the word at `target` is tested.
   - Remember that some `target` passed this test.
   - Skip `target` when none of the reference words `target .. target + (last - start)` is wrong (lines 457-461).
   - For each `offset` from -1 up to `last - start` (line 463) a destination exists, as the next list says.
4. If no `target` passed the position test in step 3, stop growing at this `start` (the loop ends when no position was reachable).

The destination of an `offset`:

- With `offset = -1` and `target = 0`, the block goes to the front (lines 465-469).
- Otherwise let `behind = ref_pos[target + offset]`. The block goes behind hypothesis word `behind`, unless `behind` is `start` (line 470).

Each destination is a shift with its start, its last word, and the position `behind`. tercom keeps the shifts in one list for each block length (`last - start + 1`), in the order of creation (lines 481-485).

Two tests of tercom have no effect on the result, and pyrover leaves them out:

- tercom skips `offset != 0` when `behind` equals `ref_pos[target]` (lines 470-472). pyrover does not skip, and this only adds duplicate candidates with equal results.
- tercom tests, once for each `start`, whether any single-word block passes a looser position test (lines 411-422). The test for longer blocks applies the same limit more strictly.

**6. The shifted hypothesis** (`PerformShift`, lines 502-540). `Shift.to` is the position of the block in the hypothesis without it.

| Where `behind` is | Where the block goes | `Shift.to` |
| :--- | :--- | :--- |
| before `start` | behind hypothesis word `behind` (-1: to the front) | `behind + 1` |
| after `last` | behind hypothesis word `behind`, counted in the hypothesis before the shift | `behind - (last - start)` |
| inside the block (it is not `start`) | forward by `behind - start` words | `min(behind, n - length)` |

In the last case, the words after the block that fit are placed before it, and the block goes to the end when fewer words remain.

**7. The choice** (`CalcBestShift`, lines 332-382). Take the candidates by block length, longest first, and inside one length in the order of step 5. For each, compute the distance `D'` of the hypothesis after the shift (the whole table, as in rule 1). `D` is the distance before the shift.

A candidate is taken when both of these are true:

- `D' < D`
- Nothing is taken yet, or `D'` is strictly lower than the `D'` of the one taken.

So the first candidate with the lowest `D'` wins. A net gain of 0 counts: the test is on line 373 (gain above 0, or gain 0 when nothing is taken, with a cost of 1 for the shift). When no candidate is taken, there is no shift.

**8. The cost and the stop** (`TER`, lines 192-214; `CostFunction.java`). A shift costs 1.

1. Apply the chosen shift and add 1 to the shift count.
2. Recompute the distance table and the alignment of the shifted hypothesis.
3. Choose again (rules 2 to 7). Stop when no shift is chosen.

`edits` is the shift count plus the final distance.

**9. The closest reference** (`TER.java`, lines 379-399). Run rules 1 to 8 for each reference. The reference with the fewest `edits` wins, and a later one wins only with strictly fewer edits, so a tie goes to the first. `words` is the mean length of the references.

**10. The empty cases** (`TERnullstr`, lines 146-172). An empty hypothesis against a reference gives as many edits as the reference has words. A hypothesis against an empty reference gives as many edits as the hypothesis has words. Neither shifts.

### The beam and the early stop

The distance after a shift is the exact distance. tercom computes it with a beam of 20 (`BEAM_WIDTH`, line 713). For pairs where the beam cuts the best path, tercom with the default beam gives a different number from tercom with a wide beam. pyrover has no beam and follows the wide beam.

tercom also stops looking at shorter blocks when the best shift so far cannot be beaten (lines 336-352). A block of L words changes the distance by at most 2L, so this stop never changes the result, and pyrover uses it as a speed-up.

### Cost

The cost grows as the product of the two lengths, for each candidate shift. Sentences of 8 to 14 words take milliseconds.

One call took 0.31 s for a random sentence of 100 words against a shuffle of it (48 edits, 28 shifts). This is the best of 5, with Python 3.11 on an AMD Ryzen 5 7600. The words are drawn from `w0` to `w7` with `choice` of `random.Random(1)`.

pyrover uses exact dynamic programming. The paper uses a beam search for the edit distance, to keep the cost linear in the length.

### What makes the search faster

The search compares integer keys, one for each distinct key of the call. These steps make it faster and do not change a result:

- The distance after a candidate shift comes from the bit vectors of Myers (key `myers1999` in [sources](sources.md), section 3).
- The words before the first end of a shift keep their row.
- Two shifts of one round that give the same words between their ends share one distance.

In the bit vectors, two integers hold a row of the table, one bit for each reference word. One hypothesis word needs a fixed number of integer operations.

The paper of Myers searches for a pattern at any place of a text, so a word of the text before the pattern costs 0. Here each hypothesis word before the reference costs 1. Footnotes 2 and 3 of the paper describe this case.

The table of numbers is computed once for each round, for the alignment and its marks.

`ConsensusMT` computes the TER of each ordered pair of sources once. `MultiSkeletonMT` computes it once for each network.

## Agreement with tercom

pyrover gives the result of tercom with a wide beam on all 3,004 test pairs. The reference is tercom 0.10.0 in the copy of J. Clark (`jhclark/tercom`, commit `e413d077e5b9ecc96b0e7de5fe6015eb135c2f6d`, LGPL-2.1), run as:

```text
java -cp <classes> ter.TER -r ref.txt -h hyp.txt -s -b <beam> -d <distance> -o pra -n <name>
```

`-s` keeps the case, and there is no tokenization: one segment of space-separated words on each line.

### The test pairs

`bench/tercom_golden.py` makes 3,004 seeded pairs. They are short and long, with alphabets of 3 to 80 words, and a quarter has two references. Two pairs are empty cases, and in one pair a block moves inside itself near the end.

For each pair, the script stores four values: the index of the closest reference, the edits, the number of shifts and the hypothesis after the shifts. It stores them for a beam of 20, a beam of 1000, and a beam of 1000 with `-d 1` and with `-d 3`.

The data is in `tests/data/tercom_golden.jsonl`. `tests/test_ter_tercom.py` checks `ter` on every 15th pair, and on every pair with `pytest -m slow`.

### The result

| Check | Pairs equal | Pairs |
| :--- | ---: | ---: |
| Wide beam (1000), index of the closest reference, edits, shifts and shifted words | 3,004 | 3,004 |
| Wide beam and `-d 1` (`max_distance=1`) | 3,004 | 3,004 |
| Wide beam and `-d 3` (`max_distance=3`) | 3,004 | 3,004 |
| Beam of 20 and beam of 1000 equal | 3,003 | 3,004 |

The beam matters for 1 pair (a hypothesis of 104 words and a reference of 106): tercom with a beam of 20 gives 27 edits, and with a beam of 1000 gives 29. pyrover gives 29, because it searches the whole table: its result is the one of tercom with a beam that is wide enough not to cut.

### Limits with no tercom setting

`max_shift` below 10 has no tercom setting (`MAX_SHIFT_SIZE` is fixed). `tests/ter_reference.py` is a plain version of the same rules, with one full alignment for each candidate and no tables. The tests compare `ter` with it for other limits and for `key`.

## Source

The code of tercom (key `tercom_code` in [sources](sources.md), `jhclark_tercom_e413d07_TerScorer.java`, LGPL-2.1) is the source of the rules above and of the defaults of 10 words (`MAX_SHIFT_SIZE`, line 717) and 50 positions (`MAX_SHIFT_DIST`, line 718). The code of pyrover is not a copy: it states the rules in its own form and holds no code of that file.

---
[← Metrics](metrics.md) · [Home](index.md) · [Confidence intervals →](evaluation.md)
