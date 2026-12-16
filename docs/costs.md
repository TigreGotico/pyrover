# Alignment costs

An alignment cost sets what each move costs when a source joins the network. The contract is in [the architecture contract](contract.md). `ZeroOne` is the default cost. `CharCost` is an option.

## CharCost

```python
from pyrover import CharCost, CrowdKitROVER, ROVER

rover = CrowdKitROVER(mbr=0.5, null_penalty=0.8, cost=CharCost())
rover = ROVER(cost=CharCost(scale=2.0))
```

`CharCost(scale=2.0)` has `span = 1`. `scale` must be a finite number, 0 or more. Other values raise `ValueError`.

| Move | Cost |
| :--- | :--- |
| `match`, the key of the token is a candidate of the slot | 0 |
| `match`, other | `scale` times the smallest `d` between the token and a word of the slot |
| `match`, the slot holds only the null candidate | `scale` |
| `insert` | 1 |
| `delete` | 0 when the slot holds the null candidate, else 1 |

`d(a, b)` is the character edit distance of `str(a)` and `str(b)` divided by the longer length. The word of the token is `str` of its key, the same key that the zero test uses, so a case-folding key gives the same cost for "CASA" and "casa". An insertion, a deletion and a substitution each count 1. A swap of two letters counts 2. The value is 0 for equal words and 1 or less for any two words. Two empty words have `d = 0`. The null candidate is not a word. A token whose key is a candidate of the slot costs 0, so the anchors, which need equal keys, stay valid.

`d` works on `str()` of the keys, so `CharCost` is for string tokens. Other token types get distances from their text form, and these can be meaningless.

### Why

With 0/1 costs, two substitutions of unlike words cost the same as a deletion and an insertion, and the tie goes to the substitutions. So unlike words share a slot. With `CharCost`, an unlike pair costs nearly `scale`. The deletion and the insertion win, and the words stay apart. A close spelling of one or two letters still pairs.

Example: "strada bella destra" and "strada destra lunga". With `ZeroOne`, both paths cost 2 (two substitutions, or a deletion and an insertion), and the substitutions win. "bella" shares a slot with "destra", and "destra" with "lunga". With `CharCost`, the substitutions cost 4/6 * 2 + 5/6 * 2 = 3, and the path with the gaps costs 2 and wins.

### When it helps and when it hurts

It helps when the sources can write one word in several spellings: a name with two spellings, a typing slip, or an ASR error of one or two letters. The close spellings share a slot and vote against each other.

It can hurt in two ways.

- It can pair two different short words that differ by one letter, such as "casa" and "cosa". That is wanted when they are spellings of one word. It is not wanted when they are two words.
- When the sources make substitution errors that bear no resemblance to the reference, the wrong words no longer share the slot of the right word. A wrong word is an insertion in its own slot, and its source votes for the null candidate in the slot of the right word. A second source that deletes the word adds to that null vote, and the null candidate can win. The measurements below show the effect.

Use it only when the errors are spelling variants. The default stays `ZeroOne`.

### Speed

`pair_row` computes the row of one token with a loop that has no call of `match`. The distance of a pair of words comes from a cache (`functools.lru_cache`, 65,536 pairs). The cost is about 1.3 to 3.4 times that of `ZeroOne`: 1.3 times for 5 sources of 30 tokens, and 3.2 to 3.4 times for 5 sources of 2,000 tokens.

## Measurements

The script is `bench/costs.py`. Run it from the `bench` directory:

```bash
PYTHONPATH=. python costs.py
```

It takes about 45 seconds. The rover is `CrowdKitROVER(mbr=0.5, null_penalty=0.8)` with the given cost.

### Anchored alignment

`ProgressiveAligner(anchor="auto")` can give a higher cost than the exact alignment. Setup: 60 inputs per row. Source 1 has 600 words, and source 2 is the same words without words 150 to 449, with 10 % of its words replaced at random. The words come from the 26 letters, or from 300 random words of 3 to 8 letters. The table gives the inputs where the anchored cost equals the exact cost.

| Words | `ZeroOne` | `CharCost` |
| :--- | :--- | :--- |
| 26 letters | 26 of 60 | 27 of 60 |
| 300 words | 59 of 60 | 54 of 60 |

The largest excess over the exact cost is 3.0 for `ZeroOne` and 6.0 for `CharCost` with letters, and 1.0 and 1.7 with words.

### Golden rows

`tests/data/golden_weighted_crowdkit.jsonl` has 52 rows. With `cost=CharCost()` and the parameters of each row, 3 rows change their output: `order-sensitive-two-words`, `long-400` and `date-forms`. With the default cost, no row changes.

- `order-sensitive-two-words` gives "strada destra" instead of "strada bella destra".
- `date-forms` gives "festa trentuno" and "duemilatrentuno" with two empty slots between them, where the default has "aprile". "aprile" and "quattro" are unlike words. With `CharCost` each has its own slot with one vote against two null votes, so both lose.
- `long-400` gives the same words and two more empty slots, because the text has two more slots (421 and 419, with `keep_empty=True`).

### WER on simulated sources

Each row has 300 cases. A case has 5 sources of a 30-word reference. The reference words come from a vocabulary of 500 random words of 3 to 8 letters, so the words are unlike each other. Substitution rate: the error rate in the first column. Deletion and insertion: 5 % each. The seed of case k comes from its row and k. The WER of a case is the edit errors of the output divided by 30. The table gives the mean over the cases.

| Variant | Error rate | Mean WER `ZeroOne` | Mean WER `CharCost` | `CharCost` better | `ZeroOne` better |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pyrover.sim`, random substitutions | 10 % | 0.0153 | 0.0200 | 45 | 87 |
| `pyrover.sim`, random substitutions | 25 % | 0.0538 | 0.0952 | 24 | 207 |
| One-letter substitutions | 10 % | 0.0119 | 0.0037 | 69 | 7 |
| One-letter substitutions | 25 % | 0.0362 | 0.0062 | 168 | 3 |

`pyrover.sim` replaces a word by another word of the vocabulary, chosen at random. It cannot make a close spelling. The one-letter rows use a generator in `bench/costs.py` that changes one letter of the word. The rest of the setup is the same.

With unlike substitutions, `CharCost` is worse. With one-letter substitutions, it is better.

### Speed

Sources are noisy copies of one reference (10 % disagreement) from `bench/speed.py`. The machine is the one of [performance](performance.md).

| Case | `ZeroOne` | `CharCost` |
| :--- | :--- | :--- |
| 5 sources of 30 tokens | 503 combines per second | 369 combines per second |
| 5 sources of 2,000 tokens | 2.74 s | 9.27 s |
