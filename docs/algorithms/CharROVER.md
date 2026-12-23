# CharROVER

`CharROVER` votes on characters. The tokens are the characters of the sources, the space included. A text that no source wrote can win, because each character is a decision. The output word can differ from every source. This is the use for OCR: Wemhoener, Yalniz and Manmatha (2013) write that "it is not necessary for a word to be correct in any of the sequences".

The class has two vote regions:

- `region="aligned"` is the normal pipeline on character tokens. Any voter works.
- `region="left"` is the region vote of the ISRI `vote` program. The sources vote round by round from the left inside each region of disagreement.

## Characters

A `str` source is split with `list`. The detokenizer is `"".join`. A source that is a list of `Token` objects or strings is taken as character tokens, as given.

A `Hypothesis` of word tokens becomes a `Hypothesis` of character tokens. The source name, the weight and the `meta` of the hypothesis stay. The characters get their values as follows:

| Part | Value |
| :--- | :--- |
| A character of a word | The `conf` of its word when `word_conf=True` (Hieronymus et al. 2009: "The confidence score of each word is assigned to each character it contains."). `None` when `word_conf=False`. The `start` and `end` of its word. |
| The space between two words | A choice of pyrover: the `conf` of the word before it (`None` when `word_conf=False`), and the `end` of the word before it as `start` and as `end`. |
| `Token.meta` | Not copied. |

The string form of the word value gives the characters.

## `region="aligned"`

The aligner builds a network of characters. Each slot votes alone, as in [ROVER](ROVER.md). With `order="centroid"`, the method is close to the pivot method of Wemhoener et al. (2013). It is not the same. Their method aligns each text with one pivot text (a centre-star alignment). The aligner of pyrover merges the sources one by one into the network (a progressive alignment).

A slot where the winner is the null candidate gives no character. A character that only one source has, for example an inserted character, loses to the null candidate when most of the other sources have no character in that slot.

## `region="left"`

The vote follows `place_vote`, `winner` and `perform_vote` in the ISRI `vote` program (`isri_vote`, lines 246 to 307). Rice and Nartker (1996, section 2.8) describe it as: "The input files are first aligned so that agreements and disagreements among the page readers are evident. Then a majority vote is taken to resolve the disagreements."

### Regions

The ISRI tool finds its synchronisation regions with its own `synchronize` step. That step is not in the saved source file. The regions of pyrover are a choice of pyrover. They come from the aligned network:

- An agreement slot is a slot where every source has the same non-null token. Its token is the output.
- A disagreement region is the run of slots between two agreement slots (or the ends of the text).

The text of a source in a region is the concatenation of its tokens in the slots of the region.

### Rounds

Inside a disagreement region, the vote goes round by round from the left:

1. Each source gives the next character of its text of the region, or "no character" (the null candidate) when its text is exhausted.
2. A reject character gives no vote.
3. The candidate with the most votes wins. A tie goes to the candidate that the first source in merge order placed.
4. When the null candidate wins, the region ends. The characters that remain in the longer texts are cut.

A source keeps its place in its own text. Thus the vote is left-aligned inside the region and does not follow the slots of the network. The same region can give another output than `region="aligned"`.

The votes use the source weights. ISRI counts 1 for each vote (or `suspect_weight` for a suspect character). The suspect marks and the `--optimize` voter choice of the ISRI tool are not in `CharROVER`.

With `reject` set, a source that gives the reject character in a round gives no vote. When every source gives the reject character in one round, the output is the reject character, as `winner()` does when `num_candidates` is 0.

### Decisions

`region="left"` builds its own network. `Result.network` holds the agreement slots of the aligned network and one slot for each round of each region. A slot of a round holds, for each source, the token of that round, or no token. Thus each output character is one `Decision`, and `Decision.cells` maps it to the characters that the sources gave in that round.

- The `candidates` of a round are the characters that voted, in the order of first placement, and the null candidate. A reject character is a cell of its source but is not a candidate. When every source rejected, the one candidate is the reject character.
- The round where the null candidate wins is a null decision. The later rounds of the region are not in the network.
- `Decision.index` is the index in the new network. The policies work on the new network.

`region="left"` sets its own voter (`FrequencyVoter`). It takes no `voter`, and it takes no `gaps`.

### Output that no source has

Each output character is a character that a source proposed in that round. The output string can still be a string that no source wrote, because the rounds take characters from different sources.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `region` | `"aligned"` | `"aligned"` or `"left"`. |
| `reject` | `None` | One character that gives no vote. It needs `region="left"`. |
| `word_conf` | `True` | A character takes the confidence of its word. |

Other keyword arguments go to `ROVER`, for example `voter`, `order`, `cost`, `policies` and `weights`. `CharROVER` sets `tokenizer` and `detokenizer` itself, and a value for them raises `ValueError`. `ValueError` also follows for an unknown `region`, for `reject` with `region="aligned"`, for a `reject` that is not one character, and for `gaps` with `region="left"`. `TypeError` follows for `voter` with `region="left"`.

## Examples

Three sources. Each has one wrong character, in another place. No source has the word:

```python
from pyrover import CharROVER, ROVER

sources = ["it was wxnderful", "it was wonderfal", "it was wondertul"]
print(ROVER()(sources))                   # it was wxnderful
print(CharROVER()(sources))               # it was wonderful
print(CharROVER(region="left")(sources))  # it was wonderful
```

The word vote has three words with one vote each, and the first source wins. Each character column has a majority.

```text
it was wxnderful
it was wonderful
it was wonderful
```

The same regions can give different outputs. In the network of the next sources, the second slot holds `p` of the first source alone, and the third slot holds `q`, `q` and `r`. The aligned vote gives the null candidate (2 votes) in slot 2 and `q` in slot 3. The region texts are `pq`, `q` and `r`. In round 0 of the left vote, `p`, `q` and `r` tie and the first source wins. In round 1, two sources have no character, so the null candidate wins and the region ends.

```python
sources = ["apqz", "aqz", "arz"]
print(CharROVER()(sources))
print(CharROVER(region="left")(sources))
```

```text
aqz
apz
```

The null candidate cuts the longer text. The weights change the votes:

```python
sources = ["aBz", "aCz", "aDEFz"]
print(CharROVER(region="left")(sources))
print(CharROVER(region="left")(sources, [1, 1, 3]))
```

In the first vote, `B`, `C` and `D` tie in round 0 and `B` wins. In round 1, the null candidate has 2 votes against 1 for `E`, so the region ends. With the weight 3 for the third source, `D`, `E` and `F` win their rounds.

```text
aBz
aDEFz
```

## When it helps

It helps when the sources make independent character errors, and the errors of two sources are rarely in the same place. Then each character column has a correct majority even when no source has the whole word correct.

It can hurt when sources share an error. The character vote then keeps the shared character, and the null candidate removes characters that the word vote would keep. `TwoLevelROVER` limits the character vote to the slots that the word vote leaves open.

`bench/chars.py` runs a simulation and writes `docs/data/chars.json`. The generator is in `tests/test_chars.py`. Five sources write 150 lines of 5 words from a list of 36 words. "The best source" is the source with the lowest mean over the seeds. The mean word error and character error (in percent) over 5 seeds:

![With independent errors, every character vote has a word error rate of at most 1.73 %, against 10.21 % for ROVER. With shared errors, only TwoLevelROVER with contested="tie" has a lower word error rate than ROVER, 22.00 % against 23.36 %, and its 95 % interval is below 0 in 5 of 5 seeds.](../img/chars.png)

`docs/img/plot_results.py` makes this figure from `docs/data/chars.json`.

| System | Independent: word | Independent: char | Shared: word | Shared: char |
| :--- | ---: | ---: | ---: | ---: |
| The best source | 42.59 | 7.60 | 25.65 | 4.15 |
| `ROVER` | 10.21 | 1.80 | 23.36 | 3.56 |
| `CharROVER` aligned | 1.12 | 0.17 | 24.51 | 3.55 |
| `CharROVER` left | 1.73 | 0.26 | 24.40 | 3.55 |

In "independent", each source changes each character alone (5 % substitution, 2 % deletion, 2 % insertion). In "shared", sources 0, 1 and 2 write the same wrong character in a quarter of the words, and each source adds light noise. A paired bootstrap against `ROVER` (B = 2000, two-sided 95 %) puts every interval of "independent" below 0, on both measures and on every seed. In "shared", the word error of the aligned vote is above that of `ROVER` on every seed, with an interval above 0 on 3 of 5 seeds. The word error of the left vote is not below that of `ROVER` on any seed, with an interval above 0 on 2 of 5 seeds.

## Source

Keys `wemhoener2013` (pivot alignment and a majority vote for each character), `rice1996` and `isri_vote` (the region vote), and `hieronymus2009` (the confidence of a word for its characters). See [sources](../sources.md).
