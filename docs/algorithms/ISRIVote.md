# ISRIVote

`ISRIVote` is the region vote of the ISRI `vote` program, for OCR text. The tokens are the characters of the sources, the space included. The sources are aligned, and inside each region of disagreement they vote round by round from the left.

The vote follows `place_vote`, `winner` and `perform_vote` in the ISRI `vote` program (`isri_vote`, lines 246 to 307). Rice and Nartker (1996, section 2.8) describe it as: "The input files are first aligned so that agreements and disagreements among the page readers are evident. Then a majority vote is taken to resolve the disagreements."

## Characters

The sources become characters as in [CharROVER](CharROVER.md#characters). With `word_conf=True`, a character of a word takes the `conf` of its word. Hieronymus et al. (2009) write: "The confidence score of each word is assigned to each character it contains." The vote counts source weights, so the confidences do not change the winner. They stay on the output tokens.

## Regions

The ISRI tool finds its synchronisation regions with its own `synchronize` step. That step is not in the saved source file. The regions of pyrover are a choice of pyrover. They come from the aligned network:

- An agreement slot is a slot where every source has the same non-null token. Its token is the output.
- A disagreement region is the run of slots between two agreement slots (or the ends of the text).

The text of a source in a region is the concatenation of its tokens in the slots of the region.

## Rounds

Inside a disagreement region, the vote goes round by round from the left:

1. Each source gives the next character of its text of the region, or "no character" (the null candidate) when its text is exhausted.
2. A reject character gives no vote.
3. The candidate with the most votes wins. A tie goes to the candidate that the first source in merge order placed.
4. When the null candidate wins, the region ends. The characters that remain in the longer texts are cut.

A source keeps its place in its own text. Thus the vote is left-aligned inside the region and does not follow the slots of the network. The same region can give another output than [CharROVER](CharROVER.md).

The votes use the source weights. ISRI counts 1 for each vote (or `suspect_weight` for a suspect character). The suspect marks and the `--optimize` voter choice of the ISRI tool are not in `ISRIVote`.

With `reject` set, a source that gives the reject character in a round gives no vote. When every source gives the reject character in one round, the output is the reject character, as `winner()` does when `num_candidates` is 0.

## Decisions

`ISRIVote` builds its own network. `Result.network` holds the agreement slots of the aligned network and one slot for each round of each region. A slot of a round holds, for each source, the token of that round, or no token. Thus each output character is one `Decision`, and `Decision.cells` maps it to the characters that the sources gave in that round.

- The `candidates` of a round are the characters that voted, and the null candidate when a source has no character. The winner is first. Candidates with equal votes stay in the order of first placement. A reject character is a cell of its source but is not a candidate. When every source rejected, the one candidate is the reject character.
- The round where the null candidate wins is a null decision. The later rounds of the region are not in the network.
- `Decision.index` is the index in the new network. The policies work on the new network.

`ISRIVote` sets its own voter (`pyrover.voting.FrequencyVoter`). It takes no `voter`, and it takes no `gaps`.

## Output that no source has

Each output character is a character that a source proposed in that round. The output string can still be a string that no source wrote, because the rounds take characters from different sources.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `reject` | `None` | One character that gives no vote, compared with the character that the source wrote and not with a key. The ISRI tools use `~` (user guide, section 1.2). |
| `word_conf` | `True` | A character takes the confidence of its word. |

Other keyword arguments go to `ROVER`, for example `order`, `cost`, `aligner`, `policies` and `weights`. `ISRIVote` sets `tokenizer`, `detokenizer` and `voter` itself. `ValueError` follows for a `tokenizer` or a `detokenizer`, for `gaps`, and for a `reject` that is not one character. `TypeError` follows for `voter`. `TimeCost` needs characters with [their own times](CharROVER.md#times).

## Examples

Three sources. Each has one wrong character, in another place. No source has the word:

```python
from pyrover import ISRIVote

sources = ["it was wxnderful", "it was wonderfal", "it was wondertul"]
print(ISRIVote()(sources))
```

```text
it was wonderful
```

The same regions can give another output than `CharROVER`. In the network of the next sources, the second slot holds `p` of the first source alone, and the third slot holds `q`, `q` and `r`. The aligned vote gives the null candidate (2 votes) in slot 2 and `q` in slot 3. The region texts are `pq`, `q` and `r`. In round 0 of the region vote, `p`, `q` and `r` tie and the first source wins. In round 1, two sources have no character, so the null candidate wins and the region ends.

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

## When it helps

It helps when the sources make independent character errors, and the errors of two sources are rarely in the same place. It can hurt when sources share an error. The simulation of [CharROVER](CharROVER.md#when-it-helps) measures both cases for the two classes.

## Source

Keys `rice1996` and `isri_vote` (the region vote), and `hieronymus2009` (the confidence of a word for its characters). See [sources](../sources.md).
