# LMROVER

**In short.** A language model is a table of which words usually follow each other. This class votes as `ROVER` does, and only when two words get the same number of votes does it ask the table which one reads better.

New to this? Read [Write your own part](../guide/custom-parts.md) first.

## Example

```python
from pyrover import ROVER, ArpaLM, LMROVER

bigrams = {("<s>", "I"): -0.2, ("I", "want"): -0.2, ("want", "to"): -0.3, ("want", "do"): -1.2,
           ("to", "go"): -0.4, ("do", "go"): -1.5, ("go", "</s>"): -0.3}
lm = ArpaLM(bigrams, {}, 2)
sources = ["I want do go", "I want to go"]
print(ROVER()(sources))    # I want do go
print(LMROVER(lm)(sources))  # I want to go
```

The two sources differ in one word, "do" against "to". `ROVER` takes the word of the first source. The small model here says that "want to go" is much more usual, so `LMROVER` takes "to". The numbers are base-10 logarithms of probabilities.

## When to use it

- Use it when you have a language model for your language, and your sources often end in a draw, as with two sources or an even number. On crowd transcripts the best `null_penalty` tried was 4, not the default of 0.
- Do not use it when you have no language model (use [`ROVER`](ROVER.md)).
- Do not use it when the model should also overrule the vote (use [`LMSearchROVER`](LMSearchROVER.md)).

**Label: special case.** With a language model, `LMROVER` had lower error than `ROVER()` on crowd transcripts ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `lm` | required | The language model: an object with `order`, `bos`, `eos` and `logprob(context, value)`. `ArpaLM` is one. A path raises `TypeError`: read the file with `ArpaLM.read(path)`. |
| `null_penalty` | `0.0` | The amount that a chosen null subtracts from the path score. A finite number. |
| `beam` | `None` | The number of states that the search keeps. `None` keeps all. An integer of at least 1. |

`voter` is accepted: the LM works on any vote. The other keyword arguments go to `ROVER`. Any other value raises `ValueError`.

**Your own model.** `logprob(context, value)` gives the log10 probability of `value` after `context`. The context holds the last `order - 1` values. At the start of the text it can be shorter, and `bos` is its first value.

## Algorithm

`LMROVER` is ROVER with a language model, after Schwenk and Gauvain (2000), section 4. The vote runs as in `ROVER`. Where words tie, an n-gram model chooses the word sequence that the model finds most likely.

The paper: "first the outputs of all recognizers are aligned and the most likely word is selected at each branch of the word transition network. If several words are equally frequent, all of them are kept. Second the language model of the LIMSI broadcast news system is used to select the word sequence among all alternatives that minimizes the perplexity."

Against "the tendency to prefer short sentences", the paper adds: "a fixed penality was applied each time a null-arc was used during the optimization process." (The paper spells it "penality".)

The search is a dynamic program (DP), a method that builds the best path step by step. The paper gives three steps:

- "1) build the DP start node using the first two words in the WTN ..."
- "2) repeat until end of the WTN: build DP-nodes as a combination of all words in the current WTN-node ... and all right words in the previous DP-node word pairs ...;
  - evaluate the 3-gram LM models between all corresponding DP-nodes, retaining only the minimum in the case of multiple entering arcs ...;
  - if the current WTN-node contains a null-arc, copy all previous DP-nodes and add the null-arc penality instead of evaluating a LM ..."
- "3) backtrack to find the solution."

Section 5 of the paper compares this with the model on the whole network: [LMNetworkROVER](LMNetworkROVER.md). [LMSearchROVER](LMSearchROVER.md) also reads the vote scores.

The paper counts the begin and end of the sentence: "(including begin and end of sentence)".

## Steps in pyrover

1. `ROVER` aligns the sources, scores the candidates of each [slot](../concepts.md#glossary) and ranks them. The rank and the scores do not change.
2. `LMROVER` replaces only the choice of the winner. The options of a slot are the candidates whose score equals the score of the first candidate. The comparison is exact equality, as for the flag `tie`.
3. A search over the slots finds the best path of options (see "State and search"). The path gives the winner of each slot.
4. A decision whose winner is not the first candidate of the vote has the flag `lm_choice`.

The fields of such a decision:

| Field | Value |
| :--- | :--- |
| `candidates` | The rank and the scores of the vote |
| `score`, `agreement` | Those of the winner |
| `margin` | The score of the winner minus the score of the first candidate: 0 for a tied word, negative for a word that lost the vote |
| `tie` | Keeps its meaning: the vote had a tie |

`Abstain` and the other policies remove `lm_choice` from a decision that they replace.

A slot without a tie has one option, so the vote winner stays.

The LM score of a path is the sum of the log10 probabilities of the chosen values, plus the log10 probability of the end marker after the last value, minus `null_penalty` for each [null](../concepts.md#glossary) that the path chooses.

## State and search

The three language-model classes use this search.

The values that the LM scores for a candidate are the key when it is not a tuple, and the elements of the key in order when it is a tuple (a `Span` key, for example). The null candidate scores no value: it keeps the state and adds `-null_penalty`.

A state is the tuple of the last `lm.order - 1` output values. The start state is `(lm.bos,)`, and `()` for a model of order 1. The search is an exact Viterbi search over the states: for each state, it keeps the best path.

- The states are visited in the order of their first insertion, and the options in the rank of the vote. A path replaces another path to the same state only when its score is strictly higher.
- At the end, the state with the best final score wins. The first in insertion order wins on equal scores.
- With `beam=k`, the search keeps only the `k` best states after each slot. `beam=1` is a greedy search.
- A slot with one option and one live state needs no LM call: every later path has the same term.

The null penalty is a value that the caller chooses. With a penalty of 0, a path that uses a null has fewer LM terms, so the model can prefer it. The paper uses a fixed penalty "to reduce the tendency to prefer short sentences".

## A longer example

This example reads the model from text in the ARPA format.

The two sources tie on the third word. The first source comes first, so `ROVER` takes its word.

```python
from pyrover import ROVER, ArpaLM, LMROVER

ARPA = """\
\\data\\
ngram 1=7
ngram 2=7

\\1-grams:
-99 <s> -0.3
-1.0 </s>
-1.0 I -0.3
-1.1 want -0.3
-1.4 to -0.3
-1.4 do -0.3
-1.2 go

\\2-grams:
-0.2 <s> I
-0.2 I want
-0.3 want to
-1.2 want do
-0.4 to go
-1.5 do go
-0.3 go </s>

\\end\\
"""
lm = ArpaLM.parse(ARPA.splitlines())
sources = ["I want do go", "I want to go"]
print(ROVER()(sources))        # I want do go
print(LMROVER(lm)(sources))    # I want to go
```

By hand: "I want to go" has the log10 probability -0.2 - 0.2 - 0.3 - 0.4 - 0.3 = -1.4. "I want do go" has -0.2 - 0.2 - 1.2 - 1.5 - 0.3 = -3.4. The slot of "to" and "do" gets the flag `lm_choice`.

## ARPA format

`ArpaLM.read(path)` reads a file. `ArpaLM.parse(lines)` reads an iterable of text lines. The constructor keyword `unk_logprob` (default -99.0) is the value of a word that the model does not list.

### The format

The ARPA back-off format is a text format: "The ARPA backoff format was developed by Doug Paul at MIT Lincoln Labs".

- The header `\data\` lists "the number of N-grams of each length" as `ngram n=count`.
- Each section `\n-grams:` has one line for each n-gram: the log10 probability, the n words, and "optionally followed by the logarithm (base 10) of the backoff weight".
- The file ends with `\end\`.

`ArpaLM` ignores every line before `\data\`, as SRILM does. The line `\data\` can occur again before the first section. A header line can have spaces around the number and around `=`, as in `ngram  1=         6`, which IRSTLM writes.

pyrover splits each line on any white space. The manual page ngram-format(5) names no separator character. It says: "There is no way to specify words with embedded whitespace."

### The back-off rule

The log10 probability of a word `w` after a history `h` is:

- the listed value of `h w`, when the model lists it;
- else the back-off weight of `h` plus the log10 probability of `w` after `h` without its first word. The weight is 0 when `h` is not listed.

The SRILM manual page ngram-discount(7): "If the N-gram a_z has not been observed in the training data, we use the lower order distribution p(_z). If the context has never been observed (c(a_) = 0), we can use the lower order distribution directly (bow(a_) = 1)."

The same page gives "the backoff weight is implicitly 1 (or 0, in log representation)" for an n-gram with no recorded weight.

### Words that the model does not list

**The model lists `<unk>`.** A word that is not in the unigrams counts as `<unk>`, as the scored word and in the history. Thus the n-grams and the back-off weight of `<unk>` apply. SRILM also maps such words to "the default <unk> tag" (manual page ngram(1), option `-map-unk`).

**The model does not list `<unk>`.** The word takes `unk_logprob` at the unigram level. The sources do not say what to do in that case. Using the value -99 for a word that is not listed is the choice of pyrover.

The value -99 is the dummy value that SRILM reads as log(0): "the designated dummy value (-99 in SRILM) is interpreted as log(0) when read back from file into memory." A listed value of -99 stays -99.0, a finite number.

### Errors in a file

**The count check.** `ArpaLM` compares the counts in `\data\` with the entries that it read. A difference raises `ValueError`, so a truncated file is found.

SRILM does not do this: "The correctness of the N-gram counts n1, n2, ... in the header is not enforced by SRILM software when reading models (although a warning is printed when an inconsistency is encountered)."

| Case | What happens |
| :--- | :--- |
| A malformed line, also one with a number that is not finite | `ValueError` with the line number |
| An n-gram is listed twice | The last probability counts, and the last back-off weight that a line gives. The header must count both lines |
| A file that is not UTF-8 | `ValueError` with the path and the line number |

A file is read as UTF-8, with or without a BOM: for another encoding, give the lines to `ArpaLM.parse`.

Keys: `srilm_ngram_format` for the format, `srilm_ngram_discount` for the back-off rule and `srilm_ngram` for the unknown word. See [sources](../sources.md).

## Measurement

On crowd transcripts, `LMROVER` had lower error than `ROVER()`. The comparison is a main comparison of the planned runs. After the Holm correction over the 18 main comparisons (Holm p = 0.000130), the error of `LMROVER` is lower.

- **Data.** CrowdSpeech: each recording has the answers of seven workers.
- **Error rate.** The numbers are the pooled word error rate over the 5,559 recordings of test-clean and test-other.
- **Interval.** The group of an interval is a block of 100 consecutive recording numbers, not a speaker.
- **Language model.** The pruned LibriSpeech 3-gram model of OpenSLR 11.
- **Settings.** dev-clean and dev-other choose them.

The method is in [Crowd answers](../domains/crowd.md#language-model-and-other-classes).

| Class | Kind | Setting | test-clean | test-other | Both, 95 % interval | Difference to `ROVER()`, 95 % interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ROVER` | comparator | default | 6.65 | 12.26 | 9.45 [8.45, 10.53] | - |
| `LMROVER` | main | `null_penalty` 4 | 6.50 | 11.90 | 9.19 [8.23, 10.26] | -0.26 [-0.34, -0.18] |

The class has 0.26 points fewer errors than `ROVER()`. The development part chose `null_penalty` 4, the highest value of the grid. A higher value can be better. It was not tried.

`OneCoinROVER` (8.56 %) and `CrowdKitROVER` (8.94 %) have a lower error than each language-model class, with no model. This compares point values: no interval of these differences exists.

## Limits

- An ARPA model is read into memory. A large model needs a lot of memory.
- The values of the sources are compared with the words of the model as they are. There is no case folding. A word in another case counts as unknown. With a key that lowers case, use a model in lower case.
- The model must use the same tokens as the sources. With a tokenizer that splits words differently from the model, every word can be unknown.
- The search runs once for each slot and each state. A state count of `V ** (order - 1)` is the worst case: use `beam` for a large model and a large network.

## Source

Key `schwenk2000`: Schwenk and Gauvain 2000, sections 4 and 5 (PDF p. 3 to 5). Keys `srilm_ngram_format`, `srilm_ngram_discount` and `srilm_ngram` for the ARPA format. See [sources](../sources.md).

---
[← MBRDecoding](MBRDecoding.md) · [Home](../index.md) · [LMNetworkROVER →](LMNetworkROVER.md)
