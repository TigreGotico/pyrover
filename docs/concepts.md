# Glossary
<!-- agent-hint
covers: the words that the docs use, each with the page that explains it
source: pyrover/network.py:Slot, pyrover/tokens.py:Token
generated: no
verify: .venv/bin/python -m pytest tests/test_entry_pages.py -q
see: index.md
-->

**In short.** The words that the docs use, in alphabetical order. The last column has the page that explains the word.

| Word | Meaning | Explained in |
| :--- | :--- | :--- |
| Agreement | The weight of the winner of a slot, divided by the weight of all sources | [Count the votes](guide/voting.md) |
| Alignment | The step that puts the words that belong together into one slot | [Line up the words](guide/alignment.md) |
| Anchor | In a policy, the source that the policy follows in place of the vote. In an aligner, a run of equal tokens that a long alignment keeps fixed | [Policies](policies.md), [Performance](performance.md#anchor-size-against-alphabet) |
| Bootstrap | A test for luck: it draws the items again many times and measures the result each time | [Did it help?](guide/measuring.md) |
| Candidate | One option of a slot: a word, or the null | [Count the votes](guide/voting.md) |
| Catalogue | The table of the algorithm classes, `pyrover.catalogue()`. It gives the source, the family and the needs of each class. `pyrover classes` prints it | [Command line](cli.md#classes) |
| Cell | The part of one source in one slot | [Contract](contract.md#25-slot-pyrovernetworkpy) |
| Confidence | A number from a source, by convention from 0 to 1, that says how sure it is of a token | [Use confidences](guide/confidence.md) |
| Contested | In a policy, a slot whose two strongest candidates have about the same weight. In the [diagnostics](diagnostics.md#contested), a slot with two or more candidates | [Policies](policies.md#contested-slot) |
| Cost | The price of each alignment move. The aligner takes the cheapest alignment | [Inside ROVER](guide/inside.md) |
| Cross-validation | Each part of the data is held out once: the choice is made on the rest and scored on that part | [Choose sources and settings](guide/choosing.md) |
| Decision | The outcome of one slot: the winner, its score, the other candidates and the flags | [Count the votes](guide/voting.md) |
| Development set | Utterances with references that are used to choose settings, weights or sources. The utterances that measure the final result are not in it | [Choose sources and settings](guide/choosing.md) |
| Hypothesis | One source as pyrover holds it: the object `Hypothesis`, with tokens, a name and a weight | [Contract](contract.md) |
| Key | The value that identifies a candidate. By default `pyrover.network.default_key` makes it: `None` for the null, the word for one token, and a `Span` for two or more tokens. See [candidate key](contract.md#24-candidate-key) | [Count the votes](guide/voting.md) |
| Margin | The score of the winner minus the score of the next candidate. It is `None` when the slot has one candidate | [Contract](contract.md) |
| Merge order | The order in which the sources join the network. It decides ties | [Source order](order.md) |
| Network | The list of all slots of one item | [Line up the words](guide/alignment.md) |
| Null | The empty content of a cell: the source has no token there. `pretty()` and `pyrover inspect` print it as `*`, and its key is `None` | [Contract](contract.md#24-candidate-key) |
| `null_conf` | The fixed confidence that a confidence class gives to the null, which has none of its own | [Use confidences](guide/confidence.md) |
| Policy | A step that changes decisions after the vote | [Write your own part](guide/custom-parts.md) |
| Reference | The correct text of an utterance | [Did it help?](guide/measuring.md) |
| Segment, in the bootstrap | One unit that the bootstrap draws again, for example an utterance or all utterances of one speaker. [Confidence intervals](evaluation.md) uses this meaning | [Did it help?](guide/measuring.md) |
| Segment, in time | A part of a recording with a start and an end. The [readers](io.md#segment-files) use this meaning |  |
| Slot | One position of the network, with one cell for each source. Slots count from 0 | [Line up the words](guide/alignment.md) |
| Source | One output that takes part in a vote | [Getting started](guide/getting-started.md) |
| Source key | The short name of a paper or a program in [Sources](sources.md), for example `fiscus1997`. It has no relation to the sources of a vote. `original` marks a class that is original to pyrover |  |
| System | The program or model that makes the outputs. One system gives one source to the vote of each utterance |  |
| Test set | Items with references that measure the final result, and that no choice has used | [Choose sources and settings](guide/choosing.md) |
| Tie | A slot where the two best candidates have the same score. See the [tie chain](contract.md#53-tie-chain) | [When a vote fails](guide/limits.md) |
| Token | One unit of a source, for example a word. It can have times and a confidence | [Use confidences](guide/confidence.md) |
| Voter | The part that gives each candidate its score | [Write your own part](guide/custom-parts.md) |
| Weight | The number of votes of a source. The default is 1 | [Trust some sources more](guide/weights.md) |
| WER | Word error rate: wrong, missing and extra words, divided by the words of the reference | [Did it help?](guide/measuring.md) |

---
[← Robustness](robustness.md) · [Home](index.md) · [API reference →](api.md)
