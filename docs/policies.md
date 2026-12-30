# Policies

**In short.** A policy is a rule that runs after the vote, for example to mark the words on which the sources disagree, so that a person can check them. You do not need this page to use ROVER.

New to this? Read [Write your own part](guide/custom-parts.md) first.

## A first example

```python
from pyrover import ROVER, Abstain

rover = ROVER(policies=[Abstain()])
print(rover(["the cat sat", "the hat sat", "the mat sat"]))  # the <?> sat
```

Each source has a different second word, so the policy `Abstain` writes the mark `<?>` in that place.

## Common tasks

- I want to mark the places where the sources disagree -> [Abstain](#abstain)
- I want to keep the words of a trusted source there -> [keep_anchor](#keep_anchor)
- I want to guard words such as "not" or numbers -> [Protect](#protect)
- I want to find guarded words that the result lost -> [Lost words](#lost-words)
- I want to let a language model change the vote -> [Blend](#blend)
- I want to run several policies -> [Policy order](#policy-order)
- I want to let a person or a program decide -> [Arbitrate](#arbitrate)
- I want to run a policy on a confusion network -> [Confusion networks](#confusion-networks)
- I want to see more examples -> [Examples](#examples)

## What a policy does

A policy is a callable `policy(result) -> None`. It changes the decisions of a `Result` in place. A decision is the outcome of the vote for one place of the text, a [slot](concepts.md#glossary).

A `ROVER` runs its policies in order, after the vote and after the time interpolation. Give an object, such as `Abstain()`: a class in `policies` raises `TypeError`. See the [contract](contract.md), section 1.

## Abstain

`pyrover.Abstain` replaces the vote of a contested slot. The code is in `pyrover/policies.py`.

```python no-run: a signature, not a program
Abstain(min_margin=0.0, min_agreement=None, outcome="mask", mask="<?>", anchor=0)
```

### Contested slot

Let `w1` and `w2` be the two largest `vote_weight` values of the candidates of the slot, with `w1 >= w2`. Let `T` be the summed weight of all sources. A slot is contested when one of these holds:

- `(w1 - w2) / T <= min_margin`
- `min_agreement` is not `None` and `w1 / T < min_agreement`

In plain words, a slot is contested when its two strongest candidates are close in support, whichever one the vote picked. A slot with one candidate is never contested. The two values do not depend on the tie chain, and the margin is never negative.

The policy changes no other decision. It never changes `candidates`, `score`, `margin` or `cells`.

Both limits must be finite numbers, else `ValueError`.

### Weight, not score

The rule compares `vote_weight`, not `score`. A voter such as `pyrover.voting.MinRiskVoter` can give two candidates of equal weight different scores, because the risk depends on the other candidates. The slot is still a tie in votes, so it is contested.

`vote_weight` is the summed source weight of the candidate. For a [confusion network](#confusion-networks), it is the summed posterior. `pyrover.voting.FrequencyVoter` and `MinRiskVoter` multiply it by their `null_penalty` for the null candidate. Other voters leave it as the summed weight.

### Outcomes

| Outcome | The decision gets | `key` | Flags |
| :--- | :--- | :--- | :--- |
| `"mask"` | One token `Token(mask, start, end)` | The mask value | `abstained` |
| `"null"` | No tokens | `None` | `abstained` |
| `"keep_anchor"` | The words of the anchor source | The key of the anchor cell | `kept_anchor` |

A mask also replaces a winning null candidate.

The times of a mask are the first start and the last end of the timed cells of the slot, over all sources. A null cell has no times and is skipped. When no cell has times, the mask has `None` times.

The policy runs after the interpolation, and the mask takes the span of its own cells only. A mask never gets interpolated times.

### keep_anchor

With `outcome="keep_anchor"`, `Abstain` puts the words of the anchor in each contested slot. The anchor here is the second source, which has the index 1. It has "a" in slot 2 and nothing in slot 4:

```python
from pyrover import ROVER, Abstain

keep = Abstain(outcome="keep_anchor", anchor=1)
print(ROVER(policies=[keep]).combine(["turn on the light please", "turn on a light"]).text)  # turn on a light
```

#### How do I name the anchor?

`anchor` is an index of `network.sources`, or a source name (`Hypothesis.source`). A name must match exactly one source, among the kept and the dropped sources together.

With `LVROVER`, `ISRIVote(nearest=...)`, `NBestROVER` and `MBRDecoding`, `network.sources` holds only the kept sources, so name the sources.

With N-best lists, the anchor is one hypothesis, and not a list:

- **`NBestROVER` and `MBRDecoding`.** A hypothesis has the name of its `NBestList` and its position in that list, from 1, for example `asr1#1`. The scores do not change the number, so `asr1#1` is the best text only when the caller put it first.
- **`combine_nbest` of `ConsensusMT` and `MultiSkeletonMT`.** The method gives no names. An index counts the hypotheses of all lists, one list after the other, from 0. To use a name, give the hypothesis its own `source`: `Hypothesis.of(text, source="asr1#1")`.

An `anchor` that is not exactly one source raises `ValueError`:

| Anchor | Message |
| :--- | :--- |
| An index outside `0 .. len(network.sources) - 1` | `anchor 5 is not a source index` |
| A name that matches no source or more than one source | `anchor 'x' names 0 sources, need exactly 1`, with the count of the matches |

On a result with no decisions, `Abstain` does nothing and does not check the anchor.

#### What does the decision get?

The decision keeps the cell of the anchor. It gets `weight = 0.0` and `key` set to the key of that cell (`None` for a null cell).

The anchor keeps its own words. Under `SplitMergeROVER`, two kinds of token are special:

- A token that the join made from several tokens of the anchor becomes those tokens again.
- A token that the `convention` table produced gives the words of its canonical form, and the decision gets the flag `convention`.

#### Which times do the words get?

A cell of the anchor is timed when all its tokens, parts included, have times. The parts keep their own times. Without times, the parts count as one cell for rule 2.

1. The anchor cell has times: the tokens stay as they are.
2. The anchor cell has tokens without times: the words take, in equal parts, the span of the timed cell with the largest source weight (merge order breaks a tie). The decision has the flag `time_borrowed`.
3. The anchor cell is null: the decision has no tokens.

In case 2, when no cell of the slot has times, the tokens stay as they are.

#### When does the vote stay?

A slot where the anchor is silent (a member gap, see [Member gaps](gaps.md)) keeps the vote. The decision does not change and gets no flag, because the anchor did not vote there.

A named source that the engine dropped (`Result.dropped`) counts as silent in every slot. So every slot keeps the vote when the anchor is such a source.

#### Which flags go away?

These flags of the vote do not stay on a changed decision, because they describe tokens that the policy replaced:

- Times: `time_borrowed`, `time_interpolated`.
- Splits and joins: `split_merge`, `convention`, `joined`.
- The way the vote chose: `class_choice`, `lm_choice`, `classifier_choice`, `poa_choice`, `priority_choice`, `char_vote`.
- Marks on the word: `unproposed`, `suspect`.

## Protect

`pyrover.Protect` guards the words of protected classes, such as negations, sides and numbers. The code is in `pyrover/policies.py`.

```python no-run: a signature, not a program
Protect(classes, action="flag", anchor="heaviest", mask="<?>")
```

`classes` maps a class name to a collection of values or to a predicate `value -> bool`. A `str` in the place of the collection raises `TypeError`: give a list. The same applies to `protect` of `Blend`.

### Which candidates are protected?

A candidate is protected when one of its values is in a class. A cell with several tokens has several values. The null candidate has none, unless a [custom key](#other-cases-of-critical-disagreement) gives `None` for a word.

The values of a candidate are:

- the token values of the cells of its supporters, each form included. With a key that folds case, `NOT` and `not` are two forms of one candidate, and the class `{"NOT"}` protects it.
- the values of its key. With the same key, the class `{"not"}` protects a candidate that all supporters wrote as `NOT`. A predicate gets the values of the key too.
- under `SplitMergeROVER`, the words that a source wrote before a join. The class `{"not"}` protects the candidate `cannot` that a source wrote as `can not`.
- for a token that the `convention` table changed, two sets of words: those that the source wrote, and those of the canonical form.

The joined word of `SplitMergeROVER` is a key. Here no source wrote `cannot`: the table joins `can not` to it, so the class `{"cannot"}` protects the candidate. Under `ROVER`, the same text gives two slots with the keys `can` and `not`, and this class protects neither.

```python
from pyrover import Protect, ROVER, SplitMergeROVER

sources = ["we can not go", "we can not go", "we may go"]
protect = Protect({"negation": {"cannot"}})
result = SplitMergeROVER(convention={"can not": "cannot"}, policies=[protect]).combine(sources)
print(result.text)  # we cannot go
print(result.decisions[1].key, sorted(result.decisions[1].flags))  # cannot ['convention', 'critical_disagreement', 'joined']
print([sorted(d.flags) for d in ROVER(policies=[protect]).combine(sources).decisions])  # [[], [], [], []]
```

### Rules

The rule is: a protected word is in dispute. The flag does not say that the output lost the word. The flags describe the decision as `Protect` finds it, after the earlier policies and before its own action.

| Flag | When the decision gets it |
| :--- | :--- |
| `critical_disagreement` | It has two or more candidates, of which at least one is protected, or it is one of the [other cases](#other-cases-of-critical-disagreement). This is a critical disagreement. |
| `critical_override` | It has a critical disagreement, no earlier policy made it [final](#policy-order), the [reference cell](#the-reference-cell) exists, and the key of that cell differs from the key of the decision. The action `"keep_anchor"` does not set it. |

#### The reference cell

The reference cell is the cell of the one source with the largest weight. When two or more sources share the largest weight, there is no reference cell.

With `anchor` set to a source index (of `network.sources`) or a source name, the reference cell is the cell of that source. A source named `"heaviest"` cannot be selected by name.

An `anchor` that is not exactly one source raises `ValueError` with the two messages of [keep_anchor](#keep_anchor). `Protect` checks the anchor on every call, with every action.

A reference source that is silent in the slot (a member gap, see [Member gaps](gaps.md)) did not vote there. The slot has no reference cell: no `critical_override`, and `"keep_anchor"` does not switch. The action `"abstain"` still masks. A named reference source that the engine dropped is silent in every slot.

A reference cell whose key is not one of the candidates has the same effect. `LVROVER` counts only the tokens on its path, so the reference token can be off the path.

#### Other cases of critical disagreement

The first two cases are decisions with one candidate only. The third case can have one candidate or more.

**A custom key** can put a protected word and an unprotected word in one candidate. A decision with this candidate only has a critical disagreement.

The null candidate can also be the one candidate: the key gives `None` for the protected word of one source, and another source has no word there and is not silent in a [member gap](gaps.md). This decision has a critical disagreement too.

When all forms of the candidate are protected, or its key is, the forms are one word for the key, and nothing is in dispute. So do not use a key that gives one key to two protected words that differ in meaning, such as two numbers.

**A join of `SplitMergeROVER`** can put different words in one candidate, for example `not able` and `notable`. A decision with this candidate only has a critical disagreement when one of these holds:

- two of its sources wrote different protected words.
- a source wrote a protected word and the output does not hold it.

So `can not` against `cannot` has one for the class `{"not"}`, also when the output is `can not`. The same rule applies when the spelling of the whole text splits a protected `notable` into `not able`. When the `convention` table gives both sources the same protected words, nothing is in dispute.

**A class can leave a word out of the candidates:**

- `LVROVER`: a word off its path.
- `ISRIVote`: the reject character.
- The subclasses of `pyrover.stacked.StackedROVER`: a tag that the model scores 0.

The decision has a critical disagreement when a source wrote such a word in the slot, the word is protected, and the output of the decision does not hold it. It can have one candidate only.

#### Rare case: a word with no key

A word whose key is `None` is no word for the vote. When every source wrote such a word, the words go away. Without a `convention` table, there is no flag when all of these words are protected, or none is. When only some are, the decision has a critical disagreement.

Protected words that go away with no flag are in [`lost_words`](#lost-words). When the reference source wrote a protected one, the slot has no reference cell.

### Actions

| Action | On a critical disagreement, when no earlier policy made the decision [final](#policy-order) |
| :--- | :--- |
| `"flag"` | Only the flags. |
| `"keep_anchor"` | When a reference cell exists, the decision gets `kept_anchor`, and this action adds no `critical_override`. When the key of that cell differs from the key of the decision, the decision also switches to the candidate of the reference cell. When the output form does not hold a protected word of the reference cell, the decision takes the form of the reference cell. |
| `"abstain"` | The decision becomes the mask token `mask`, as with `Abstain(outcome="mask")`. It gets `abstained`. |

A reference cell that is not a candidate is no reference cell. So `"keep_anchor"` keeps the output of the vote there, with `critical_disagreement` and no `kept_anchor`: the class left the word out on purpose. `"abstain"` masks the slot.

Two kinds of text are in no slot, so a protected word in them gives no flag. `Result.lost_words` holds these words.

- A source that the engine dropped (`Result.dropped`): for `LVROVER` by its token count, for `NBestROVER` and `MBRDecoding` a hypothesis of an N-best list with the weight 0, and for `ISRIVote` with `nearest`.
- The characters after the end of a region of `ISRIVote`.

### Lost words

After its actions, `Protect` compares each source, dropped or not, with the output. `Result.lost_words` gets a pair `(source, word)` when the source wrote a protected word more times than the result holds it. The result holds a word in these places:

- each output token.
- each cell of a decision with the flag `critical_disagreement`, because the flag already points to the word. So a mask of `abstain` adds no pair for the words of its slot.

A slot counts the word as many times as the cell or the output of the slot with the most.

Two words are the same word when the key of the network gives them one key. A word whose key is `None` is the same only as an equal word.

Each pair occurs once. `Result.to_dict` holds the pairs in `lost_words`.

- `word` is the word as the source wrote it.
- `source` is the name of the source. A source with no name, or with a name that a second source has, has its index in `network.sources` followed by `dropped`.

That index depends on the class:

| Class | The order of the sources |
| :--- | :--- |
| `ROVER` | The position that the caller gave. |
| `LVROVER`, and `NBestROVER` and `MBRDecoding` with N-best lists | The kept sources in the order of the caller, then the dropped ones in the order of the caller. With lists, a number counts hypotheses. |
| `ISRIVote` with `nearest` | The voting texts in the order of their distance, then the others in the order of the caller. |

```python
from pyrover import LVROVER, Protect

rover = LVROVER(policies=[Protect({"negation": {"not"}})])
result = rover.combine(["we can go", "we can go", "we can not go"])
print(result.text)  # we can go
print(result.lost_words)  # ((2, 'not'),)
```

A number indexes `network.sources` followed by `dropped`, and not the list of the caller. Here the caller gave the lost source first. `(*result.network.sources, *result.dropped)[i]` gives the source of index `i`:

```python
from pyrover import LVROVER, Protect

rover = LVROVER(policies=[Protect({"negation": {"not"}})])
result = rover.combine(["we can not go", "we can go", "we can go"])
source, word = result.lost_words[0]
hyp = (*result.network.sources, *result.dropped)[source]
print(source, word, [t.value for t in hyp.tokens])  # 2 not ['we', 'can', 'not', 'go']
```

#### What does the check not see?

The check counts words and does not compare positions. When the output holds the word in one place, a source that wrote it in another place gets no pair.

A flagged decision hides such a word too. `LVROVER` on `we not go`, `we do go` and `we go not now` drops the third source and gives no pair, because slot 1 has the flag, although that source wrote `not` at another place.

A policy that runs after `Protect` can change the output, and `Protect` does not see that change.

A chunk of `Result.chunks` starts with no lost words, because a pair belongs to the whole result. `Protect` on a chunk compares only the words in the slots of the chunk, so it does not see dropped sources.

### Output times after a switch

A switch uses rules 1 and 2 of the output [times](times.md), as the vote does. The tokens of the new candidate come from its output form (or from the form of the reference cell, see [Actions](#actions)).

- When a supporter of that form has times, the tokens keep their own times.
- Otherwise they take the span of the timed cell with the largest source weight, and the decision gets `time_borrowed`.

The flags `time_borrowed`, `time_interpolated`, `split_merge`, `convention`, `joined` and `unproposed` of the old winner do not stay. A switch to a candidate with no source (see [contract](contract.md)) sets `unproposed`.

Under `SplitMergeROVER`, a candidate that is a joined word gives the words that its supporter wrote, not the respelled form of the vote. When the token of the supporter came from the `convention` table, the switch gives the words of the canonical form and sets the flag `convention`.

## Arbitrate

`pyrover.Arbitrate` lets a judge of the caller choose the words of each run of contested slots. The judge can be a person, a rule or a language model. The library calls no model. Original to pyrover. The code is in `pyrover/policies.py`.

```python no-run: a signature, not a program
Arbitrate(judge, min_margin=0.0, min_agreement=None, context=3, free_form=False)
```

### Spans

A span is a run of adjacent contested decisions, and the policy calls `judge(span)` once for each span, from left to right. A slot is contested by the [rule of `Abstain`](#contested-slot), with the same `min_margin` and `min_agreement`. A decision with a [final flag](#policy-order) is not part of a span, and it ends the run.

`span` is a `ContestedSpan`, a frozen dataclass:

| Field | Value |
| :--- | :--- |
| `left` | The last `context` token values of the output before the span |
| `right` | The first `context` token values of the output after the span |
| `forms` | A tuple of `SpanForm(values, sources, weight)` |

The context is the current output. It holds the masks of earlier policies and the answers of the judge for the spans on the left. `context` is an `int` of 0 or more, else `ValueError`.

#### What is a form?

A form is the tuple of the words that the slots of the span hold for a source. A source that wrote nothing there gives the empty tuple. Sources with equal words share one `SpanForm`:

- `sources` holds indexes of `network.sources` in merge order.
- `weight` is their summed weight.

The forms are in the order of weight, heaviest first, then merge order. A form can be a word sequence that the vote does not give, and the vote can give a sequence that no form holds.

A source that is silent in one slot of the span (a member gap, see [Member gaps](gaps.md)) gives no form. Thus `forms` can be empty. Then the policy calls the judge only with `free_form=True`, and otherwise the vote stays.

Two classes have their own forms:

- Under `ISRIVote`, a form holds only the characters of the voted rounds, so it can be a part of the text of the source.
- Under `SplitMergeROVER`, the words of a form are the words that the source wrote, as in [keep_anchor](#keep_anchor).

### Answers

| The judge returns | Result |
| :--- | :--- |
| `None` | The vote stays. No decision changes and no decision gets a flag. |
| The `values` of a form | Each decision of the span gets the words of one source of the form. |
| Another tuple, with `free_form=True` | The tuple is a free form. |
| Another tuple with `free_form=False`, an object that is not a tuple, or a free form with `None` in it | `ValueError`, and no slot of the span changes |

Each decision of an answered span gets the flag `arbitrated`. An answer that equals the words of the current output changes no token. A decision whose key and words are those of the answer keeps its tokens, times and flags, and gets only `arbitrated`.

#### How does an answer become words?

**A source form.** The policy takes the cells of the source of the form with the largest weight, then the first in merge order. Each changed decision gets the words of that cell, with its own times or borrowed times, by the rules of [keep_anchor](#keep_anchor).

Its key is the key of the cell, and a null cell gives a decision with no tokens.

**A free form.** The words go to the slots of the span in order. With `n` slots and `k` words, slot `i` (from 0) takes the words `ceil(i * k / n)` to `ceil((i + 1) * k / n) - 1`.

One word for three slots goes to the first slot. Five words for three slots go 2, 2 and 1.

- The key of a decision is the key of its words.
- Each changed decision gets `unproposed`, because no source wrote the form.
- Its tokens have no confidence.
- The tokens share the span of the timed cell of their slot with the largest weight, in equal parts, and the decision gets `time_borrowed`. A slot with no timed cell gives tokens with no times.

#### What stays the same?

The policy changes only output tokens, keys, flags and `time_source`. `candidates`, `score`, `margin`, `agreement`, `weight`, `cells` and the network stay as the vote left them. Each source still reads back from the network.

The times that the vote interpolated are not computed again, and the output starts can decrease, as after [a switch](#output-times-after-a-switch).

`arbitrated` is a final flag. The judge saw the context, which the votes of one slot do not show, so a later `Abstain` or `Blend` must not undo the answer. A span that the judge left (`None`) is not final.

### Example

Three sources write a name in three ways, so three adjacent slots make one span. `min_margin=0.4` also selects the last slot, with two votes against one, and the judge leaves that span.

```python
from pyrover import ROVER, Arbitrate

sources = [
    "please call doctor Ann Lee at nine",
    "please call Dr. Anne Leigh at nine",
    "please call the Annie Li at night",
]


def judge(span):
    print(span.left, [" ".join(f.values) for f in span.forms], span.right)
    if "Dr. Anne Leigh" in [" ".join(f.values) for f in span.forms]:
        return ("Dr.", "Anne", "Leigh")
    return None


result = ROVER(policies=[Arbitrate(judge, min_margin=0.4)]).combine(sources)
print(result.text)
print([sorted(d.flags) for d in result.decisions])
```

Output:

```text
('please', 'call') ['doctor Ann Lee', 'Dr. Anne Leigh', 'the Annie Li'] ('at', 'nine')
('Anne', 'Leigh', 'at') ['nine', 'night'] ()
please call Dr. Anne Leigh at nine
[[], [], ['arbitrated', 'tie'], ['arbitrated', 'tie'], ['arbitrated', 'tie'], [], []]
```

### A judge with a language model

A prompt recipe:

1. Give the model the context and a numbered list of the forms, and ask for one number.
2. Ask for 0 when the model is not sure.
3. Map every other reply to `None`, so that a bad reply keeps the vote.

`ask` is a function of the caller that sends a prompt and returns the reply text. The stub below replaces it.

```python
from pyrover import ROVER, Arbitrate

PROMPT = """Several transcribers wrote the same speech. They differ at [?].

Text: {left} [?] {right}

Choices for [?]:
{choices}

Reply with the number of the choice that fits. Reply 0 if you cannot tell. Reply with the number only."""


def make_judge(ask):
    def judge(span):
        choices = "\n".join(
            f"{i}. {' '.join(map(str, f.values)) or '(nothing)'}" for i, f in enumerate(span.forms, 1)
        )
        prompt = PROMPT.format(left=" ".join(map(str, span.left)), right=" ".join(map(str, span.right)), choices=choices)
        reply = ask(prompt).strip()
        if reply.isdigit() and 1 <= int(reply) <= len(span.forms):
            return span.forms[int(reply) - 1].values
        return None

    return judge


def stub(prompt):
    print(prompt)
    return "2"


rover = ROVER(policies=[Arbitrate(make_judge(stub))])
print(rover(["the cat sat", "the hat sat", "the mat sat"]))
```

Output:

```text
Several transcribers wrote the same speech. They differ at [?].

Text: the [?] sat

Choices for [?]:
1. cat
2. hat
3. mat

Reply with the number of the choice that fits. Reply 0 if you cannot tell. Reply with the number only.
the hat sat
```

The prompt does not give the weights or the number of sources for each form. Add them to measure whether they help.

### What to expect

pyrover has no measurement of `Arbitrate` with a language model or any other judge.

Ma et al. 2024 (arXiv:2409.09554v2, key `ma2024` in [sources](sources.md)) measured zero-shot correction of recognised speech with GPT-4, on whole sentences. No result below is for spans.

**Several recognisers** (Table XI, LibriSpeech test other): the input is a list of five hypotheses from two recognisers.

- The baseline is ROVER on that list.
- "Closest" lets GPT-4 write freely, then takes the hypothesis of the list with the smallest edit distance to the reply.
- "Free" keeps the reply.

| Input, word error rate in % | ROVER | GPT-4, closest | GPT-4, free |
| :--- | ---: | ---: | ---: |
| Whisper small.en and a Transducer | 5.95 | 5.00 | 4.72 |
| Whisper small and small.en | 6.82 | 5.80 | 5.70 |

"Closest" gives 16 % and 15 % fewer errors than ROVER.

**One recogniser** (Table IV): here GPT-4 must select one hypothesis of the N-best list. The baseline is the first hypothesis.

| Test set, word error rate in % | Transducer | Transducer with GPT-4 | Whisper small.en | Whisper small.en with GPT-4 |
| :--- | ---: | ---: | ---: | ---: |
| LibriSpeech test other | 6.90 | 6.55 | 7.37 | 7.17 |
| TED-LIUM3 | 13.53 | 11.91 | 3.89 | 4.58 |
| Artie Bias | 23.67 | 20.97 | 9.03 | 8.46 |

Limits of these numbers:

- The judge of the paper sees whole sentences. `Arbitrate` shows it a span and a context of a few words.
- Table XI has one test set, and the order of the hypotheses in each list was chosen by its ROVER result.
- The model can have seen test text in its training. Section VI-E of the paper finds some such contamination for GPT-4 on LibriSpeech and TED-LIUM3.
- A judge can make the output worse, as for Whisper small.en on TED-LIUM3.

Measure the judge on your data with [`edit_counts`](metrics.md) and the [paired bootstrap](evaluation.md) against the vote without the policy. A free form also lets the judge write words that no source heard.

## Blend

`pyrover.Blend` lets an external scorer, such as a language model, change the vote under rules.

```python no-run: a signature, not a program
Blend(scorer, threshold=5.0, protect=None)
```

`scorer(decision, network)` returns a mapping from candidate key to a score. A higher score is better, for example a log probability.

- A key that is not a candidate is ignored, because the output takes only candidate words.
- A candidate that the scorer leaves out has no score, and the scorer cannot choose it.

`protect` is `None` or a `classes` mapping as in `Protect`, with the same rule for a protected candidate.

### Rules

Let `v` be the key of the decision, after earlier policies. Let `s` be the scored candidate with the highest score. The earlier candidate in the ranking wins an equal score. The first rule that holds applies:

1. When no candidate has a score, or `s` equals `v`, nothing changes.
2. When `protect` is given and `v` or `s` is protected, nothing changes. The decision gets `scorer_blocked`.
3. When the two largest `vote_weight` values of the slot are equal, and `s` has that `vote_weight`, the decision switches to `s`. It gets `scorer_tiebreak`. Any score margin is enough.
4. When `score(s) - score(v)` is at least `threshold`, the decision switches to `s`. It gets `scorer_override`. A missing score of `v` counts as minus infinity.
5. Otherwise nothing changes.

A switch sets the times and the time flags as `Protect` does.

Details of these rules:

- Rule 3 uses the two largest values, not the first two ranked candidates, as `Abstain` does.
- The null candidate can win by rule 4, and the word is removed.
- With `threshold=float("inf")`, only a tie or an infinite score difference switches the decision, for example when `v` has no score.
- `protect` guards the candidates only. A word that the class left out of the candidates is lost in the vote, not by the scorer, so `Blend` gives no flag for it. `Protect` does.

### Policy order

A `ROVER` runs its policies in the order of the `policies` list. Put `Protect` before `Blend`. Then the word that `Protect` keeps is final, and `protect` guards the same words in the slots that `Protect` only flags.

A decision is final when it has one of these flags from an earlier policy:

| Final flag | The decision holds |
| :--- | :--- |
| `abstained` | A mask or a null |
| `kept_anchor` | The word of an anchor |
| `arbitrated` | The answer of a judge |

`Abstain`, `Protect`, `Arbitrate` and `Blend` do not change a final decision. `Protect` still adds `critical_disagreement` to it.

`Arbitrate` with the other policies:

- `Arbitrate` can change a word that `Protect` only flags, so use the action `"keep_anchor"` or `"abstain"` to guard it.
- `Abstain` after `Arbitrate` masks the contested slots that the judge left.

A switch by `Protect` or `Blend` does not change `weight`.

## Confusion networks

The four policies also work on the result of [ConfusionNetworkCombination](algorithms/ConfusionNetworkCombination.md) and [MaxPosteriorCombination](algorithms/MaxPosteriorCombination.md). A source token there is a bin of words with posteriors, so a policy reads it by the rules of this section.

All these rules are choices of pyrover. Hoffmeister et al. 2006, the source of the vote, has no such policy.

**The candidates.** A candidate is a word, or the null word, with a posterior above 0 in one bin of the slot or more. Its `vote_weight` is the sum over the sources of the source weight times the posterior of the word. Both classes use this sum, so `MaxPosteriorCombination` can give a winner that does not have the largest `vote_weight`.

**The words of a source** are the best words of its bins. The best word is the first entry of the `Bin`: the largest posterior, then the smallest `repr`, with null last. A null best word gives no word.

| Rule | On a confusion network |
| :--- | :--- |
| Contested slot (`Abstain`, `Arbitrate`) | `w1` and `w2` are posterior sums. `(w1 - w2) / T` is the difference of the two largest mean posteriors, and `min_agreement` is a limit for the largest one. |
| `Abstain` with `"keep_anchor"` | The decision gets the best word of the anchor's bin, with its posterior as confidence. |
| Times of a mask, of `Abstain` with `"keep_anchor"` and of `Arbitrate` | A bin with times counts as a timed cell, also when its best word is null. |
| Times after a switch by `Protect` or `Blend` | As in the vote of the class: the times of the bin of the supporter with the largest weight times posterior, among the bins with times. When no supporter has times, the token has none, and nothing is borrowed. |
| `Arbitrate`: the forms | A form is the best words of the bins of one source over the span. `weight` is the summed source weight. |
| `Protect`: in dispute | A slot with two or more candidates, one of them protected. |
| `Protect`: reference cell, `"keep_anchor"` | The best word of the bin of the reference source. A switch gives this word with its score in the vote as confidence. |
| `Protect`: lost words | A source wrote the best words of its bins, and no other word. |
| `Blend`: a tie of the votes | The two largest posterior sums are equal. |
| `Blend`: `protect` | A candidate is protected when its word is in a class. The other words in the bins of its supporters do not count. |

- Two sums of posteriors are seldom equal, and the comparison has no tolerance for float rounding: .1 + .2 is not .3. Give `Abstain` and `Arbitrate` a `min_margin` above 0.
- A protected word with a posterior of 0.001 in one bin is a candidate, so `Protect` flags the slot. Remove the entries that you do not want to count before you build the `ConfusionNetwork`, and give `normalize=True`.
- The scorer of `Blend` gets the words in `decision.candidates`. The tokens of its argument `network` hold `Bin` objects. The same holds for a policy of your own.

## Examples

Three sources disagree on one word. The slot has no majority, so it becomes a mask.

```python
from pyrover import ROVER, Abstain

rover = ROVER(policies=[Abstain()])
rover(["the cat sat", "the hat sat", "the mat sat"])
# 'the <?> sat'
```

The anchor keeps its own word and borrows the times of the source that has them.

```python
from pyrover import ROVER, Abstain, Token as T

rover = ROVER(policies=[Abstain(outcome="keep_anchor", anchor=0)])
result = rover.combine([[T("x")], [T("y", 1.0, 2.0)]])
decision = result.decisions[0]
print(result.text, result.tokens[0].start, result.tokens[0].end)  # x 1.0 2.0
print(sorted(decision.flags), decision.weight)  # ['kept_anchor', 'tie', 'time_borrowed'] 0.0
```

A side word is in dispute. The source with the largest weight wrote `destra`, but the other two sources outvote it. `Protect` flags the override.

```python
from pyrover import ROVER, Protect

rover = ROVER(policies=[Protect({"side": {"destra", "sinistra"}})])
result = rover.combine(["la porta destra", "la porta sinistra", "la porta sinistra"], weights=[2.0, 1.5, 1.5])
print(result.text)  # la porta sinistra
print(sorted(result.decisions[2].flags))  # ['critical_disagreement', 'critical_override']
```

A scorer overrules a vote of two against one, because its margin of 12 is above the threshold of 5.

```python
from pyrover import ROVER, Blend

scores = {"margherita": 0.0, "margarita": -12.0}
rover = ROVER(policies=[Blend(lambda decision, network: scores)])
result = rover.combine(["torta margherita", "torta margarita", "torta margarita"])
print(result.text)  # torta margherita
print(sorted(result.decisions[1].flags))  # ['scorer_override']
```

---
[← Output times](times.md) · [Home](index.md) · [Chunks →](chunks.md)
