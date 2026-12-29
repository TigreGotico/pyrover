# NaiveBayesROVER

**In short.** `NaiveBayesROVER` learns the habits of each source, for example that one often writes `a` where the correct text has `b`. It learns them from practice items with correct answers. In a vote it asks which answer best explains what all the sources wrote.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, NaiveBayesROVER

references = list("bbbbaaaa")
items = [list("aab"), list("aab"), list("bab"), list("bbb")] + [list("aaa")] * 4
rover = NaiveBayesROVER(tokenizer=list, detokenizer="".join, smoothing=0).fit(items, references)

print(rover.accuracies)                                     # (0.75, 0.625, 1.0)
print(ROVER(tokenizer=list, detokenizer="".join)(list("aab")))   # a
print(rover(list("aab")))                                   # b
```

Two sources write `a` and one writes `b`, so plain `ROVER` gives `a`. This class gives `b`: in practice the two often wrote `a` for `b`, and the third never wrote `b` for `a`.

`smoothing` is a number that is added to each count, so that a mistake that practice never showed stays possible. The example sets it to 0, and the default of 1 gives `b` too.

## When to use it

- Use it when you have items with correct answers, and each source makes its own typical mistakes, as OCR engines do.
- Do not use it when you have no correct answers (use [DawidSkeneROVER](DawidSkeneROVER.md) or [OneCoinROVER](OneCoinROVER.md)).
- When the sources share mistakes, compare the class with your best source first, on items that you did not give to `fit`. The class counts each copy of a mistake as separate proof, also when the practice items show the mistake.
- Do not use it when you set `smoothing=0` and have few practice items: one mistake that practice never showed can rule out the right answer.

**Label: special case.** In a simulation of OCR engines, `NaiveBayesROVER` with `smoothing=1` had fewer errors than `ROVER` ([OCR result](../domains/ocr.md#result)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

Naive Bayes is a method that multiplies the chances from each source as if the sources were independent. The prior of a key is how often the key occurs in the correct texts. A logarithm turns that product into a sum. Other words are in the [glossary](../concepts.md#glossary).

`NaiveBayesROVER` is a ROVER whose vote is the naive Bayes classifier of Boschetti et al. (2009). It works in two parts:

- **Training.** The class counts, on items that have a reference, how often each source gives the key c where the reference has the key x.
- **Vote.** In a slot, it chooses the key x that has the highest product of these probabilities and of the prior of x. The winner is always a key that at least one source gave.

The paper votes on the characters of three OCR engines. The class takes any tokens.

## About the example

The training set has 8 items with one token each and 3 sources. The example sets `smoothing=0`, the rule of the paper. Sources 0 and 1 often write a where the reference has b. Source 2 is right in all items.

For the sources a, a and b, `ROVER` takes the word of the two weak sources. The Bayes vote takes the word of the reliable source. The reason is that the weak sources have the probability 1/2 and 3/4 of writing a for b, and the reliable source never writes b for a.

### The calculation by hand

N = 8 and P(a) = P(b) = 4/8. For the slot a, a, b:

- b: 4/8 * P_0(a | b) * P_1(a | b) * P_2(b | b) = 4/8 * 2/4 * 3/4 * 4/4 = 3/16.
- a: 4/8 * 4/4 * 4/4 * P_2(b | a) = 4/8 * 0 = 0.

So b wins.

For the slot b, b, a, both candidates have a zero factor, so all scores are `-inf`. The best source in training is source 2, so the winner is its key, a.

With `smoothing=1` there are K = 3 keys: a, b and null. The same slot b, b, a then has a winner by score:

- b: 5/11 * 3/7 * 2/7 * 1/7 = 30/3773.
- a: 5/11 * 1/7 * 1/7 * 5/7 = 25/3773.

So b wins.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `smoothing` | 1.0 | The count that is added to every count of the table. A finite number of at least 0. A negative number, `nan`, `inf`, a bool and a non-number raise `ValueError`. |
| `order` | `"accuracy"` | The merge order: `"accuracy"` or `"given"`. Another value raises `ValueError`. |

The other keyword arguments go to `ROVER`. `order` and `cost` go to the aligner. So with an `aligner` the class needs `order="given"`, and the aligner holds the order.

The class sets its own voter, and the table is the weight, so it takes no `voter`, `gaps` or `weights`. These calls are errors:

| Call | Result |
| :--- | :--- |
| `voter` | `TypeError` |
| `gaps` or `weights`, in the constructor or in `combine` | `TypeError` |
| `combine` before `fit` | `ValueError` |
| a network with another number of sources than the fit | `ValueError` with both numbers |

### A second fit

A failed `fit` leaves the earlier fit as it was. A second `fit` replaces it. The tables stay private. `accuracies` is public.

## Algorithm

### How the paper trains

Boschetti et al. (p. 5) align first: "The adjusted OCR output has been aligned to the ground truth by a dynamic programming alignment algorithm".

Formula (1) is the probability that the output a stands for the ground truth b. It is "the number of occurrences of the current alignment, C(a → b), divided by the total number of occurrences of the b character (or n-gram) in the ground truth, C(b)".

The paper multiplies it with the cube root of C(b) / N, "for the sake of efficiency", so that the prior needs no search at vote time.

### How the paper votes

The paper describes the vote on pp. 6 and 7.

The probability that a position holds x, given the characters c1, c2 and c3 of three engines, is P(e0 = x | e1 = c1, e2 = c2, e3 = c3) (Eq. 2). The paper takes the naive Bayes form and drops the denominator, which is the same for every x (Eq. 5):

```
x0 = argmax P(e1 = c1 | e0 = x) * P(e2 = c2 | e0 = x) * P(e3 = c3 | e0 = x) * P(e0 = x)
```

Eq. 6 is the same for n engines, with the prior as a factor P(e0 = x) to the power 1/n. That is the form that the stored cube root serves.

pyrover uses Eq. 5 for n sources: the product over the sources of P(c_i | x), times P(x) once. It sums the logarithms, so a long product cannot underflow.

### Which keys can win

The candidates of a slot are the keys that the sources gave. The paper limits the vote in this way to "the current study, which is limited to the selection among characters provided by at least one engine" (p. 6).

The paper also says: "a triple agreement is unprocessed and in case of probability equal to zero, the output of the first engine (FineReader, in this case) is selected" (p. 7). FineReader is the engine with the best accuracy in training.

## Steps in pyrover

### Training

`fit(hyps_list, references)` takes one list of sources for each item and one reference for each item.

1. For each item, the engine aligns the reference and the sources together with its own tokenizer, normalizer and aligner. The reference is the first source. The alignment is the one of `BayesROVER.fit`.
2. Each slot of the network counts once. This holds for a slot where only the reference has a token, where only some sources have tokens, and where only sources have tokens.
3. A slot has the key x of the reference cell, and for each source i the key c of its cell.
4. A cell with no token has the null key, which is a key like any other:
   - a reference with no token in a slot (an inserted token of a source) gives x = null
   - a source with no token where the reference has x gives c = null
5. `C_i(c, x)` is the number of slots where the reference has the key x and source i has the key c. `C(x)` is the number of slots where the reference has x. `N` is the number of slots.
6. `P_i(c | x) = C_i(c, x) / C(x)` and `P(x) = C(x) / N`.

`C(null)` is the number of slots where the reference has no token: a slot that only some sources fill. The source counts and the prior use the same slots: every slot of every item. Every source has a cell in every slot, because `NaiveBayesROVER` takes no `gaps` rule.

The training differs from the paper in these ways, and each is a choice of pyrover:

- **Alignment.** The paper aligns each engine to the ground truth on its own (p. 5). Here, one multiple alignment holds the reference and all sources of an item.
- **`N`.** In the paper, N is the number of characters. Here, it is the number of slots.
- **Slots with no reference token.** Here, a slot where the reference has no token counts.
- **Smoothing.** The paper has none. See [Smoothing](#smoothing).
- **Keys.** The paper also counts n-grams of 2 to 4 characters. Here, a key is one token.
- **Prior.** The paper stores each probability multiplied with the cube root of C(b) / N. Here, the prior is a separate table.

An item with no token in the reference and in all sources has no slot, so it adds nothing. When no item has a token, `fit` raises `ValueError`.

### Vote

The vote of a slot gives each candidate key x the score

```
log P(x) + sum over the sources i of log P_i(c_i | x)
```

where c_i is the key of source i in the slot, null when it has no token. The highest score wins. A probability of 0 gives `-inf`. The score is in `Decision.score`, and in the score of each candidate.

A slot where all sources agree has one candidate, so the vote cannot change it. The slot still gets its score.

After `fit`, `accuracies` is a tuple with one number for each source: the share of the slots where the source has the key of the reference. It is in the order of the caller.

## Unseen events

A pair (c, x) that the training never held needs a rule. With a `smoothing` above 0, no score is `-inf`: see [Smoothing](#smoothing).

### When every score is `-inf`

With `smoothing=0`, any pair (c, x) that the training never held has probability 0. A slot can have no candidate with a score above `-inf`. Then the winner is the candidate of the first source in merge order, as in the paper ("the output of the first engine").

The tie chain of this class is `score`, then the position in merge order of the first source of the candidate. Thus the chain gives this rule with no extra code. The source can have no token in the slot. Then its null key is the winner, as for any source.

### Which source is first

The default is `order="accuracy"`: the sources sorted by their training accuracy, best first. A tie goes to the caller order. Before a `fit`, and in a `fit`, the merge order is the caller order.

With `order="given"`, the merge order is the caller order, and the first source of the caller wins when every score is `-inf`.

The default is a choice of pyrover. The paper uses the accuracy rating to choose which pairs of engines to align first: "it is enough to rate each engine according to the average accuracy value established during the training process" (p. 6).

The paper picks FineReader, the engine with the highest accuracy, when the probability is zero (p. 7).

### A key that the references never held

With `smoothing=0`, a candidate x with C(x) = 0 has P(x) = 0, so its score is `-inf`. Such a candidate cannot win against a candidate with a finite score.

The rule is a choice of pyrover. The paper has the same zero: when the training sets lack an error pattern, "the probability for a correct item is zero" (section 3.5, p. 7).

### A key that a source never gave in training

A source can give a key c with no known x for which the training held the pair (c, x). This makes every candidate `-inf`. With the default `order`, the best source then decides. This case is common for OCR with rare characters. Use `smoothing` to avoid it.

### The margin of two candidates at `-inf`

The `margin` of a slot with two candidates at `-inf` is 0.0, not `nan`.

### Smoothing

`smoothing=a` with a > 0 adds a to every count of the table. This is a choice of pyrover. The paper has no smoothing.

Let K be the number of different keys that the training holds in the references and the sources, the null included. Then:

```
P_i(c | x) = (C_i(c, x) + a) / (C(x) + a * K)
P(x)       = (C(x) + a) / (N + a * K)
```

With a > 0 no score is `-inf`:

- A pair that the training never held has the count 0 and gets a.
- A key x that no reference holds has C(x) = 0 and `P_i(c | x) = 1 / K`.
- A key that is not in the training gets the same count as an unseen key of the table.

`smoothing` is read at `fit`. Another value needs another `fit`.

`smoothing=0` is the rule of the paper: when every candidate has the probability 0, the best engine decides (with the default `order`). The default `smoothing=1.0` is a choice of pyrover. The reason is measured in the simulation of [OCR](../domains/ocr.md):

- With 0, the class has a higher character error rate than `ROVER` in all 5 seeds of the setting `independent` and in the mean of the setting `shared`.
- With 1, it has a lower rate in all 10 runs.

## Limits

### Sources that share errors

The sources must err independently of each other given the true key. This is the conditional independence of Eq. 4. Sources that share a model, a training set or a decoder make the same errors.

The product treats the errors of two sources as independent events. So two sources that always err together count as two pieces of evidence, and the product counts their agreement twice.

See [OneCoinROVER](OneCoinROVER.md) for the quote of Ghahramani and Kim (2003): several poor classifiers with highly correlated mistakes bias the result toward majority voting.

### Other limits

- The paper counts n-grams of 2 to 4 characters in its error file, in addition to single characters. This class counts single tokens only.
- A slot that the network cuts differently from the reference counts as it is. An alignment error counts as an error of the source.
- With `smoothing=0`, a pair that the training never held makes the product of its candidate 0.
- When the highest scores are equal, the merge order decides, with any `smoothing`. By default, the most accurate source is first in that order.
- The scores are rounded sums of logarithms, so two equal products can give scores that differ in the last digit. Then the higher score wins.
- The cost is one dictionary lookup for each source and candidate. The tables grow with the number of different pairs in the training.
- The paper tests three OCR engines on ancient Greek print. See [OCR](../domains/ocr.md) for a simulation with invented data.
- With `smoothing=0`, a score can be `-inf`, and the margin of a finite winner against a `-inf` rival is `inf`. `Result.to_dict()` then holds non-finite floats. The default `smoothing=1` gives finite scores and margins.
- The policies `Abstain`, `Protect` and `Blend` count the sources. They do not read the score.

## Source

Key `boschetti2009`: Boschetti et al. (2009), section 3.3 (p. 5, Eq. 1), section 3.4 (pp. 5 to 7, Eq. 2 to 6) and section 3.5 (p. 7). Original to pyrover: the sum of logarithms, the null as a key, the smoothing, the margin 0.0, and the rule for a key that the references never held. See [sources](../sources.md).

---
[← ClassAwareROVER](ClassAwareROVER.md) · [Home](../index.md) · [IROVER →](IROVER.md)
