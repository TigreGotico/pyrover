# DawidSkeneROVER

**In short.** `DawidSkeneROVER` learns how each source mixes up a few fixed answers, such as `spam` and `ham`. It needs no correct answers, only many items from the same sources. A filter that often misses spam but never blocks a good message is then believed when it says `spam`.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, DawidSkeneROVER, OneCoinROVER

items = (
    [["spam", "spam", "spam"]] * 3 + [["spam", "spam", "ham"]] * 5 + [["ham", "ham", "ham"]] * 8
    + [["ham", "spam", "ham"], ["spam", "ham", "ham"]]
)
rover = DawidSkeneROVER().fit(items)
for true, row in rover.error_rates[2].items():
    print(true, {key: round(p, 2) for key, p in row.items()})
# spam {'spam': 0.38, 'ham': 0.62}
# ham {'ham': 1.0}

message = ["ham", "ham", "spam"]
print(ROVER()(message), OneCoinROVER().fit(items)(message), rover(message))  # ham ham spam
```

Two filters say `ham` and one says `spam`. Plain `ROVER` and `OneCoinROVER` give `ham`. This class gives `spam`, because it learnt that the third filter often says `ham` for spam and never says `spam` for ham.

## When to use it

- Use it when the answers come from a small fixed set, such as tags, yes and no, or multiple choice, and each source answers many items.
- Use it when a source confuses the answers in one direction.
- Do not use it when the sources write ordinary words, as in a transcript (use [OneCoinROVER](OneCoinROVER.md)).
- Do not use it when a source answers only a few items of one kind: the result can be wrong and can overrule all the other sources, even when they all agree (use [OneCoinROVER](OneCoinROVER.md)).
- Do not use it when you have correct answers (use [NaiveBayesROVER](NaiveBayesROVER.md)).

**Label: alternative.** Higher error: `DawidSkeneROVER` had higher error than `OneCoinROVER(labels=3)` on crowd labels, with one dominant answer in some task sets, and its case, sources that confuse a small set of labels in one direction, is not measured ([planned comparisons](../benchmark.md#planned-comparisons)). [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

A key is the value that identifies an answer. EM is a method that estimates numbers in repeated rounds. The prior of a key is how often the key is the true one. Other words are in the [glossary](../concepts.md#glossary).

`DawidSkeneROVER` is a ROVER whose vote uses a full table of error rates for each source. The table holds the probability that the source gives the key l when the true key is j. The class learns the tables without references, with the EM algorithm of Dawid and Skene (1979).

## About the example

The data is invented. Source 2 writes "ham" for many spam messages. It never writes "spam" for ham. The last item has one "spam", from source 2.

## Which data it fits

Use it for a small, closed set of keys that comes back in many slots: class labels, tags, yes and no, or the answers of a multiple choice question.

It is for sources that confuse the keys in one direction, for example a filter that lets spam pass but never blocks a good message. One accuracy for each source, as in [OneCoinROVER](OneCoinROVER.md), cannot state this.

### Why it does not fit a transcript

Do not use it for the words of a transcript. Each word is then a key with its own row in each table. Two facts make the result useless there:

- The model has (J - 1)(JK + 1) free parameters for J keys and K sources (p. 25). For 3 sources, 4 labels give 39 parameters, and 1,000 different words give about 3 million.
- A slot whose keys occur in no other slot teaches nothing and learns nothing. Its probabilities stay at the vote shares in every round, so its vote is the plain vote.

For words, use [OneCoinROVER](OneCoinROVER.md), which learns one number for each source from all slots. With references, [NaiveBayesROVER](NaiveBayesROVER.md) counts the same tables and smooths them.

### Why each source needs many items

Give each source many items of each key. One item is enough for a row of a table to count, and one worker can then overrule all others, also a unanimous answer.

Example: seven workers answer "y" to an item, and the output is "n" with the score 1.0. The fit had these items:

- Six workers have 30 items each, and each of them answers "y" for a different "n" item.
- The seventh worker has 22 of the items: 20 right "n", one "n" item answered "y", and one "y" item answered "n".

The seventh worker never answered "y" for a true "y", which rules out "y", and the slips of the others keep "n" possible. Without those slips, the output is "y". This is exact Eq. 2.5.

A larger `min_items` asks for more items: with `min_items=2`, the output is "y".

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `by` | `"index"` | The key of a table: `"index"`, the place in the list of the caller, or `"source"`, the name `Hypothesis.source`. |
| `max_iter` | 100 | The largest number of rounds. An integer of at least 1. |
| `tol` | 1e-6 | The change that stops the loop. A finite number of at least 0. |
| `min_items` | 0.5 | A row of a table with fewer expected slots has no data. A finite number of at least 0. |

The other keyword arguments go to `ROVER`. The class sets its own voter and takes no `weights`: both raise `TypeError`. `combine` before `fit` raises `ValueError`.

### When the sources change from item to item

Use `by="source"` when the sources of one item are not those of the next, as with [crowd workers](../domains/crowd.md). The items may then have different numbers of sources. Two sources of one item with the same name raise `ValueError`, and so does a name that the fit does not hold.

### Tables that you know

`pyrover.dawid_skene.DawidSkeneVoter(marginals, error_rates)` is the vote alone, for tables that you know. `ROVER(voter=DawidSkeneVoter(...))` uses it, without the flag `vote_shares`. A missing or empty row is a row with no data.

### Sequences of labels

For sequences of labels of equal length, give `aligner=PositionalAligner()`: label j of each source goes to slot j.

## Algorithm

The paper has patients, clinicians and responses:

| In the paper | Here |
| :--- | :--- |
| a patient | a slot |
| a clinician | a source |
| a response | a key |

T_ij is 1 when j is the true key of slot i, and n_il^(k) is the number of times that source k gives the key l in slot i.

```
pi_jl^(k) = sum_i T_ij n_il^(k) / sum_l sum_i T_ij n_il^(k)                    (Eq. 2.3, p. 22)
p_j       = sum_i T_ij / I                                                     (Eq. 2.4, p. 22)
P(T_ij = 1 | data) = prod_k prod_l (pi_jl^(k))^n_il^(k) p_j / the same sum over all j   (Eq. 2.5, p. 23)
```

The steps (pp. 23 and 24): "(i) Take initial estimates of the T's. (ii) Use equations (2.3) and (2.4) to obtain estimates of the p's and π's. (iii) Use equation (2.5) and the estimates of the p's and π's to calculate new estimates of the T's. (iv) Repeat steps (ii) and (iii) until the results converge."

The first estimates are the vote shares (Eq. 3.1, p. 24). The vote of a slot is the key with the highest probability of Eq. 2.5.

## What follows the paper, and what does not

The start, the two steps, their order and Eq. 2.5 are those of the paper. No count is smoothed and no probability is clipped, so an error rate can be 0. These points are choices of pyrover:

- **Slots.** `fit(hyps_list)` aligns each item with the engine, and each slot is one patient. The paper has no alignment.
- **The null.** A source with no token in a slot gives the null key. The null is a key like any other, with its own row and column. A source that a `MemberGaps` rule makes silent gives no response.
- **The keys.** The keys are all keys that a source gives in the training. The paper has a fixed list of responses.
- **The stop.** The loop stops when no p and no error rate changes by more than `tol`, or after `max_iter` rounds. The paper gives no number.
- **A source with no data for a key.** See [the section below](#a-source-with-no-data-for-a-key).
- **No possible key.** When the tables exclude every key for a mix of answers, Eq. 2.5 is 0 / 0. The scores are then the vote shares, the first estimates of the paper, and the decision has the flag `vote_shares`.
- **A key that no source gave.** Eq. 2.5 gives a probability to every key. When the tables show that both answers of a slot are errors for a third key, that key wins. The decision has the flag `unproposed`.
- **Ties.** The tie chain is the one of `ROVER`: score, weight, order. A key that no source gave comes last.

## A source with no data for a key

A row of a table can come from no slot, or from almost none. pyrover then does not trust it.

The denominator of Eq. 2.3 is the expected number of slots with the true key j that source k answered. `row_items[k][j]` holds it.

- When it is 0, Eq. 2.3 is 0 / 0 and the paper gives no value.
- When it is close to 0, the row comes from almost nothing, but Eq. 2.5 takes it as certain. A worker who gave no "yes" for a "yes" message then rules out "yes" against all others.

### The rule of pyrover

A row has no data when its number of slots is 0 or below `min_items`. The row is then empty in `error_rates`, and the vote changes. The fit does not change.

- **A key that a source of the slot gave.** When a source of the slot has no data for it, the model cannot score the slot. The scores are the vote shares, and the decision has the flag `vote_shares`.
- **A key that the training does not hold.** No source has data for it, so it has the same effect.
- **A key that no source of the slot gave.** It cannot win when a source of the slot has no data for it.

The default 0.5 is a number of pyrover, not of the paper: a row below it is nearer to no slot than to one. With `min_items=0`, only a row with the number 0 has no data, so each row that Eq. 2.3 defines counts.

### What the rule costs

One worker with little data turns the model off for each of their slots where a source gives a key that they have no data for. The learned tables of the other workers do not count there. Give that worker more training items, or leave them out, or use [OneCoinROVER](OneCoinROVER.md).

No limit repairs a fit on a few items for each worker. EM then gives wrong tables with rows above any small limit, and wrong answers.

### Find the slots

`Abstain` and the other policies do not read the flag. Find the slots in the result: `[d.index for d in result.decisions if "vote_shares" in d.flags]`. The flag stays when a policy changes the decision.

## Outcome of a fit

The paper lets a clinician see the same patient more than once. A source has one cell in each slot, so it responds once.

After `fit`, these attributes hold the outcome. They are `None` before.

| Attribute | Meaning |
| :--- | :--- |
| `marginals` | A dictionary from the key j to p_j. |
| `error_rates` | One table for each source: `error_rates[k][j][l]` is the probability that source k gives l when j is true. A tuple by index, or a dictionary by name with `by="source"`. A key l that is not in a row has the probability 0. An empty row has no data. |
| `row_items` | `row_items[k][j]` is the expected number of slots with the true key j that source k answered, in the form of `error_rates`. |
| `iterations` | The number of rounds that ran. |
| `converged` | `True` when the loop stopped because of `tol`. |
| `log_likelihood` | The logarithm of the likelihood (Eq. 2.7, p. 23). |

A second `fit` replaces them. `fit` raises `ValueError` in these cases:

- The list is empty.
- No source has a cell.
- By index, the items differ in their number of sources, or a source has no cell.

## Run on crowd labels

On this data, `DawidSkeneROVER` had more errors than `OneCoinROVER(labels=3)`.

`bench/crowd_labels.py` compares `DawidSkeneROVER` with [OneCoinROVER](OneCoinROVER.md), `ROVER`, [AgreementROVER](AgreementROVER.md) and the mean worker. The data is one of the 15 files of [NetEaseCrowd](https://github.com/fuxiAIlab/NetEaseCrowd-Dataset) (CC BY-SA 4.0), with three choices for each task.

### Run it

The script gets the file (20 MB) into `DIR`.

```bash
uv pip install -e .
python bench/crowd_labels.py --data DIR --work WORK
```

The script writes `docs/data/crowd-labels.json`. The file names each fit that stops at its limit of rounds, and the script prints it. `WORK` keeps the answers of each class, so a second start continues the run. `--dry` runs the script on invented labels.

### The method

- **Items.** Each task is an item, and each worker who answered it is a source with one token.
- **Fit.** The classes are fitted by worker on the tasks that they vote on, without the true answers. The true answers give the score only.
- **Main comparison.** It is `DawidSkeneROVER` against `OneCoinROVER(labels=3)`, the number of choices of a task. The default, `labels=10`, is an exploratory row.
- **Mean worker.** Its error is the share of wrong answers of each task, averaged over the tasks.
- **Group.** The group of the intervals and of the test is the task set.

### The result

The file holds 401,088 answers to 75,763 tasks in 137 task sets. A task set is a group.

| System | Kind | Wrong answers, percent, 95 % interval | Difference to `OneCoinROVER(labels=3)`, 95 % interval | Difference to the mean worker, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| `DawidSkeneROVER` | main | 7.45 [5.65, 10.11] | +4.599 [+3.166, +6.801] | -9.136 [-12.373, -5.407] |
| `OneCoinROVER(labels=3)` | comparator | 2.85 [2.03, 3.87] | - | -13.734 [-16.456, -11.363] |
| `OneCoinROVER(labels=10)` | exploratory | 3.15 [2.05, 4.42] | +0.298 [-0.181, +0.894] | -13.436 [-15.591, -11.488] |
| `ROVER` | exploratory | 3.75 [2.16, 5.71] | +0.901 [-0.187, +2.290] | -12.833 [-14.231, -11.434] |
| `AgreementROVER` | exploratory | 3.16 [2.06, 4.43] | +0.306 [-0.168, +0.898] | -13.428 [-15.585, -11.477] |
| mean worker | one source | 16.59 [13.90, 19.77] | +13.734 [+11.363, +16.456] | - |

`DawidSkeneROVER` had 4.599 points more errors than `OneCoinROVER(labels=3)` [+3.166, +6.801], p = 0.000010. After the Holm correction over the 18 main comparisons (Holm p = 0.000130), the error of `DawidSkeneROVER` is higher.

The Dawid-Skene fit stopped at its limit of 100 rounds without convergence, and no run with more rounds is stored. This is a main comparison of the planned runs.

### What is special in this data

The model has one class prior for all items. This part of the data has task sets in which one answer is true for nearly all tasks. Most answers there come from a few workers who almost always give that answer.

The model finds that such a worker carries no information and gives the worker no weight. The majority vote counts these answers, which are mostly right there.

### The figures of the data set

The README of the data set gives the accuracy 0.952 for Dawid-Skene and 0.927 for the majority vote on the data set. This run has part 1 only, so it does not contradict these figures and does not reproduce them.

![Wrong answers on NetEaseCrowd: DawidSkeneROVER 7.45 %, OneCoinROVER with 3 labels 2.85 %, and the mean worker 16.59 %.](../img/crowd-labels.png)

`docs/img/plot_results.py` makes this figure from `docs/data/crowd-labels.json`.

## Limits

- **Independence.** The model assumes "The responses given by a single patient to successive clinicians or to repeated questioning by a single clinician are independent, given the true response." (p. 21).
- **Shared errors.** Sources that share their errors break this assumption, and EM can then trust the wrong ones. See [OneCoinROVER](OneCoinROVER.md#limit-sources-that-make-the-same-errors).
- **A local maximum.** "The EM algorithm is only guaranteed to converge to a local maximum" (p. 24). The start is fixed, so the same data gives the same result.
- **Rates of 0 and 1.** An error rate of 0 or 1 comes from few data, and "One consequence of probability estimates which are either zero or one is that unrealistically accurate estimates of the T's are obtained." (p. 25).
- **The score.** Do not read the score as a confidence. In the example, one "spam" of source 2 gives the probability 1.0.
- **Rates near 0.** EM on few items can leave an error rate near 0, such as 1e-210, and not 0. Such a rate can decide a slot with the score 1.0 and no flag.
- **Many parameters.** "For a model as highly parameterized as this, having (J- 1)(JK+ 1) parameters, it would be naive to expect any of the theoretical large sample optimality properties to hold." (p. 25). Each key needs many slots, for each source.
- **Wrong names.** The names of the keys come from the votes. When most sources are wrong about a key in the same way, the tables learn the wrong name.
- **Policies.** The policies `Abstain`, `Protect` and `Blend` count the sources. They do not read the probability.
- **One prior.** One class prior holds for all items. Groups of items with one dominant class, answered by workers who always give that class, can make the model worse than the majority vote. The crowd labels above show it by point value only.

## Check against the paper

The test suite runs the data of Table 1 (p. 25) through the EM. The printed data gives the probabilities of Table 4 (p. 27) to 0.005. With one more response "2" of observer 2, for a patient of class 1, it gives all of them to the three printed decimals.

The rate 0.22 in Table 2 also needs this response: it is 4 of 18, and Table 1 holds 3. So Table 1 probably has a misprint. The paper does not say so.

Table 2 and Table 3 (p. 26) contradict each other for observer 2 and the true response 2:

| From | Rates |
| :--- | :--- |
| Table 2 | 0.06, 0.84 and 0.10 |
| Table 3, divided by the marginal 0.42 | 0.05, 0.64 and 0.31 |
| the EM | 0.05, 0.63 and 0.31 |

In the other cells of Table 2, with the extra response, the largest difference is 0.015.

## Source

Key `dawid1979`: Dawid and Skene (1979), Eq. 2.3 and 2.4 on p. 22, Eq. 2.5 and 2.7 on p. 23, the steps on pp. 23 and 24, Eq. 3.1 on p. 24, and the example on pp. 25 to 27. See [sources](../sources.md).

---
[← OneCoinROVER](OneCoinROVER.md) · [Home](../index.md) · [CATD →](CATD.md)
