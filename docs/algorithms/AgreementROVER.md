# AgreementROVER

**In short.** `AgreementROVER` gives more say to the sources that agree with the group most often. It needs no correct answers, only many items from the same sources. It is like trusting the classmate whose answers usually match what the class settled on.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, AgreementROVER

items = [["a", "a", "b"], ["c", "c", "d"], ["e", "e", "f"],
         ["g", "h", "g"], ["i", "j", "i"], ["k", "l", "k"],
         ["x", "y", "y"]]

rover = AgreementROVER(labels=3).fit(items)
print([round(p, 3) for p in rover.accuracies])   # [0.889, 0.444, 0.444]
print(rover.rounds_run, rover.converged)         # 2 True
print(ROVER()(["x", "y", "y"]))                  # y
print(rover(["x", "y", "y"]))                    # x
```

The last item has one `x` and two `y`, so plain `ROVER` gives `y`. This class gives `x`, because the first source agreed with the group on the earlier items far more than the others did.

`labels=3` says that about three answers are possible for each word. With the default, 10, two sources that agree count for more, and the result is `y`.

## When to use it

- Use it when you have no correct answers, at least three sources, and many items from them.
- Use it when the sources make their mistakes on their own.
- Do not use it when the sources share mistakes: the class then trusts the sources that share them (see the [simulation](#simulation)).
- Do not use it when you have only two sources (use [ROVER](ROVER.md)).
- Do not use it when you have correct answers (use [BayesROVER](BayesROVER.md)).

**Label: special case.** With one accuracy for each crowd worker, `AgreementROVER` had fewer errors than `ROVER()` on all four splits (exploratory) ([crowd answers](../domains/crowd.md#worker-keyed-classes)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

Three words of this page:

- The consensus is the answer that the vote of all sources gives.
- The posterior is the probability of an answer after the class sees the votes.
- EM is a method that estimates numbers in repeated rounds.

Other words are in the [glossary](../concepts.md#glossary).

`AgreementROVER` is a ROVER whose vote weighs each source by its accuracy. The class learns the accuracies without references. It counts how often each source agrees with the consensus of all sources, and votes again with these accuracies. It repeats both steps until the consensus stops changing.

### How it differs from `OneCoinROVER`

Original to pyrover. The class is a hard-consensus analogue of [OneCoinROVER](OneCoinROVER.md): each slot has one consensus label, where EM keeps a posterior over the labels. The two classes differ also in three other points:

- The consensus is the aligned vote of the sources.
- The count adds 1 to the agreements and 2 to the slots.
- The rounds stop when no consensus changes, and EM stops when the accuracies change by at most `tol`.

The vote is Eq. 14 of Zhang et al. (2016), as in [BayesROVER](BayesROVER.md).

## About the example

Three sources, seven items. The first source agrees with the vote most often. With three labels, a source that is nearly always right wins against two weaker sources that agree.

By hand:

1. Round 0 votes y on the last item. So the first source agrees on 6 of 7 slots, and gets 7/9. The others agree on 4 of 7, and get 5/9.
2. With these accuracies, x has 7/9 * (2/9)^2 and y has (5/9)^2 * 1/9, so x wins.
3. Round 2 counts 8/9, 4/9 and 4/9. The vote then keeps x.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `accuracies` | `None` | One accuracy for each source. With `None`, call `fit` before `combine`. |
| `rounds` | 10 | The largest number of rounds. An integer of at least 1. |
| `labels` | 10 | The number k of labels of a slot. An integer of at least 2. See [BayesROVER](BayesROVER.md). |

The other keyword arguments go to `ROVER`.

- The class sets its own voter, so `voter` raises `TypeError`.
- It takes no `weights`: "the accuracies are the weights".
- With `by="index"`, every item must have the same number of sources, else `ValueError` names the index of the item.

## Algorithm

1. Round 0: the consensus of each item is the output of `ROVER(**rover_kwargs)` with equal weights. It has the aligner, the costs and the gaps of the class.
2. For each source i, count over all slots of all items. `slots_i` is the number of slots where the source has a cell. `agree_i` is the number of those slots where the key of the source is the key of the consensus.
3. The accuracy is `(agree_i + 1) / (slots_i + 2)`. A source that equals the consensus everywhere gets (n + 1) / (n + 2), not 1.
4. The class votes again with these accuracies (`pyrover.reliability.ReliabilityVoter`). The output of each item is the new consensus.
5. Steps 2 to 4 repeat until no consensus changes, or until `rounds` rounds have run.

### After `fit`

- `rounds_run` is the number of rounds.
- `converged` is `True` when the last vote changed no consensus. When it is `False`, the accuracies are those that the last round counted.

### Exact rules

- The `weight` of a `Hypothesis` has no effect on round 0.
- `fit` applies the `normalizer` to each source once, and the consensus is not normalised again.
- The consensus is aligned with the sources as the reference of [BayesROVER](BayesROVER.md) is, so the counting is the same code.
- A source that a `MemberGaps` rule silences in a slot has no cell there.
- The accuracies do not depend on the order of the items. They follow the sources in any order of the sources when the aligner gives the same cells. The counting uses no iteration over a set.

## Worker key

Use `by="source"` when the sources of one item are not the same as in the next item, as in [crowd answers](../domains/crowd.md). It keys the accuracies by the name of a source, `Hypothesis.source`, and not by the index in the list of the caller.

The parameters `by`, `accuracies`, `default` and `prior` are those of [BayesROVER](BayesROVER.md#worker-key). Dawid and Skene (1979) model one error rate for each observer, and Zhang et al. (2016) one accuracy for each worker, so a worker name is the key of their models.

With `by="source"`:

- The count of each round is against the consensus.
- The accuracy of worker w is (h_w + k p) / (n_w + k) with p = (H + 1) / (N + 2) and k = `prior`, kept in [1e-6, 1 - 1e-6].
- In each round, h_w is the number of slots where worker w has the key of the consensus, and n_w is the number of slots where w has a cell. H and N are the sums over all workers.
- `default` is p of the last round.
- The prior is a choice of pyrover. A worker with few answers moves toward p.
- The items of a fit may have different numbers of sources, at least one each. Two sources of one item with the same name raise `ValueError`.

### Example with worker names

Three workers, three items, in a different order each time. The consensus of round 0 is x, x and y.

- Workers a and b agree in 3 slots of 3, and c in 0 of 3, so H = 6, N = 9 and p = 7/11.
- With k = 2, a and b have (3 + 2 * 7/11) / 5 = 47/55, and c has (0 + 2 * 7/11) / 5 = 14/55.
- The vote with these accuracies keeps the consensus, so `rounds_run` is 1 and `converged` is `True`.

```python
from pyrover import AgreementROVER, Hypothesis

def item(*pairs):
    return [Hypothesis.of(w, source=n) for n, w in (p.split(":") for p in pairs)]

items = [item("a:x", "b:x", "c:y"), item("c:y", "b:x", "a:x"), item("a:y", "b:y", "c:x")]
rover = AgreementROVER(by="source", prior=2).fit(items)
print({n: round(p, 4) for n, p in rover.accuracies.items()})   # {'a': 0.8545, 'b': 0.8545, 'c': 0.2545}
print(rover.rounds_run, rover.converged)                       # 1 True
```

With `by="index"` the class is the class of the sections above, bit for bit.

## Simulation

No gain of `AgreementROVER` over `ROVER()` is shown here, and it is worse when the weak sources share many errors.

The data are five sources with the accuracies 0.95, 0.85, 0.7, 0.7 and 0.6. Each deletes and inserts a word with 0.02. A reference has 20 words from a vocabulary of 500. Each seed has 100 development items for `fit` and 100 test items.

The table gives the WER in percent, pooled over 5 seeds (10 000 test words). The difference is the WER of the class minus the WER of `ROVER()`, in points, with the 95 % interval of the paired bootstrap (2000 samples).

`bench/agreement.py` writes the numbers to `docs/data/agreement.json` and prints the tables of this page. The generator is `make_items` in `bench/generators.py`.

![With shared errors at a correlation of 0.5, AgreementROVER is +0.23 and OneCoinROVER +0.25 points from ROVER, and both 95 % intervals are above 0. With independent errors and at a correlation of 0.3, the intervals hold 0.](../img/agreement.png)

`docs/img/plot_results.py` makes this figure from `docs/data/agreement.json`.

| Errors | `ROVER()` | `AgreementROVER` | Difference | `OneCoinROVER` | Difference |
| :--- | ---: | ---: | ---: | ---: | ---: |
| independent | 1.27 | 1.27 | +0.00 [+0.00, +0.00] | 1.27 | +0.00 [+0.00, +0.00] |
| the four weak sources share errors, correlation 0.3 | 11.25 | 11.29 | +0.04 [-0.06, +0.14] | 11.39 | +0.14 [-0.01, +0.29] |
| the same, correlation 0.5 | 17.93 | 18.16 | +0.23 [+0.08, +0.39] | 18.18 | +0.25 [+0.10, +0.40] |

- With independent errors, the accuracies come out in the right order in 20 of 20 seeds. The vote does not change, because a majority of five sources is right in nearly every slot.
- With shared errors, the weights move toward the majority. The source with 0.95 gets less weight than a weak source in each of the 5 seeds at a correlation of 0.5. See [shared errors](../shared-errors.md).
- `AgreementROVER` and `OneCoinROVER` differ by less than 0.11 points in each row, and the interval of their difference contains 0.

## Benchmark

On real speech, no gain over `ROVER()` is shown on any of six sets.

The protocol is in the [benchmark](../benchmark.md): the development part fits the class, the development WER chooses the number of sources and `labels`, and the test part scores. Difference to `ROVER()` in WER points, with the 95 % interval, on six public Italian speech sets:

![No 95 % interval of AgreementROVER against ROVER is below 0. On MLS the interval is above 0, at +0.25 points. On the other sets it holds 0.](../img/agreement-benchmark.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Sources | `labels` | Difference to `ROVER()` |
| :--- | ---: | ---: | ---: |
| Common Voice 17 | 13 | 3 | +0.01 [-0.00, +0.03] |
| FLEURS | 5 | 3 | -0.02 [-0.09, +0.05] |
| MINDS-14 | 3 | 3 | +0.00 [+0.00, +0.00] |
| MLS | 13 | 10 | +0.25 [+0.14, +0.42] |
| mTEDx | 3 | 3 | +0.00 [+0.00, +0.00] |
| VoxPopuli | 3 | 3 | +0.00 [+0.00, +0.00] |

### Against `ROVER()`

No interval is below 0. On MLS the class is worse than `ROVER()`. On the other five sets, the intervals contain 0. The accuracies that the class learns for the voting sources differ by less than 0.06 on five sets, and by 0.11 on MLS.

### Against `OneCoinROVER`

- The class has the same difference to `ROVER()` as `OneCoinROVER` on five sets.
- On VoxPopuli, its WER is 0.28 points lower than that of `OneCoinROVER`.
- On VoxPopuli, the difference of `AgreementROVER` to `ROVER()` is 0 with the interval [+0.00, +0.00], so it has the errors of `ROVER()` in these groups. The interval of `OneCoinROVER` against `ROVER()`, +0.28 [+0.11, +0.48], is thus also its interval against `AgreementROVER`.

## Run on crowd labels

The data is part 1 of NetEaseCrowd, with three choices for each task, and `bench/crowd_labels.py` makes these numbers. The method is in [Run on crowd labels](DawidSkeneROVER.md#run-on-crowd-labels).

The file holds 401,088 answers to 75,763 tasks in 137 task sets. A task set is a group.

| System | Kind | Wrong answers, percent, 95 % interval | Difference to `OneCoinROVER(labels=3)`, 95 % interval | Difference to the mean worker, 95 % interval |
| :--- | ---: | ---: | ---: | ---: |
| `OneCoinROVER(labels=3)` | comparator | 2.85 [2.03, 3.87] | - | -13.734 [-16.456, -11.363] |
| `AgreementROVER` | exploratory | 3.16 [2.06, 4.43] | +0.306 [-0.168, +0.898] | -13.428 [-15.585, -11.477] |
| mean worker | one source | 16.59 [13.90, 19.77] | +13.734 [+11.363, +16.456] | - |

`AgreementROVER` had 0.306 points more errors than `OneCoinROVER(labels=3)` [-0.168, +0.898]. No difference is shown. This is not proof of equality. This comparison is exploratory.

## Limits

- Use the class only with sources that err on their own. The consensus is the vote of the sources, so a source that agrees with the majority gets a high accuracy, whether the majority is right or not.
- Shared errors pull the weights toward the majority, as they do for [OneCoinROVER](OneCoinROVER.md).
- With two sources, the consensus is one of the two, and the accuracies carry no information. Use at least three sources.
- The accuracy is one number for each source. It does not depend on the word, on the position or on the confidence. See [ClassAwareROVER](ClassAwareROVER.md).
- The start is the equal-weight vote, so the result is fixed for the same data. Another start can give another result.
- A source that deletes words gets a miss for each deleted word, because the null is a label. An alignment error counts as an error of the sources.
- The policies `Abstain`, `Protect` and `Blend` count the sources. They do not read the posterior. The fit counts the sources against the vote before the policies, so a policy changes only the output.

## Source

Key `original`: the counting against the consensus and the repeated vote are original to pyrover. The vote is Eq. 14 of Zhang et al. (2016), key `zhang2016` in [sources](../sources.md), p. 14.

---
[← IROVER](IROVER.md) · [Home](../index.md) · [OneCoinROVER →](OneCoinROVER.md)
