# ClassAwareROVER

**In short.** `ClassAwareROVER` knows that a source can be good at one kind of word, such as numbers, and weak at another. You name the kinds. The class learns from practice items with correct answers how good each source is at each kind, like asking a different friend for each subject of a quiz.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

```python
from pyrover import ROVER, ClassAwareROVER

refs = list("123456abcdef")
first = list("123456") + list("axcyez")
second = ["1", "9", "3", "9", "5", "9"] + list("abcdef")
third = ["q", "2", "3", "q", "5", "6", "a", "q", "c", "d", "q", "f"]
items = [list(row) for row in zip(first, second, third)]

rover = ClassAwareROVER({"digit": lambda v: v.isdigit()}, k=2, labels=3).fit(items, refs)
print([{c: round(p, 3) for c, p in row.items()} for row in rover.accuracies])
# [{'digit': 0.929, 'other': 0.554, 'null': 0.714}, {'digit': 0.554, 'other': 0.929, 'null': 0.714}, {'digit': 0.661, 'other': 0.661, 'null': 0.643}]
print(ROVER()(["4", "8", "8"]))     # 8
print(rover(["4", "8", "8"]))       # 4
```

One source says `4` and two say `8`, so plain `ROVER` gives `8`. `ClassAwareROVER` gives `4`, because the first source was the good one on digits in the practice items. The example sets `k=2` and `labels=3`, because it has few items. With the default settings the result is `8`.

## When to use it

- Use it when you have items with correct answers, and you can say which kinds of word the sources differ on.
- Do not use it when you have no correct answers (use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md)).
- Do not use it when each source is equally good on every kind of word (use [BayesROVER](BayesROVER.md)).
- On six public speech sets it had more errors than `ROVER` on two and fewer on one.

**Label: special case.** In a simulation in which the accuracy of a source depends on the class of the word, `ClassAwareROVER` had fewer errors than `ROVER` ([simulation](../algorithms/ClassAwareROVER.md#simulation)). The class is original to pyrover. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

- The posterior is the probability of an answer after the class sees the votes.
- Shrinkage moves a number that comes from few items toward the average of the source.

Other words are in the [glossary](../concepts.md#glossary).

`ClassAwareROVER` is a ROVER whose vote weighs each source by its accuracy on the class of the word. A source can be good on numbers and weak on short words. The class counts one accuracy for each source and class on a development set that has a reference for each item.

Original to pyrover: one accuracy for each source and class, the shrinkage toward the accuracy of the source, and the counting on a development set.

The vote is Eq. 14 of Zhang et al. (2016) with an accuracy that depends on the class of the candidate. See [BayesROVER](BayesROVER.md) for the one-accuracy form.

## About the example

Three sources, 12 items of one word. The first source is good on digits, the second on letters, and the third is average.

On the test item, the first source says 4, and the other two say 8. `ROVER` takes 8. The class vote takes the word of the source that is good on digits. With `labels=3`, one source that is right on nearly all digits wins against two sources that agree.

The accuracies after `fit`:

- The first source has 0.929 on digits and 0.554 on other words, and the second source has the reverse.
- The third has 0.661 on both.
- The null class has the pooled accuracy, because no slot of the development set has a null reference.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `classes` | required | The mapping of a class name to a collection or a predicate. |
| `k` | 10.0 | The shrinkage. A finite number of at least 0. |
| `labels` | 10 | The number of labels of a slot. An integer of at least 2. |

The other keyword arguments go to `ROVER`. The class sets its own voter, so `voter` raises `TypeError`. It takes no `weights`. `class_of(key)` gives the class of a key.

### Very large `k`

With a very large `k`, the accuracies become p_i and the output equals that of `BayesROVER` fitted on the same data. The test suite asserts this with `k=1e12`.

For a finite `k` the class accuracy of a class that holds all slots is (hits + k p_i) / (n + k), which is not p_i.

## Algorithm

Each candidate gets a probability from the accuracies of the sources for its class, and the highest one wins.

Eq. 14 of Zhang et al. (2016, p. 14), for the slot j with the labels z_ij that the sources gave, with k labels in all:

```
q_jl  is proportional to  exp( sum_i [ I(z_ij = l) log p_i + I(z_ij != l) log((1 - p_i) / (k - 1)) ] )
```

pyrover uses p_ig for the label l, with g the class of l.

- A candidate of the class g is scored with the accuracies of the sources for g, both for the sources that support it and for the sources that do not.
- The k - c labels that no source gave have the class `"other"`.
- The scores are the posterior of the label, so they add up to 1 over the k labels.

### The voter

`pyrover.reliability.ClassReliabilityVoter(accuracies, classify, labels=10)` computes the score.

- `accuracies[i]` maps each class to the accuracy of the source at index i.
- `classify` maps a candidate key to its class.

With one accuracy for every class the scores are those of `pyrover.reliability.ReliabilityVoter`, bit for bit. The function that does the sum, `_posterior` in `pyrover/reliability.py`, takes an optional accuracy for each label, and `ReliabilityVoter` does not use it.

### The classes

`classes` is a mapping of a name to a collection of values or to a predicate on a token value, as the classes of `Protect` are. A predicate is a function that returns true or false. A `str` in the place of the collection raises `TypeError`: give a list.

The class of a slot:

- A value in no class has the class `"other"`.
- A value in two classes takes the first class in the order of the mapping.
- The null has the class `"null"`.
- A key of two or more values (an n:1 cell) has the class of its first value.

The names `other` and `null` are reserved. Accuracies that the caller sets need exactly the classes of the mapping, `other` and `null`, for each source. The assignment of other accuracies raises `ValueError`.

During `fit`, the class of a slot is the class of the key of the reference in that slot. In the vote, it is the class of the key of the candidate.

### With a network key of your own

With a custom network key, `classes` must hold the values that the key gives, and not the words of the sources. With a key that folds case, the class `{"NOT"}` stays empty. This differs from `Protect`, which also reads the words.

### The fit

`fit(hyps_list, references)` labels the slots as [BayesROVER](BayesROVER.md) does. For each source i and class g:

- `hits_ig` is the number of slots of class g where the source has the key of the reference;
- `slots_ig` is the number of such slots where it has a cell.

The accuracies come from these counts:

- The pooled accuracy: p_i = (hits_i + 1) / (slots_i + 2), over all classes.
- The accuracy of the class, with the shrinkage `k`: p_ig = (hits_ig + k p_i) / (slots_ig + k).
- A class with no slot of the source gets p_i.
- Each accuracy is kept in [1e-6, 1 - 1e-6]. With `k=0`, p_ig is the raw rate hits / slots, so a class where the source is always right gets 1 - 1e-6.

The shrinkage is a choice of pyrover. A class with few slots gets an accuracy close to p_i, and a class with many slots gets its own rate.

After `fit`, `accuracies` is a tuple with one dict for each source, in the order of the classes of the mapping, then `other` and `null`.

## Simulation

In this simulation, two of the three sources are each good at one kind of word. `ClassAwareROVER` has less than half the errors of `ROVER()`.

The data have two kinds of word, digits and letters, one word for each slot. There are three sources:

| Source | Right on digits | Right on letters |
| :--- | ---: | ---: |
| A | 0.95 | 0.55 |
| B | 0.55 | 0.95 |
| C | 0.75 | 0.75 |

Each seed has 100 development items for `fit` and 100 test items of 20 words. WER in percent, pooled over 5 seeds (10 000 test words), with 95 % intervals of the paired bootstrap (2000 samples). The classes: `digit` (the value is made of digits).

`bench/class_aware.py` writes the numbers to `docs/data/class-aware.json` and prints the table. The generator is in `bench/generators.py`, and it draws each word from 100 numbers or 100 letter words.

![ClassAwareROVER has a WER of 3.15 %, against 7.89 % for ROVER and 9.73 % for BayesROVER. The 95 % intervals do not overlap.](../img/class-aware.png)

`docs/img/plot_results.py` makes this figure from `docs/data/class-aware.json`.

| Class | WER | Difference to `ROVER()` | Difference to `BayesROVER` |
| :--- | ---: | ---: | ---: |
| `ROVER()` | 7.89 [7.33, 8.44] | | |
| `BayesROVER` | 9.73 [9.13, 10.36] | +1.84 [+1.22, +2.50] | |
| `ClassAwareROVER` | 3.15 [2.82, 3.49] | -4.74 [-5.20, -4.29] | -6.58 [-7.15, -6.02] |

The three sources have the same true accuracy over both kinds of word, 0.75. So the differences that `BayesROVER` learns between them are noise.

When the accuracy does not depend on the class (0.9, 0.8 and 0.7 on both kinds), the three classes make the same output on all 10 000 words: the difference is +0.00 [+0.00, +0.00].

## Benchmark

On real speech, `ClassAwareROVER` has fewer errors than `ROVER()` on one set of six, and more on two.

The classes are defined in `bench/public.py`, not in the library:

- `number`: a digit, or a word that [`text2spoken`](https://pypi.org/project/text2spoken/) writes for an integer from 0 to 1000, for 10^6 or for 10^9. `text2spoken` exposes no list of number words, so the list comes from its output for these integers.
- `short`: 3 characters or fewer.
- `other`.

The development part fits the class and chooses the number of sources and `k` (1, 10 or 100), with `labels` at 10. The test part scores. Difference to `ROVER()` in WER points, with the 95 % interval, on six public Italian speech sets:

![The 95 % interval of ClassAwareROVER against ROVER is below 0 on MINDS-14 only, at -0.15 points. It is above 0 on Common Voice 17 and MLS.](../img/class-aware-benchmark.png)

`docs/img/plot_results.py` makes this figure from `docs/data/public.json`.

| Set | Sources | `k` | Difference to `ROVER()` |
| :--- | ---: | ---: | ---: |
| Common Voice 17 | 13 | 1 | +0.06 [+0.03, +0.09] |
| FLEURS | 3 | 100 | +0.02 [-0.11, +0.15] |
| MINDS-14 | 3 | 1 | -0.15 [-0.29, -0.03] |
| MLS | 9 | 10 | +0.06 [+0.03, +0.10] |
| mTEDx | 3 | 1 | -0.01 [-0.05, +0.02] |
| VoxPopuli | 3 | 1 | +0.10 [-0.04, +0.25] |

The interval is below 0 on MINDS-14 only. It is above 0 on Common Voice 17 and on MLS, so the class is worse than `ROVER()` there. The benchmark does not test why the class does not gain. The class is for sources whose accuracy depends on the class of the word, as in the simulation.

## Limits

- The class needs references. Without them, use [AgreementROVER](AgreementROVER.md) or [OneCoinROVER](OneCoinROVER.md), which have one accuracy for each source.
- The classes are the choice of the caller. A split that does not separate the errors of the sources gives no gain, and a class with few slots gets the accuracy of the source.
- The class of a slot comes from the reference in `fit` and from the candidate in the vote. A candidate that is a wrong word of another class gets the accuracies of its own class.
- The development set must look like the data, and each class needs enough slots. The shrinkage `k` is a setting that the development set must choose.
- The sources must err independently of each other given the true label. See [OneCoinROVER](OneCoinROVER.md).
- The labels that no source gave count as class `"other"`. This is a choice of pyrover.
- The policies `Abstain`, `Protect` and `Blend` count the sources. They do not read the posterior.

## Source

Key `original`. The vote is Eq. 14 of Zhang et al. (2016), key `zhang2016` in [sources](../sources.md), p. 14. The class of a word, the accuracy of each class and the shrinkage are original to pyrover.

---
[← BayesROVER](BayesROVER.md) · [Home](../index.md) · [NaiveBayesROVER →](NaiveBayesROVER.md)
