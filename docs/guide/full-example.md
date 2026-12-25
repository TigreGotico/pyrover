# A full example
<!-- agent-hint
covers: A full example
source: pyrover/tune.py:select
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/full-example.md]" -q
see: ../index.md
-->

**In short.** This page uses all the others: it goes from raw texts of five systems to a result that you can defend.

Five recognisers heard 300 commands. You have the correct text of all of them. Two questions are open: **which ones should you install, and how good will the result be?**

```python
from example import commands, mishear

said = commands(300, seed=7)
rates = [0.30, 0.12, 0.10, 0.35, 0.14]
sources = [mishear(said, rate, 70 + n) for n, rate in enumerate(rates)]
```

This is the plan:

| Step | What to do | Explained in |
| :--- | :--- | :--- |
| 1 | Look at the data | [Use your own files](files.md) |
| 2 | Split it into a development set and a test set | [Choose sources and settings](choosing.md) |
| 3 | Choose the sources on the development set | [Choose sources and settings](choosing.md) |
| 4 | Compare plain and learned votes, also on the development set | [Trust some sources more](weights.md) |
| 5 | Measure the final choice one time on the test set, with an interval | [Did it help?](measuring.md) |

## Steps 1 and 2: look, then split

```python
from pyrover import ROVER, BayesROVER, tune, wer

print(sources[0][0], "|", sources[1][0], "|", said[0])
items = [tune.Item(texts, said[i], group=i // 10) for i, texts in enumerate(zip(*sources))]
development, test = items[:200], items[200:]
```

```text
lock a back night at tin | lock the black light at ten | lock the back light at ten
```

## Steps 3 and 4: choose

`tune.select` can compare whole classes too. `fit=True` makes it train the class again for each group that it holds back:

```python
plain = tune.select(ROVER, development, ks=[3, 5])
learned = tune.select(BayesROVER, development, ks=[3, 5], fit=True)
print("ROVER     ", plain.final.sources, f"{plain.held_out_wer:.1%}")
print("BayesROVER", learned.final.sources, f"{learned.held_out_wer:.1%}")
print("best alone", plain.best_single, f"{plain.best_single_held_out_wer:.1%}")
```

```text
ROVER      (2, 1, 4) 2.9%
BayesROVER (2, 1, 4) 2.9%
best alone 2 9.4%
```

Both choose the same three sources and make equally many mistakes. **Take the simpler one**, `ROVER`: it needs no training. The two weak sources stay out.

## Step 5: measure one time

```python
from pyrover.bootstrap import paired_bootstrap, segment_counts

truth = [item.reference for item in test]
alone = [item.sources[plain.best_single] for item in test]
voted = [ROVER()([item.sources[n] for n in plain.final.sources]) for item in test]
print(f"best alone {wer(truth, alone):.1%}, vote {wer(truth, voted):.1%}")
result = paired_bootstrap(segment_counts(truth, voted), segment_counts(truth, alone), seed=1)
print(f"difference {result.delta:.1%}, between {result.low:.1%} and {result.high:.1%}")
```

```text
best alone 11.4%, vote 4.8%
difference -6.7%, between -9.4% and -3.6%
```

Look at the vote: 4.8 % here, and 2.9 % in step 4. The best source alone went up too, from 9.4 % to 11.4 %. The commands are of the same kind, so this is luck: a small set moves the number. Report the number of the **test set**, because no choice has used it.

So the answer is: install the sources 2, 1 and 4 with a plain vote. They count from 0, so these are the third, the second and the fifth one.

Expect about 5 % of the words to be wrong. The best one alone has 11 %, and the whole interval is below zero, so luck does not explain the difference.

## Where to go from here

This is the end of the guide. The other pages are for looking things up:

- **Use it on your data:** [Choose a class](../choose.md) has a row for each kind of input.
- **See the whole family:** [The ROVER family](../variants.md) shows what each of the other classes changes.
- **See how it does on real speech:** [Benchmark](../benchmark.md).
- **Look up a word or a name:** [Glossary](../concepts.md) and [API reference](../api.md).

---
[← Write your own part](custom-parts.md) · [Home](../index.md) · [The ROVER family →](../variants.md)
