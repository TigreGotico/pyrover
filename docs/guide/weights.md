# Trust some sources more
<!-- agent-hint
covers: Trust some sources more
source: pyrover/reliability.py:BayesROVER
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/weights.md]" -q
see: ../index.md
-->

**In short.** A good source can get more votes than a weak one. You can set this yourself, or pyrover can find out who is good.

By default each source has one vote. That is a problem when most sources are weak. Here are three weak recognisers and one good one. They hear 200 commands:

```python
from example import commands, mishear
from pyrover import ROVER, wer

said = commands(200, seed=1)
rates = [0.35, 0.30, 0.25, 0.05]
sources = [mishear(said, rate, seed) for seed, rate in enumerate(rates)]
items = list(zip(*sources))
print([f"{wer(said, texts):.1%}" for texts in sources])
print("vote", f"{wer(said, [ROVER()(texts) for texts in items]):.1%}")
```

```text
['36.6%', '31.2%', '27.2%', '5.4%']
vote 18.1%
```

The vote is much worse than the best source alone. The weak ones often make the same mistake ("night" for "light"), and together they outvote the good one.

## Give it a weight

If you know who is good, say so. A **weight** is the number of votes of a source. Here the last one gets four:

```python
print("weights", f"{wer(said, [ROVER()(texts, weights=[1, 1, 1, 4]) for texts in items]):.1%}")
```

```text
weights 5.4%
```

With four votes against three, the good source decides everything. That is the same as using it alone.

## Learn the weights

Usually you do not know who is good. If you have references for some commands, `BayesROVER` can count how often each source is right. This is called **fit**. Learn from the first 100 commands, and test on the other 100:

```python
from pyrover import BayesROVER

model = BayesROVER()
model.fit(items[:100], said[:100])
print([round(a, 2) for a in model.accuracies])
print("one vote each", f"{wer(said[100:], [ROVER()(texts) for texts in items[100:]]):.1%}")
print("learned      ", f"{wer(said[100:], [model(texts) for texts in items[100:]]):.1%}")
print("best source  ", f"{wer(said[100:], sources[3][100:]):.1%}")
```

```text
[0.67, 0.68, 0.75, 0.95]
one vote each 20.0%
learned       5.2%
best source   5.4%
```

It found the good source by itself.

![Word error rate: the good source alone 5.4 %, ROVER with one vote for each source 20.0 %, and BayesROVER with learned accuracies 5.2 %.](../img/guide-weights.png)

## Without any reference

Even that is not always possible. `OneCoinROVER` needs no references. It looks at who agrees with whom: a source that often agrees with the others is probably good.

```python
from pyrover import OneCoinROVER

model = OneCoinROVER()
model.fit(items[:100])
print([round(a, 2) for a in model.accuracies])
print("learned", f"{wer(said[100:], [model(texts) for texts in items[100:]]):.1%}")
```

```text
[0.68, 0.71, 0.79, 0.91]
learned 5.2%
```

The numbers are not exact, but the order is right.

**Do not use it when sources copy each other.** Copies always agree, so it trusts them most, right or wrong.

**When is this worth it?** When the sources differ a lot in quality, as with [crowd workers](../domains/crowd.md#worker-keyed-classes). When they are about equally good, use plain `ROVER`. On [six real speech sets](../benchmark.md), `BayesROVER` and `OneCoinROVER` did not clearly beat it on any set.

The model learns from one half of the commands, and the other half tests it. The next page explains why.

**Next:** [Choose sources and settings](choosing.md)

---
[← Use confidences](confidence.md) · [Home](../index.md) · [Choose sources and settings →](choosing.md)
