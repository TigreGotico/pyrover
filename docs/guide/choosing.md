# Choose sources and settings
<!-- agent-hint
covers: Choose sources and settings
source: pyrover/tune.py:select
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/choosing.md]" -q
see: ../index.md
-->

**In short.** This page shows how to pick the best sources and settings, and how to get a number that you can believe.

You have five recognisers. Should all of them vote, or only the best three? And which `alpha`? You could try everything and keep the best result. There is a trap in that.

## The trap

If you try many settings, one of them looks good by luck. Report the result **on the same commands** that you chose on, and you report the luck too.

So split your data:

| Part | Use it to |
| :--- | :--- |
| **Development set** | choose: which sources, which settings |
| **Test set** | measure the final result, one time |

## Let pyrover choose

`tune.select` tries the choices on the development set. It also hides a part of it each time, chooses on the rest, and scores on the hidden part. That is **cross-validation**: each command is scored once, by a choice that did not see it.

Each `Item` has the sources, the reference, and a group. Things that belong together get the same group, for example all commands of one speaker. Here ten commands make a group:

```python
from example import commands, mishear
from pyrover import ROVER, tune, wer

said = commands(200, seed=1)
rates = [0.10, 0.12, 0.15, 0.35, 0.40]
sources = [mishear(said, rate, seed) for seed, rate in enumerate(rates)]
items = [tune.Item(texts, said[i], group=i // 10) for i, texts in enumerate(zip(*sources))]

development, test = items[:100], items[100:]
choice = tune.select(ROVER, development, ks=[3, 4, 5])
print("use the sources", choice.final.sources)
print(f"expect {choice.held_out_wer:.1%}")
```

```text
use the sources (0, 1, 2)
expect 5.3%
```

`ks` has the numbers of sources to try. It chose three of the five. Now the test set, which played no part in the choice:

```python
def score(numbers):
    texts = [ROVER()([item.sources[n] for n in numbers]) for item in test]
    return f"{wer([item.reference for item in test], texts):.1%}"

print("best source alone", score([choice.best_single]))
print("all five         ", score(range(5)))
print("the choice       ", score(choice.final.sources))
```

```text
best source alone 11.4%
all five          6.9%
the choice        3.9%
```

![Word error rate: the vote of the three good sources 3.9 %, the vote of all five 6.9 %, and source 0 alone 11.4 %.](../img/guide-choosing.png)

**More sources are not always better.** Two weak ones made the vote worse.

The same function tries settings. Give the values to try as `grid`, for example `grid={"alpha": [0.3, 0.5, 0.7]}` for `MaxConfidenceROVER`. See [Tune](../tune.md).

## Summary

- Choose on the **development set**, and measure on the **test set**.
- `tune.select` chooses the sources and the settings with **cross-validation**.

Up to here, all sources were texts made of words. But not all data is words.

**Next:** [Letters, labels, answers and speakers](other-data.md)

---
[← Trust some sources more](weights.md) · [Home](../index.md) · [Letters, labels, answers and speakers →](other-data.md)
