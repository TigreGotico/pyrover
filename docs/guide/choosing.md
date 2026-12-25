# Choose sources and settings
<!-- agent-hint
covers: Choose sources and settings
source: pyrover/tune.py:select
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/choosing.md]" -q
see: ../index.md
-->

**In short.** This page shows how to pick the best sources and settings, and how to get a result that also holds for other data.

You have five recognisers. Maybe all of them should vote, and maybe only the best three. You could try everything and keep the best result, but there is a trap in that.

## The trap

If you try many settings, one of them looks good by luck. Report the result **on the same commands** that you chose on, and you report the luck too.

So split your data:

| Part | Use it to |
| :--- | :--- |
| **Development set** | choose: which sources, which settings |
| **Test set** | measure the final result, one time |

## Let pyrover choose

`tune.select` tries the choices on the development set. It does this many times. Each time it holds back one group of commands, chooses on the others, and scores the choice on the group that it held back. This is **cross-validation**: each command is scored once, by a choice that did not see it.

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

| Name | Meaning |
| :--- | :--- |
| `ks=[3, 4, 5]` | How many sources can vote: try three, four and five |
| `choice.final.sources` | The sources to use, best first. They count from 0, so `(0, 1, 2)` is the first three |
| `choice.held_out_wer` | The word error rate on the groups held back: what you can expect on other data |
| `choice.best_single` | The best source alone |

## Measure the choice

The test set played no part in the choice, so it gives the honest result:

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

**More sources are not always better.** Two weak ones made the vote worse. The result, 3.9 %, is not exactly the expected 5.3 %, because the test set has other commands.

The same function tries settings. Give the values to try as `grid`, for example `grid={"alpha": [0.3, 0.5, 0.7]}` for `MaxConfidenceROVER`. See [Tune](../tune.md).

For your own files, make the lists with `read` of [Use your own files](files.md#the-same-with-files), and make one `Item` for each line. Use `group=i` when the lines have nothing in common. A number in `ks` cannot be higher than the number of your sources. A few lines are not enough: the result is then luck.

Up to here, all sources are texts made of words. The next page has other kinds of data.

**Next:** [Letters, labels, answers and speakers](other-data.md)

---
[← Trust some sources more](weights.md) · [Home](../index.md) · [Letters, labels, answers and speakers →](other-data.md)
