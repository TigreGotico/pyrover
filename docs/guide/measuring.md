# Did it help?
<!-- agent-hint
covers: Did it help?
source: pyrover/metrics.py:wer
generated: no
verify: .venv/bin/python -m pytest "tests/test_examples.py::test_docs_examples[docs/guide/measuring.md]" -q
see: ../index.md
-->

**In short.** This page shows how to measure the result, and how to say honestly whether the vote was worth it.

To measure, you need the correct text for some recordings. It is called the **reference**. In the [example data](getting-started.md#get-the-example-data) it is `said`.

## Count the mistakes

The usual measure is the **word error rate** (WER): the wrong, missing and extra words, divided by the number of words in the reference. Lower is better, and 0 is perfect.

```python
from example import ann, bob, cleo, said
from pyrover import ROVER, wer

for name, texts in {"Ann": ann, "Bob": bob, "Cleo": cleo}.items():
    print(name, f"{wer(said, texts):.1%}")
combined = [ROVER()(texts) for texts in zip(ann, bob, cleo)]
print("vote", f"{wer(said, combined):.1%}")
```

```text
Ann 7.9%
Bob 15.8%
Cleo 15.8%
vote 0.0%
```

## Compare with the right thing

It is easy to look good against Bob. **Compare with your best single source**, here Ann. If the vote does not beat Ann, use Ann alone: it is cheaper.

Here the vote wins, 0.0 % against 7.9 %.

## Is it luck?

Eight commands are very few. Maybe the vote had a good day. The test is to ask: if I had other commands of the same kind, would the vote still win?

The **bootstrap** answers this. It draws commands from your list again and again, some twice and some not at all, and measures the difference each time:

```python
from pyrover.bootstrap import paired_bootstrap, segment_counts

result = paired_bootstrap(segment_counts(said, combined), segment_counts(said, ann), seed=1)
print(f"difference {result.delta:.1%}, between {result.low:.1%} and {result.high:.1%}")
```

```text
difference -7.9%, between -16.2% and 0.0%
```

The difference is below zero, so the vote had fewer mistakes. But the interval reaches 0: it may be luck. **Eight commands do not prove it.** Collect more.

With 200 commands the answer is clear. `commands` invents them, and `mishear` plays a recogniser that gets about 10 % of the words wrong:

```python
from example import commands, mishear

said = commands(200)
sources = [mishear(said, 0.10, seed) for seed in (1, 2, 3)]
combined = [ROVER()(texts) for texts in zip(*sources)]
best = min(sources, key=lambda texts: wer(said, texts))
result = paired_bootstrap(segment_counts(said, combined), segment_counts(said, best), seed=1)
print(f"best {wer(said, best):.1%}, vote {wer(said, combined):.1%}")
print(f"difference {result.delta:.1%}, between {result.low:.1%} and {result.high:.1%}")
```

```text
best 9.7%, vote 2.8%
difference -6.9%, between -9.1% and -5.0%
```

Now the whole interval is below zero.

## Summary

- **WER** counts the mistakes against a **reference**.
- Compare with the **best single source**, and give an interval.

[Measure](../measure.md) has the same steps for files, with word times too. When you can measure, you can try to make the vote smarter.

**Next:** [Use confidences](confidence.md)

---
[← Use your own files](files.md) · [Home](../index.md) · [Use confidences →](confidence.md)
