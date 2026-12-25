# Member gaps

**In short.** Sometimes one source misses a long part of what was said, and its silence then counts as a vote against those words. With the member gaps option, a source does not vote where it is silent for a long run. It is off by default. You do not need this page to use ROVER.

New to this? Read [Count the votes](guide/voting.md) first.

## A first example

```python
from pyrover import ROVER, MemberGaps

sources = ["good morning how are you today", "good morning today"]
print(ROVER(weights=[1, 3])(sources))                       # good morning today
print(ROVER(weights=[1, 3], gaps=MemberGaps(3))(sources))   # good morning how are you today
```

The second source counts three times as much, so its silence removes three words. With `MemberGaps(3)`, a silence of three words or more does not vote, and the words stay.

## How it works

A source can be silent over a long part of the segment. Its null cells then vote for the null, and they can remove words that other sources have. With member gaps, a silent source does not vote in those slots.

```python
from pyrover import CrowdKitROVER, MemberGaps

sources = [
    "il treno parte alle otto porta un ombrello perché pioverà la cena è pronta",
    "il treno parte alle otto la cena è pronta",
]
weights = [1.0, 3.0]
stock = CrowdKitROVER(mbr=0.5, null_penalty=0.8).combine(sources, weights)
gapped = CrowdKitROVER(mbr=0.5, null_penalty=0.8, gaps=MemberGaps(5)).combine(sources, weights)
print(stock.text)   # il treno parte alle otto la cena è pronta
print(gapped.text)  # il treno parte alle otto porta un ombrello perché pioverà la cena è pronta
print(gapped.gaps)  # [(1, 5, 9)]
```

## Rules

`MemberGaps(min_len=5)` finds the long silences. `min_len` is an int of at least 1. Another value raises `ValueError`, and a `bool` is refused.

### What counts as a gap

A gap is a run of consecutive slots in which the cell of the source is null, with at least `min_len` slots. A source with no tokens is null in every slot. It is a gap when the network has at least `min_len` slots.

The one method is `find(network)`. It returns `(source, first_slot, last_slot)` for each gap:

- The list is sorted by source, then by first slot.
- Source numbers are the caller order.
- Slot numbers are the network order, and both ends are included.

### What changes in a gap

In a gap slot:

- The vote sees the slot without the cell of the silent source. The weights of the slot are summed again for the other sources, in [first-support order](contract.md#25-slot-pyrovernetworkpy). The network does not change.
- The totals that the voters divide by stay the totals of the whole network. The silent source still counts in `agreement` and in the share of a candidate.
- `Decision.cells` keeps the full cells.
- The output times use the reduced slot. A silent source has no tokens there, so they do not change.
- A silent source is no reference and no anchor in its gap slots. `Protect` adds no `critical_override` and does not switch there. `Abstain(outcome="keep_anchor")` keeps the vote there. See [Policies](policies.md).

## Flags and result

| Flag | Meaning |
| :--- | :--- |
| `member_gap` | A silent source did not vote in this slot. |
| `single_support` | The winner of a `member_gap` slot has exactly one supporter after the removal. |

`Result.gaps` holds the runs. It is an empty list when `gaps` is `None`.

## When it helps and when it can hurt

It helps when a source drops a whole phrase and the other sources agree on it. A heavy source that drops a phrase cannot then remove it with its null votes.

It can hurt when the silence is right. A source that is silent over a long run can be the only one that is correct, for example when the other sources hallucinate text over noise. The gap then removes its only protection.

A `single_support` winner is the weakest case: one source supports it and no other source confirms it. Check the flag before you trust the winner. The winner can be the null candidate.

Use `min_len` larger than the longest silence that is normal for the sources.

---
[← Source order](order.md) · [Home](index.md) · [Output times →](times.md)
