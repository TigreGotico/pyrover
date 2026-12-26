# PriorityROVER

**In short.** You know which of your systems are the best ones. When the best ones agree on a word, their word wins at once, and the other systems cannot outvote them. Everywhere else, all systems vote.

New to this? Read [Trust some sources more](../guide/weights.md) first.

## Example

Five systems write the sounds of "cat". The two best systems come first, and three weak ones follow.

```python
from pyrover import ROVER, PriorityROVER

systems = ["k a t", "k a t", "k a d", "k a d", "k a d"]
print(ROVER()(systems))                  # k a d
print(PriorityROVER(best=2)(systems))    # k a t
```

`ROVER` counts three votes for "d" against two for "t". `PriorityROVER(best=2)` sees that the two first systems agree on "t", and takes it.

## When to use it

- Use it when you know from a test which systems are the best, and you also have weaker systems that would outvote them.
- Use it when the weak systems can still help: they decide each place where the best systems disagree.
- Do not use it when you have one best system only (use [WeightedROVER](WeightedROVER.md)): the priority needs two sources that agree.
- Do not use it when your systems are about equally good (use [ROVER](ROVER.md)).
- Do not use it when the best systems make the same mistakes: they then agree on wrong words, and nothing corrects them.

**Label: special case.** This class is not measured: it needs a known order of the sources from best to worst, and no benchmark of pyrover runs it. [The three labels](../labels.md).

## Details

The rest of this page is for readers who want the exact behaviour.

## Parameters

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `best` | 2 | N, the number of best sources. An integer of at least 1. They are the first `best` sources in the list of the caller. |
| `alpha` | 1.0 | Weight of the vote share, from 0 to 1. Below 1, `confidences` is required. |
| `confidences` | `None` | One finite number for each source, in the order of the sources. At `alpha=1` they have no effect. |
| `mode` | `"avg"` | `"avg"` takes the mean confidence of the sources that have the word, and `"max"` takes the largest. |

Other keyword arguments go to `ROVER`. The class sets its own voter, so it takes no `voter`.

Give the sources from best to worst. The first source also starts the alignment and wins ties in the vote.

## Algorithm

Kheang et al. (2015) call the method "model prioritization voting". They combine programs that turn the spelling of a word into its sounds. The sounds are aligned as in ROVER, and each [slot](../concepts.md#glossary) is decided by Algorithm 1 (p. 100-4):

1. If the N best models give the same phoneme, and N is greater than 1, that phoneme wins. The paper calls this "rapid selection".
2. If not, the phoneme with the highest score wins:

```
score(ph) = alpha * N(ph, i) / n + (1 - alpha) * C(ph, i)                  (Eq. 3)
C(ph, i)  = the mean or the largest confidence of the models that give ph  (Eq. 4)
```

N(ph, i) is the number of models that give the phoneme ph in slot i, and n is the number of models.

### The null

The [null](../concepts.md#glossary), "no phoneme here", is a candidate as any other one. When the best sources all have a null, the slot gives no word.

`ROVER` with confidences gives each null one fixed confidence. The paper gives it "a value equal to the confidence score assigned to the model where it belongs" (p. 100-4), and so does this class.

### The three schemes of the paper

| Scheme | Call |
| :--- | :--- |
| Frequency | `PriorityROVER(best=N)` |
| Average confidence | `PriorityROVER(best=N, alpha=0.5, confidences=[...])` |
| Maximum confidence | `PriorityROVER(best=N, alpha=0.5, confidences=[...], mode="max")` |

The paper set the confidences by hand from the rank of each model: 0.6 for the best one, then 0.5, 0.4, 0.3, 0.2 and 0.1 (p. 100-5).

## The scores by hand

```python
systems = ["b a t", "p a t", "p a d"]
rover = PriorityROVER(best=2, alpha=0.5, confidences=[0.9, 0.3, 0.2])
result = rover.combine(systems)
print(result.text)                                                        # b a t
for d in result.decisions:
    print({c.key: round(c.score, 3) for c in d.candidates})
# {'b': 0.617, 'p': 0.458}
# {'a': 0.733}
# {'t': 0.633, 'd': 0.267}
```

The two best systems disagree in the first slot, so the scores decide it:

- "b" has 0.5 * 1/3 + 0.5 * 0.9 = 0.617.
- "p" has 0.5 * 2/3 + 0.5 * (0.3 + 0.2) / 2 = 0.458.

They agree on "a" and on "t", so these win without a look at the scores.

## Read the result

- A decision has the flag `priority_choice` when the best sources agree and the vote alone gives another word. See [flags](../contract.md#flags).
- `candidates` keeps the order of the vote, and `score` is that of the winner. So `margin` can be below 0.

```python
result = PriorityROVER(best=2).combine(["k a t", "k a t", "k a d", "k a d", "k a d"])
last = result.decisions[2]
print(last.key, last.flags, [c.key for c in last.candidates])             # t {'priority_choice'} ['d', 't']
```

## The alignment of the paper

The paper also changes the alignment. This class aligns as `ROVER` does, and you can give it another cost.

- An insertion or a deletion costs 6.
- A substitution costs the number of articulatory features that differ, out of 28, and 10 more between a vowel and a consonant (Eq. 1 and 2, p. 100-3).

The paper does not print the table of the 28 features, so pyrover does not have this cost. For a cost from your own features, give `cost=DistanceCost(...)`: see [Phones and G2P](../domains/g2p.md).

## Choices of pyrover

- **`best`.** The paper gives no fixed N. Its test sets use 0, 2 and 3 best models (Table 2, p. 100-6). The default 2 is the smallest number that has an effect.
- **Fewer sources than `best`.** All sources are then the best ones.
- **Weights.** A source weight of `ROVER` (`weights`) counts in the vote share and in the mean confidence. It does not change which sources are the best.
- **Confidences of words.** The class reads no `Token.conf`, only `confidences`.
- **Gaps.** With `gaps=MemberGaps()`, a source with no vote in a slot does not agree there, so the vote decides the slot.
- **Policies.** `Abstain`, `Protect` and `Blend` count the sources. They do not know which sources are the best, so `Abstain` can mask a word that the best ones agree on.
- **Ties.** Equal scores are decided by the tie chain `score`, `weight`, `order`.

## Limits

The paper reports the share of right words, in percent, for unknown English words (Table 2 and p. 100-5). pyrover does not reproduce these numbers.

| System | Right words |
| :--- | ---: |
| The best single model | 73.89 |
| Twelve sequences, frequency | 74.92 |
| Twelve sequences, average confidence | 74.86 |
| Twelve sequences, maximum confidence | 74.97 |

- Three of the nine sets with best models are below the best single model for at least one scheme. A priority does not always help.
- The paper does not print the results of the plain ROVER vote on the same sets, so its table does not show the gain of the priority alone.
- It finds that "voting by frequency is the most stable and reliable voting scheme" (p. 100-6).

## Source

Key `kheang2015`: Kheang, Katsurada, Iribe and Nitta 2015, section 2.3 with Algorithm 1 and Eq. 3 and 4 (p. 100-4), and section 2.2 with Eq. 1 and 2 (p. 100-3). See [sources](../sources.md).

---
[← SystemWeightedConfidenceROVER](SystemWeightedConfidenceROVER.md) · [Home](../index.md) · [FrameROVER →](FrameROVER.md)
