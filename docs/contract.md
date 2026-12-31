# Architecture contract

**In short.** This page has the exact rules of pyrover: what data it holds, what each step does and how a tie ends. It is for people who extend pyrover or who must know why a word won. You do not need this page to use ROVER.

New to this? Read [Inside ROVER](guide/inside.md) first.

The main facts for `ROVER` with its default settings:

- Each version of the text that you give is one source.
- pyrover puts the sources side by side, one position for each word.
- At each position, the word with the most votes wins. No word can win too.
- When two words have equal votes, the word whose first source comes earlier in your list wins.
- Words are compared exactly: "Cat" and "cat" are two words.
- The package needs only Python 3.11 or later and its standard library.

## Common tasks

- I want to know which data pyrover holds -> [Data model](#2-data-model)
- I want to know how a tie ends -> [Tie chain](#53-tie-chain)
- I want to write my own vote -> [A custom voter](#55-a-custom-voter)
- I want to know where the word times of the result come from -> [Output times](#output-times)
- I want to know how the sources are put side by side -> [Alignment](#4-alignment-pyroveralignpy)
- I want to see the rules that hold for all of pyrover -> [Fixed rules](#8-fixed-rules)

## What this page defines

This page defines the data model, the stage protocols and the fixed rules of pyrover. Every module implements this page.

This page is the reference. The [design page](design.md) has the short list of promises that a user relies on.

## 1. Pipeline

A combination has four stages:

1. **Input.** The caller gives a list of sources. Each source becomes a `Hypothesis`.
2. **Alignment.** An aligner merges the sources, one at a time, into a `Network` of slots.
3. **Vote.** A voter scores the candidates of each slot. The tie chain ranks them. The winner of a slot is the first candidate, except in a few classes ([see below](#classes-that-pick-another-candidate)).
4. **Policies.** Each policy reads the `Result` and can change decisions in place. The policies are in `pyrover/policies.py` and are described in [Policies](policies.md). With `CrowdKitROVER(keep_empty=True)`, a policy gets the result type that keeps the empty slots in `text`.

A named class, for example `ROVER` or `MinRiskROVER`, is a preset of the four stages. Every stage object is public, so a caller can build any combination. [Add a part of your own](extend.md) shows how.

### Classes that pick another candidate

Some classes can pick another candidate from the ranked candidates of all slots. The decision then has a flag that names the reason:

| Class | Flag |
| :--- | :--- |
| `LMROVER`, `LMNetworkROVER`, `LMSearchROVER` | `lm_choice` |
| `IROVER` | `classifier_choice` |
| `POAROVER` | `poa_choice` |
| `PriorityROVER` | `priority_choice` |
| a class of a caller | `class_choice` |

In such a decision:

- `candidates` keeps the rank of the vote.
- `score` and `agreement` are those of the winner.
- `margin` is negative when the first candidate has a higher score.

## 2. Data model

### 2.1 `Token` (`pyrover/tokens.py`)

```python no-run: a signature, not a program
@dataclass(frozen=True, slots=True)
class Token:
    value: Hashable
    start: float | None = None
    end: float | None = None
    conf: float | None = None
    meta: Any = None   # excluded from eq and hash
    own_times: bool = True   # excluded from eq, hash and repr
```

The rules for each field:

| Field | Rule |
| :--- | :--- |
| `value` | Any hashable object except `None`. `Token(None)` raises `ValueError`. The engine never changes it |
| `start`, `end` | `None` or a finite real number ([section 2.2](#22-hypothesis-pyrovertokenspy)) |
| `conf` | `None` or a finite real number, by the same rule as a time. Another `conf` raises `ValueError` |
| `own_times` | `False` when `start` and `end` are the times of a longer token that holds this one |

The engine compares values with `==` and applies no Unicode normalisation ([text is compared as given](design.md#text-is-compared-as-given)).

#### Number types

`start`, `end` and `conf` keep an `int`, a `float` and a `Fraction` as they are. Another number is converted:

- Another integer (`numbers.Integral`, for example `numpy.int64`) becomes an `int`.
- Another number, for example `numpy.float32`, becomes a `float`.

So no later sum rounds or wraps in a narrow type, and an integer time stays an index. A weight, and the `start` and `end` of an `Interval`, follow the same rule.

#### A value must be equal to itself

`value == value` must be true. NaN breaks this rule, and the engine does not check it. Give a missing value another marker, for example the string `"nan"`.

What happens with NaN:

- A vote puts one NaN object in one candidate, but two NaN objects are two candidates.
- `MBRDecoding` aligns with the same equality as the vote.
- The edit counts and each `fit` compare with `==`, so they count a NaN as wrong against the same NaN.

#### Tokens with the times of a longer token

`own_times=False` marks these tokens. `CharROVER` and `ISRIVote` set it on the characters of a word.

- `TimeCost` and `FrameROVER` take such a token as a token without times.
- A `normalizer` never removes the mark, also when it changes `start` or `end`.
- The rules for [output times](#output-times) do not read it, but a token that gets its times from such a token has the mark too.
- The joins of `SplitMergeROVER`, the mask of `Abstain` and the `pyrover.cn.Bin` of `ConfusionNetwork.from_hypothesis` also have the mark of the token that they take the times from.
- A file does not hold the mark.

#### `JoinedToken`

A `JoinedToken` is a `Token` of `Result.network.sources` that `SplitMergeROVER` made from several tokens of one source, or that its `convention` table respelled.

| Field | A `JoinedToken` | Every other `Token` |
| :--- | :--- | :--- |
| `parts` | the tokens that the source wrote | `()` |
| `tabled` | `True` when the value comes from the table | `False` |

### 2.2 `Hypothesis` (`pyrover/tokens.py`)

```python no-run: a signature, not a program
@dataclass(frozen=True, slots=True)
class Hypothesis:
    tokens: tuple[Token, ...]
    source: str = ""
    weight: float = 1.0
    meta: dict | None = None   # excluded from eq and hash

    @classmethod
    def of(cls, data, *, source="", weight=None, tokenizer=str.split) -> Hypothesis
```

`Hypothesis.of` accepts:

- a `Hypothesis`: returned as it is, or with `source` and `weight` replaced when the caller gives them;
- a `str`: `tokenizer(data)`, each item made a `Token`;
- any other iterable: each item that is a `Token` is kept, each other item becomes `Token(item)`.

#### Weights

`weight=None` keeps the weight of a given `Hypothesis`, else 1.0. A weight must be a finite real number greater than 0, else `ValueError`. A `bool`, a string or a `Decimal` is not a real number here.

The sum of the weights of the sources must be a finite float: an engine and `Network` raise `ValueError` otherwise.

#### Times

A `Token` time (`start` or `end`) is `None` or a finite real number (`numbers.Real`, for example `int`, `float` or `Fraction`). A missing time is `None`. A `bool`, a string, a `Decimal`, NaN, an infinite value or an `int` too large for a float raises `ValueError`.

#### `meta`

`meta` holds caller data, for example the time span of a segment. The engine reads only `meta["start"]` and `meta["end"]`, and only with `segment_bounds=True` ([Output times](#output-times)). `Hypothesis.of` keeps the `meta` of a given `Hypothesis`.

#### A text or a mapping in the wrong place

A list of sources must not be a `str`, because each character would be one source. These calls raise an error for a `str`:

| Where the `str` is | Error |
| :--- | :--- |
| the list of sources of every engine and of every `fit` that takes one | `TypeError` |
| an entry in the lists of `ConsensusMT.combine_nbest` and `MultiSkeletonMT.combine_nbest` | `TypeError` |
| the list of `tune.select`, `NBestList` or `Calibrate.apply` | `TypeError` |
| the list of references of a `fit` | `TypeError` |
| an item of `agreement` or `pyrover.diagnostics.error_overlap` | `ValueError` |

Three more rules:

- A `Result` as a source of `ROVER` raises `TypeError`: give `result.text` or `result.tokens`.
- `Network` and the aligners take `Hypothesis` objects only.
- `pyrover.mt.ter` takes one `str` reference.

A mapping raises `TypeError`, because it would be read as its keys. This holds in the place of:

- a list of sources, or one source;
- the items of a `fit`, or a list of references;
- a sequence that a function compares.

For a `dict` of names and texts, give `[Hypothesis.of(text, source=name) for name, text in d.items()]`.

A `set` raises `TypeError` too, because it has no order. One exception: a source of the interval classes can be a set of intervals, which are sorted by time.

### 2.3 `Span` (`pyrover/network.py`)

`Span` is a subclass of `tuple` for the key of a cell that holds two or more tokens. `Span` overrides `__eq__` and `__hash__`, so a `Span` is never equal to a plain `tuple`:

```python
from pyrover.network import Span

Span(("a", "b")) == ("a", "b")   # False
hash(Span(("a", "b"))) == hash(("pyrover.Span", "a", "b"))   # True
```

This keeps a token whose value is a tuple apart from two tokens.

### 2.4 Candidate key

`Network.key(values: tuple) -> Hashable` maps the token values of one cell to the key of its candidate. The default:

| Cell | Key |
| :--- | :--- |
| `()` (null) | `None` |
| one value `v` | `v` |
| two or more values | `Span(values)` |

#### Your own key function

A caller can give another key function, for example one that joins a split form so that `"a b"` and `"ab"` are one candidate. A key function must return `None` for the empty cell `()`: `Network` raises `ValueError` otherwise.

Where to give it:

| Class | How |
| :--- | :--- |
| `CrowdKitROVER`, `SplitMergeROVER`, `POAROVER` | They take `key` and give it to their aligner |
| a class that takes `aligner` | The aligner takes the key: `ROVER(aligner=ProgressiveAligner(key=key))` |
| a class that sets its own aligner, or that aligns nothing | It raises `TypeError` for `aligner` |
| `TimeROVER`, `NaiveBayesROVER` | They give a cost or an order to the default aligner of `ROVER`, so `aligner` raises the `ValueError` of `ROVER`. `NaiveBayesROVER(order="given")` takes an `aligner` |

With a custom key, the supporters of one candidate can have cells with different values. Each distinct tuple of values is one form of the candidate. The output tokens are the tokens of one form (section 6, output times). With the default key, all supporters of a candidate have the same values, so the candidate has one form.

### 2.5 `Slot` (`pyrover/network.py`)

```python no-run: a signature, not a program
@dataclass(slots=True)
class Slot:
    cells: dict[int, tuple[int, ...]]   # source index -> token indexes in that source
    weights: dict[Hashable, float]      # candidate key -> summed source weight
```

- `cells` has one entry for each source merged so far, in merge order.
- `()` is the null cell: the source has no token in this slot.
- A cell with two or more indexes comes from a merge move (n:1) or from a split move (section 4.3).
- `weights` is derived from `cells`. Its keys are in first-support order: the order of the first source, in merge order, that supports each key. The sums run in merge order.

### 2.6 `Network` (`pyrover/network.py`)

```python no-run: a signature, not a program
class Network:
    sources: tuple[Hypothesis, ...]  # caller order, unless `reordered`
    order: tuple[int, ...]           # merge order, indexes into sources
    slots: list[Slot]
    key: Callable[[tuple], Hashable]
    approximate: bool                 # True when an aligner did not use the exact DP everywhere
    dropped: tuple[Hypothesis, ...]   # sources that the engine left out; empty by default
    reordered: bool                   # True when the engine changed the order of the sources that stay

    def values(self, slot, source) -> tuple       # token values of one cell
    def tokens(self, slot, source) -> tuple[Token, ...]
    def weight(self, source) -> float
    def seed(self, source) -> None                # first source: one slot per token
    def merge(self, source, steps, at=None) -> None  # later sources: apply an alignment; joins `order` at the end, or at `at`
    def remove(self, source) -> None              # drop a source and the slots that only it filled
    def pretty(self) -> str                        # one row per source, one column per slot
```

pyrover does not detect a changed order or a source that is left out. An aligner or a subclass that changes the order of the sources must set `network.reordered = True`. One that leaves sources out must put them in `network.dropped`. Without this, [`contested`](diagnostics.md#what-a-source-index-means) can count wins for the wrong source.

Invariant, tested after every `seed` and `merge`: for each merged source, the cells read across the slots, in slot order, give the indexes `0 .. len(tokens) - 1` exactly once and in order. So the network read along one source gives that source back.

#### The one exception

The network of rounds of `ISRIVote` does not keep this invariant, because the class builds it without `merge`. In it, the cells of a source give each index at most once and in order. A source lacks only the characters after the round where a region ends.

In that round the null candidate wins, and the slot of that round holds the last index before the missing ones. The next slot is an agreement slot that holds the next index, or the network ends. See [ISRIVote](algorithms/ISRIVote.md).

## 3. Costs (`pyrover/costs.py`)

```python no-run: a signature, not a program
class Cost:
    span: int = 1   # the largest n of an n:1 or 1:n move; 1 means no such move
    anchors: bool = True   # False when a match of equal keys can cost more than 0

    def match(self, tokens: tuple[Token, ...], slot: Slot, net: Network) -> float | None
    def split(self, token: Token, slots: tuple[Slot, ...], net: Network) -> float | None
    def insert(self, token: Token, net: Network) -> float
    def delete(self, slot: Slot, net: Network) -> float
    def pair_row(self, token: Token, slots: Sequence[Slot], net: Network) -> list[float | None]
```

- `pair_row` returns `match((token,), slot)` for every slot. The default does exactly that. A subclass can override it to compute the row faster. `align` uses it when `span == 1`.
- `match` with one token is the 1:1 move. With 2 to `span` tokens it is the merge move. `None` forbids the move.
- `split` puts one token against 2 to `span` adjacent slots. `None` forbids the move.
- A cost must be a subclass of `Cost`, which gives `span`, `anchors` and `pair_row`. A class with only `match`, `insert` and `delete` raises `AttributeError` for `span`.
- With `span = 1`, a cost must give `match`, `insert` and `delete`. With `span` of 2 or more, it must also give `split`, or the alignment raises `NotImplementedError`.
- All costs are finite and 0 or more.
- `anchors` says whether `align` may keep anchors (section 4.2). A cost that gives equal keys a cost above 0, such as `TimeCost`, sets it to `False`.

`ZeroOne` is the default cost:

| Move | Cost |
| :--- | :--- |
| `match`, one token | 0 when `net.key((token.value,))` is a key of `slot.weights`, else 1 |
| `match`, two or more tokens | `None` |
| `split` | `None` |
| `insert` | 1 |
| `delete` | 0 when `None` is a key of `slot.weights`, else 1 |

Three other costs are options. See [costs](costs.md):

- `CharCost(scale=2.0)` has a graded 1:1 move.
- `DistanceCost(distance, scale=2.0)` is the same move with a distance from the caller ([DistanceCost](algorithms/DistanceCost.md)). `CharCost` is its spelling case.
- `TimeCost()` reads the token times.

## 4. Alignment (`pyrover/align.py`)

### 4.1 `Step`

```python no-run: a signature, not a program
@dataclass(frozen=True, slots=True)
class Step:
    items: tuple[int, int]   # half-open range of token indexes in the new source
    slots: tuple[int, int]   # half-open range of slot indexes in the network before the merge
```

| Move | `items` length | `slots` length |
| :--- | :--- | :--- |
| pair (1:1) | 1 | 1 |
| merge (n:1) | n ≥ 2 | 1 |
| split (1:n) | 1 | n ≥ 2 |
| insert | 1 | 0 |
| delete | 0 (`items=(i, i)`, `i` = the next token index) | 1 |

`align` returns the steps in order. Together they cover every token index and every slot index exactly once.

### 4.2 `align`

```python no-run: a signature, not a program
def align(tokens, slots, cost, net, prefer=PREFER, boundary="cumulative",
          anchor=0, exact_cells=4_000_000) -> list[Step]
PREFER = ("pair", "delete", "insert", "merge", "split")
```

`align` fills a table with the lowest costs, then reads the best path back from the end:

- The forward DP fills `D[i][j]`, the lowest cost to align the first `i` tokens with the first `j` slots.
- The backtrace starts at `D[n][m]`. At each cell it takes the first move in `prefer` whose predecessor cost plus move cost equals `D[i][j]`. For merge and split, a smaller n comes first.
- Costs are compared with `==` on floats that the DP added in one fixed order, so the result is deterministic.

#### `prefer="most_equal"`

This value takes, among the alignments that the backtrace can reach with the `==` of the rule above, one with the most pairs whose token key is a candidate of the slot. The backtrace with `PREFER` decides between the alignments that are left.

Merge and split moves do not count as equal pairs. With anchors, the rule applies inside each gap. See [ties of the alignment](order.md#ties-of-the-alignment).

#### `boundary`

| Value | Row 0 and column 0 |
| :--- | :--- |
| `"cumulative"` (the default) | filled with the move costs |
| `"unit"` | `D[0][j] = j` and `D[i][0] = i`, even when slot `j` holds the null. Then the backtrace only deletes at row 0 and only inserts at column 0 |

`ProgressiveAligner` takes the same keyword.

#### Anchors

`anchor=0` (the default) always runs the exact DP. A cost with `anchors = False` always runs the exact DP, whatever `anchor` and `exact_cells` are.

With `anchor=n` (n ≥ 1) and a cost with `anchors = True`, `align` uses anchors when `len(tokens) * len(slots)` is more than `exact_cells`:

1. **Find.** An anchor is a pair (i, j) where the n-gram of keys `tokens[i:i+n]` occurs once among the tokens and matches the slots at exactly one position `j`.
2. **Chain.** The longest chain of anchors that rises in i and in j is kept. Ties go to the smaller i, then the smaller j.
3. **Trim.** Anchors on one diagonal with touching n-grams form a run of matched pairs. A run loses its first and last pair, because they border a gap.
4. **Drop runs.** A run that is far from its neighbours is dropped (see below). The rule repeats until no run is dropped.
5. **Check.** Each pair that is left has equal keys. It becomes a pair step when `cost.match` for it returns 0; otherwise it is dropped.
6. **Fill the gaps.** Each gap between kept pairs is aligned with the exact DP, or with a band when the gap is large (see below).

`net.approximate` is set to `True` when a pair was kept or a band was used.

#### The exact rules of the anchors

- **Which positions match.** A slot position matches an n-gram when each key is a key of its slot. A position with more than 16 key combinations is not indexed. Null keys never take part.
- **The edges of a gap.** The first gap keeps `boundary`. Every later gap uses `"cumulative"`, because `"unit"` applies to row 0 and column 0 of the whole table only.

**The n of `anchor="auto"`.** It is the smallest integer n ≥ 3 with `V**n >= 16 * len(tokens) * len(slots)`. V is the number of distinct non-null keys in the tokens and the slots. The `Span` keys of merged cells are not counted. With V < 2 it uses no anchors.

**When a run is dropped.** The diagonal of a run is the token index minus the slot index. The start has diagonal 0 and the end has `len(tokens) - len(slots)`.

Take a run on diagonal d, between runs on diagonals a and b. It is dropped when `|d - a| + |b - d| - |b - a|` is larger than its number of pairs.

**A large gap.** A gap with more than `exact_cells` cells uses a band with half-width `W = max(abs(n_gap - m_gap) + 50, 200)`. Each row has up to `2W + 1` cells, centred on the line from the corner (0, 0) to the corner (n_gap, m_gap).

When `W` is at least the number of slots of the gap, the exact DP runs.

### 4.3 How `Network.merge` applies each step

The new source `s` gets one cell in each slot:

| Step | Effect on the network |
| :--- | :--- |
| pair | slot `j` gets cell `(i,)` |
| merge | slot `j` gets cell `(i, ..., i+n-1)` |
| delete | slot `j` gets cell `()` |
| insert | `slots=(j, j)`: a new slot goes in before slot `j` of the network before the merge (`j = len(slots)` appends). Every source merged earlier gets `()` in it, `s` gets `(i,)` |
| split | slots `j .. j+n-1` become one slot. Each earlier source gets the concatenation of its cells in those slots. `s` gets `(i,)` |

After the merge, `Network.merge` recomputes `weights` of every slot that changed.

### 4.4 `ProgressiveAligner`

```python no-run: a signature, not a program
class ProgressiveAligner:
    def __init__(self, cost=None, order="given", prefer=PREFER, key=None, boundary="cumulative",
                 anchor=0, exact_cells=4_000_000)
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
```

The first source in merge order seeds the network. Each next source is aligned against the network with `align` and merged. This is the method of Fiscus 1997, section 2.1. `anchor` and `exact_cells` go to `align` (section 4.2).

### 4.5 `PositionalAligner`

```python no-run: a signature, not a program
class PositionalAligner:
    def __init__(self, key=default_key)
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
```

All sources must have the same token count, or `build` raises `ValueError`. Slot `j` holds token `j` of every source, in caller order. `ROVER(aligner=...)` takes a `ProgressiveAligner`, a `StarAligner`, an `IterativeAligner`, a `TreeAligner`, a `POAligner`, an `MBRAligner` or a `PositionalAligner`.

### 4.5a `StarAligner`

```python no-run: a signature, not a program
class StarAligner:
    def __init__(self, cost=None, key=None, anchor=0, exact_cells=4_000_000)
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
```

The centre seeds the network. Each other source is aligned to the centre alone and merged in caller order. A run of tokens that the centre lacks is aligned with the existing slots of its gap. A cost with `span` over 1 raises `ValueError`. See [StarROVER](algorithms/StarROVER.md).

### 4.5b `IterativeAligner`

```python no-run: a signature, not a program
class IterativeAligner:
    def __init__(self, base=None, rounds=2, until="rounds", keep="always")
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
    cycles_run: int  # cycles of the last build
```

`base` is a `ProgressiveAligner` (the default) or a `StarAligner`; a `PositionalAligner` raises `ValueError`. The network of the base is the start.

A cycle visits each source in `network.order` of the start:

1. `Network.remove` drops the source.
2. `align` puts it against the remaining slots with the settings of the base.
3. `Network.merge(..., at=)` puts it back at its old position in `order`.

After `remove` and `merge`, the invariant of section 2.6 holds.

`approximate` of the start stays. A realignment can set `approximate` to True when the start network was exact (an anchored alignment). It never sets it back to False.

`Network.merge(..., at=)` takes an `int` (not a bool) from 0 to `len(order)`: another `int` raises `ValueError`, and any other type raises `TypeError`. `Network.remove` of a source that is not in `order` raises `ValueError`. See [IterativeROVER](algorithms/IterativeROVER.md).

### 4.5c `POAligner` (`pyrover/poa.py`)

```python no-run: a signature, not a program
class POAligner:
    def __init__(self, cost=None, key=None)
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
```

The sources are aligned one by one, in caller order, to a partial order graph. Each group of aligned nodes becomes one slot. A cost with `span` over 1 raises `ValueError`. See [POAROVER](algorithms/POAROVER.md).

### 4.5d `MBRAligner` (`pyrover/mbr.py`)

```python no-run: a signature, not a program
class MBRAligner:
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
```

The sources are aligned to one word sequence, which a loop of alignment and vote builds. The first sequence is the source of the highest weight. `Network.order` is the caller order. See [MBRDecoding](algorithms/MBRDecoding.md).

### 4.5e `TreeAligner`

```python no-run: a signature, not a program
class TreeAligner:
    def __init__(self, base=None, rounds=None)
    def build(self, hypotheses: Sequence[Hypothesis]) -> Network
    cycles_run: int  # cycles of the last build
```

`base` is any aligner but a `PositionalAligner`, which raises `ValueError`. The network of the base is the start.

Each edge of a tree of the sources cuts them into two groups. The slots of the two groups are aligned again, and the result stays only when it has a lower sum of pairs. `Network.order` and `approximate` of the start stay. See [TreeAligner](algorithms/TreeAligner.md).

### 4.6 Merge order

| `order` | Merge order |
| :--- | :--- |
| `"given"` | caller order |
| `"weight"` | weight descending; equal weights in caller order |
| `"canonical"` | the [canonical chain](#the-canonical-chain): the weight first, then the content of the source |
| `"centroid"` | summed `ZeroOne` edit distance to the other sources ascending, then the `"canonical"` chain |
| a callable | `order(hypotheses) -> list[int]`, a permutation |

`ROVER(order=...)` and `CrowdKitROVER(..., order=...)` pass `order` to the aligner. See [source order](order.md). The distance of `"centroid"` is `errors` of `edit_counts` on the token values, with each pair computed once.

#### The canonical chain

`"canonical"` compares two sources by these keys, in order:

1. weight, descending;
2. token count, descending;
3. the tuple of `repr(value)` of the tokens, ascending;
4. source name (`Hypothesis.source`), ascending;
5. the tuple of `repr((start, end, conf))` of the tokens, ascending;
6. the tuple of `own_times` of the tokens, ascending (`False` first);
7. caller order.

Two sources that tie on the whole `"canonical"` key are equal in weight, name and every token field but `meta`, so the output is the same in either order.

A token value whose `repr` holds a memory address (an object without its own `__repr__`) gives the same order for each caller order in one process. But the order can change from one run to the next.

## 5. Vote (`pyrover/voting.py`)

### 5.1 `Candidate`

```python no-run: a signature, not a program
@dataclass(slots=True)
class Candidate:
    key: Hashable
    weight: float              # summed source weight
    sources: tuple[int, ...]   # supporters, in merge order
    score: float = 0.0
    vote_weight: float | None = None   # support: `weight`, times the voter's `null_penalty` for null; the posterior sum for `PosteriorVoter`
```

### 5.2 `Voter`

```python no-run: a signature, not a program
class Voter:
    tie_break: tuple[str, ...] = ("score", "weight", "order")

    def score(self, candidates: list[Candidate], slot: Slot, net: Network) -> None
```

`score` sets `Candidate.score`. A higher score is better.

#### The `join` of `MinRiskVoter`

`MinRiskVoter(mbr, null_penalty, distance, tie_break, join)` measures the distance on the form of each candidate key. For the risk distance, the form of a `Span` key is its values joined with the string `join`, which is one space by default. `join` changes no other key.

A voter for a network with 2:1 cells passes `join=""` to join the two words without a space, as the stock engine does. The tie keys `length` and `text` and the output use `form(key)` of section 5.3, with one space.

### Public voters

| Voter | Module | Parameters and defaults | Score of a candidate | Used by |
| :--- | :--- | :--- | :--- | :--- |
| `FrequencyVoter` | `pyrover.voting` | `null_penalty=1.0`, `tie_break=None` | `vote_weight` divided by the total source weight | `ROVER`, `WeightedROVER`, `NBestROVER`, `MBRDecoding`, `CharROVER`, `ISRIVote`, `TimeROVER`, `StarROVER`, `IterativeROVER`, `POAROVER`, `TwoLevelROVER`, `ConsensusMT`, `MultiSkeletonMT`, `LMROVER`, `LMNetworkROVER`, `LMSearchROVER`, `IROVER`, `CATD`, `OracleROVER`, and `CrowdKitROVER` and `SplitMergeROVER` with `mbr=0` |
| `MinRiskVoter` | `pyrover.voting` | `mbr=0.5`, `null_penalty=0.8`, `distance=None` (edit distance), `tie_break=None`, `join=" "` | minus the expected distance to the other candidates, weighted by `vote_weight` | `MinRiskROVER`, `CrowdKitROVER` and `SplitMergeROVER` with `mbr` above 0 |
| `ConfidenceVoter` | `pyrover.voting` | `mode="avg"`, `alpha=1.0`, `null_conf=0.0`, `null_conf_mode="fixed"`, `default_conf=None`, `tie_break=None` | `alpha` (from 0 to 1) times the weight share plus `1 - alpha` times the confidence of the candidate (`null_conf` and `default_conf` are finite numbers): the mean (`"avg"`) or the largest (`"max"`), or its share of the confidence of the slot (`"share"`) | `AvgConfidenceROVER`, `MaxConfidenceROVER`, `SCTKROVER`, and `PriorityROVER` with a subclass |
| `SystemWeightedConfidenceVoter` | `pyrover.voting` | `system_weights`, `alpha`, `null_conf`, `default_conf=None`, `tie_break=None` | `alpha` times the weight share plus `1 - alpha` times the sum over the sources of the source weight times the system weight times the confidence, divided by the total source weight | `SystemWeightedConfidenceROVER` |
| `AcousticVoter` | `pyrover.voting` | `scorer`, `alpha=0.5`, `temperature=1.0`, `margin=0.0`, `null_first=False`, `tie_break=None` | `alpha` times the weight share plus `1 - alpha` times the softmax of the outside scores of the slot; the plain share when the scorer gives `None`, a score is NaN or positive infinity, all scores are negative infinity, no word has a finite score with `null_first`, or the lead is under `margin`; one negative-infinity score remains usable; a wrong-length scorer list raises `ValueError` | `AcousticROVER` |
| `LabelVoter` | `pyrover.labels` | `qualities=None`, `tie_break=None` | the number of sources that propose the tag | `LabelROVER` |
| `TotPrecisionVoter` | `pyrover.labels` | `qualities=None`, `tie_break=None` | the sum of the accuracies of the sources that propose the tag | `TotPrecisionROVER` |
| `TagPrecisionVoter` | `pyrover.labels` | `qualities=None`, `tie_break=None` | the sum of the precisions on the tag of the sources that propose it | `TagPrecisionROVER` |
| `PrecisionRecallVoter` | `pyrover.labels` | `qualities=None`, `tie_break=None` | the sum over the sources of the precision on the tag when the source proposes it, else 1 minus the recall on the tag | `PrecisionRecallROVER` |
| `PosteriorVoter` | `pyrover.cn` | `tie_break=None` | the sum over the sources of the weight times the posterior of the word, divided by the total source weight | `ConfusionNetworkCombination` |
| `MaxPosteriorVoter` | `pyrover.cn` | `tie_break=None` | the largest weight times posterior of the word, divided by the total source weight | `MaxPosteriorCombination` |
| `StackedVoter` | `pyrover.stacked` | `rover` (a `StackedROVER`), `cases=None` (the features of each token; `None` reads them from the tags of the network) | the score of the tag from the model of the rover | `TagPairROVER`, `WPDVROVER`, `WPDVWordROVER`, `WPDVContextROVER`, `MemoryBasedROVER` |

#### What a voter needs

- `StackedVoter`, `LabelVoter` and the three voters that are its subclasses need a network of single-token cells, as `PositionalAligner` builds.
- The three subclasses also need `qualities`.
- `StackedVoter(rover)` with a `WPDVWordROVER` raises `ValueError`, because a network holds no words.
- `FrequencyVoter` and `MinRiskVoter` take a `null_penalty` that is finite and 0 or greater. Another value raises `ValueError`, as do an `alpha`, a `null_conf` or a `default_conf` outside its range.

#### `ReliabilityVoter`

`pyrover.reliability.ReliabilityVoter(accuracies, labels=10, tie_break=None, *, default=None)` takes one of two forms of `accuracies`:

- **A sequence**, with one accuracy for each source index of the caller. `default` with a sequence raises `TypeError`.
- **A mapping** from a source name (`Hypothesis.source`) to an accuracy. `default` is the accuracy of a name that the mapping lacks, and with `default=None` such a name raises `ValueError`. Two sources of one vote with the same name raise `ValueError`.

#### `DawidSkeneVoter`

`pyrover.dawid_skene.DawidSkeneVoter(marginals, error_rates)` takes the probability of each key and one table of error rates for each source, as a sequence or as a mapping from a source name. See [DawidSkeneROVER](algorithms/DawidSkeneROVER.md).

- A missing or empty row is a row with no data: when a source of the slot has none for a key of the slot, the scores are the vote shares.
- The voter adds a candidate with no source for each other key with a positive probability.

#### Pages of the voters

| Voter | Described with |
| :--- | :--- |
| `ReliabilityVoter` | [BayesROVER](algorithms/BayesROVER.md). `AgreementROVER` and `OneCoinROVER` use it too |
| `pyrover.reliability.ClassReliabilityVoter` | [ClassAwareROVER](algorithms/ClassAwareROVER.md) |
| `pyrover.naive_bayes.NaiveBayesVoter` | [NaiveBayesROVER](algorithms/NaiveBayesROVER.md) |

#### `StackedROVER` and `StackedVoter`

`StackedROVER` is the base of [TagPairROVER](algorithms/TagPairROVER.md), [WPDVROVER](algorithms/WPDVROVER.md), [WPDVWordROVER](algorithms/WPDVWordROVER.md), [WPDVContextROVER](algorithms/WPDVContextROVER.md) and [MemoryBasedROVER](algorithms/MemoryBasedROVER.md). It aligns with `PositionalAligner` and counts the training data in `fit`. `WPDVWordROVER` also takes the words in `fit`, `combine` and `vote`.

It ranks the tags by these keys, in order:

1. the score;
2. the most accurate source that proposed the tag, where equal accuracy keeps the caller order;
3. the training frequency of the tag;
4. the text of the tag.

`StackedVoter` scores every tag that the model gives a score above 0. A tag that no source proposed becomes a candidate with weight 0, and its decision has the flag `unproposed`.

#### `build_candidates`

`pyrover.voting.build_candidates(slot, net)` returns one `Candidate` for each key of the slot, in first-support order. The `weight` of a candidate is the summed source weight of the key, and `sources` are its supporters in merge order. Each `pyrover.voting.Voter.score` receives this list.

### 5.3 Tie chain

The candidates of a slot are ranked by the keys of `tie_break`, in order:

| Key | Rank |
| :--- | :--- |
| `score` | descending |
| `weight` | descending |
| `vote_weight` | descending: the support of the candidate. A voter with a `null_penalty` (`FrequencyVoter`, `MinRiskVoter`) sets it to `weight` times `null_penalty` for the null candidate. `PosteriorVoter` sets it to the weighted sum of the posteriors. For every other candidate, and with every other voter, it is `weight` |
| `order` | the position in merge order of the first supporter, ascending; a candidate with no source comes last |
| `length` | the length of `form(key)` descending |
| `text` | `form(key)` ascending, by code point |
| `text_desc` | `form(key)` descending, by code point |

`form(key)` of `pyrover.voting` is `""` for `None`, `str(v)` for one value, and the `str` of each value joined by one space for a `Span`. Every chain ends with `order`, then `text`, so the ranking is total.

### 5.4 Confidence of a cell

The confidence of a non-null cell is the mean `conf` of its tokens. A token with `conf=None` takes the voter's `default_conf`. When `default_conf` is `None`, a missing confidence raises `ValueError`. The null cell takes the voter's `null_conf`.

### 5.5 A custom voter

A voter is a subclass of `Voter`. It has one required method, `score`, and one optional attribute, `tie_break`. It must not change `key`, `sources` or the network.

#### `score`

`score(candidates, slot, net)` sets `Candidate.score` on every candidate of the slot. A higher score is better. `ROVER` calls it once for each slot, with the candidates in first-support order, then ranks them with `tie_break`. It returns nothing.

- A score must be a finite number. pyrover does not check it: a score of NaN gives a wrong output with no error.
- A voter that sets no score leaves every score at 0, so the tie chain alone ranks the candidates, by weight with the default `tie_break`.
- `total_weight(net)` of `pyrover.voting` is the summed weight of all sources. A voter divides the weight of a candidate by it to get the share.

#### `tie_break`

`tie_break` is the tuple of keys of section 5.3. The default is `("score", "weight", "order")`. The constructor takes `tie_break=` to change it. A text raises `TypeError`: give a sequence of keys.

#### `vote_weight`

`vote_weight` starts equal to `weight`. A voter may set it. The tie key `vote_weight` and the `Abstain` rule of [policies](policies.md) read it.

- `FrequencyVoter` and `MinRiskVoter` set it with their method `vote_weight(candidate, slot, net)`: `weight`, times `null_penalty` for the null candidate. A subclass that overrides this method changes the weights that the score uses.
- In `MinRiskVoter`, the same weights go into the risk and into the tie key.
- `PosteriorVoter` and its subclass `MaxPosteriorVoter` set it to the sum over the sources of the weight times the posterior.

#### Example: favour some words

The example doubles the weight of the words in a set before `MinRiskVoter` computes the risk. In slot 2, "cat" has weight 3 and "cot" has weight 2. The risk of "cat" is 4 x (0.5 + 0.5 x 1) = 4 and the risk of "cot" is 3 x 1 = 3, so the lower risk wins.

```python
from pyrover import ROVER
from pyrover.voting import MinRiskVoter


class Favour(MinRiskVoter):
    """Minimum risk, with the weight of the words in `words` doubled."""

    def __init__(self, words, **kwargs):
        super().__init__(**kwargs)
        self.words = set(words)

    def vote_weight(self, candidate, slot, net):
        weight = super().vote_weight(candidate, slot, net)
        return 2 * weight if candidate.key in self.words else weight


sources = ["the cat sat"] * 3 + ["the cot sat"] * 2
print(ROVER(voter=MinRiskVoter())(sources))
print(ROVER(voter=Favour({"cot"}))(sources))
```

Output:

```text
the cat sat
the cot sat
```

#### Which classes take `voter=`

**Classes that take `voter=`.** `ROVER`, `TimeROVER`, `StarROVER`, `IterativeROVER`, `CrowdKitROVER`, `SplitMergeROVER`, `LMROVER`, `LMNetworkROVER`, `LMSearchROVER`, `CharROVER`, `TwoLevelROVER`, `ConsensusMT`, `MultiSkeletonMT` and `POAROVER`. `CrowdKitROVER` and `SplitMergeROVER` build a voter from `mbr` and `null_penalty` when `voter` is `None`.

With a `voter` given to `CrowdKitROVER` or `SplitMergeROVER`:

- A value of `mbr` or `null_penalty` that is not the default raises `ValueError`: give them to the voter.
- The voter also brings its own `tie_break`, and the default tie chain of the class does not apply.

These voters give the default chain or output of the two classes:

| Case | Voter |
| :--- | :--- |
| `mbr` 0 | `FrequencyVoter(tie_break=("score", "length", "text_desc"))` |
| `mbr` greater than 0 | `MinRiskVoter(mbr, null_penalty)` |
| `SplitMergeROVER(align21=True)` | `MinRiskVoter(mbr, null_penalty, join="")` |

**Classes that refuse `voter=`.** `AvgConfidenceROVER`, `MaxConfidenceROVER`, `SystemWeightedConfidenceROVER`, `PriorityROVER`, `AcousticROVER`, `SCTKROVER`, `WeightedROVER`, `MinRiskROVER`, `NBestROVER`, `MBRDecoding`, `BayesROVER`, `AgreementROVER`, `ClassAwareROVER`, `NaiveBayesROVER`, `OneCoinROVER`, `DawidSkeneROVER`, `CATD`, `IROVER`, `LabelROVER`, `TotPrecisionROVER`, `TagPrecisionROVER`, `PrecisionRecallROVER`, `StackedROVER`, `TagPairROVER`, `WPDVROVER`, `WPDVWordROVER`, `WPDVContextROVER`, `MemoryBasedROVER`, `LVROVER`, `OracleROVER` and `ISRIVote` raise `TypeError("<Class> sets its own voter; use ROVER(voter=...) for another voter")`. For each of them the voter is the algorithm.

Some of them refuse other arguments too:

| Class | Its vote | Also raises `TypeError` for |
| :--- | :--- | :--- |
| `BayesROVER`, `AgreementROVER`, `ClassAwareROVER`, `OneCoinROVER` | a voter built from their accuracies | `weights`: "the accuracies are the weights" |
| `DawidSkeneROVER` | a `DawidSkeneVoter` built from its tables | `weights` |
| `CATD` | it learns the weights of the sources | `weights` |
| `NaiveBayesROVER` | a `NaiveBayesVoter` built from its counts | `weights` and `gaps` |
| `OracleROVER` | it does not vote | `policies` |

`LVROVER` does not call a `Voter`: its vote is the lexicon path vote.

**Every other class of `catalogue()`** has no `voter` argument, so `voter=` raises `TypeError`. Eight of them raise `TypeError` for `weights` too:

- The reliabilities of `RASA` and `HRRASA`, and the points of `WeightedWordVote` and `WeightedCharVote` are the weights, and so are the learned probabilities of `BAYCOM`.
- `MajoritySelect` and `CharVote` give each source one vote.
- `HybridSelect` takes the weights in `combine`.

#### Arguments that a class does not take

An argument of `ROVER` that a class sets itself or does not use raises `TypeError` with the name of the argument, as an unexpected keyword argument does in Python. This holds for the stages (`voter`, `aligner`, `policies`) and for `order`, `cost`, `gaps`, `weights`, `tokenizer` and `detokenizer`.

An argument that a class keeps but fixes raises `TypeError` for any value other than the default: `tokenizer` of `ConsensusMT` and `MultiSkeletonMT`, and `gaps` of `POAROVER`.

`ValueError` is for a wrong value, or for values that do not go together, of arguments that the class takes: `ROVER(aligner=..., cost=...)` raises it. `TimeROVER` sets a cost and `NaiveBayesROVER` sets an order by default, so both raise this `ValueError` of `ROVER` for `aligner`.

## 6. Result (`pyrover/result.py`)

```python no-run: a signature, not a program
@dataclass(slots=True)
class Decision:
    index: int                        # slot index
    key: Hashable                     # winning key; None for null; a policy can replace it
    tokens: tuple[Token, ...]         # output tokens of the slot; () for null
    score: float
    margin: float | None              # winner score minus the score of the first other candidate; None with one candidate
    agreement: float                  # winner weight / summed weight of all sources
    candidates: list[Candidate]       # ranked, winner first
    cells: dict[int, tuple[int, ...]] # index of network.sources -> token indexes
    flags: set[str]
    weight: float = 1.0               # training weight; policies can set 0
    time_source: int | None = None    # index of the source whose times the output tokens carry

class Result:
    decisions: list[Decision]   # one for each slot, null slots included
    network: Network
    tokens -> list[Token]       # non-null decisions, slot order
    values -> list              # token values
    text -> str                 # detokenizer(values)
    gaps: list[tuple[int, int, int]]  # (source, first slot, last slot) of each member gap; empty by default
    dropped: tuple[Hypothesis, ...]   # prepared sources that the engine left out of the network; empty by default
    lost_words: tuple[tuple[str | int, value], ...]   # protected words that `Protect` did not find; empty by default
    span: tuple[int, int, float | None, float | None] | None  # (first slot, end slot, t0, t1) of a chunk; None by default
    chunks(max_len, *, min_gap=0.0, measure="tokens") -> list[Result]
    to_dict() -> dict           # JSON-ready record
```

### Notes on the fields

- `Decision.tokens` holds the output tokens of the slot. The rules for their times are in "[Output times](#output-times)" below.
- `Result.chunks` cuts the result into independent results where the slots on both sides are agreed. `span` is set on a chunk only. The rules are in [Chunks](chunks.md).
- `Result.lost_words` holds the pairs `(source, word)` of protected words that `Protect` did not find in the output or in a flagged decision. It is empty without `Protect`. A chunk starts with an empty tuple. See [Policies](policies.md#lost-words).

`Result.dropped` is empty for every engine but these:

| Engine | `Result.dropped` |
| :--- | :--- |
| `LVROVER` | the sources that the token-count vote dropped, in caller order |
| `ISRIVote(nearest=...)` | the sources that it left out, in caller order |
| `NBestROVER`, and `MBRDecoding` with N-best lists | the hypotheses with the weight 0 (the posterior times the weight of the list) |

#### What the indexes of `Decision.cells` count

`Decision.cells` maps an index of `network.sources` to token indexes. For most engines, that is the caller order. The exceptions:

| Engine | What an index counts |
| :--- | :--- |
| `NBestROVER`, and `MBRDecoding` with N-best lists | The hypotheses of all lists, without those of `Result.dropped`. So an index is not the position of a list in the input |
| `LVROVER` | The kept sources, because it keeps only some sources |
| `combine_nbest` of `ConsensusMT` and `MultiSkeletonMT` | The hypotheses of all lists |
| `ISRIVote(nearest=...)` | The voting texts, the nearest first. `Network.reordered` is `True` when the voting texts are not in the order of the caller |

Two cases need more care:

- `ISRIVote` builds its own network: one slot for each vote. See [ISRIVote](algorithms/ISRIVote.md).
- `ConsensusMT` and `MultiSkeletonMT` reorder the sources to a skeleton. `Result.network.sources` holds the reordered hypotheses, in caller order, with the same `Token` objects, and `Decision.cells` index the reordered tokens. See [ConsensusMT](algorithms/ConsensusMT.md).

The network of `ConsensusMT` and `MultiSkeletonMT` has two more attributes. `Result.network.skeleton` is the index of the skeleton. `Result.network.originals` holds the sources before the reordering, and `()` without a source.

#### `Decision.time_source`

`Decision.time_source` is the index in `network.sources` of the source whose times the output tokens carry. It is the supporter of rule 1, or the donor of rule 2, of the [output times](#output-times).

- It is `None` for a null decision, for rule 3 (interpolation), when no cell has times, and for a mask token.
- A switch by a policy follows the same rules. `Abstain(outcome="keep_anchor")` gives the anchor when its own times stay, else the donor of the borrowed times.
- `Result.chunks` copies it.
- `SplitMergeROVER` keeps the value of the cell that its tokens came from.

### The record of `to_dict`

`Result.to_dict()` returns the record below. `json.dumps` accepts it when the token values are `str`, `int` or `float`. A `Fraction` weight, time, confidence or score is a `float` in the record.

```python no-run: the shape of a record, not a program
{"text": str,
 "sources": [{"index": int, "name": str, "weight": float}],   # network.sources, in its order
 "decisions": [{                                              # every decision, null winners included
     "index": int,
     "form": str | None,                                      # form of the key; None for the null winner
     "tokens": [{"value": ..., "start": float | None, "end": float | None, "conf": float | None}],
     "time_source": int | None,
     "time_kind": "own" | "borrowed" | "interpolated" | "span" | None,
     "score": float, "margin": float | None, "agreement": float, "weight": float,
     "flags": [str, ...],                                     # sorted
     "supporters": [{"source": int, "share": float}],         # sources of the winner, merge order
     "candidates": [{"form": str | None, "weight": float, "vote_weight": float, "score": float, "sources": [int, ...]}],
 }, ...],                                                     # candidates in the rank of the vote
 "gaps": [[source, first, last], ...], "span": [first, end, t0, t1] | None, "dropped": [name, ...], "lost_words": [[name or index, word], ...]}
```

`time_kind` says where the times of the tokens come from:

| `time_kind` | When |
| :--- | :--- |
| `"own"` | the tokens have the times of `time_source`, and the decision has neither `time_borrowed` nor `time_interpolated` |
| `"borrowed"` | the decision has the flag `time_borrowed` |
| `"interpolated"` | the decision has the flag `time_interpolated` |
| `"span"` | the tokens have times from no single source (a mask token takes the span of the timed cells of its slot) |
| `None` | the tokens have no times |

`share` is the weight of the source divided by the summed weight of all sources, the base of `agreement`. The `share` values of a decision are divided one by one, so their sum can differ from `agreement` in the last bit.

`candidates` keep the rank of the vote. When a policy changes the key, the winner is the candidate whose `form` is the `form` of the decision, and it need not be first.

A decision that a policy settled with a new key has no supporters when the key is not a candidate, for example a mask.

### The record of an engine

`describe(engine)` returns `{"class": "<module>.<qualname>", "version": <pyrover version>, "settings": {...}}`, to store with each output. `settings` holds the public attributes of the engine (from `__dict__` and `__slots__`, names without a leading `_`) in sorted order.

How each value is written:

| Value | In the record |
| :--- | :--- |
| `None`, `bool`, `int`, `float`, `str` | the value itself |
| a `Fraction` | a `float` |
| a list or a tuple | a list |
| a set | a list in the order of the `repr` of its items |
| a `dict` with `str` keys | a `dict` with its values by the same rule |
| a `dict` with other keys | the `repr` of such a `dict` |
| a stage object (voter, aligner, cost, policy, tokenizer object) | `{"class": ..., "settings": {...}}` by the same rule |
| a function, a method or a class | `"<module>.<qualname>"` |
| a `functools.partial` | `{"function": ..., "args": [...], "keywords": {...}}` |
| any other object with attributes, a callable object included | `{"class": ..., "settings": {...}}` |
| anything else | its `repr` |

An object that occurs twice on one path becomes its class name.

### Flags

A flag is a mark on a decision. These names exist:

- Flag names: `tie`, `abstained`, `kept_anchor`, `time_borrowed`, `time_interpolated`, `split_merge`, `convention`, `joined`, `class_choice`, `lm_choice`, `classifier_choice`, `poa_choice`, `priority_choice`, `approximate`, `member_gap`, `single_support`, `oracle`, `unproposed`, `vote_shares`, `char_vote`, `suspect`, `arbitrated`. `tie` is set when the first two candidates in the rank of the vote have the same score.
- Exception for `tie`: with a lexicon, `LVROVER` sets it only when both candidates are in the lexicon, or both are not.
- Policy flags, set by `Protect`, `Arbitrate` and `Blend`: `arbitrated` (Arbitrate), `critical_disagreement` (Protect), `critical_override` (Protect), `scorer_blocked` (Blend), `scorer_tiebreak` (Blend) and `scorer_override` (Blend).

#### Flags for a winner that is not the vote winner

Each of these flags is on a decision whose key is not the vote winner:

| Flag | Set only by |
| :--- | :--- |
| `class_choice` | a class of a caller that picks a winner other than that of the vote. No class of `catalogue()` sets it |
| `lm_choice` | `LMROVER`, `LMNetworkROVER` and `LMSearchROVER`. See [LMROVER](algorithms/LMROVER.md) |
| `classifier_choice` | `IROVER`. See [IROVER](algorithms/IROVER.md) |
| `poa_choice` | `POAROVER`. See [POAROVER](algorithms/POAROVER.md) |
| `priority_choice` | `PriorityROVER`. See [PriorityROVER](algorithms/PriorityROVER.md#read-the-result) |

#### Flags of one class

| Flag | Set only by | On which decision |
| :--- | :--- | :--- |
| `joined` | `SplitMergeROVER` | See [SplitMergeROVER](algorithms/SplitMergeROVER.md) |
| `oracle` | `OracleROVER` | Each decision. See [OracleROVER](algorithms/OracleROVER.md) |
| `suspect` | `ISRIVote` with `suspect_limit` | A character with no more than that share of the votes. See [ISRIVote](algorithms/ISRIVote.md#suspect-characters) |
| `vote_shares` | `DawidSkeneROVER` | A decision whose scores are the vote shares, because the model has no data for a key of the slot, or because its tables exclude every key. A policy that replaces the winner keeps it |
| `char_vote` | `TwoLevelROVER` | Each decision that its character vote decided, also when the character vote gives the word of the word vote. A policy that replaces the winner removes it |

#### `unproposed`

`unproposed` is set on a decision whose winner is a candidate that no source proposed:

- `StackedVoter` and `DawidSkeneVoter` add such candidates in every class that takes them. See [TagPairROVER](algorithms/TagPairROVER.md), [WPDVROVER](algorithms/WPDVROVER.md) and [DawidSkeneROVER](algorithms/DawidSkeneROVER.md).
- `TwoLevelROVER` writes one. See [TwoLevelROVER](algorithms/TwoLevelROVER.md).

It is also set by `Arbitrate` with `free_form`, on a decision that a free form changed.

#### Policy flags

| Flag | Set by | When |
| :--- | :--- | :--- |
| `arbitrated` | `Arbitrate` | The judge chose the words of the span of the decision |
| `critical_disagreement` | `Protect` | One of the cases below |
| `critical_override` | `Protect` | The decision has a critical disagreement, no earlier policy made it [final](policies.md#policy-order), the [reference cell](policies.md#the-reference-cell) exists and has another key than the decision, and the action is not `"keep_anchor"` |
| `scorer_blocked` | `Blend` | It found a protected candidate and kept the vote |
| `scorer_tiebreak` | `Blend` | It broke a tie of the vote weights |
| `scorer_override` | `Blend` | It switched because the score margin reached the threshold |

`critical_disagreement` has these cases:

- two or more candidates, one of them protected;
- one candidate that a custom key made from a protected word and an unprotected word, when the key itself is not protected;
- one candidate `None`, when a custom key gives `None` for the protected word of one source, and another source has no word there and is not silent in a [member gap](gaps.md);
- one candidate that a join made, when its sources wrote different protected words or the output lost one;
- a protected word that one or more sources wrote and that the `convention` table or the spelling of `SplitMergeROVER` took out of the output;
- a protected word that the class left out of the candidates and the output.

See [Policies](policies.md).

#### When `tie` misses a tie

Scores are compared with exact float equality, and each voter computes a score in one fixed order of operations. `FrequencyVoter` applies `null_penalty` before it divides by the total. Thus integer weights give exact ties when `null_penalty` is a value that a float holds exactly, for example 1 or 0.5.

A tie that holds in exact arithmetic can be missed for two reasons:

- A decimal `null_penalty`, a decimal `alpha` or a decimal confidence is not exact as a float.
- The division by the total weight and the weighted mean of confidences round. So a voter such as `ConfidenceVoter` can miss such a tie even when a float holds every input exactly.

### Output times

The words that the rules use:

- **A token has times** when it has `start` and `end`.
- **A cell has times** when it has at least one token and all its tokens have times.
- **The best supporter** of the winner is the supporter with the largest weight, then the earliest in merge order.
- **A form** is a group of supporters of the winner. They are grouped by the tuple of the values of their cells.
- **The output form** is the form with the largest summed weight, added one by one in merge order. A tie goes to the form that holds the best supporter.
- **The best supporter of the output form** is its supporter with the largest weight, then the earliest in merge order.

The rules below pick the tokens inside the output form. `vote` runs the rules in two passes.

| Rule | Usual case | Times of the output tokens | Flag |
| :--- | :--- | :--- | :--- |
| 1 | A supporter of the output form has times | its times | none |
| 2 | Only another cell of the slot has times | borrowed from that cell | `time_borrowed` |
| 3 | No cell of the slot has times | a part of the gap between the neighbours | `time_interpolated` |
| 4 | No source of the network has times | those of the source tokens | none |
| 5 | The decision is null | no tokens and no times | none |

#### Pass 1

Pass 1 gives each slot rule 1 or rule 2. A slot that gets neither rule has the tokens of the best supporter of the output form, not changed, and no flag.

**Rule 1.** A supporter of the output form has times. The output tokens are the tokens of the first such supporter, by weight descending, then merge order. They are not changed. No flag. A supporter without times never changes the output times in this case.

**Rule 2.** No supporter of the output form has times, but another cell of the same slot has times. A null cell is not such a cell. The cells of the other forms of the winner can be donors. The flag is `time_borrowed`.

- The donor is the source of the timed cell with the largest weight, then the earliest in merge order.
- The output tokens are the tokens of the best supporter of the output form (value, `conf` and `meta` stay). Their times come from the donor cell: the span is [first `start`, last `end`] of that cell.
- With k output tokens, the span is split into k equal parts in order. When the decision writes the words of a joined token or of a canonical form ([SplitMergeROVER](algorithms/SplitMergeROVER.md)), k is the number of these words.
- A word never keeps its own time in a borrowed span: with one token without times, the whole cell has none.
- A switch by a policy follows the same rule.

#### Pass 2

Pass 2 gives rule 3 to each slot that is still without times. It reads only the times from pass 1. An interpolated time is never the neighbour of another interpolation.

**Rule 3.** No cell of the slot has times. The decisions that have output tokens are read in order. A null decision is skipped. The flag is `time_interpolated`.

1. A run of consecutive decisions without times has two neighbours: the nearest earlier decision with times, and the nearest later one.
2. The gap is [`end` of the last token of the earlier neighbour, `start` of the first token of the later neighbour].
3. The gap is split into equal parts, one for each decision of the run, in order.
4. Each part is then split into k equal parts for the k tokens of its decision.

When the run has only one neighbour, or the earlier `end` is greater than the later `start`, the tokens keep the times that pass 1 gave them, and no flag is set. These times are `None` when no source token has them.

**Rule 4.** No source of the network has times. The output tokens keep the times of their source tokens, which are `None` or only a `start` or an `end`. No flag. This follows from rule 3, which has no neighbour.

**Rule 5.** A null decision has no tokens and no times.

#### How a span is split

A part of a span from `start` to `end` in k parts has the boundaries `start + (end - start) * i / k` for `i` from 0 to k - 1. The last boundary is `end` exactly. Times are floats.

#### The order of the output times

The rules do not make the output starts non-decreasing. Rule 2 can copy the time of a cell that the alignment placed out of order with its neighbours, and sources with different clocks can give decreasing times through rule 1. A policy can check the order.

#### Segment bounds

With `segment_bounds=True`, rules 3 and 4 change. The segment span is (the smallest `meta["start"]`, the largest `meta["end"]`) over the sources whose `Hypothesis.meta` has both keys as finite numbers (a `bool` is not a number). When no source has them, nothing changes.

In this mode, a run that lacks a neighbour uses the span:

- A run without an earlier neighbour takes the span start as the earlier end.
- A run without a later neighbour takes the span end as the later start.
- A run with neither neighbour keeps no times and has no flag: rule 4 holds, because the span is not a time of any token.

The rest of rule 3 stays: equal parts for each decision, then for each token, flag `time_interpolated`, and no change when the earlier end is greater than the later start.

#### A winner that no source wrote

A candidate with no source (`sources == ()`) is a valid winner, as `StackedVoter`, `DawidSkeneVoter` and `TwoLevelROVER` produce. Its output is one token `Token(key)`.

- The token takes the span of the timed cell with the largest weight, then the earliest in merge order, and the decision has the flag `time_borrowed`.
- When no cell has times, the token has none and rule 3 can interpolate them.
- A policy that switches to such a candidate outputs the same token, and the decision has the flag `unproposed`.

### `Selection` (`pyrover/selection.py`)

The `pyrover.selection.Select` classes make no network of their own, so they return a `Selection` and not a `Result`. A `Selection` has no `network` and no `decisions`, and policies do not apply.

- `index` is the position of the chosen source in `sources`, and `hypothesis` is that source. `index` is `None` when a vote made the output, as in `HybridSelect` and `FrameROVER`. Then `hypothesis` holds the output, and its `source` is `"vote"`.
- `sources` holds the sources that took part, after the tokenizer and the `normalizer`.
- `scores` has one value for each source, and a higher value is better. `None` means that the source took no part in the choice. `scores` is `()` for `CharVote` and `WeightedCharVote`, and when `HybridSelect` uses the vote.
- `score` is the score of the output.
- `result` is the `Result` of the vote inside `HybridSelect`, and `None` for the other classes.
- `tokens`, `values` and `text` are the output. They read `hypothesis`, and `text` uses the `detokenizer`.

## 7. `ROVER` (`pyrover/rover.py`)

```python no-run: a signature, not a program
class ROVER:
    def __init__(self, *, voter=None, aligner=None, order="given", cost=None, policies=(), weights=None,
                 tokenizer=str.split, detokenizer=" ".join, normalizer=None,
                 gaps=None, segment_bounds=False)
    def align(self, hyps, weights=None) -> Network
    def prepare(self, sources) -> list[Hypothesis]
    def vote(self, network) -> Result
    def combine(self, hyps, weights=None) -> Result
    def __call__(self, hyps, weights=None) -> str
```

- `hyps` is a sequence of anything that `Hypothesis.of` accepts. A source that is `None`, a number, `bytes` or a `bytearray` raises `TypeError`.
- `order` and `cost` go to the default aligner. Giving `aligner` together with `order` other than `"given"`, or with `cost`, raises `ValueError`.
- `weights`, in `combine` or in the constructor, replaces the weights of the hypotheses. `combine` wins over the constructor.
- `prepare(sources)` is a hook that sees all sources after normalisation and before alignment. The default returns them unchanged; `SplitMergeROVER` uses it to join split words.
- The token indexes in `Decision.cells` and `Slot.cells` refer to `network.sources`, which are the prepared sources.
- `normalizer(token) -> Token` runs on every token before alignment, when the caller gives it. The default is no normalisation.
- `voter` is a `Voter` or `None`, `aligner` an object with a `build` method or `None`, and `normalizer` returns a `Token`.
- `weights` is a list, a tuple or another object that is read by index, with one number for each source. A mapping, a set, a generator, a text or a single number is not such an object.
- Each wrong kind of these arguments raises `TypeError` with the name of the argument.
- `gaps` is a `MemberGaps` or `None`. See [Member gaps](gaps.md). `segment_bounds` is described in "Output times".
- `detokenizer` gets the list of `str(value)` of the output tokens.

### `catalogue()`

`catalogue()` returns a dict from the name of every algorithm class to its `Algorithm`, one family after the other. The table is in `pyrover/algorithms.py`. The command line reads it, and the tests compare it with a run of each class and with the docs.

`Algorithm` is a frozen dataclass:

| Field | Meaning |
| :--- | :--- |
| `cls` | The class |
| `source` | A key of [Sources](sources.md) |
| `family` | A key of `FAMILIES`, which holds the title of each group |
| `summary` | One line of plain text, the same words as in the [list of all pages](pages.md#classes-by-family) |
| `needs` | The keys of `NEEDS` that the class cannot work without. Empty: the class takes plain strings |
| `takes_weights` | Whether `combine` takes `weights` |
| `writes_ctm` | Whether `pyrover.io.write_ctm` can write the output for timed sources |

```python
from pyrover import catalogue

rasa = catalogue()["RASA"]
print(rasa.source, rasa.family, sorted(rasa.needs))  # li2019 selection ['embed', 'fit-unlabelled']
```

## 8. Fixed rules

- **No hidden order.** No result depends on the iteration order of a `set`, or on `PYTHONHASHSEED`.
- **Sums.** Floats are summed in merge order, added one by one, or with `math.fsum` where no order of the values must change the sum. The result does not depend on the Python version: `sum` is compensated since Python 3.12.
- **Rounding.** A tolerance of 1e-12 covers float results that differ by their rounding only ([see below](#the-tolerance-for-rounding)).
- Every module starts with `from __future__ import annotations`, except `__main__.py` and `version.py`.
- Python 3.11 or later.
- The package imports only the standard library.

### The tolerance for rounding

In `pyrover.intervals`, a source total or mean rate, a common duration and a tuple cost are ranked with the tolerance of 1e-12. Two values a and b are tied when |a - b| <= 1e-12 * max(|a|, |b|, s), where s is the largest absolute time of the call in the unit of the values ([DOVERLap](algorithms/DOVERLap.md#totals-and-costs-that-are-tied)).

- A value that is tied with the value before it in rank order is in its tie, so a chain of such neighbours is one tie.
- Tied values keep the order of the caller, or of the label indexes.
- Of the label maps of `DOVER`, `MultiAnchorDOVER` and `interval_error` that have the same summed duration within this tolerance, pyrover takes the [first one](algorithms/DOVER.md#label-maps-that-are-equal).
- Tallies of a region are compared with exact float equality.

---
[← Design and promises](design.md) · [Home](index.md) · [Sources →](sources.md)
