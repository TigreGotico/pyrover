from __future__ import annotations

import hashlib
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyrover import ROVER, CharROVER, Hypothesis, Token, MajoritySelect, MBRSelect, MinRiskROVER, SplitMergeROVER, edit_counts, tune
from pyrover.tune import Item

ROOT = Path(__file__).resolve().parent.parent


class First:
    """Returns the best-ranked source: the first of the hypotheses it gets."""

    def combine(self, hyps, weights=None):
        return hyps[0]


class Nth:
    def __init__(self, j):
        self.j = j

    def combine(self, hyps, weights=None):
        return hyps[self.j]


class Ignore:
    def __init__(self, p):
        self.p = p

    def combine(self, hyps, weights=None):
        return hyps[0]


def errs(reference, n):
    """The reference with its first n words replaced by x: exactly n substitutions."""
    words = reference.split()
    return " ".join(["x"] * n + words[n:])


# ---------------------------------------------------------------- 1. planted optimum

# Wrong word per source (word index -> wrong token). By hand, a word of a 3-source vote is wrong when
# at least 2 of the 3 sources are wrong there; there are no ties with 3 or 5 sources.
#   s0: word 1 X          s1: words 1 X, 2 Y     s2: word 2 Y
#   s3: word 3 Z          s4: words 1 X, 2 Y, 3 Z
# Errors of every 3-subset on one item (4 words):
#   012: 2  013: 1  014: 2  023: 0  024: 2  034: 2  123: 1  124: 2  134: 3  234: 2   all five: 2
PLANT = {0: {1: "X"}, 1: {1: "X", 2: "Y"}, 2: {2: "Y"}, 3: {3: "Z"}, 4: {1: "X", 2: "Y", 3: "Z"}}
HAND = {(0, 1, 2): 2, (0, 1, 3): 1, (0, 1, 4): 2, (0, 2, 3): 0, (0, 2, 4): 2, (0, 3, 4): 2,
        (1, 2, 3): 1, (1, 2, 4): 2, (1, 3, 4): 3, (2, 3, 4): 2}


def planted_item(words, group):
    ref = words.split()
    sources = []
    for s in range(5):
        w = list(ref)
        for i, tok in PLANT[s].items():
            w[i] = tok
        sources.append(" ".join(w))
    return Item(sources, words, group)


def planted_items():
    texts = ["a b c d", "e f g h", "i j k l", "m n o p", "q r s t", "u v w z"]
    return [planted_item(t, g) for t, g in zip(texts, "AABBCC")]


def test_the_hand_table_matches_the_vote():
    item = planted_item("a b c d", "A")
    for subset, expected in HAND.items():
        out = ROVER()([item.sources[i] for i in subset])
        assert edit_counts(item.reference, out).errors == expected, subset
    assert edit_counts("a b c d", ROVER()(item.sources)).errors == 2


def test_planted_optimum_is_found_in_every_fold():
    sel = tune.select(lambda: ROVER(), planted_items(), ks=(3, 5), subsets="all")
    assert len(sel.folds) == 3
    for fold in sel.folds:
        assert sorted(fold.sources) == [0, 2, 3]
        assert fold.train_errors == 0 and fold.held_out_errors == 0
        assert fold.held_out_words == 8 and fold.train_words == 16
    assert sel.held_out_wer == 0.0 and sel.in_sample_wer == 0.0
    assert sorted(sel.final.sources) == [0, 2, 3]


def test_default_ks_try_every_size_from_3():
    sizes = set()

    class Spy:
        def combine(self, sources):
            sizes.add(len(sources))
            return sources[0]

    tune.select(Spy, planted_items())  # 5 sources
    assert sizes == {3, 4, 5}


def test_a_fit_without_references_works_through_the_documented_wrapper():
    from pyrover import DawidSkeneROVER

    class DawidSkeneTune(DawidSkeneROVER):
        def fit(self, sources, references):
            return super().fit(sources)

    sel = tune.select(DawidSkeneTune, planted_items(), ks=(5,), fit=True)
    assert len(sel.folds) == 3 and sel.final.sources == (0, 2, 3, 1, 4)


def test_default_ks_and_prefix_find_the_plant_when_it_ranks_first():
    sel = tune.select(lambda: ROVER(), planted_items(), subsets="all")
    assert sorted(sel.final.sources) == [0, 2, 3]
    # the sources rank by errors: s0, s2, s3 have 1 each per item, s1 has 2, s4 has 3
    prefix = tune.select(lambda: ROVER(), planted_items())
    assert sorted(prefix.final.sources) == [0, 2, 3]
    assert prefix.final.sources == (0, 2, 3)


# ---------------------------------------------------------------- 2. prefix

REF5 = "a b c d e"


def ranked_items(groups="ABC"):
    counts = [4, 1, 3, 1, 2]
    return [Item([errs(REF5, n) for n in counts], REF5, g) for g in groups]


def test_prefix_ranks_by_training_errors_with_index_ties_and_prefers_the_smaller_k():
    sel = tune.select(lambda: First(), ranked_items(), ks=(3, 5))
    # per fold the training part is 2 items: errors [8, 2, 6, 2, 4], ranks 1, 3, 4, 2, 0
    for fold in sel.folds:
        assert fold.sources == (1, 3, 4)
        assert fold.train_errors == 2 and fold.train_words == 10
        assert fold.held_out_errors == 1 and fold.held_out_words == 5
    assert sel.held_out_wer == 3 / 15
    assert sel.in_sample_wer == 6 / 30
    assert sel.best_single_held_out_wer == 3 / 15
    assert sel.final.sources == (1, 3, 4)
    assert sel.final.errors == 3 and sel.final.words == 15


def test_a_larger_k_wins_only_with_fewer_errors():
    class Last:
        def combine(self, hyps, weights=None):
            return hyps[-1]

    # the last of the k best: k=3 gives rank 4 (source 4: 2 errors), k=5 gives rank 5 (source 0: 4 errors)
    sel = tune.select(lambda: Last(), ranked_items(), ks=(3, 5))
    assert [len(f.sources) for f in sel.folds] == [3, 3, 3]
    # k=2 gives the second best (source 3: 1 error), k=3 gives 2 errors: the smaller k wins on errors
    sel = tune.select(lambda: Last(), ranked_items(), ks=(2, 3))
    assert [len(f.sources) for f in sel.folds] == [2, 2, 2]
    assert all(f.sources == (1, 3) for f in sel.folds)


def test_ties_between_equal_subsets_go_to_the_smallest_index_tuple():
    # First returns the best-ranked source of the subset. Ranks are [1, 3, 4, 2, 0].
    # Every pair with source 1 or with source 3 as its best source has the same training errors (2);
    # of those, (0, 1) is the smallest sorted tuple, and it votes in rank order: (1, 0).
    sel = tune.select(lambda: First(), ranked_items(), ks=(2,), subsets="all")
    assert all(f.sources == (1, 0) for f in sel.folds)
    assert sel.final.sources == (1, 0)


def test_equal_subsets_of_one_size_pick_the_smaller_sorted_tuple():
    class Table:
        """Exact for the subsets {s0, s3} and {s1, s2}, one error for every other subset."""

        def combine(self, hyps, weights=None):
            return "r" if sorted(hyps) in (["s0", "s3"], ["s1", "s2"]) else "z"

    items = [Item(["s0", "s1", "s2", "s3"], "r", g) for g in "ABC"]
    sel = tune.select(lambda: Table(), items, ks=(2,), subsets="all")
    # (0, 3) is smaller than (1, 2); the reverse order of each tuple would pick (1, 2)
    assert all(f.sources == (0, 3) and f.train_errors == 0 for f in sel.folds)
    assert sel.final.sources == (0, 3)


def test_best_single_ties_go_to_the_lower_index():
    ref = "a b c d"
    table = {"A": (0, 2, 4), "B": (2, 0, 4), "C": (0, 1, 4)}
    items = [Item([errs(ref, n) for n in table[g]], ref, g) for g in "ABC"]
    sel = tune.select(lambda: First(), items, ks=(3,))
    # hold out A: training sums (2, 1, 8), best source 1, 2 errors on A. Hold out B: sums (0, 3, 8), source 0, 2 errors.
    # Hold out C: sums (2, 2, 8) tie, source 0, 0 errors on C.
    assert sel.best_single_held_out_wer == 4 / 12


def test_sources_rank_by_all_error_kinds():
    ref = "a b c d"
    sources = ["a b c d e f", "a b c", "a b c d"]  # 2 insertions, 1 deletion, exact
    sel = tune.select(lambda: First(), [Item(sources, ref, g) for g in "ABC"], ks=(3,))
    assert all(f.sources == (2, 1, 0) for f in sel.folds)


def test_empty_references_give_a_wer_of_zero():
    sel = tune.select(lambda: First(), [Item(["", "", ""], "", g) for g in "ABC"], ks=(3,))
    assert sel.held_out_wer == 0.0 and sel.in_sample_wer == 0.0 and sel.best_single_held_out_wer == 0.0


# ---------------------------------------------------------------- 3. leak

class Spy:
    log: list = []

    def __init__(self, tag=None):
        pass

    def fit(self, sources, references):
        Spy.log.append((tuple(references), [len(s) for s in sources]))

    def combine(self, hyps, weights=None):
        return hyps[0]


def test_fit_sees_only_the_training_items():
    Spy.log = []
    items = [Item([errs(f"w{i} b c d", n) for n in (2, 0, 1, 3)], f"w{i} b c d", g)
             for i, g in enumerate("AABBCC")]
    sel = tune.select(lambda: Spy(), items, ks=(2, 3), fit=True)
    refs = {g: {it.reference for it in items if it.group == g} for g in "ABC"}
    allrefs = {it.reference for it in items}
    seen = {frozenset(r) for r, _ in Spy.log}
    assert seen == {frozenset(allrefs - refs[g]) for g in "ABC"} | {frozenset(allrefs)}
    for g in "ABC":
        held = refs[g]
        assert any(not (set(r) & held) and len(r) == 4 for r, _ in Spy.log)
    for r, widths in Spy.log:
        assert len(set(widths)) == 1 and widths[0] in (2, 3)
    assert [f.held_out_groups for f in sel.folds] == [(g,) for g in sorted("ABC", key=lambda g: hashlib.sha256(repr(g).encode()).hexdigest())]
    # the final fit is the only call that sees every item
    assert sum(1 for r, _ in Spy.log if set(r) == allrefs) >= 1


def test_without_fit_nothing_is_fitted():
    Spy.log = []
    tune.select(lambda: Spy(), ranked_items(), ks=(3,))
    assert Spy.log == []


# ---------------------------------------------------------------- 4. folds

def digest_order(groups):
    return sorted(groups, key=lambda g: hashlib.sha256(repr(g).encode()).hexdigest())


def test_leave_one_group_out_gives_one_fold_per_group():
    sel = tune.select(lambda: First(), ranked_items(), ks=(3,))
    assert len(sel.folds) == 3
    assert sorted(g for f in sel.folds for g in f.held_out_groups) == ["A", "B", "C"]
    assert all(len(f.held_out_groups) == 1 for f in sel.folds)


def test_n_folds_assign_groups_by_the_sha256_rule():
    groups = ["a", "b", "c", "d", "e"]
    order = digest_order(groups)
    sel = tune.select(lambda: First(), ranked_items(groups), ks=(3,), folds=2)
    assert len(sel.folds) == 2
    assert sel.folds[0].held_out_groups == (order[0], order[2], order[4])
    assert sel.folds[1].held_out_groups == (order[1], order[3])
    assert sel.folds[0].held_out_words == 15 and sel.folds[1].held_out_words == 10
    assert sel.folds[0].train_words == 10


def test_folds_hash_the_repr_of_the_group():
    groups = [1, "1", (1,)]
    order = digest_order(groups)
    sel = tune.select(lambda: First(), ranked_items(groups), ks=(3,))
    assert [f.held_out_groups[0] for f in sel.folds] == order


# ---------------------------------------------------------------- 5. grid

def test_grid_picks_the_value_with_fewest_training_errors():
    # per item the errors are [3, 1, 2, ...]: rank 0 is source 1 (1 error), rank 1 source 2, rank 2 source 0
    items = [Item([errs("a b c d", n) for n in (3, 1, 2)], "a b c d", g) for g in "ABC"]
    sel = tune.select(lambda j: Nth(j), items, ks=(3,), grid={"j": [2, 1, 0]})
    assert all(f.params == {"j": 0} for f in sel.folds)
    assert sel.final.params == {"j": 0}
    assert sel.held_out_wer == 3 / 12


def test_grid_ties_pick_the_first_value():
    items = ranked_items()
    for values in ([5, 7], [7, 5]):
        sel = tune.select(lambda p: Ignore(p), items, ks=(3,), grid={"p": values})
        assert all(f.params == {"p": values[0]} for f in sel.folds)
        assert sel.final.params == {"p": values[0]}


def test_grid_with_two_parameters_tries_every_combination_in_order():
    items = ranked_items()
    sel = tune.select(lambda a, b: Ignore((a, b)), items, ks=(3,), grid={"a": [1, 2], "b": [3, 4]})
    assert sel.final.params == {"a": 1, "b": 3}


def test_grid_on_a_real_class_matches_a_direct_computation():
    texts = ["a b c d", "a b c e", "a b d d", "a x c d", "y b c d", "a b c"]
    items = []
    for i, ref in enumerate(texts):
        srcs = [ref.replace("a", "q", 1) if i % 2 else ref, "a b c d", "a b x d", "z b c d"]
        items.append(Item(srcs, ref, i % 3))
    sel = tune.select(lambda mbr: MinRiskROVER(mbr=mbr), items, ks=(3, 4), grid={"mbr": [0.0, 0.5]})
    for fold in sel.folds:
        held = [it for it in items if it.group in fold.held_out_groups]
        direct = sum(
            edit_counts(it.reference, MinRiskROVER(mbr=fold.params["mbr"])([it.sources[i] for i in fold.sources])).errors
            for it in held)
        assert fold.held_out_errors == direct
        assert fold.params["mbr"] in (0.0, 0.5)


# ---------------------------------------------------------------- 6. in-sample against held-out

def test_in_sample_is_lower_than_held_out():
    ref = "a b c d"
    table = {"A": (0, 2, 2), "B": (2, 0, 2), "C": (2, 2, 0)}
    items = [Item([errs(ref, n) for n in table[g]], ref, g) for g in "ABC"]
    sel = tune.select(lambda: First(), items, ks=(3,))
    by_group = {f.held_out_groups[0]: f for f in sel.folds}
    # hold out A: training B+C sums [4, 2, 2], rank [1, 2, 0], source 1 has 2 errors on A and 2 in training
    assert by_group["A"].sources == (1, 2, 0) and by_group["A"].held_out_errors == 2 and by_group["A"].train_errors == 2
    # hold out B: sums [2, 4, 2], rank [0, 2, 1]
    assert by_group["B"].sources == (0, 2, 1) and by_group["B"].held_out_errors == 2
    # hold out C: sums [2, 2, 4], rank [0, 1, 2]
    assert by_group["C"].sources == (0, 1, 2) and by_group["C"].held_out_errors == 2
    assert sel.held_out_wer == 6 / 12
    assert sel.in_sample_wer == 6 / 24
    assert sel.best_single_held_out_wer == 6 / 12
    assert sel.in_sample_wer < sel.held_out_wer
    assert sel.final.sources == (0, 1, 2) and sel.final.errors == 4 and sel.final.words == 12


def test_best_single_is_the_top_training_source_scored_on_the_held_out_part():
    # the vote (always the worst of 3) differs from the best single source
    class Worst:
        def combine(self, hyps, weights=None):
            return hyps[-1]

    ref = "a b c d"
    items = [Item([errs(ref, n) for n in (0, 1, 4)], ref, g) for g in "ABC"]
    sel = tune.select(lambda: Worst(), items, ks=(3,))
    assert sel.held_out_wer == 12 / 12
    assert sel.best_single_held_out_wer == 0.0


# ---------------------------------------------------------------- 7. determinism

SCRIPT = """
import sys
sys.path.insert(0, ROOT_PATH)
from pyrover import ROVER, tune
words = "a b c d e f".split()
items = []
for i, g in enumerate(["x", "y", "z", "w", "v"] * 2):
    ref = " ".join(words[i % 3:])
    srcs = [ref, ref.replace("b", "q"), ref.replace("c", "r"), ref.replace("d", "s"), ref + " t"]
    items.append(tune.Item(srcs, ref, g))
for subsets in ("prefix", "all"):
    print(repr(tune.select(lambda: ROVER(), items, subsets=subsets, folds=2)))
"""


def run_script(seed):
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    out = subprocess.run([sys.executable, "-I", "-c", SCRIPT.replace("ROOT_PATH", repr(str(ROOT)))], env=env, capture_output=True, text=True, check=True)
    return out.stdout


def test_the_selection_is_the_same_for_any_hash_seed():
    a, b = run_script(0), run_script(1)
    assert a == b and "Selection(" in a


# ---------------------------------------------------------------- 8. validation

def test_validation_errors():
    ok = ranked_items()

    def call(items=ok, **kw):
        return tune.select(lambda: First(), items, **kw)

    with pytest.raises(ValueError):
        call(items=[])
    with pytest.raises(ValueError):
        call(items=[ok[0], Item(["a", "b"], "a", "B")])
    with pytest.raises(ValueError):
        call(ks=(1,))
    with pytest.raises(ValueError):
        call(ks=(6,))
    with pytest.raises(ValueError):
        call(subsets="suffix")
    with pytest.raises(ValueError):
        call(folds=1)
    with pytest.raises(ValueError):
        call(folds=4)
    with pytest.raises(ValueError):
        call(items=ranked_items("AAA"))
    with pytest.raises(ValueError):
        call(items=[Item(["a", "b"], "a", g) for g in "ABC"])  # no default k fits 2 sources
    many = [Item(["a"] * 13, "a", g) for g in "ABC"]
    with pytest.raises(ValueError):
        call(items=many, subsets="all", ks=(3,))
    call(items=many, ks=(3,))  # prefix has no such limit


def test_validation_accepts_the_edges():
    sel = tune.select(lambda: First(), ranked_items(), ks=(2, 5), subsets="all", folds=3)
    assert len(sel.folds) == 3


def test_selection_is_frozen_and_items_may_hold_token_sequences():
    sel = tune.select(lambda: First(), ranked_items(), ks=(3,))
    with pytest.raises(Exception):
        sel.held_out_wer = 0.0
    items = [Item([s.split() for s in it.sources], it.reference.split(), it.group) for it in ranked_items()]
    again = tune.select(lambda: ROVER(), items, ks=(3,))
    assert again.final.sources == (1, 3, 4)


# ---------------------------------------------------------------- the example of the docs

def test_the_example_of_the_docs_runs_as_written():
    code = (ROOT / "docs" / "tune.md").read_text().split("## Example")[1].split("```python\n")[1].split("```")[0]
    ns = {}
    exec(code, ns)


# ---------------------------------------------------------------- review of PR 38


def test_tokens_that_are_not_strings_are_scored_on_their_values():
    # two of three sources are exact, so the vote and the best single source are exact
    items = [Item([[1, 2, 3], [1, 2, 3], [1, 9, 3]], [1, 2, 3], g) for g in "AABB"]
    sel = tune.select(lambda: ROVER(), items)
    assert sel.held_out_wer == 0.0
    assert sel.best_single_held_out_wer == 0.0
    assert (sel.final.errors, sel.final.words) == (0, 12)


def test_errors_on_empty_references_give_inf_as_edit_counts_does():
    items = [Item(["a b", "a b", "a c"], "", g) for g in "AB"]
    sel = tune.select(lambda: ROVER(), items)
    assert (sel.final.errors, sel.final.words) == (4, 0)  # 2 insertions on each of 2 items
    assert sel.held_out_wer == float("inf") == edit_counts("", "a b").wer
    assert sel.best_single_held_out_wer == float("inf")


def test_fit_gets_the_sources_in_vote_order():
    # source 2 has no errors, source 0 has 1, source 1 has 2: the vote order is (2, 0, 1)
    item = lambda g: Item(["a b X", "a Y Z", "a b c"], "a b c", g)
    seen = []

    class Spy:
        def fit(self, sources, references):
            seen.extend(tuple(s) for s in sources)

        def combine(self, sources):
            return sources[0]

    sel = tune.select(Spy, [item(g) for g in "ABC"], ks=(3,), fit=True)
    assert sel.final.sources == (2, 0, 1)
    assert set(seen) == {("a b c", "a b X", "a Y Z")}


def test_a_grid_parameter_without_values_is_refused():
    with pytest.raises(ValueError, match="at least one value"):
        tune.select(lambda mbr: MinRiskROVER(mbr=mbr), planted_items(), grid={"mbr": []})


class Wrap:
    """An object with `combine` and no `tokenizer`: `make` can return any such object."""

    def __init__(self, engine):
        self.engine = engine

    def combine(self, sources):
        return self.engine.combine(sources)


# The sources of each item give the reference by a vote of 2 to 1. Scored on the text split on white space,
# a right vote gives 0 errors in 3 + 2 = 5 words.
UNIT_ITEMS = [
    Item(["the cat sat", "the cat sit", "the cot sat"], "the cat sat", "g1"),
    Item(["foo bar", "foo baz", "fob bar"], "foo bar", "g2"),
]


@pytest.mark.parametrize("make", [
    ROVER,
    lambda: ROVER(tokenizer=list, detokenizer="".join),
    lambda: ROVER(tokenizer=lambda s: s.split()),
    CharROVER,
    lambda: Wrap(CharROVER()),
    MBRSelect,
    MajoritySelect,
    lambda: SplitMergeROVER(),
], ids=["default", "character-tokenizer", "lambda-tokenizer", "char-rover", "wrapped-char", "mbr-select", "majority-select", "split-merge"])
def test_a_string_reference_is_compared_with_the_words_of_the_text(make):
    final = tune.select(make, UNIT_ITEMS, ks=(3,)).final
    assert (final.errors, final.words) == (0, 5)


def test_a_detokenizer_without_white_space_is_scored_on_its_text():
    # "the|cat|sat" is one word against 3: 1 substitution and 2 deletions; "foo|bar" against 2: 1 + 1. Total 5 in 5.
    final = tune.select(lambda: ROVER(detokenizer="|".join), UNIT_ITEMS, ks=(3,)).final
    assert (final.errors, final.words) == (5, 5)
    # a sequence reference is compared with the token values, so the detokenizer has no effect
    items = [Item(it.sources, it.reference.split(), it.group) for it in UNIT_ITEMS]
    final = tune.select(lambda: ROVER(detokenizer="|".join), items, ks=(3,)).final
    assert (final.errors, final.words) == (0, 5)


def test_integer_tokens_match_a_string_reference():
    items = [Item([[1, 2, 3], [1, 2, 4], [1, 5, 3]], "1 2 3", "g1"), Item([[7, 8], [7, 8], [9, 8]], "7 8", "g2")]
    final = tune.select(ROVER, items, ks=(3,)).final
    assert (final.errors, final.words) == (0, 5)


def test_a_joined_form_is_split_like_the_string_reference():
    # the vote outputs the one value "ice cream": the reference "ice cream" has 2 words, and 0 errors
    items = [Item([["ice cream"], ["ice cream"], ["ice crem"]], "ice cream", "g1"), Item([["a"], ["a"], ["b"]], "a", "g2")]
    final = tune.select(ROVER, items, ks=(3,)).final
    assert (final.errors, final.words) == (0, 3)


# ---------------------------------------------------------------- single sources in words


@pytest.mark.parametrize(
    "source, reference",
    [([1, 2], "1 2"), (["new york", "is"], "new york is")],
)
def test_a_single_source_and_the_vote_count_the_same_words(source, reference):
    items = [Item([Hypothesis.of(source)] * 3, reference, g) for g in "ab"]
    result = tune.select(ROVER, items)
    assert (result.held_out_wer, result.best_single_held_out_wer) == (0.0, 0.0)


def test_a_phrase_token_does_not_cost_the_best_source_its_rank():
    good = Hypothesis.of(["new york", "is", "big"])
    other = Hypothesis.of("new york was big")
    items = [Item([other, other, other, good], "new york is big", g) for g in "ab"]
    assert tune.select(ROVER, items).final.sources[0] == 3


def test_a_sequence_reference_still_compares_values():
    items = [Item([Hypothesis.of(["new york", "is"])] * 3, ["new york", "is"], g) for g in "ab"]
    result = tune.select(ROVER, items)
    assert (result.held_out_wer, result.best_single_held_out_wer) == (0.0, 0.0)


def test_a_normaliser_of_the_class_applies_to_the_vote_and_not_to_a_single_source():
    def lower(token):
        return Token(token.value.lower())

    items = [Item(["A b"] * 3, "a b", g) for g in "ab"]
    result = tune.select(lambda: ROVER(normalizer=lower), items)
    assert (result.held_out_wer, result.best_single_held_out_wer) == (0.0, 0.5)


@pytest.mark.parametrize("form", [lambda h: h, lambda h: h.tokens, lambda h: list(h.tokens)])
def test_a_reference_of_tokens_counts_by_value(form):
    sources = [["a b", "a b", "a x"], ["c d", "c d", "y d"]]
    items = [tune.Item(s, form(Hypothesis((Token(r[0], 0.0, 0.5, 0.9), Token(r[1])))), i) for i, (s, r) in enumerate(zip(sources, ["ab", "cd"]))]
    result = tune.select(ROVER, items)
    # two of the three sources are right on each item, so the vote and the best source have no error
    assert (result.held_out_wer, result.best_single_held_out_wer, result.final.words) == (0.0, 0.0, 4)


@pytest.mark.parametrize("reference", ["A b", ["A", "b"], [Token("A"), Token("b")]])
def test_the_case_of_a_reference_counts(reference):
    # the first source is right, the two others have a for A: 1 error of 2 words, and they win the vote
    items = [tune.Item(["A b", "a b", "a b"], reference, group) for group in "xy"]
    result = tune.select(ROVER, items)
    assert (result.held_out_wer, result.best_single_held_out_wer) == (0.5, 0.0)
