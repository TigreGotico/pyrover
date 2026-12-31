"""Tests of pyrover.diagnostics. Expected values come from hand arithmetic."""
from __future__ import annotations

import importlib.util
import os
import random
import subprocess
import sys
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import pytest

from helpers import docs_section, fenced, run_printed
from pyrover import LVROVER, ROVER, Abstain, Hypothesis, ISRIVote, ProgressiveAligner, edit_counts
from pyrover.diagnostics import Contest, agreement, contested, error_overlap
from pyrover.metrics import alignment

ROOT = Path(__file__).resolve().parent.parent


def load_bench(name, filename=None):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / (filename or f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- agreement

# item 1: A = a b c d, B = a b x d, C = a c d.   item 2: A = p q, B = p q r, C = q r.
# (A, B): item 1 hits a b d = 3; item 2 hits p q = 2. hits 5, tokens 6 and 7, 2 * 5 / 13.
# (A, C): item 1 hits a c d = 3; item 2 p q against q r: the best path deletes p, hits q, inserts r: 1.
#         hits 4, tokens 6 and 5, 8 / 11.
# (B, C): item 1 a b x d against a c d: hits a d = 2; item 2 p q r against q r: hits 2.
#         hits 4, tokens 7 and 5, 8 / 12.
AGREE_ITEMS = [["a b c d", "a b x d", "a c d"], ["p q", "p q r", "q r"]]


def test_agreement_by_hand():
    got = agreement(AGREE_ITEMS)
    assert [(p.a, p.b, p.names) for p in got] == [(0, 1, ("0", "1")), (0, 2, ("0", "2")), (1, 2, ("1", "2"))]
    assert [(p.hits, p.tokens_a, p.tokens_b) for p in got] == [(5, 6, 7), (4, 6, 5), (4, 7, 5)]
    assert [F(p.agreement).limit_denominator(100) for p in got] == [F(10, 13), F(8, 11), F(2, 3)]
    assert [p.agreement for p in got] == [10 / 13, 8 / 11, 8 / 12]


def test_agreement_names_come_from_the_first_item():
    items = [[Hypothesis.of("a b", source="x"), Hypothesis.of("a b"), ["a", "c"]]]
    got = agreement(items)
    assert [p.names for p in got] == [("x", "1"), ("x", "2"), ("1", "2")]
    assert [p.hits for p in got] == [2, 1, 1]


def test_agreement_none_when_both_sources_are_empty():
    got = agreement([["", "", "a"]])
    assert [(p.hits, p.agreement) for p in got] == [(0, None), (0, 0.0), (0, 0.0)]


def test_agreement_lower_and_tokenizer():
    assert agreement([["A b", "a B"]])[0].hits == 0
    assert agreement([["A b", "a B"]], lower=True)[0].hits == 2
    assert agreement([["a-b", "a-c"]], tokenizer=lambda s: s.split("-"))[0].hits == 1


def test_agreement_is_symmetric_on_random_data():
    rng = random.Random(3)
    for _ in range(200):
        x = [rng.choice("abc") for _ in range(rng.randint(0, 9))]
        y = [rng.choice("abc") for _ in range(rng.randint(0, 9))]
        (ab,) = agreement([[x, y]])
        (ba,) = agreement([[y, x]])
        assert ab.hits == ba.hits == edit_counts(x, y).hits == edit_counts(y, x).hits
        assert (ab.tokens_a, ab.tokens_b) == (ba.tokens_b, ba.tokens_a)


def test_agreement_needs_equal_source_counts():
    with pytest.raises(ValueError):
        agreement([["a", "b"], ["a"]])
    assert agreement([]) == ()
    assert agreement([["a"]]) == ()


# ---------------------------------------------------------------- error_overlap

# reference 1: a b c d e f g h, reference 2: u v. Source D repeats both references and adds a token at the end.
# A: b -> x, f -> q, h deleted.        wrong {b: x, f: q, h: deleted}
# B: b -> x, d deleted, f -> z.        wrong {b: x, d: deleted, f: z}
# C: h deleted.                        wrong {h: deleted}
# D: right, plus an inserted token.    wrong {}
# Source texts of reference 2 are right. Reference words: 8 + 2 = 10.
REFS = ["a b c d e f g h", "u v"]
ITEMS = [
    ["a x c d e q g", "a x c e z g h", "a b c d e f g", "a b c d e f g h zz"],
    ["u v", "u v", "u v", "u v"],
]


def test_error_overlap_by_hand():
    got = error_overlap(REFS, ITEMS)
    assert [(p.a, p.b) for p in got] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert all(p.words == 10 and p.names == (str(p.a), str(p.b)) for p in got)
    rows = [
        # wrong_a, wrong_b, both, same, a_only, b_only
        (3, 3, 2, 1, 1, 1),  # A, B: both b (same x) and f (q against z); a only h; b only d
        (3, 1, 1, 1, 2, 0),  # A, C: both h, a deletion in both
        (3, 0, 0, 0, 3, 0),  # A, D
        (3, 1, 0, 0, 3, 1),  # B, C
        (3, 0, 0, 0, 3, 0),  # B, D
        (1, 0, 0, 0, 1, 0),  # C, D
    ]
    assert [(p.wrong_a, p.wrong_b, p.both, p.same, p.a_only, p.b_only) for p in got] == rows
    shares = [F(1, 2), F(1), None, None, None, None]
    assert [None if p.same_share is None else F(p.same_share) for p in got] == shares
    # both * words / (wrong_a * wrong_b): 2 * 10 / 9, 1 * 10 / 3, None, 0 * 10 / 3, None, None
    ratios = [F(20, 9), F(10, 3), None, F(0), None, None]
    assert [None if p.joint_ratio is None else F(p.joint_ratio).limit_denominator(100) for p in got] == ratios
    assert got[3].joint_ratio == 0.0


def test_error_overlap_inputs_may_be_hypotheses_and_token_lists():
    got = error_overlap(
        [["a", "b"]],
        [[Hypothesis.of("a x", source="s"), ["a", "b"]]],
    )
    assert got[0].names == ("s", "1")
    assert (got[0].words, got[0].wrong_a, got[0].wrong_b, got[0].both) == (2, 1, 0, 0)


def test_error_overlap_lower_makes_case_a_hit():
    assert error_overlap(["A b"], [["a b", "x b"]])[0].wrong_a == 1
    assert error_overlap(["A b"], [["a b", "x b"]], lower=True)[0].wrong_a == 0


def test_error_overlap_checks_lengths():
    with pytest.raises(ValueError):
        error_overlap(["a"], [["a", "b"], ["a", "b"]])
    with pytest.raises(ValueError):
        error_overlap(["a", "b"], [["a", "b"], ["a"]])


def test_a_token_that_looks_like_the_deletion_marker_is_a_wrong_output():
    # A deletes the word; B replaces it by the empty token. The two wrong outputs differ.
    got = error_overlap([["a", "b"]], [[["a"], ["a", ""]]])[0]
    assert (got.both, got.same) == (1, 0)


def test_order_of_items_does_not_change_the_counts():
    rng = random.Random(5)
    refs, items = random_set(rng, 30, 4)
    order = list(range(30))
    rng.shuffle(order)
    assert error_overlap(refs, items) == error_overlap([refs[i] for i in order], [items[i] for i in order])
    assert agreement(items) == agreement([items[i] for i in order])


def random_set(rng, count, sources):
    refs, items = [], []
    for _ in range(count):
        refs.append(" ".join(rng.choice("abcde") for _ in range(rng.randint(0, 10))))
        items.append([mutate(rng, refs[-1]) for _ in range(sources)])
    return refs, items


def mutate(rng, text):
    out = []
    for w in text.split():
        r = rng.random()
        if r < 0.15:
            out.append(rng.choice("abcde"))
        elif r < 0.25:
            continue
        else:
            out.append(w)
        if rng.random() < 0.1:
            out.append(rng.choice("abcde"))
    return " ".join(out)


# ---------------------------------------------------------------- bench/public.py

def old_shared_errors(refs, hyps, uids, systems):
    """The function of bench/public.py before it used error_overlap."""
    out = {s: [] for s in systems}
    total = 0
    for uid in uids:
        ref = refs[uid].split()
        total += len(ref)
        for s in systems:
            hyp = hyps[s][uid].split()
            word = [None] * len(ref)
            for i, j in alignment(ref, hyp):
                if i is not None and (j is None or hyp[j] != ref[i]):
                    word[i] = "" if j is None else hyp[j]
            out[s].extend(word)
    wrong = {s: sum(w is not None for w in out[s]) for s in systems}
    shares, rates = [], []
    for a, b in combinations(systems, 2):
        both = same = 0
        for x, y in zip(out[a], out[b]):
            if x is not None and y is not None:
                both += 1
                same += x == y
        if both:
            shares.append(same / both)
        if wrong[a] and wrong[b]:
            rates.append(both * total / (wrong[a] * wrong[b]))
    import statistics

    def spread(xs):
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)} if xs else {}

    return {"words": total, "pairs": len(shares), "same_output_share": spread(shares), "joint_error_rate_ratio": spread(rates)}


def test_shared_errors_equals_the_old_function_on_200_random_cases():
    public = load_bench("public")
    rng = random.Random(11)
    for _ in range(200):
        count, sources = rng.randint(1, 6), rng.randint(2, 5)
        systems = [f"s{k}" for k in range(sources)]
        refs_list, items = random_set(rng, count, sources)
        uids = [f"u{k}" for k in range(count)]
        refs = dict(zip(uids, refs_list))
        hyps = {s: {uid: items[k][i] for k, uid in enumerate(uids)} for i, s in enumerate(systems)}
        assert public.shared_errors(refs, hyps, uids, systems) == old_shared_errors(refs, hyps, uids, systems)


# ---------------------------------------------------------------- contested

# Four sources n0 to n3, equal weight, order "given".
# R1: n0 "the cat sat", n1 "the cat sat", n2 "the hat sat", n3 "the hat mat". Slots:
#   0 the (all) | 1 cat (n0 n1) against hat (n2 n3): tie, order gives cat | 2 sat (n0 n1 n2) against mat (n3)
#   wins: n0, n1 at slot 1; n0, n1, n2 at slot 2. One tie.
# R2: n0 "go home", n1 "go house", n2 "go hole", n3 "go hose". Slots: 0 go | 1 four forms of weight 1: tie,
#   order gives home (n0 alone). wins n0, sole n0. One tie.
# R3: R1 with Abstain(mask): slot 1 has margin 0 and is masked, so its key "<?>" is no candidate key. Slot 2 has margin
#   (3 - 1) / 4 and stays. The flag tie stays on slot 1. One unmatched. wins n0, n1, n2 at slot 2.
# Sum over R1, R2, R3: slots 3 + 2 + 3 = 8, contested 2 + 1 + 2 = 5, ties 1 + 1 + 1 = 3, unmatched 1.
#   wins n0: 2 + 1 + 1 = 4, n1: 2 + 0 + 1 = 3, n2: 1 + 0 + 1 = 2, n3: 0. sole wins: n0 once.
def named(texts, weights=None):
    return [Hypothesis.of(t, source=f"n{i}") for i, t in enumerate(texts)]


R1_TEXTS = ["the cat sat", "the cat sat", "the hat sat", "the hat mat"]
R2_TEXTS = ["go home", "go house", "go hole", "go hose"]


def test_contested_by_hand():
    r1 = ROVER().combine(named(R1_TEXTS))
    r2 = ROVER().combine(named(R2_TEXTS))
    r3 = ROVER(policies=[Abstain(min_margin=0.0)]).combine(named(R1_TEXTS))
    assert r1.text == "the cat sat" and r2.text == "go home" and r3.text == "the <?> sat"
    assert contested([r1]) == Contest(3, 2, 1, (2, 2, 1, 0), (0, 0, 0, 0), ("n0", "n1", "n2", "n3"), 0)
    assert contested([r2]) == Contest(2, 1, 1, (1, 0, 0, 0), (1, 0, 0, 0), ("n0", "n1", "n2", "n3"), 0)
    got = contested([r1, r2, r3])
    assert got == Contest(8, 5, 3, (4, 3, 2, 0), (1, 0, 0, 0), ("n0", "n1", "n2", "n3"), 1)


def test_sources_are_the_caller_indexes_even_when_the_merge_order_differs():
    # weights 1, 1, 3 and order "weight": the merge order is 2, 0, 1; the winner hole is source 2 alone
    rover = ROVER(order="weight")
    result = rover.combine(named(["go home", "go house", "go hole"]), weights=[1, 1, 3])
    assert result.network.order == (2, 0, 1)
    assert [h.source for h in result.network.sources] == ["n0", "n1", "n2"]
    got = contested([result])
    assert (got.wins, got.sole_wins, got.ties) == ((0, 0, 1), (0, 0, 1), 0)


def test_contested_without_results_and_with_unequal_networks():
    assert contested([]) == Contest(0, 0, 0, (), (), (), 0)
    with pytest.raises(ValueError):
        contested([ROVER().combine(["a b", "a c"]), ROVER().combine(["a b", "a c", "a d"])])


# ---------------------------------------------------------------- determinism

SCRIPT = """
import random
from pyrover import ROVER
from pyrover.diagnostics import agreement, contested, error_overlap

rng = random.Random(9)
refs, items, results = [], [], []
for _ in range(40):
    ref = [rng.choice("abcd") for _ in range(rng.randint(1, 12))]
    refs.append(ref)
    hyps = [[w if rng.random() > 0.3 else rng.choice("abcd") for w in ref if rng.random() > 0.1] for _ in range(4)]
    items.append(hyps)
    results.append(ROVER().combine(hyps))
print(agreement(items))
print(error_overlap(refs, items))
print(contested(results))
"""


def run(hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return done.stdout


def test_output_is_identical_for_two_hash_seeds():
    a, b = run(0), run(1)
    assert a == b and a.count("PairAgreement") == 6 and a.count("Contest(") == 1


# ---------------------------------------------------------------- the docs

def test_the_example_of_the_docs_prints_the_output_that_the_page_shows(capsys):
    quick = docs_section("diagnostics.md", "Quick example")
    assert run_printed(fenced(quick)[0]) == fenced(quick, "text")[0]
    page = docs_section("diagnostics.md", "Example")
    code = page.split("```python\n")[1].split("```")[0]
    shown = page.split("```text\n")[1].split("```")[0]
    exec(code, {})
    assert capsys.readouterr().out == shown


def test_the_pages_link_to_the_diagnostics():
    assert "diagnostics.md" in (ROOT / "docs" / "pages.md").read_text()
    assert "error_overlap" in (ROOT / "docs" / "benchmark.md").read_text()
    assert "diagnostics.md" in (ROOT / "docs" / "metrics.md").read_text()


def test_an_abstained_decision_gives_no_win():
    # Slot 0: "a" from all four, one candidate. Slot 1: b (sources 0, 2), null (source 1), c (source 3):
    # agreement 2/4 < 0.75, so Abstain(outcome="null") gives the null, which source 1 alone supports.
    rover = ROVER(policies=[Abstain(min_agreement=0.75, outcome="null")])
    result = rover.combine(["a b", "a", "a b", "a c"])
    assert "abstained" in result.decisions[1].flags and result.decisions[1].key is None
    c = contested([result])
    assert (c.slots, c.contested, c.ties, c.wins, c.sole_wins, c.unmatched) == (2, 1, 0, (0, 0, 0, 0), (0, 0, 0, 0), 1)


def test_results_with_other_sources_raise():
    def named(texts, names):
        return [Hypothesis.of(t, source=n) for t, n in zip(texts, names)]

    one = ROVER().combine(named(["a b", "a c"], "AB"))
    other = ROVER().combine(named(["a b", "a c"], "BA"))
    with pytest.raises(ValueError, match="same sources"):
        contested([one, other])


def test_a_result_that_left_a_source_out_needs_named_sources():
    rover = LVROVER()
    unnamed = rover.combine(["a b c", "a x c", "a b", "a b c"])
    assert [h.source for h in unnamed.dropped] == [""]
    with pytest.raises(ValueError, match="name"):
        contested([unnamed])
    # Named: the first item keeps A, B, D and the second B, C, D, so index 0 is A in one and B in the other.
    first = rover.combine([Hypothesis.of(x, source=n) for x, n in zip(["a b c", "a x c", "a b", "a b c"], "ABCD")])
    second = rover.combine([Hypothesis.of(x, source=n) for x, n in zip(["a b", "a b c", "a b c", "a x c"], "ABCD")])
    assert [h.source for h in first.network.sources] == ["A", "B", "D"]
    assert [h.source for h in second.network.sources] == ["B", "C", "D"]
    with pytest.raises(ValueError, match="same sources"):
        contested([first, second])


# The character pairs of "zzz qqq ccc" are far from the median counts, so `nearest` puts this text last.
BAD_FIRST = ["zzz qqq ccc", "the cat sat", "the cat sat", "the cat sit"]
BAD_LAST = ["the cat sat", "the cat sat", "the cat sit", "zzz qqq ccc"]


def test_wins_count_the_sources_of_the_caller_without_nearest():
    assert contested([ISRIVote().combine(BAD_FIRST)]).wins[0] == 0


def test_nearest_without_source_names_is_refused():
    vote = ISRIVote(nearest=4)
    with pytest.raises(ValueError):
        contested([vote.combine(BAD_FIRST), vote.combine(BAD_LAST)])


def test_a_changed_order_needs_named_sources():
    result = ISRIVote(nearest=4).combine(BAD_FIRST)
    assert result.dropped == () and result.network.reordered
    for r in (result, *result.chunks(3)):
        with pytest.raises(ValueError, match="changed the order of the sources, so every source needs a name"):
            contested([r])


def test_nearest_keeps_the_changed_order_of_the_aligner():
    class Reversed(ProgressiveAligner):
        def build(self, hypotheses):
            network = super().build(hypotheses[::-1])
            network.reordered = True
            return network

    # The distances keep the order of the caller here, and the aligner changes it.
    result = ISRIVote(nearest=4, aligner=Reversed()).combine(BAD_LAST)
    with pytest.raises(ValueError, match="changed the order"):
        contested([result])


def test_nearest_counts_by_name_when_the_sources_have_names():
    got = contested([ISRIVote(nearest=4).combine(named(BAD_FIRST))])
    want = contested([ISRIVote().combine(named(BAD_FIRST))])
    assert got.names == ("n1", "n2", "n3", "n0")
    assert dict(zip(got.names, got.wins)) == dict(zip(want.names, want.wins)) == {"n0": 0, "n1": 9, "n2": 9, "n3": 8}


def test_nearest_that_keeps_the_order_needs_no_names():
    # The bad text is last for the caller too, so the distances give the order of the caller.
    result = ISRIVote(nearest=4).combine(BAD_LAST)
    assert not result.network.reordered
    assert contested([result]).wins == contested([ISRIVote().combine(BAD_LAST)]).wins


def test_a_string_item_raises():
    with pytest.raises(ValueError, match="not a string"):
        agreement(["abc", "abd"])
