from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from helpers import SpanCost, build, hyps, lev
from pyrover import ROVER, Hypothesis, ProgressiveAligner, SplitMergeROVER, Token, metrics
from pyrover.network import Span
from pyrover.bootstrap import segment_counts
from pyrover.metrics import (
    ClassCounts, EditCounts, OracleResult, alignment, class_counts, edit_counts, oracle_wer, wer,
)
from pyrover.sim import Channel, simulate


def pair_counts(pairs, ref, hyp):
    hits = subs = dels = ins = 0
    for i, j in pairs:
        if i is None:
            ins += 1
        elif j is None:
            dels += 1
        elif ref[i] == hyp[j]:
            hits += 1
        else:
            subs += 1
    return EditCounts(hits, subs, dels, ins)


def counts(c):
    return (c.hits, c.substitutions, c.deletions, c.insertions)


@pytest.mark.parametrize(
    "ref, hyp, expected",
    [
        ("a b c", "a b c", (3, 0, 0, 0)),
        ("a b c", "a x c", (2, 1, 0, 0)),
        ("a b c", "a c", (2, 0, 1, 0)),
        ("a c", "a b c", (2, 0, 0, 1)),
        ("a b", "b a", (1, 0, 1, 1)),
        ("", "a", (0, 0, 0, 1)),
        ("", "", (0, 0, 0, 0)),
    ],
)
def test_hand_counts(ref, hyp, expected):
    assert counts(edit_counts(ref, hyp)) == expected


def test_wer_values():
    assert edit_counts("a b c", "a b c").wer == 0.0
    assert edit_counts("a b c", "a x c").wer == pytest.approx(1 / 3)
    assert edit_counts("a c", "a b c").wer == 0.5
    assert edit_counts("", "a").wer == math.inf
    assert edit_counts("", "a").reference_length == 0
    assert edit_counts("", "").wer == 0.0


def test_swap_alignment():
    # Ending cell (2,2): sub costs 2 with 0 hits; del and ins both cost 2 with 1 hit.
    # Tie: the backtrace prefers deletion, so the last op deletes ref 1 (b).
    assert alignment("a b", "b a") == [(None, 0), (0, 1), (1, None)]


def test_alignment_simple():
    assert alignment("a b c", "a x c") == [(0, 0), (1, 1), (2, 2)]
    assert alignment("a b c", "a c") == [(0, 0), (1, None), (2, 1)]


def test_lower():
    assert counts(edit_counts("The Cat", "the cat", lower=True)) == (2, 0, 0, 0)
    assert counts(edit_counts("The Cat", "the cat")) == (0, 2, 0, 0)


def test_sequences_and_tokenizer():
    assert counts(edit_counts([1, 2, 3], [1, 3])) == (2, 0, 1, 0)
    assert counts(edit_counts("a,b", "a,c", tokenizer=lambda s: s.split(","))) == (1, 1, 0, 0)


def test_corpus_wer():
    assert wer(["a b c", "a b"], ["a x c", "a b"]) == pytest.approx(1 / 5)
    assert wer(["", ""], ["", ""]) == 0.0
    assert wer([""], ["a"]) == math.inf
    with pytest.raises(ValueError):
        wer(["a"], ["a", "b"])


def test_add():
    total = EditCounts(1, 2, 3, 4) + EditCounts(10, 20, 30, 40)
    assert counts(total) == (11, 22, 33, 44)
    assert total.errors == 22 + 33 + 44
    assert total.reference_length == 11 + 22 + 33


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def test_random_pairs_match_levenshtein():
    rng = random.Random(7)
    for _ in range(300):
        ref = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        hyp = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        c = edit_counts(ref, hyp)
        assert c.errors == levenshtein(ref, hyp)
        assert c.hits + c.substitutions + c.deletions == len(ref)
        assert c.hits + c.substitutions + c.insertions == len(hyp)
        pairs = alignment(ref, hyp)
        assert sum(1 for i, j in pairs if i is not None and j is not None and ref[i] == hyp[j]) == c.hits


def test_golden_jiwer_rows():
    path = Path(__file__).parent / "data" / "golden_jiwer.tsv"
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    *lines, total = rows
    assert total[0] == "ALL"
    summed = [0, 0, 0, 0]
    for _, ref, hyp, *numbers in lines:
        hits, subs, dels, ins = map(int, numbers[:4])
        c = edit_counts(ref, hyp, lower=True)
        assert counts(c) == (hits, subs, dels, ins)
        summed = [s + x for s, x in zip(summed, counts(c))]
    assert summed == list(map(int, total[3:7]))


def test_two_row_counts_equal_the_counts_of_the_full_table():
    rng = random.Random(17)
    for case in range(2000):
        ref = [rng.choice("abcd") for _ in range(rng.randint(0, 14))]
        hyp = [rng.choice("abcd") for _ in range(rng.randint(0, 14))]
        want = pair_counts(alignment(ref, hyp), ref, hyp)
        assert edit_counts(ref, hyp) == want, (case, ref, hyp)


@pytest.mark.parametrize(
    "ref, hyp, expected",
    [
        ("a b c", "a x c", [(0, 0), (1, 1), (2, 2)]),  # substitution
        ("a b c", "a c", [(0, 0), (1, None), (2, 1)]),  # deletion
        ("a c", "a b c", [(0, 0), (None, 1), (1, 2)]),  # insertion
        ("", "a b", [(None, 0), (None, 1)]),
        ("a b", "", [(0, None), (1, None)]),
        ("", "", []),
        # Cost 2 and 0 hits for two substitutions; cost 2 and 1 hit for a deletion plus an insertion.
        ("a b", "b a", [(None, 0), (0, 1), (1, None)]),
        # Cost 1: the pair (a, x) is a substitution, and a deletion plus an insertion costs 2.
        ("a", "x", [(0, 0)]),
        # Two alignments cost 2 with 2 hits. At the last cell the deletion keeps the cost and the hits,
        # and the pair (a, b) does not. The deletion wins, so the extra a is inserted at the front.
        ("a b a", "a a b", [(None, 0), (0, 1), (1, 2), (2, None)]),
    ],
)
def test_alignment_hand_cases(ref, hyp, expected):
    assert alignment(ref, hyp) == expected


def test_alignment_lower():
    assert alignment("The Cat", "the cat", lower=True) == [(0, 0), (1, 1)]
    assert alignment("The Cat", "the cat") == [(0, 0), (1, 1)]
    assert pair_counts(alignment("The Cat", "the cat", lower=True), ["the", "cat"], ["the", "cat"]).hits == 2


def test_alignment_counts_equal_edit_counts_on_random_pairs():
    rng = random.Random(500)
    for case in range(500):
        alphabet = "ab" if case % 2 else "abcde"
        ref = [rng.choice(alphabet) for _ in range(rng.randint(0, 40))]
        hyp = [rng.choice(alphabet) for _ in range(rng.randint(0, 40))]
        pairs = alignment(ref, hyp)
        assert pair_counts(pairs, ref, hyp) == edit_counts(ref, hyp), (case, ref, hyp)
        assert [i for i, _ in pairs if i is not None] == list(range(len(ref)))
        assert [j for _, j in pairs if j is not None] == list(range(len(hyp)))


@pytest.mark.parametrize("threshold", [0, 1, 2, 7, 30, 100])
def test_checkpointed_alignment_equals_the_full_table(monkeypatch, threshold):
    rng = random.Random(501)
    cases = [
        ([rng.choice("abc") for _ in range(rng.randint(0, 40))], [rng.choice("abc") for _ in range(rng.randint(0, 40))])
        for _ in range(500)
    ]
    full = [alignment(r, h) for r, h in cases]
    monkeypatch.setattr(metrics, "FULL_TABLE_CELLS", threshold)
    assert [alignment(r, h) for r, h in cases] == full


def test_long_pair_counts_equal_edit_counts(monkeypatch):
    monkeypatch.setattr(metrics, "FULL_TABLE_CELLS", 100_000)
    rng = random.Random(502)
    vocabulary = [f"w{k}" for k in range(300)]
    reference = [rng.choice(vocabulary) for _ in range(1000)]
    (hyp, _), = simulate(reference, [Channel(0.1, 0.05, 0.05, "none")], vocabulary, seed=3)
    assert (len(reference) + 1) * (len(hyp) + 1) > metrics.FULL_TABLE_CELLS
    pairs = alignment(reference, hyp)
    got = pair_counts(pairs, reference, hyp)
    assert got == edit_counts(reference, hyp)
    assert got.errors > 100


def test_class_counts_hand_case():
    # ref  : the cat sat on the mat
    # hyp  : the hat sat the mat on
    # pairs: (the,the) (cat,hat) (sat,sat) (on,-) (the,the) (mat,mat) (-,on)
    classes = {"animals": {"cat", "hat"}, "short": lambda w: len(w) == 3, "none": ["dog"]}
    got = class_counts("the cat sat on the mat", "the hat sat the mat on", classes)
    assert got["animals"] == ClassCounts(ref=1, hits=0, substitutions=1, deletions=0, insertions=0, confusions=0)
    assert got["short"] == ClassCounts(ref=5, hits=4, substitutions=1, deletions=0, insertions=0, confusions=0)
    assert got["none"] == ClassCounts(0, 0, 0, 0, 0, 0)
    assert got["animals"].errors == 1 and got["animals"].rate == 1.0
    assert got["short"].rate == pytest.approx(0.2)
    assert got["none"].rate is None


def test_class_counts_overlap_confusion_and_insertion():
    # ref a b c   hyp a x c y: (a,a) (b,x) (c,c) (-,y)
    classes = {"ab": {"a", "b"}, "bx": {"b", "x"}, "x": {"x"}, "y": {"y"}}
    got = class_counts("a b c", "a x c y", classes)
    assert got["ab"] == ClassCounts(2, 1, 1, 0, 0, 0)
    assert got["bx"] == ClassCounts(1, 0, 1, 0, 0, 0)  # b becomes x, both in the class: no confusion
    assert got["x"] == ClassCounts(0, 0, 0, 0, 0, 1)  # x replaces b, which is outside the class
    assert got["y"] == ClassCounts(0, 0, 0, 0, 1, 0)
    assert got["y"].errors == 1 and got["y"].rate is None


def test_class_counts_deletion_and_lower():
    got = class_counts("Red Car", "red", {"car": {"car"}}, lower=True)
    assert got["car"] == ClassCounts(1, 0, 0, 1, 0, 0)
    assert got["car"].rate == 1.0


def brute_oracle(net, ref):
    """Edit distance of the reference to every path, by the independent `lev`."""
    import itertools

    options = []
    for j in range(len(net.slots)):
        seen = {}
        for s in net.order:
            v = net.values(j, s)
            seen.setdefault(net.key(v), v)
        options.append(list(seen.values()))
    best = None
    for choice in itertools.product(*options):
        out = [x for v in choice for x in v]
        d = lev(ref, out)
        best = d if best is None else min(best, d)
    return best


def test_oracle_hand_case():
    net = build(["red car runs fast", "red cat jumps", "tan car runs far"])
    assert [list(slot.weights) for slot in net.slots] == [
        ["red", "tan"], ["car", None], ["runs", "cat"], ["fast", "jumps", "far"]
    ]
    # reference: red car jumps far. f over reference positions 0..4 after each slot:
    # start [0,1,2,3,4]; slot 1 [1,0,1,2,3]; slot 2 [1,0,0,1,2];
    # slot 3 (runs or cat) [2,1,1,1,2]; slot 4 at position 4: far hits after f3[3] = 1, so 1.
    got = oracle_wer(net, "red car jumps far")
    assert got == OracleResult(errors=1, ref=4, path=("red", "car", "runs", "far"))
    assert got.rate == 0.25
    assert oracle_wer(net, "tan car runs fast").errors == 0
    assert oracle_wer(net, "tan cat jumps far").errors == 1
    assert oracle_wer(net, "red cat jumps").path == ("red", None, "cat", "jumps")
    assert oracle_wer(net, "red cat jumps").errors == 0
    assert oracle_wer(net, "red cat jumps", lower=True).errors == 0
    assert oracle_wer(net, "Red Cat Jumps", lower=True).errors == 0
    assert oracle_wer(net, "Red Cat Jumps").errors == 3


def test_oracle_empty_reference_and_network():
    net = build(["red car", "red cat"])
    assert oracle_wer(net, "") == OracleResult(2, 0, ("red", "car"))
    assert oracle_wer(net, "").rate is None
    assert oracle_wer(build([[], []]), "a b").errors == 2


def test_oracle_of_a_result_uses_its_network():
    result = ROVER().combine(hyps(["red car runs", "red cat runs", "red car jumps"]))
    assert oracle_wer(result, "red cat jumps") == oracle_wer(result.network, "red cat jumps")
    assert oracle_wer(result, "red cat jumps").errors == 0
    assert oracle_wer(result, "red cat jumps now").errors == 1


def test_oracle_tie_prefers_the_earlier_candidate():
    net = build(["car", "cat"])
    assert oracle_wer(net, "dog").path == ("car",)


def test_oracle_with_a_two_token_cell():
    net = ProgressiveAligner(cost=SpanCost()).build(hyps(["red woodpile", "red wood pile"]))
    assert [list(slot.weights) for slot in net.slots] == [["red"], ["woodpile", Span(("wood", "pile"))]]
    for ref in ["red wood pile", "red woodpile"]:
        assert oracle_wer(net, ref).errors == brute_oracle(net, ref.split())
    assert oracle_wer(net, "red wood pile").errors == 0
    assert oracle_wer(net, "red wood").errors == brute_oracle(net, ["red", "wood"])


def test_oracle_never_exceeds_the_rover_output():
    rng = random.Random(77)
    vocabulary = [f"w{k}" for k in range(8)]
    for case in range(200):
        reference = [rng.choice(vocabulary) for _ in range(rng.randint(1, 25))]
        channels = [Channel(0.2, 0.1, 0.1, "none") for _ in range(rng.randint(2, 5))]
        sources = [items for items, _ in simulate(reference, channels, vocabulary, seed=case)]
        result = ROVER().combine(hyps(sources))
        oracle = oracle_wer(result, reference)
        assert oracle.errors <= edit_counts(reference, result.values).errors, case
        assert oracle.errors <= min(edit_counts(reference, src).errors for src in sources), case


def test_oracle_is_zero_when_the_reference_is_a_source():
    rng = random.Random(78)
    vocabulary = [f"w{k}" for k in range(8)]
    for case in range(200):
        sources = [
            [rng.choice(vocabulary) for _ in range(rng.randint(1, 15))] for _ in range(rng.randint(2, 5))
        ]
        net = ROVER().combine(hyps(sources)).network
        pick = rng.randrange(len(sources))
        assert oracle_wer(net, sources[pick]).errors == 0, case


def test_oracle_equals_brute_force_over_all_paths():
    rng = random.Random(79)
    checked = 0
    while checked < 200:
        texts = [
            [rng.choice("abcd") for _ in range(rng.randint(0, 4))] for _ in range(rng.randint(2, 3))
        ]
        net = build(texts)
        if not 0 < len(net.slots) <= 6:
            continue
        ref = [rng.choice("abcd") for _ in range(rng.randint(0, 6))]
        got = oracle_wer(net, ref)
        assert got.errors == brute_oracle(net, ref), (texts, ref)
        out = [x for j, key in enumerate(got.path) for x in _values_of(net, j, key)]
        assert lev(ref, out) == got.errors
        checked += 1


def _values_of(net, j, key):
    return next(net.values(j, s) for s in net.order if net.key(net.values(j, s)) == key)


def test_class_counts_predicate_by_truthiness():
    import re

    got = class_counts("a 1 cat", "a 2 at", {"digit": re.compile(r"\d").fullmatch})
    # alignment: a-a hit, 1-2 substitution, cat-at substitution; "1" is the only digit of the reference
    assert got["digit"] == ClassCounts(1, 0, 1, 0, 0, 0)
    assert got["digit"].rate == 1.0


def test_oracle_of_a_join_vote_uses_the_source_words():
    result = SplitMergeROVER().combine(["ice cream is good", "icecream is good", "ice cream is good"])
    assert result.values == ["ice", "cream", "is", "good"]
    got = oracle_wer(result, "ice cream is good")
    assert got.errors == 0
    assert got.path == (("ice", "cream"), "is", "good")


def test_oracle_of_a_folding_key_chooses_among_the_output_forms():
    aligner = ProgressiveAligner(key=lambda v: None if not v else tuple(x.lower() for x in v))
    result = ROVER(aligner=aligner).combine(["the Cat", "the cat"], weights=[1, 2])
    assert oracle_wer(result, "the cat").errors == 0
    assert oracle_wer(result, "the Cat").errors == 0
    assert oracle_wer(result, "the cat").path == ("the", "cat")


def test_oracle_path_shape_per_form():
    net = ProgressiveAligner(cost=SpanCost()).build(hyps(["red woodpile", "red wood pile", "red"]))
    got = oracle_wer(net, "red wood pile")
    assert got.path == ("red", ("wood", "pile"))
    assert oracle_wer(net, "red").path == ("red", None)


def test_oracle_is_never_above_a_voter_output():
    from pyrover import Abstain, Blend, CrowdKitROVER, MemberGaps, Protect, SplitMergeROVER

    rng = random.Random(4242)
    alphabet = ["a", "b", "c", "ab", "bc", "abc"]

    def scorer(decision, network):
        return {key: rng.random() * 10 for key in network.slots[decision.index].weights}

    engines = [
        lambda: ROVER(),
        lambda: CrowdKitROVER(),
        lambda: SplitMergeROVER(),
        lambda: SplitMergeROVER(align21=True),
        lambda: ROVER(gaps=MemberGaps(2)),
        lambda: ROVER(policies=[Protect({"x": {"a", "b"}}, action="keep_anchor", anchor=0)]),
        lambda: ROVER(policies=[Abstain(outcome="keep_anchor")]),
        lambda: ROVER(policies=[Blend(scorer, threshold=0.0)]),
    ]
    for case in range(600):
        sources = [[rng.choice(alphabet) for _ in range(rng.randint(0, 6))] for _ in range(rng.randint(2, 4))]
        reference = [rng.choice(alphabet) for _ in range(rng.randint(0, 7))]
        result = engines[case % len(engines)]().combine(sources)
        assert oracle_wer(result, reference).errors <= edit_counts(reference, result.values).errors, (case, sources, reference)


# tokens, hypotheses and results

TIMED = [Token("the", 0.0, 0.2, 0.9), Token("cat", 0.2, 0.5, 0.4), Token("sat", 0.5, 0.9, 0.7)]


@pytest.mark.parametrize("hyp", [TIMED, tuple(TIMED), Hypothesis(tuple(TIMED))])
def test_a_token_counts_by_its_value(hyp):
    # against "the hat sat": 2 hits and 1 substitution of 3 words
    assert counts(edit_counts("the hat sat", hyp)) == (2, 1, 0, 0)
    assert counts(edit_counts(hyp, ["the", "hat", "sat"])) == (2, 1, 0, 0)
    assert wer(["the hat sat"], [hyp]) == 1 / 3
    assert segment_counts(["the hat sat"], [hyp]) == [(3, 1)]
    assert alignment("cat", hyp) == [(None, 0), (0, 1), (None, 2)]
    assert class_counts("the hat sat", hyp, {"animal": {"cat", "hat"}})["animal"].substitutions == 1
    assert oracle_wer(ROVER().combine(["the cat sat", "a cat sat"]), hyp).errors == 0


def test_the_tokens_of_a_result_equal_its_text():
    result = ROVER().combine(["a b", "a b"])
    assert wer(["a b"], [result.tokens]) == 0.0
    assert wer(["a b"], [[Token("A"), "B"]], lower=True) == 0.0


def test_a_result_names_what_to_pass():
    with pytest.raises(TypeError, match=r"got a Result: pass result\.text for its words, or result\.tokens for its tokens"):
        wer(["a b"], [ROVER().combine(["a b"])])


@pytest.mark.parametrize("function", [wer, segment_counts])
def test_a_str_is_not_a_list_of_utterances(function):
    with pytest.raises(TypeError, match=r"expected a list of references, got the str 'the cat': pass a list, for example \[text\]"):
        function("the cat", ["the cat"])
    with pytest.raises(TypeError, match="expected a list of hypotheses, got the str 'the cat'"):
        function(["the cat"], "the cat")
