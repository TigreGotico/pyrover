from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import build
from pyrover import CrowdKitROVER, ROVER

GOLDEN = [
    json.loads(line)
    for line in (Path(__file__).parent.parent / "bench" / "golden_weighted_crowdkit.jsonl")
    .read_text()
    .splitlines()
]


def rover_for(row, members):
    return CrowdKitROVER(
        weights=[m["weight"] for m in members],
        null_penalty=row["params"]["null_penalty"],
        mbr=row["params"]["mbr"],
        keep_empty=True,
    )


def permutations(members):
    """The rotations by 1 to n-1 places, then the reverse (the order of `order_outputs`)."""
    n = len(members)
    rotations = [members[k:] + members[:k] for k in range(1, n)]
    return [*rotations, members[::-1]]


def test_golden_file_size():
    assert len(GOLDEN) == 52
    assert sum(row["order_sensitive"] for row in GOLDEN) == 2


@pytest.mark.parametrize("row", GOLDEN, ids=[row["id"] for row in GOLDEN])
def test_golden_output(row):
    members = row["members"]
    result = rover_for(row, members).combine([m["text"] for m in members])
    assert result.text == row["output"]
    assert result.text.split() == row["output_tokens"]


@pytest.mark.parametrize(
    "row", [r for r in GOLDEN if r["order_sensitive"]], ids=lambda r: r["id"]
)
def test_golden_order_outputs(row):
    perms = permutations(row["members"])
    assert len(perms) == len(row["order_outputs"])
    for members, expected in zip(perms, row["order_outputs"]):
        assert rover_for(row, members)([m["text"] for m in members]) == expected


def test_order_sensitive_rows_really_differ():
    for row in GOLDEN:
        if row["order_sensitive"]:
            assert len(set(row["order_outputs"])) > 1


# Unit boundary against the default ROVER, as pretty() of the network.
# Hand derivation of case 1: after "a" and "b c b" the slots are {*,b} {*,c} {a,b}.
# "b" against them: D[0][j] = j under "unit", so the walk (1,3) delete, delete, pair gives "b * *".
# Under "cumulative" the first two slots hold the null, so D[0][2] = 0 and "b" pairs with slot 3.
BOUNDARY_CASES = [
    ([["a"], ["b", "c", "b"], ["b"]], "* * a\nb c b\n* * b", "* * a\nb c b\nb * *"),
    (
        [list("bbbc"), [], list("aa")],
        "b b b c\n* * * *\n* * a a",
        "b b b c\n* * * *\na * * a",
    ),
    (
        [list("dccd"), ["d"], ["b", "d"]],
        "d c c d\n* * * d\n* * b d",
        "d c c d\n* * * d\nb * * d",
    ),
]


@pytest.mark.parametrize("texts, cumulative, unit", BOUNDARY_CASES)
def test_unit_boundary_changes_the_alignment(texts, cumulative, unit):
    assert build(texts).pretty() == cumulative
    assert build(texts, boundary="unit").pretty() == unit


def test_crowdkit_rover_uses_the_unit_boundary():
    net = CrowdKitROVER().align([["a"], ["b", "c", "b"], ["b"]])
    assert net.pretty() == "* * a\nb c b\nb * *"
    assert ROVER().align([["a"], ["b", "c", "b"], ["b"]]).pretty() == "* * a\nb c b\n* * b"


def test_tie_longer_word_wins():
    assert CrowdKitROVER()(["ab", "c"]) == "ab"


def test_tie_last_word_by_code_point_wins():
    assert CrowdKitROVER()(["a", "b"]) == "b"
    assert CrowdKitROVER()(["b", "a"]) == "b"


# Hand-computed with the rules of Crowd-Kit: unit boundary, count vote, ties to the longer then the last word.
CROWDKIT_CASES = [
    (["a b c", "a b c"], "a b c"),
    (["a b c", "a x c", "a b c"], "a b c"),
    # "a" against slots a, b: pair, then delete; slot 2 is b against "" (tie, b is longer)
    (["a b", "a"], "a b"),
    # the same with a second "a": the null has 2 votes in slot 2
    (["a b", "a", "a"], "a"),
    (["a", "b"], "b"),
    (["ab", "c"], "ab"),
    # "c" pairs with slot 3; slots 1 and 2 get the null; a and b beat the null on length
    (["a b c", "c"], "a b c"),
    (["a b c", "c", "c"], "c"),
    # "b c" against slot a: c pairs with a, b is inserted in front; slot 1 is b, slot 2 is c (last)
    (["a", "b c"], "b c"),
    # y z pairs with x y; then z pairs with slot 2 and the null goes to slot 1: y (last of x, y, "")
    (["x y", "y z", "z"], "y z"),
]


@pytest.mark.parametrize("texts, expected", CROWDKIT_CASES)
def test_crowdkit_defaults(texts, expected):
    assert CrowdKitROVER()(texts) == expected


def test_empty_winners_are_dropped_or_kept():
    texts = ["a b", "a", "a"]
    assert CrowdKitROVER()(texts) == "a"
    assert CrowdKitROVER(keep_empty=True)(texts) == "a "


def test_weights_move_the_vote():
    assert CrowdKitROVER(weights=[3, 1])(["a", "b"]) == "a"


def test_mbr_ties_go_to_the_first_word():
    assert CrowdKitROVER(mbr=0.5)(["b", "a"]) == "a"


def test_text_desc_ranks_later_words_first():
    from pyrover.voting import Candidate, rank

    net = CrowdKitROVER().align(["a", "b", "c", "d"])
    cands = [Candidate(k, 1.0, (i,)) for i, k in enumerate(["a", "ab", "b", None])]
    ranked = rank(cands, ("score", "text_desc"), net)
    assert [c.key for c in ranked] == ["b", "ab", "a", None]


def test_keep_empty_text_follows_policies():
    def drop_low(result):
        for d in result.decisions:
            if d.agreement < 0.6:
                d.tokens = ()

    texts = ["a b c", "a x c", "a y c"]
    assert CrowdKitROVER(policies=[drop_low]).combine(texts).text == "a c"
    assert CrowdKitROVER(policies=[drop_low], keep_empty=True).combine(texts).text == "a  c"


def test_negative_mbr_raises():
    with pytest.raises(ValueError, match="mbr"):
        CrowdKitROVER(mbr=-0.1)


def test_nan_mbr_raises():
    with pytest.raises(ValueError, match="mbr"):
        CrowdKitROVER(mbr=float("nan"))


def test_a_key_puts_the_forms_of_one_word_in_one_candidate():
    texts = ["Not x", "not x", "no x"]
    # no key: a tie of three, then the longer word, then the last in code point order
    assert CrowdKitROVER()(texts) == "not x"
    # "Not" and "not" weigh 2 together; each form weighs 1, and the form of the first source wins
    result = CrowdKitROVER(key=lambda values: " ".join(values).lower() or None).combine(texts)
    assert result.text == "Not x"
    assert (result.decisions[0].key, result.decisions[0].candidates[0].weight) == ("not", 2.0)
