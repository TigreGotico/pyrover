"""Each flag of a decision declares in `pyrover.result.FLAGS` whether new output tokens remove it."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from pyrover.result import FLAGS, Decision, replace_words
from pyrover.tokens import Token

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = (ROOT / "docs" / "contract.md").read_text()
POLICIES = (ROOT / "docs" / "policies.md").read_text()


def strings(nodes):
    return {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier()}


def flags_of(source):
    """Each literal string that the source adds or assigns to a set of flags, gives as `choice_flag` or `flag`, or
    returns in a tuple (the time flag). A flag under another variable name is not seen."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and re.search(r"flags\.(add|update)$", ast.unparse(node.func)):
            found |= strings(n for arg in node.args for n in ast.walk(arg))
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if re.search(r"(^|[._])flags?$", ast.unparse(target)):
                found |= strings(ast.walk(node.value))
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
            found |= strings(node.value.elts)
    return found


@pytest.mark.parametrize("line", [
    'd.flags.add("x")', 'd.flags.add("x" if a else "y")', 'd.flags |= {"x"}', 'flags = {"x"}', 'd.flags.update({"x"})',
    'choice_flag = "x"', 'def f(): return (), "x", None',
])
def test_the_search_finds_each_way_to_set_a_flag(line):
    assert "x" in flags_of(line)


def test_each_flag_has_a_known_kind():
    assert set(FLAGS.values()) == {"tokens", "final", "kept"}


def test_the_code_sets_the_declared_flags_and_no_other():
    assert set().union(*(flags_of(p.read_text()) for p in (ROOT / "pyrover").glob("*.py"))) == set(FLAGS)


def test_the_contract_names_the_declared_flags():
    names = re.search(r"^- Flag names: (.*?)\. `tie` is set", CONTRACT, re.M)[1]
    policy = re.search(r"^- Policy flags, set by [^:]*: (.*)$", CONTRACT, re.M)[1]
    assert set(re.findall(r"`(\w+)`", names)) | set(re.findall(r"`([a-z_]+)` \(", policy)) == set(FLAGS)


@pytest.mark.parametrize("flag", sorted(FLAGS))
def test_new_words_remove_the_flags_that_the_policies_page_names(flag):
    sentence = re.search(r"^These flags of the vote do not stay on a changed decision, .*?:\n\n(.*?)\n\n", POLICIES, re.M | re.S)[1]
    decision = Decision(0, "a", (Token("a"),), 1.0, None, 1.0, [], {}, {flag, "my_flag"}, time_source=1)
    replace_words(decision, "b", (Token("b"),))
    assert decision.flags == ({"my_flag"} if f"`{flag}`" in sentence else {flag, "my_flag"})
    assert (decision.key, decision.tokens, decision.time_source) == ("b", (Token("b"),), None)


def test_the_final_flags_are_those_of_the_policies_page():
    rows = re.search(r"^A decision is final when it has one of these flags .*?:\n\n(.*?)\n\n", POLICIES, re.M | re.S)[1]
    assert set(re.findall(r"^\| `(\w+)`", rows, re.M)) == {flag for flag, about in FLAGS.items() if about == "final"}
