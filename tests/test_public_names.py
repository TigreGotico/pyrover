"""The public names: the top level holds the algorithms and their types, each module states the rest in `__all__`."""
from __future__ import annotations

import ast
import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import pyrover

ROOT = Path(__file__).resolve().parents[1]
# `version.py` is written by the release tool, and `__main__` only runs the command.
MODULES = sorted(info.name for info in pkgutil.iter_modules(pyrover.__path__) if info.name not in ("__main__", "version"))
# The release workflow writes CHANGELOG.md from the titles of pull requests, with escaped names.
PAGES = [*({*ROOT.glob("*.md")} - {ROOT / "CHANGELOG.md"}), *ROOT.glob("docs/**/*.md")]
# The names of the top level that are not algorithm classes.
TYPES = [
    # data
    "Hypothesis", "Token", "Result", "Decision", "Selection", "ConfusionNetwork", "NBestList", "Interval", "Labelling",
    # policies and gaps
    "Abstain", "Protect", "Blend", "Arbitrate", "MemberGaps", "Calibrate",
    # costs and aligners
    "ZeroOne", "CharCost", "DistanceCost", "TimeCost",
    "ProgressiveAligner", "StarAligner", "IterativeAligner", "TreeAligner", "POAligner", "PositionalAligner", "MBRAligner",
    # others
    "ArpaLM", "wer", "edit_counts", "paired_bootstrap", "catalogue", "describe", "__version__",
]


def module(name):
    return importlib.import_module(f"pyrover.{name}")


def definitions(name):
    """The names that the module defines itself, not the names that it imports."""
    names = set()
    for statement in ast.parse(Path(module(name).__file__).read_text()).body:
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            names.add(statement.name)
        elif isinstance(statement, ast.Assign):
            names |= {target.id for target in statement.targets if isinstance(target, ast.Name)}
    return names


def test_the_top_level_is_the_catalogue_and_the_listed_types():
    assert len(pyrover.catalogue()) == 67
    assert pyrover.__all__ == sorted([*pyrover.catalogue(), *TYPES])
    for name in pyrover.__all__:
        assert hasattr(pyrover, name), name


@pytest.mark.parametrize("name", MODULES)
def test_each_module_states_its_public_names(name):
    names = module(name).__all__
    assert names == sorted(set(names))
    assert [n for n in names if n.startswith("_")] == []
    assert set(names) <= definitions(name)


def test_each_top_level_name_is_public_in_its_module():
    public = {id(getattr(module(m), n)) for m in MODULES for n in module(m).__all__}
    assert [n for n in pyrover.__all__ if n != "__version__" and id(getattr(pyrover, n)) not in public] == []


def imports_of_the_docs():
    """(page, module, name) of each `from pyrover... import` in a Python example of the docs, and in the scripts of docs/."""
    for page in [*PAGES, *ROOT.glob("docs/**/*.py")]:
        text = page.read_text()
        blocks = [text] if page.suffix == ".py" else re.findall(r"^```python[^\n]*\n(.*?)^```", text, re.M | re.S)
        for block in blocks:
            for found in re.finditer(r"^[ \t]*from (pyrover[\w.]*) import (\([^)]*\)|[\w ,]+)", block, re.M):
                for name in found[2].strip("()").split(","):
                    if name.strip():
                        yield str(page.relative_to(ROOT)), found[1], name.split()[0]


def test_each_docs_example_imports_from_a_public_place():
    found = list(imports_of_the_docs())
    assert len(found) > 100
    wrong = [
        (page, source, name)
        for page, source, name in found
        if name not in importlib.import_module(source).__all__ and not (source == "pyrover" and name in MODULES)
    ]
    assert wrong == []


def test_no_docs_text_names_an_attribute_that_does_not_exist():
    """`pyrover.<name>` in prose, inline code or an example is a top-level name or a module, and `pyrover.<module>.<name>`
    is a public name of the module."""
    modules = {*MODULES, "version"}
    wrong, in_a_module = [], 0
    for page in [*PAGES, *ROOT.glob("docs/**/*.py")]:
        # a quote before the name makes it a string value, such as the hash of a `Span`
        for found in re.finditer(r"""(?<![\w./"'-])pyrover\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?(\(?)""", page.read_text()):
            name, member, call = found.groups()
            if name in modules and member:
                in_a_module += 1
                right = member in module(name).__all__
            else:
                right = name in pyrover.__all__ or name.startswith("__") or name in modules and not call
            if not right:
                wrong.append((str(page.relative_to(ROOT)), found[0]))
    assert wrong == []
    assert in_a_module > 20


def test_no_docs_text_names_an_attribute_of_an_imported_module_that_does_not_exist():
    """`tune.Item`, after `from pyrover import tune` or in inline code, is a public name of the module. In inline code,
    `network`, `result` and `lm` are objects of the example, and `labels.json` is a file."""
    wrong, found = [], 0
    for page in PAGES:
        text = page.read_text()
        named = [(m[1], m[2]) for m in re.finditer(r"`(\w+)\.(?!(?:json|md|png|py)\b)([A-Za-z_]\w*)[^`\n]*`", text)
                 if m[1] in {*MODULES} - {"network", "result", "lm"}]
        for block in re.findall(r"^```python[^\n]*\n(.*?)^```", text, re.M | re.S):
            for line in re.finditer(r"^[ \t]*from pyrover import ([\w ,]+)", block, re.M):
                for name in {*re.split(r"[ ,]+", line[1])} & {*MODULES}:
                    named += [(name, member) for member in re.findall(rf"(?<![\w.]){name}\.([A-Za-z_]\w*)", block)]
        found += len(named)
        wrong += [(str(page.relative_to(ROOT)), f"{name}.{member}") for name, member in named if member not in module(name).__all__]
    assert wrong == []
    assert found > 15
