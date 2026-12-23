"""Every file of bench/ runs from a checkout with the package and bench/ alone, and `--help` starts nothing."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "bench").glob("*.py"))
IN_TESTS = {p.stem for p in (ROOT / "tests").glob("*.py")} | {"tests", "pytest"}


def imported(tree) -> set[str]:
    """The first part of each module that the file imports, also inside a function or by name."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                "import_module", "__import__"):
            out |= {a.value.split(".")[0] for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return out


def test_the_walk_sees_an_import_inside_a_function_and_by_name():
    source = 'def f():\n    from test_a import x\n    importlib.import_module("test_b.c")\n'
    assert imported(ast.parse(source)) == {"test_a", "test_b"}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_file_of_bench_takes_anything_from_tests(path):
    tree = ast.parse(path.read_text())
    assert not imported(tree) & IN_TESTS
    # no path into tests/, such as one for sys.path or for a data file
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "tests"]


def files() -> dict:
    return {p: p.stat().st_mtime_ns for folder in ("bench", "docs") for p in (ROOT / folder).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_help_exits_at_once_and_writes_nothing(path, tmp_path):
    before = files()
    done = subprocess.run([sys.executable, str(path), "--help"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=5, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode == 0, done.stderr
    main = any(isinstance(n, ast.If) and "__main__" in ast.dump(n.test) for n in ast.parse(path.read_text()).body)
    assert done.stdout.startswith("usage: ") if main else done.stdout == ""
    assert files() == before and not list(tmp_path.iterdir())
