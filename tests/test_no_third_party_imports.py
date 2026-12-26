import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "pyrover"


def imported_roots(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


def test_package_imports_only_stdlib_and_itself():
    allowed = set(sys.stdlib_module_names) | {"pyrover", "__future__"}
    found = {
        (str(path.relative_to(PACKAGE)), root)
        for path in sorted(PACKAGE.rglob("*.py"))
        for root in imported_roots(path)
        if root not in allowed
    }
    assert found == set()


def test_version_string():
    import pyrover
    from pyrover.version import VERSION_STR

    assert pyrover.__version__ == VERSION_STR
