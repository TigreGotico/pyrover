"""Run the Python examples of the docs and compare every stated output.

The blocks of one page run in order in one namespace. A statement states its output in a
comment on its last line or on the lines directly after it: the printed text, or the repr
of the value of a bare expression. A `text` fence in the same section, before the next
fence, states all of the output of a block.
A block that cannot run is marked `python no-run: <reason>` and is listed in NOT_RUN.
"""
from __future__ import annotations

import ast
import contextlib
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = (".", "docs", "docs/guide", "docs/domains", "docs/algorithms")

NOT_RUN = {
    "docs/contract.md": [
        '@dataclass(frozen=True, slots=True)',
        '@dataclass(frozen=True, slots=True)',
        '@dataclass(slots=True)',
        'class Network:',
        'class Cost:',
        '@dataclass(frozen=True, slots=True)',
        'def align(tokens, slots, cost, net, prefer=PREFER, boundary="cumulative",',
        'class ProgressiveAligner:',
        'class PositionalAligner:',
        'class StarAligner:',
        'class IterativeAligner:',
        'class POAligner:',
        'class MBRAligner:',
        'class TreeAligner:',
        '@dataclass(slots=True)',
        'class Voter:',
        '@dataclass(slots=True)',
        '{"text": str,',
        'class ROVER:',
    ],
    "docs/evaluation.md": [
        'from collections import defaultdict',
    ],
    "docs/policies.md": [
        'Abstain(min_margin=0.0, min_agreement=None, outcome="mask", mask="<?>", anchor=0)',
        'Protect(classes, action="flag", anchor="heaviest", mask="<?>")',
        'Arbitrate(judge, min_margin=0.0, min_agreement=None, context=3, free_form=False)',
        'Blend(scorer, threshold=5.0, protect=None)',
    ],
    "docs/tune.md": [
        'tune.select(make, items, *, ks=None, grid=None, subsets="prefix", folds=None, fit=False)',
    ],
    "docs/domains/g2p.md": [
        'from pyrover import ROVER, DistanceCost',
        'from orthography2ipa.distance import segment_distance',
    ],
    "docs/domains/ocr.md": [
        'from pyrover import NaiveBayesROVER',
        'from pyrover import CharROVER',
    ],
}


def _blocks(path: Path):
    """Yield (first line, marker, code, `text` fence or None) for each Python fence."""
    lines = iter(enumerate(path.read_text().splitlines(), 1))
    block = None
    for number, line in lines:
        if line.startswith("```python"):
            if block:
                yield *block, None
            code = []
            for _, inner in lines:
                if inner.startswith("```"):
                    break
                code.append(inner)
            block = (number + 1, line[len("```python") :].strip(), "\n".join(code))
        elif block and line.startswith("```text"):
            output = []
            for _, inner in lines:
                if inner.startswith("```"):
                    break
                output.append(inner)
            yield *block, "\n".join(output)
            block = None
        elif block and line.startswith(("#", "```")):
            yield *block, None
            block = None
    if block:
        yield *block, None


def _stated(code: str):
    """Map each top-level statement to the comment that states its output, or None."""
    comments, alone = {}, set()
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.COMMENT:
            row = token.start[0]
            comments[row] = token.string[2:] if token.string.startswith("# ") else token.string[1:]
            if not token.line[: token.start[1]].strip():
                alone.add(row)
    for statement in ast.parse(code).body:
        row = statement.end_lineno
        found = [comments[row]] if row in comments else []
        while row + 1 in alone:
            row += 1
            found.append(comments[row])
        yield statement, "\n".join(found) if found else None


def _matches(stated: str, got: str) -> bool:
    """`...` in a comment stands for further digits."""
    return re.fullmatch(r"\d*".join(map(re.escape, stated.split("..."))), got) is not None


def _run(code: str, fence: str | None, namespace: dict, name: str):
    """Without a fence, one comment can state the output of several statements in a row."""
    whole, unstated = "", ""
    for statement, stated in _stated(code):
        out = io.StringIO()
        value = None
        with contextlib.redirect_stdout(out):
            if isinstance(statement, ast.Expr):
                value = eval(compile(ast.Expression(statement.value), name, "eval"), namespace)
            else:
                exec(compile(ast.Module([statement], []), name, "exec"), namespace)
        printed = out.getvalue()
        whole += printed
        where = f"{name}, line {statement.lineno} of the block"
        if stated is not None and isinstance(statement, (ast.Expr, ast.For, ast.While, ast.With, ast.If)):
            assert printed or value is not None, f"{where}: states {stated!r}, gives nothing"
        if stated is None or not (printed or value is not None):
            unstated += printed
            continue
        if fence is None:
            printed, unstated = unstated + printed, ""
        got = printed.rstrip("\n") if printed else repr(value)
        assert _matches(stated, got), f"{where}: states {stated!r}, gives {got!r}"
    if fence is None:
        assert not unstated, f"{name}: output with no stated value: {unstated!r}"
    else:
        assert fence in (whole.rstrip("\n"), unstated.rstrip("\n")), f"{name}: the `text` fence differs from the output"


PAGES = {
    str(path.relative_to(ROOT)): blocks
    for folder in FOLDERS
    for path in sorted((ROOT / folder).glob("*.md"))
    if (blocks := list(_blocks(path)))
}


def test_every_folder_has_examples():
    assert {str(Path(page).parent) for page in PAGES} == set(FOLDERS)


def test_the_blocks_that_do_not_run_are_listed():
    marked = {}
    for page, blocks in PAGES.items():
        for _, marker, code, _ in blocks:
            if marker:
                assert marker.startswith("no-run: "), f"{page}: marker {marker!r} gives no reason"
                marked.setdefault(page, []).append(code.splitlines()[0])
    assert marked == NOT_RUN


# Pages whose Python examples read the files that their shell commands write.
READS_FILES = ("docs/measure.md",)


def _write_files(page: str, folder: Path):
    for commands in re.findall(r"^```bash\n(.*?)^```", (ROOT / page).read_text(), re.M | re.S):
        if commands.startswith("printf "):
            script = f'pyrover() {{ "{sys.executable}" -m pyrover "$@"; }}\n{commands}'
            subprocess.run(["bash", "-ec", script], cwd=folder, check=True, capture_output=True)


@pytest.mark.parametrize("page", PAGES)
def test_docs_examples(page, tmp_path, monkeypatch):
    if page in READS_FILES:
        _write_files(page, tmp_path)
        monkeypatch.chdir(tmp_path)
    if page.startswith("docs/guide/"):  # the reader has example.py in the folder and has run it
        monkeypatch.syspath_prepend(ROOT / "docs" / "guide")
        monkeypatch.chdir(tmp_path)
        subprocess.run([sys.executable, ROOT / "docs" / "guide" / "example.py"], check=True, capture_output=True)
    namespace = {}
    for start, marker, code, fence in PAGES[page]:
        if not marker:
            _run(code, fence, namespace, f"{page}:{start}")
