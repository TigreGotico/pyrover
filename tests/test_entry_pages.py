"""The entry pages (README, index, guide, list of pages, API reference) against the package, the docs folder and the result file."""
from __future__ import annotations

import importlib
import json
import pkgutil
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from helpers import slug, slugs

import pyrover

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
API_ROW = re.compile(r"^\| \[`(\w+)`\]\(([^)]+)\) \| .+ \|$")


def public_names():
    """(module, name) of each public name: `__all__` of the top level, then the names that are only in a module."""
    top = {id(getattr(pyrover, name)) for name in pyrover.__all__}
    names = {("", name) for name in pyrover.__all__}
    for info in pkgutil.iter_modules(pyrover.__path__):
        if info.name not in ("__main__", "version"):
            module = importlib.import_module(f"pyrover.{info.name}")
            names |= {(info.name, name) for name in module.__all__ if id(getattr(module, name)) not in top}
    return names


def api_rows():
    """(module, name, link) of each row of docs/api.md. The module of a row is in the heading above it."""
    module, rows = "", []
    for line in (DOCS / "api.md").read_text().splitlines():
        heading = re.match(r"#+ (?:`pyrover\.(\w+)`)?", line)
        if heading:
            module = heading[1] or ""
        elif row := API_ROW.match(line):
            rows.append((module, row[1], row[2]))
    return rows


def test_the_api_page_lists_each_public_name_once():
    listed = Counter((module, name) for module, name, _ in api_rows())
    assert set(listed) == public_names()
    assert [name for name, count in listed.items() if count > 1] == []


def test_each_api_row_has_a_link():
    rows = [line for line in (DOCS / "api.md").read_text().splitlines() if line.startswith("|")]
    other = [line for line in rows if not API_ROW.match(line)]
    assert set(other) == {"| Name | What it does |", "| :--- | :--- |"}


def section(page, anchor):
    """The part of a page under the heading with this anchor, or the whole page without an anchor."""
    text = page.read_text()
    if not anchor:
        return text
    lines, level, fenced = [], 0, False
    for line in text.splitlines():
        fenced ^= line.startswith("```")
        heading = None if fenced else re.match(r"(#+) (.+)", line)
        if heading and level and len(heading[1]) <= level:
            break
        if heading and slug(heading[2]) == anchor:
            level = len(heading[1])
        if level:
            lines.append(line)
    return "\n".join(lines)


def test_each_api_row_links_a_section_that_has_the_name():
    missing = []
    for _, name, link in api_rows():
        path, _, anchor = link.partition("#")
        word = "--version" if name == "__version__" else name
        if not re.search(rf"(?<!\w){re.escape(word)}(?!\w)", section(DOCS / path, anchor)):
            missing.append((name, link))
    assert missing == []


def test_the_list_of_pages_has_each_page_once():
    links = re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\) \|", (DOCS / "pages.md").read_text(), re.M)
    pages = {str(page.relative_to(DOCS)) for page in DOCS.rglob("*.md")} - {"index.md", "pages.md"}
    assert sorted(links) == sorted(pages)


GUIDE = re.findall(r"^\| \[[^\]]+\]\(guide/([\w-]+)\.md\) \|", (DOCS / "index.md").read_text(), re.M)


@pytest.mark.parametrize("name", sorted(str(p.relative_to(DOCS)) for p in DOCS.rglob("*.md")))
def test_the_links_and_anchors_resolve(name):
    for link in re.findall(r"\]\((?!https?://)([^)\s]+)\)", (DOCS / name).read_text()):
        path, _, anchor = link.partition("#")
        target = (DOCS / name).parent / path if path else DOCS / name
        assert target.exists(), link
        assert not anchor or anchor in slugs(target), link


def result(name):
    return json.loads((DOCS / "data" / f"{name}.json").read_text())


def test_the_result_table_comes_from_the_result_files():
    crowd, tags, speakers = result("crowd")["splits"]["test-clean"], result("tags")["classes"], result("speakers")["classes"]
    speech = result("public")["sets"]["commonvoice"]
    vote = speech["classes"]["ROVER"]

    def interval(d, low="low", high="high"):
        return f"{d['delta']:+.2f} [{d[low]:+.2f}, {d[high]:+.2f}]"

    expected = [
        ("ROVER", crowd["Random"]["mean_wer"], crowd["classes"]["ROVER"]["mean_wer"], "no interval"),
        ("LabelROVER", tags["best tagger"]["error"], tags["LabelROVER"]["error"], interval(tags["LabelROVER"]["against_single"])),
        ("DOVERLap", speakers["VB"]["error"], speakers["DOVERLap"]["error"], interval(speakers["DOVERLap"]["against_single"])),
        ("ROVER", speech["best_single"]["test_wer"], vote["test_wer"], interval(vote, "delta_low", "delta_high")),
    ]
    assert speakers["VB"]["error"] == min(speakers[name]["error"] for name in ("VB", "SC", "RPN"))
    text = (ROOT / "README.md").read_text()
    rows = re.findall(r"^\| .+? \| (?:English|Italian) \| ([\d.]+) % .+? \| ([\d.]+) % \| (.+?) \| \[`(\w+)`\]", text, re.M)
    assert rows == [(f"{alone:.2f}", f"{combined:.2f}", d, name) for name, alone, combined, d in expected]
    assert f"| {vote['k']} speech recognisers |" in text and f"Only the comparison of the {vote['k']} speech recognisers was planned" in text
    assert f"| Part-of-speech tags of {len(result('tags')['systems'])} taggers |" in text
    outputs = [name for name in result("speakers")["published"] if name != "DOVERLap"]
    assert f"| Who spoke when in {result('speakers')['groups']} meetings, {len(outputs)} systems |" in text
    dover = interval(speakers["DOVER"]["against_single"]).split(" ", 1)
    assert f"best system: {speakers['DOVER']['error']:.2f} %, a difference of {dover[0]} points {dover[1]}" in text


def test_the_family_page_has_each_class_once():
    text = (DOCS / "variants.md").read_text()
    rows = re.findall(r"^\| \[`(\w+)`\]\(algorithms/(\w+)\.md\) \|", text, re.M)
    assert all(name == page for name, page in rows)
    assert sorted(name for name, _ in rows) == sorted(pyrover.catalogue())
    original = sum(entry.source == "original" for entry in pyrover.catalogue().values())
    assert f"pyrover has {len(rows)} classes: {len(rows) - original} from published methods and programs, and {original} of its own" in (
        ROOT / "README.md").read_text()


def test_the_numbers_of_the_figure_text_come_from_the_result_file():
    alt = re.search(r"!\[([^\]]+)\]\(img/benchmark\.png\)", (DOCS / "benchmark.md").read_text())[1]
    titles = {
        "commonvoice": "Common Voice", "fleurs": "FLEURS", "minds14": "MINDS-14",
        "mls": "MLS", "mtedx": "mTEDx", "voxpopuli": "VoxPopuli",
    }
    shown = {title: re.search(rf"{title}[^\d-]*(-?[\d.]*\d)", alt)[1] for title in titles.values()}
    sets = result("public")["sets"]
    assert shown == {titles[key]: f"{s['classes']['ROVER']['delta']:.2f}" for key, s in sets.items()}


def test_the_claims_of_the_start_table_hold_in_the_result_files():
    rows = {row[1]: row[0] for row in re.finditer(r"^\| .+? \| \[`(\w+)`\].*$", (DOCS / "choose.md").read_text(), re.M)}
    sets = result("public")["sets"]
    assert "all six sets" in rows["ROVER"] and len(sets) == 6
    for name in sets["commonvoice"]["classes"].keys() - {"ROVER"}:
        assert any(s["classes"][name]["against_rover"]["delta"] >= 0 for s in sets.values()), name
    cells = [cell for scenario in result("shared")["scenarios"].values() for cell in scenario.values()]
    assert re.search(r"all (\d+)", rows["MaxConfidenceROVER"])[1] == str(len(cells))
    assert all(cell["classes"]["MaxConfidenceROVER"]["vs_rover"]["high"] < 0 for cell in cells)


@pytest.mark.parametrize("page", ["docs/guide/files.md", "docs/guide/measuring.md", "docs/measure.md", "docs/tune.md"])
def test_the_commands_of_a_page_run_as_written(page, tmp_path):
    fences = re.findall(r"^```(\w+)\n(.*?)^```", (ROOT / page).read_text(), re.M | re.S)
    examples = [
        (code, after) for (language, code), after in zip(fences, [*fences[1:], ("", "")])
        if language == "bash" and re.search(r"^(pyrover|python) ", code, re.M)
    ]
    assert examples
    shutil.copy(DOCS / "guide" / "example.py", tmp_path)
    if page == "docs/guide/measuring.md":  # the reader has the files from the page before
        subprocess.run([sys.executable, "example.py"], cwd=tmp_path, check=True, capture_output=True)
    for commands, (language, shown) in examples:
        assert language == "text", f"no output after {commands!r}"
        script = f'pyrover() {{ "{sys.executable}" -m pyrover "$@"; }}\npython() {{ "{sys.executable}" "$@"; }}\n{commands}'
        run = subprocess.run(["bash", "-ec", script], cwd=tmp_path, capture_output=True, text=True)
        assert (run.returncode, run.stdout) == (0, shown), run.stderr


def test_the_footers_chain_the_pages_in_the_order_of_the_list():
    links = {}
    for page in DOCS.rglob("*.md"):
        footer = page.read_text().rstrip("\n").split("\n")[-1]
        for text, target in re.findall(r"\[(←[^\]]*|[^\]]*→)\]\(([^)]+)\)", footer):
            links[page, "prev" if text.startswith("←") else "next"] = (page.parent / target.split("#")[0]).resolve()
    after = {page: target for (page, way), target in links.items() if way == "next"}
    before = {page: target for (page, way), target in links.items() if way == "prev" and target != DOCS / "index.md"}
    assert {target: page for page, target in after.items()} == before
    rows = [DOCS / t for t in re.findall(r"^\| \[[^\]]*\]\(([\w/-]+\.md)\)", (DOCS / "pages.md").read_text(), re.M)]
    chained = []
    for first in (DOCS / "guide/getting-started.md", DOCS / "algorithms/ROVER.md"):
        chain = [first]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        assert [p for p in chain if p in rows] == [p for p in rows if p in chain]
        chained += chain
    assert sorted(chained) == sorted(p for p in DOCS.rglob("*.md") if p != DOCS / "index.md")


@pytest.mark.parametrize("page", sorted(str(p.relative_to(DOCS)) for p in DOCS.rglob("*.md")))
def test_each_page_starts_with_plain_words(page):
    paragraphs = (DOCS / page).read_text().split("\n\n")
    assert paragraphs[1].startswith("**In short.** ")
    assert sum(p.startswith("**In short.** ") for p in paragraphs) == 1


def test_the_index_has_the_guide_in_the_order_of_the_footers():
    rows = re.findall(r"^\| \[[^\]]+\]\(guide/([\w-]+)\.md\) \|", (DOCS / "pages.md").read_text(), re.M)
    assert GUIDE == rows
    assert set(GUIDE) == {p.stem for p in (DOCS / "guide").glob("*.md")}


@pytest.mark.parametrize("name", GUIDE)
def test_a_page_of_the_guide_is_short_and_leads_to_the_next_one(name):
    text = (DOCS / "guide" / f"{name}.md").read_text()
    prose = re.sub(r"^```.*?^```|<!--.*?-->", "", text, flags=re.M | re.S)
    assert len(prose.split()) < 600
    paragraphs = [p for p in prose.split("\n\n") if not p.startswith(("|", "-", "1."))]
    assert max(len(p.split()) for p in paragraphs) <= 60
    if name != GUIDE[-1]:
        following = GUIDE[GUIDE.index(name) + 1]
        assert f"]({following}.md)" in text.split("**Next:**")[1].split("---")[0]


@pytest.mark.parametrize("name", sorted(pyrover.catalogue()))
def test_the_page_of_a_class_links_the_guide(name):
    assert "](../guide/" in (DOCS / f"algorithms/{name}.md").read_text().split("## Example")[0]


@pytest.mark.parametrize("path", sorted(DOCS.rglob("*.md")), ids=lambda p: str(p.relative_to(DOCS)))
def test_a_page_has_no_wall_of_text(path):
    """At most 60 words in a paragraph and 45 in a list item. Tables, code and quotes of a source are free."""
    text = re.sub(r"^```.*?^```|<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    for block in text.split("\n\n"):
        for part in re.split(r"\n(?=\s*(?:-|\d+\.) )", block.strip()):
            item = re.match(r"\s*(?:-|\d+\.) ", part)
            own = re.sub(r'^(\s*(?:-|\d+\.) )"[^"]*"', r"\1", part)  # an item that starts with a quote: the words after it
            words = len(re.sub(r"\]\([^)]*\)", "]", own).split())
            quote = part.startswith((">", "|"))
            assert quote or words <= (45 if item else 60), f"{words} words: {part[:80]}"
