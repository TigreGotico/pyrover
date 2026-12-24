from __future__ import annotations

import re
from pathlib import Path

from helpers import slugs

ROOT = Path(__file__).parent.parent
BLOB = "https://github.com/TigreGotico/pyrover/blob/dev/"


def test_readme_links_work_outside_the_repository():
    """PyPI shows the README without the repository, so a relative link is dead there."""
    links = re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert links
    assert [link for link in links if not link.startswith("https://")] == []
    for link in links:
        if link.startswith(BLOB):
            path, _, anchor = link.removeprefix(BLOB).partition("#")
            assert (ROOT / path).exists(), link
            assert not anchor or anchor in slugs(ROOT / path), link
