from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
BLOB = "https://github.com/TigreGotico/pyrover/blob/dev/"


def test_readme_links_work_outside_the_repository():
    """PyPI shows the README without the repository, so a relative link is dead there."""
    links = re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert links
    assert [link for link in links if not link.startswith("https://")] == []
    assert [link for link in links if link.startswith(BLOB) and not (ROOT / link.removeprefix(BLOB)).exists()] == []
