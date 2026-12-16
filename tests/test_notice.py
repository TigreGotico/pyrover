from __future__ import annotations

from pathlib import Path


def test_notice_names_crowd_kit():
    text = (Path(__file__).parent.parent / "NOTICE").read_text()
    assert "Crowd-Kit" in text
    assert "Apache-2.0" in text
    assert "Copyright 2020 Crowd-Kit team authors" in text
