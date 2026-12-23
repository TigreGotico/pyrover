"""bench/dover.py takes its command line before it starts a study."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_help_prints_the_usage_and_starts_nothing():
    done = subprocess.run([sys.executable, str(ROOT / "bench" / "dover.py"), "--help"],
                          capture_output=True, text=True, timeout=60, check=True)
    assert done.stdout.startswith("usage: dover.py")
    assert "## DOVER" not in done.stdout
