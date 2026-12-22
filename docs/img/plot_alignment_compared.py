"""Plot the aligner comparison from docs/data/alignment-compared.json and docs/data/alignment-public.json.

Run: python docs/img/plot_alignment_compared.py
The script writes a .json and a .png file for each of the two results. The PNG needs matplotlib.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from plot_style import save

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from report_alignment_compared import DATA, PUBLIC, difference  # noqa: E402
from report_public import NAMES  # noqa: E402

LABELS = {"iterative": "Iterative", "star": "Star", "poa": "POA, heaviest link", "poa_vote": "POA, plain vote"}
WEAK = ("mls", "mtedx")  # fewer than 10 speakers or talks: open circles


def load(path: Path) -> dict:
    """channel or set -> aligner -> [difference, low, high]"""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {channel: {name: list(difference(row, name)) for name in LABELS} for channel, row in data.items()}


def draw(fig, theme, data) -> None:
    axes = fig.subplots(1 if len(data) < 5 else 2, 4 if len(data) < 5 else 3, sharey=True)
    for ax, (channel, rows) in zip(axes.flat, data.items()):
        ax.axvline(0, color=theme["muted"], linewidth=1)
        for y, (name, (delta, low, high)) in enumerate(rows.items()):
            color = theme["series"][1 if name == "poa" else 0]
            ax.plot([low, high], [y, y], color=color)
            ax.plot(delta, y, "o", color=color, mfc="white" if channel in WEAK else color)
        ax.set_title(NAMES.get(channel, channel.capitalize()))
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.set_ylim(len(LABELS) - 0.5, -0.5)
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("WER minus WER of progressive ROVER (points, 95 % interval). Each panel has its own scale.", fontsize=9)


if __name__ == "__main__":
    save(str(ROOT / "docs" / "img" / "alignment-compared"), draw, load(DATA), width=10.0, height=2.8)
    save(str(ROOT / "docs" / "img" / "alignment-public"), draw, load(PUBLIC), width=10.0, height=5.0)
