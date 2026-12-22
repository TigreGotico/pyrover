"""Plot the aligner comparison from docs/data/alignment-compared.json.

Run: python docs/img/plot_alignment_compared.py
The script writes docs/img/alignment-compared.json and docs/img/alignment-compared.png. The PNG needs matplotlib.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from plot_style import save

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from report_alignment_compared import DATA, difference  # noqa: E402

LABELS = {"iterative": "Iterative", "star": "Star", "poa": "POA, heaviest link", "poa_vote": "POA, plain vote"}


def load() -> dict:
    """channel -> aligner -> [difference, low, high]"""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    return {channel: {name: list(difference(row, name)) for name in LABELS} for channel, row in data.items()}


def draw(fig, theme, data) -> None:
    axes = fig.subplots(1, len(data), sharey=True)
    for ax, (channel, rows) in zip(axes, data.items()):
        ax.axvline(0, color=theme["muted"], linewidth=1)
        for y, (name, (delta, low, high)) in enumerate(rows.items()):
            color = theme["series"][1 if name == "poa" else 0]
            ax.plot([low, high], [y, y], color=color)
            ax.plot(delta, y, "o", color=color)
        ax.set_title(channel.capitalize())
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.set_ylim(len(LABELS) - 0.5, -0.5)
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("WER minus WER of progressive ROVER (points, 95 % interval). Each panel has its own scale.", fontsize=9)


if __name__ == "__main__":
    save(str(ROOT / "docs" / "img" / "alignment-compared"), draw, load(), width=10.0, height=2.8)
