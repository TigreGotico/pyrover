"""Sequence combination by alignment and voting."""
from __future__ import annotations

from pyrover.align import PREFER, ProgressiveAligner, Step, align
from pyrover.costs import Cost, ZeroOne
from pyrover.metrics import EditCounts, edit_counts, wer
from pyrover.network import Network, Slot, Span, default_key
from pyrover.tokens import Hypothesis, Token
from pyrover.version import VERSION_STR as __version__

__all__ = [
    "PREFER",
    "Cost",
    "EditCounts",
    "Hypothesis",
    "Network",
    "ProgressiveAligner",
    "Slot",
    "Span",
    "Step",
    "Token",
    "ZeroOne",
    "__version__",
    "align",
    "default_key",
    "edit_counts",
    "wer",
]
