"""Sequence combination by alignment and voting."""
from __future__ import annotations

from pyrover.align import PREFER, PositionalAligner, ProgressiveAligner, Step, align
from pyrover.bootstrap import (
    PairedInterval,
    WERInterval,
    bootstrap_wer,
    interval,
    mean_and_se,
    paired_bootstrap,
    segment_counts,
)
from pyrover.calibrate import Calibrate, HistogramBinning, PlattScaling, ece, nce, word_labels
from pyrover.cn import Bin, BinCost, ConfusionNetwork, ConfusionNetworkCombination, PosteriorVoter
from pyrover.compat import CrowdKitROVER
from pyrover.costs import CharCost, Cost, TimeCost, ZeroOne
from pyrover.gaps import MemberGaps
from pyrover.intervals import (
    DOVER,
    Interval,
    IntervalErrors,
    IntervalResult,
    IntervalVote,
    Labelling,
    RegionVote,
    interval_error,
    regions,
)
from pyrover.io import (
    cut,
    join_segments,
    read_ctm,
    read_rttm,
    read_segments,
    read_vosk,
    read_words,
    union_segments,
    write_ctm,
    write_rttm,
)
from pyrover.irover import IROVER, LogisticRegression
from pyrover.lm import LM, ArpaLM, LMROVER
from pyrover.lvrover import LVROVER
from pyrover.metrics import (
    ClassCounts,
    EditCounts,
    OracleResult,
    alignment,
    class_counts,
    edit_counts,
    oracle_wer,
    wer,
)
from pyrover.oracle import OracleROVER
from pyrover.nbest import NBestList, NBestROVER
from pyrover.network import Network, Slot, Span, default_key
from pyrover.policies import Abstain, Blend, Protect
from pyrover.reliability import BayesROVER, DawidSkeneROVER, ReliabilityVoter
from pyrover.result import Decision, Result
from pyrover.rover import (
    ROVER,
    SCTKROVER,
    AvgConfidenceROVER,
    MaxConfidenceROVER,
    MinRiskROVER,
    TimeROVER,
    WeightedROVER,
)
from pyrover.selection import (
    ConfidenceSelect,
    EmbeddingSelect,
    HybridSelect,
    MajoritySelect,
    MBRSelect,
    OracleSelect,
    Select,
    Selection,
)
from pyrover.settings import describe
from pyrover.splitmerge import JoinSplits, SplitMergeCost, SplitMergeROVER
from pyrover.tokens import Hypothesis, Token
from pyrover.voting import (
    Candidate,
    ConfidenceVoter,
    FrequencyVoter,
    MinRiskVoter,
    Voter,
    build_candidates,
    rank,
)
from pyrover.version import VERSION_STR as __version__


def catalogue() -> dict[str, str]:
    """Algorithm class name -> source key in docs/sources.md."""
    return {
        "ROVER": "fiscus1997",
        "AvgConfidenceROVER": "fiscus1997",
        "MaxConfidenceROVER": "fiscus1997",
        "SCTKROVER": "sctk_rover",
        "OracleROVER": "sctk_rover",
        "TimeROVER": "sctk_time_distance",
        "WeightedROVER": "original",
        "MinRiskROVER": "original",
        "CrowdKitROVER": "pavlichenko2021",
        "SplitMergeROVER": "original",
        "LVROVER": "stuner2017",
        "ConfusionNetworkCombination": "hoffmeister2006",
        "NBestROVER": "stolcke2000",
        "LMROVER": "schwenk2000",
        "BayesROVER": "original",
        "DawidSkeneROVER": "zhang2016",
        "IROVER": "hillard2007",
        "MBRSelect": "xu2011",
        "ConfidenceSelect": "original",
        "MajoritySelect": "wang2022",
        "EmbeddingSelect": "li2019",
        "OracleSelect": "original",
        "HybridSelect": "original",
        "IntervalVote": "original",
        "DOVER": "stolcke2019",
    }


__all__ = [
    "Calibrate",
    "HistogramBinning",
    "PlattScaling",
    "ece",
    "nce",
    "word_labels",
    "Abstain",
    "ArpaLM",
    "BayesROVER",
    "DawidSkeneROVER",
    "IROVER",
    "LogisticRegression",
    "ReliabilityVoter",
    "Bin",
    "BinCost",
    "ConfusionNetwork",
    "ConfusionNetworkCombination",
    "PosteriorVoter",
    "Blend",
    "Protect",
    "PREFER",
    "ROVER",
    "SCTKROVER",
    "OracleROVER",
    "AvgConfidenceROVER",
    "Candidate",
    "ConfidenceSelect",
    "EmbeddingSelect",
    "HybridSelect",
    "MajoritySelect",
    "MBRSelect",
    "OracleSelect",
    "Select",
    "Selection",
    "CharCost",
    "ConfidenceVoter",
    "Cost",
    "CrowdKitROVER",
    "Decision",
    "LM",
    "LMROVER",
    "LVROVER",
    "PositionalAligner",
    "FrequencyVoter",
    "MaxConfidenceROVER",
    "MemberGaps",
    "MinRiskROVER",
    "MinRiskVoter",
    "NBestList",
    "NBestROVER",
    "TimeCost",
    "TimeROVER",
    "Result",
    "PairedInterval",
    "Voter",
    "WERInterval",
    "WeightedROVER",
    "bootstrap_wer",
    "build_candidates",
    "cut",
    "join_segments",
    "read_segments",
    "read_vosk",
    "read_words",
    "union_segments",
    "catalogue",
    "rank",
    "ClassCounts",
    "EditCounts",
    "OracleResult",
    "Hypothesis",
    "JoinSplits",
    "Network",
    "ProgressiveAligner",
    "Slot",
    "SplitMergeCost",
    "SplitMergeROVER",
    "Span",
    "Step",
    "Token",
    "ZeroOne",
    "__version__",
    "align",
    "alignment",
    "class_counts",
    "default_key",
    "describe",
    "edit_counts",
    "interval",
    "mean_and_se",
    "oracle_wer",
    "paired_bootstrap",
    "read_ctm",
    "segment_counts",
    "write_ctm",
    "wer",
    "DOVER",
    "Interval",
    "IntervalErrors",
    "IntervalResult",
    "IntervalVote",
    "Labelling",
    "RegionVote",
    "interval_error",
    "read_rttm",
    "regions",
    "write_rttm",
]
