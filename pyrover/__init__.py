"""Sequence combination by alignment and voting."""
from __future__ import annotations

from pyrover.algorithms import catalogue
from pyrover.align import IterativeAligner, PositionalAligner, ProgressiveAligner, StarAligner, TreeAligner
from pyrover.bootstrap import paired_bootstrap
from pyrover.calibrate import Calibrate
from pyrover.chars import CharROVER, ISRIVote, TwoLevelROVER
from pyrover.cn import ConfusionNetwork, ConfusionNetworkCombination, MaxPosteriorCombination
from pyrover.costs import CharCost, DistanceCost, TimeCost, ZeroOne
from pyrover.crowdkit import CrowdKitROVER
from pyrover.dawid_skene import DawidSkeneROVER
from pyrover.frames import FrameROVER
from pyrover.gaps import MemberGaps
from pyrover.intervals import (
    DOVER, DOVERLap, GlobalMappingDOVER, Interval, IntervalVote, Labelling, MultiAnchorDOVER,
)
from pyrover.irover import IROVER
from pyrover.labels import LabelROVER, PrecisionRecallROVER, TagPrecisionROVER, TotPrecisionROVER
from pyrover.lm import ArpaLM, LMNetworkROVER, LMROVER, LMSearchROVER
from pyrover.lvrover import LVROVER
from pyrover.mbr import MBRAligner, MBRDecoding
from pyrover.metrics import edit_counts, wer
from pyrover.mt import ConsensusMT, MultiSkeletonMT
from pyrover.naive_bayes import NaiveBayesROVER
from pyrover.nbest import NBestList, NBestROVER
from pyrover.oracle import OracleROVER
from pyrover.poa import POAROVER, POAligner
from pyrover.policies import Abstain, Arbitrate, Blend, Protect
from pyrover.reliability import AgreementROVER, BayesROVER, CATD, ClassAwareROVER, OneCoinROVER
from pyrover.result import Decision, Result
from pyrover.rover import (
    AcousticROVER, AvgConfidenceROVER, IterativeROVER, MaxConfidenceROVER, MinRiskROVER, PriorityROVER, ROVER,
    SCTKROVER, StarROVER, SystemWeightedConfidenceROVER, TimeROVER, WeightedROVER,
)
from pyrover.selection import (
    BAYCOM, CharVote, ConfidenceSelect, HRRASA, HybridSelect, MBRSelect, MajoritySelect, OracleSelect, RASA, Selection,
    SequenceMajorityVoting, SequenceMaximumSimilarity, WeightedAverageSelect, WeightedCharVote, WeightedSumSelect,
    WeightedWordVote,
)
from pyrover.settings import describe
from pyrover.splitmerge import SplitMergeROVER
from pyrover.stacked import MemoryBasedROVER, TagPairROVER, WPDVContextROVER, WPDVROVER, WPDVWordROVER
from pyrover.tokens import Hypothesis, Token
from pyrover.version import VERSION_STR as __version__

__all__ = [
    "Abstain",
    "AcousticROVER",
    "AgreementROVER",
    "Arbitrate",
    "ArpaLM",
    "AvgConfidenceROVER",
    "BAYCOM",
    "BayesROVER",
    "Blend",
    "CATD",
    "Calibrate",
    "CharCost",
    "CharROVER",
    "CharVote",
    "ClassAwareROVER",
    "ConfidenceSelect",
    "ConfusionNetwork",
    "ConfusionNetworkCombination",
    "ConsensusMT",
    "CrowdKitROVER",
    "DOVER",
    "DOVERLap",
    "DawidSkeneROVER",
    "Decision",
    "DistanceCost",
    "FrameROVER",
    "GlobalMappingDOVER",
    "HRRASA",
    "HybridSelect",
    "Hypothesis",
    "IROVER",
    "ISRIVote",
    "Interval",
    "IntervalVote",
    "IterativeAligner",
    "IterativeROVER",
    "LMNetworkROVER",
    "LMROVER",
    "LMSearchROVER",
    "LVROVER",
    "LabelROVER",
    "Labelling",
    "MBRAligner",
    "MBRDecoding",
    "MBRSelect",
    "MajoritySelect",
    "MaxConfidenceROVER",
    "MaxPosteriorCombination",
    "MemberGaps",
    "MemoryBasedROVER",
    "MinRiskROVER",
    "MultiAnchorDOVER",
    "MultiSkeletonMT",
    "NBestList",
    "NBestROVER",
    "NaiveBayesROVER",
    "OneCoinROVER",
    "OracleROVER",
    "OracleSelect",
    "POAROVER",
    "POAligner",
    "PositionalAligner",
    "PrecisionRecallROVER",
    "PriorityROVER",
    "ProgressiveAligner",
    "Protect",
    "RASA",
    "ROVER",
    "Result",
    "SCTKROVER",
    "Selection",
    "SequenceMajorityVoting",
    "SequenceMaximumSimilarity",
    "SplitMergeROVER",
    "StarAligner",
    "StarROVER",
    "SystemWeightedConfidenceROVER",
    "TagPairROVER",
    "TagPrecisionROVER",
    "TimeCost",
    "TimeROVER",
    "Token",
    "TotPrecisionROVER",
    "TreeAligner",
    "TwoLevelROVER",
    "WPDVContextROVER",
    "WPDVROVER",
    "WPDVWordROVER",
    "WeightedAverageSelect",
    "WeightedCharVote",
    "WeightedROVER",
    "WeightedSumSelect",
    "WeightedWordVote",
    "ZeroOne",
    "__version__",
    "catalogue",
    "describe",
    "edit_counts",
    "paired_bootstrap",
    "wer",
]
