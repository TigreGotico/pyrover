"""One table of the algorithm classes: the source, the family and the needs of each one."""
from __future__ import annotations

from dataclasses import dataclass

from pyrover.chars import CharROVER, ISRIVote, TwoLevelROVER
from pyrover.cn import ConfusionNetworkCombination, MaxPosteriorCombination
from pyrover.crowdkit import CrowdKitROVER
from pyrover.dawid_skene import DawidSkeneROVER
from pyrover.frames import FrameROVER
from pyrover.intervals import DOVER, DOVERLap, GlobalMappingDOVER, IntervalVote, MultiAnchorDOVER
from pyrover.irover import IROVER
from pyrover.labels import LabelROVER, PrecisionRecallROVER, TagPrecisionROVER, TotPrecisionROVER
from pyrover.lm import LMNetworkROVER, LMROVER, LMSearchROVER
from pyrover.lvrover import LVROVER
from pyrover.mbr import MBRDecoding
from pyrover.mt import ConsensusMT, MultiSkeletonMT
from pyrover.naive_bayes import NaiveBayesROVER
from pyrover.nbest import NBestROVER
from pyrover.oracle import OracleROVER
from pyrover.poa import POAROVER
from pyrover.reliability import CATD, AgreementROVER, BayesROVER, ClassAwareROVER, OneCoinROVER
from pyrover.rover import (
    ROVER,
    AcousticROVER,
    AvgConfidenceROVER,
    IterativeROVER,
    MaxConfidenceROVER,
    MinRiskROVER,
    PriorityROVER,
    SCTKROVER,
    StarROVER,
    SystemWeightedConfidenceROVER,
    TimeROVER,
    WeightedROVER,
)
from pyrover.selection import (
    BAYCOM,
    HRRASA,
    RASA,
    CharVote,
    ConfidenceSelect,
    HybridSelect,
    MajoritySelect,
    MBRSelect,
    OracleSelect,
    SequenceMajorityVoting,
    SequenceMaximumSimilarity,
    WeightedAverageSelect,
    WeightedCharVote,
    WeightedSumSelect,
    WeightedWordVote,
)
from pyrover.splitmerge import SplitMergeROVER
from pyrover.stacked import MemoryBasedROVER, TagPairROVER, WPDVContextROVER, WPDVROVER, WPDVWordROVER

__all__ = ["Algorithm", "FAMILIES", "NEEDS", "catalogue"]

FAMILIES = {
    "vote": "Vote on words",
    "alignment": "Vote on another alignment",
    "confidence": "Vote with confidences, scores or time frames",
    "network": "Networks, N-best lists and language models",
    "learned": "Learn how good each source is",
    "labels": "Label sequences",
    "characters": "Characters",
    "translation": "Translations",
    "selection": "Choose one whole source",
    "intervals": "Labelled intervals",
}

# `weights`, `system_weights`, `classes`, `lm`, `embed` and `scorer` are arguments of the constructor. `reference` is one of
# `combine`, and `words` is one of `fit` and of `combine`.
NEEDS = {
    "confidences": "a confidence on each token",
    "times": "a start and an end on each token",
    "nbest": "N-best lists as sources",
    "intervals": "labelled intervals as sources",
    "weights": "one weight for each source",
    "system_weights": "the system weights, alpha and null_conf",
    "classes": "a definition of the token classes",
    "lm": "a language model",
    "embed": "an embedding function",
    "scorer": "a function that scores the candidates",
    "fit": "a fit on items with references",
    "fit-unlabelled": "a fit on items without references",
    "reference": "the reference of each item",
    "words": "the words of each item, one for each label",
}


@dataclass(frozen=True)
class Algorithm:
    """One algorithm class. `source` is a key of docs/sources.md, `family` a key of `FAMILIES`, `summary` plain text.

    `needs` holds the keys of `NEEDS` that the class cannot work without. A value that a fit learns can also be an argument.
    `takes_weights` tells whether `combine` takes `weights`, and `writes_ctm` whether a CTM file can hold the output."""

    cls: type
    source: str
    family: str
    summary: str
    needs: frozenset[str] = frozenset()
    takes_weights: bool = True
    writes_ctm: bool = True


_TABLE = (
    Algorithm(ROVER, "fiscus1997", "vote", "The frequency vote: the base class and its parameters"),
    Algorithm(SCTKROVER, "sctk_rover", "vote", "The methods of the SCTK rover program"),
    Algorithm(WeightedROVER, "matusov2006", "vote", "The frequency vote with source weights", frozenset({"weights"})),
    Algorithm(MinRiskROVER, "original", "vote", "The candidate with the lowest expected edit distance to the others"),
    Algorithm(CrowdKitROVER, "pavlichenko2021", "vote", "The ROVER of Crowd-Kit, with weights and minimum risk"),
    Algorithm(SplitMergeROVER, "original", "vote", "The Crowd-Kit vote with a repair of split and merged words"),
    Algorithm(LVROVER, "stuner2017", "vote", "A vote on the token count, positional alignment and a vote with a lexicon check"),

    Algorithm(StarROVER, "shamir_lec05", "alignment", "Centre-star alignment: each source is aligned to the most central source"),
    Algorithm(IterativeROVER, "barton1987", "alignment", "A base alignment, refined by the realignment of each source with the others"),
    Algorithm(POAROVER, "lee2002", "alignment", "Partial order alignment and the heaviest-link consensus path"),
    Algorithm(TimeROVER, "sctk_time_distance", "alignment", "Alignment by word times, as in rover -T", frozenset({"times"})),

    Algorithm(AvgConfidenceROVER, "fiscus1997", "confidence", "Vote share and average confidence", frozenset({"confidences"})),
    Algorithm(MaxConfidenceROVER, "fiscus1997", "confidence", "Vote share and maximum confidence", frozenset({"confidences"})),
    Algorithm(
        SystemWeightedConfidenceROVER, "hoffmeister2006", "confidence", "Vote share and confidences with one weight for each system",
        frozenset({"confidences", "system_weights"}),
    ),
    Algorithm(
        PriorityROVER, "kheang2015", "confidence",
        "The word that the best sources agree on. In the other slots, the vote share and one confidence for each source",
    ),
    Algorithm(
        FrameROVER, "hoffmeister2006", "confidence",
        "No alignment: the cheapest path through the timed words of all sources, by the vote in each time frame", frozenset({"times"}),
    ),
    Algorithm(
        AcousticROVER, "original", "confidence",
        "Vote share and an outside score of each candidate, such as a forced-alignment likelihood", frozenset({"scorer"}),
    ),

    Algorithm(
        ConfusionNetworkCombination, "hoffmeister2006", "network", "Alignment of confusion networks and a vote on the summed posteriors",
    ),
    Algorithm(
        MaxPosteriorCombination, "original", "network", "Alignment of confusion networks. The word with the largest single posterior wins",
    ),
    Algorithm(NBestROVER, "stolcke2000", "network", "All hypotheses of N-best lists vote, with posterior weights", frozenset({"nbest"})),
    Algorithm(
        MBRDecoding, "xu2011", "network",
        "A loop of alignment and vote that lowers the expected edit distance to the sources. The output can be in no source",
    ),
    Algorithm(LMROVER, "schwenk2000", "network", "An n-gram model chooses among the tied words, and the ARPA format", frozenset({"lm"})),
    Algorithm(
        LMNetworkROVER, "schwenk2000", "network",
        "An n-gram model chooses on the whole network. The vote counts only break its ties", frozenset({"lm"}),
    ),
    Algorithm(LMSearchROVER, "original", "network", "The votes and an n-gram model score each path together", frozenset({"lm"})),
    Algorithm(
        OracleROVER, "sctk_rover", "network", "The path through the network with the fewest errors against a reference: a bound",
        frozenset({"reference"}),
    ),

    Algorithm(
        BayesROVER, "original", "learned", "One accuracy for each source, counted on a development set with references",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        ClassAwareROVER, "original", "learned", "One accuracy for each source and class of word, counted on a development set",
        frozenset({"classes", "fit"}), takes_weights=False,
    ),
    Algorithm(
        NaiveBayesROVER, "boschetti2009", "learned",
        "The vote of Boschetti et al. for OCR: P(key of each source given the true key), counted on items with a reference",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        IROVER, "hillard2007", "learned", "A classifier, trained against references, chooses the candidate of each slot", frozenset({"fit"}),
    ),
    Algorithm(
        AgreementROVER, "original", "learned", "Accuracies counted against the consensus of the sources, with no references",
        frozenset({"fit-unlabelled"}), takes_weights=False,
    ),
    Algorithm(
        OneCoinROVER, "zhang2016", "learned",
        "One accuracy for each source, learned by EM with no references, and its limit with sources that share errors",
        frozenset({"fit-unlabelled"}), takes_weights=False,
    ),
    Algorithm(
        DawidSkeneROVER, "dawid1979", "learned",
        "One full table of error rates for each source, learned by EM with no references, for a small set of labels",
        frozenset({"fit-unlabelled"}), takes_weights=False,
    ),
    Algorithm(
        CATD, "li2014", "learned",
        "Source weights from the errors of each source and from its number of answers, learned with no references",
        frozenset({"fit-unlabelled"}), takes_weights=False,
    ),

    Algorithm(LabelROVER, "vanhalteren2001", "labels", "Majority vote of aligned label sequences", takes_weights=False),
    Algorithm(
        TotPrecisionROVER, "vanhalteren2001", "labels", "Each source votes with its accuracy", frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        TagPrecisionROVER, "vanhalteren2001", "labels", "Each source votes with its precision on the tag that it proposes",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        PrecisionRecallROVER, "vanhalteren2001", "labels",
        "The precision for the proposed tag, and 1 minus the recall for each other candidate", frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        TagPairROVER, "vanhalteren2001", "labels",
        "Each pair of sources votes with the probability of each tag given the two tags. A tag that no source proposed can win",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        WPDVROVER, "vanhalteren2001", "labels",
        "The probability of each tag given each subset of the source tags, weighted by the size of the subset",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        WPDVWordROVER, "vanhalteren2001", "labels", "The vote of WPDVROVER with the word as one more feature",
        frozenset({"fit", "words"}), takes_weights=False,
    ),
    Algorithm(
        WPDVContextROVER, "vanhalteren2001", "labels",
        "The vote of WPDVROVER with the tags of the previous and of the next token as two more features",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        MemoryBasedROVER, "vanhalteren2001", "labels",
        "The most frequent reference tag of the training tokens whose source tags are the most like those of the token",
        frozenset({"fit"}), takes_weights=False,
    ),

    # The space between two words is a token of the first two, and a CTM word holds no white space.
    Algorithm(CharROVER, "wemhoener2013", "characters", "ROVER on characters, for OCR text", writes_ctm=False),
    Algorithm(ISRIVote, "rice1996", "characters", "The region vote of the ISRI vote program on characters", writes_ctm=False),
    Algorithm(
        CharVote, "preiss2022", "characters", "A vote on each character position, with no alignment", takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        WeightedCharVote, "preiss2022", "characters", "The vote on each character position, with points from a ranking of the sources",
        frozenset({"fit"}), takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        TwoLevelROVER, "correia2022", "characters",
        "A word vote, then a character vote in each slot that the word vote leaves open. The paper aligns to the right; the default alignment is original to pyrover",
    ),

    Algorithm(ConsensusMT, "rosti2007", "translation", "Translations reordered to a skeleton, then aligned and voted"),
    Algorithm(
        MultiSkeletonMT, "matusov2006", "translation",
        "Every translation is the skeleton once, and the consensus closest to the sources wins",
    ),

    Algorithm(MajoritySelect, "wang2022", "selection", "The answer that most sources give", takes_weights=False),
    Algorithm(WeightedSumSelect, "wang2022", "selection", "The answer with the largest summed weight"),
    Algorithm(WeightedAverageSelect, "wang2022", "selection", "The answer with the largest mean weight"),
    Algorithm(MBRSelect, "xu2011", "selection", "The source with the lowest expected edit distance to all sources"),
    Algorithm(
        ConfidenceSelect, "preiss2022", "selection", "The source with the highest mean token confidence times weight", frozenset({"confidences"}),
    ),
    Algorithm(
        WeightedWordVote, "preiss2022", "selection", "The whole prediction with the most points, from a ranking of the sources",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        BAYCOM, "lecouteux2008", "selection",
        "Bayesian model combination: the answer with the best evidence from the accuracy and the confidence of its sources",
        frozenset({"fit"}), takes_weights=False,
    ),
    Algorithm(
        SequenceMajorityVoting, "li2019", "selection", "The source that is closest to the mean of all sources in an embedding space",
        frozenset({"embed"}),
    ),
    Algorithm(
        SequenceMaximumSimilarity, "li2019", "selection", "The source with the largest sum of similarities to the other sources",
        frozenset({"embed"}),
    ),
    Algorithm(
        RASA, "li2019", "selection",
        "The mean embedding weighted by the reliability of each source, learned from many items with no references",
        frozenset({"embed", "fit-unlabelled"}), takes_weights=False,
    ),
    Algorithm(
        HRRASA, "li2020", "selection",
        "RASA with one more reliability for each answer, from its similarity to the other answers of the item",
        frozenset({"embed", "fit-unlabelled"}), takes_weights=False,
    ),
    Algorithm(HybridSelect, "original", "selection", "The vote of a ROVER when the sources agree, else a choice"),
    Algorithm(
        OracleSelect, "matusov2006", "selection", "The source with the fewest errors against a reference: a bound", frozenset({"reference"}),
    ),

    Algorithm(
        IntervalVote, "stolcke2019", "intervals", "A vote on labelled intervals of a continuous axis, with labels in one space",
        frozenset({"intervals"}), takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        DOVER, "stolcke2019", "intervals", "The interval vote after a mapping of anonymous labels, as in speaker diarization",
        frozenset({"intervals"}), takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        MultiAnchorDOVER, "stolcke2019", "intervals", "DOVER with each source once as the anchor, then DOVER on the outputs",
        frozenset({"intervals"}), takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        GlobalMappingDOVER, "raj2021", "intervals", "DOVER with the label mapping of DOVERLap: all sources at once",
        frozenset({"intervals"}), takes_weights=False, writes_ctm=False,
    ),
    Algorithm(
        DOVERLap, "raj2021", "intervals", "The mapping of all sources at once, and a vote that keeps several labels in one region",
        frozenset({"intervals"}), takes_weights=False, writes_ctm=False,
    ),
)


def catalogue() -> dict[str, Algorithm]:
    """Class name -> its row of the table, one family after the other."""
    return {algorithm.cls.__name__: algorithm for algorithm in _TABLE}
