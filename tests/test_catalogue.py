from __future__ import annotations

from pathlib import Path

import pyrover

ROOT = Path(__file__).resolve().parent.parent

EXPECTED = {
    "ROVER": "fiscus1997",
    "AvgConfidenceROVER": "fiscus1997",
    "MaxConfidenceROVER": "fiscus1997",
    "SystemWeightedConfidenceROVER": "hoffmeister2006",
    "SCTKROVER": "sctk_rover",
    "OracleROVER": "sctk_rover",
    "TimeROVER": "sctk_time_distance",
    "WeightedROVER": "original",
    "StarROVER": "shamir_lec05",
    "IterativeROVER": "barton1987",
    "POAROVER": "lee2002",
    "MinRiskROVER": "original",
    "CrowdKitROVER": "pavlichenko2021",
    "SplitMergeROVER": "original",
    "LVROVER": "stuner2017",
    "ConfusionNetworkCombination": "hoffmeister2006",
    "FrameROVER": "hoffmeister2006",
    "NBestROVER": "stolcke2000",
    "LMROVER": "schwenk2000",
    "LMNetworkROVER": "schwenk2000",
    "LMSearchROVER": "original",
    "BayesROVER": "original",
    "AgreementROVER": "original",
    "ClassAwareROVER": "original",
    "NaiveBayesROVER": "boschetti2009",
    "DawidSkeneROVER": "zhang2016",
    "IROVER": "hillard2007",
    "LabelROVER": "vanhalteren2001",
    "TotPrecisionROVER": "vanhalteren2001",
    "TagPrecisionROVER": "vanhalteren2001",
    "PrecisionRecallROVER": "vanhalteren2001",
    "TagPairROVER": "vanhalteren2001",
    "WPDVROVER": "vanhalteren2001",
    "CharROVER": "wemhoener2013",
    "ISRIVote": "rice1996",
    "TwoLevelROVER": "correia2022",
    "ConsensusMT": "rosti2007",
    "MultiSkeletonMT": "matusov2006",
    "MBRSelect": "xu2011",
    "ConfidenceSelect": "original",
    "MajoritySelect": "wang2022",
    "WeightedWordVote": "preiss2022",
    "SequenceMajorityVoting": "li2019",
    "SequenceMaximumSimilarity": "li2019",
    "RASA": "li2019",
    "OracleSelect": "original",
    "HybridSelect": "original",
    "IntervalVote": "original",
    "DOVER": "stolcke2019",
    "DOVERLap": "raj2021",
    "AcousticROVER": "original",
}


def source_keys():
    keys = set()
    for line in (ROOT / "docs" / "sources.md").read_text().splitlines():
        cell = line.split("|")[1].strip() if line.startswith("|") else ""
        if cell.startswith("`") and cell.endswith("`"):
            keys.add(cell.strip("`"))
    return keys


def test_catalogue_values_and_order():
    assert pyrover.catalogue() == EXPECTED
    assert list(pyrover.catalogue()) == list(EXPECTED)


def test_every_class_is_exported_and_a_rover_a_select_or_an_interval_vote():
    for name in pyrover.catalogue():
        assert issubclass(getattr(pyrover, name), (pyrover.ROVER, pyrover.Select, pyrover.IntervalVote, pyrover.DOVER, pyrover.DOVERLap))
        assert name in pyrover.__all__


def test_every_source_key_is_in_the_sources_table():
    keys = source_keys()
    assert "fiscus1997" in keys and "original" in keys
    for name, key in pyrover.catalogue().items():
        assert key in keys, (name, key)


def test_every_class_has_a_docs_page_in_the_index():
    index = (ROOT / "docs" / "index.md").read_text()
    for name in pyrover.catalogue():
        page = ROOT / "docs" / "algorithms" / f"{name}.md"
        assert page.is_file(), page
        assert f"algorithms/{name}.md" in index
