"""Tests of bench/ties.py, bench/report_ties.py and the section "Ties" of docs/order.md."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from pyrover import ROVER

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ties = load_script("ties")
report_ties = load_script("report_ties")
DATA = json.loads((ROOT / "docs" / "data" / "ties.json").read_text())
PAGE = (ROOT / "docs" / "order.md").read_text()
SECTION = PAGE[PAGE.index("\n## Ties\n"): PAGE.index("\n## Example\n")]

# Slot 3 holds a, b and c with one supporter each, so they tie in score and weight. Slot 2 holds x once and
# y twice. Edit distances: 0-1 is 2, 0-2 is 2, 1-2 is 1, so the sums are 4, 3 and 3. The centroid order is
# 1, 2, 0 (equal sums go to the rest of the canonical chain, then to the caller order). The earliest supporter
# is source 0 in the given order, source 1 in the centroid order, source 2 in the reverse order.
SOURCES = ["w x a", "w y b", "w y c"]


def test_given_order_gives_the_tie_to_the_first_source():
    assert ROVER()(SOURCES) == "w y a"


def test_centroid_order_gives_the_tie_to_the_source_with_the_smallest_distance():
    assert ROVER(order="centroid")(SOURCES) == "w y b"


def test_rank_weights_give_the_tie_to_the_best_source_in_any_order():
    weights = [1 - 1e-6 * i for i in range(3)]
    assert ROVER(order="centroid", weights=weights)(SOURCES) == "w y a"
    assert ROVER(order="given", weights=weights)(SOURCES) == "w y a"


def test_variants_of_the_study():
    assert ties.VARIANTS == ("best_first", "worst_first", "centroid", "centroid_weighted")
    assert ties.arrange("worst_first", SOURCES) == SOURCES[::-1]
    for v in ("best_first", "centroid", "centroid_weighted"):
        assert ties.arrange(v, SOURCES) == SOURCES
    assert ties.make_rover("centroid_weighted", 3).weights == pytest.approx([1.0, 0.999999, 0.999998], abs=1e-12)
    assert ties.make_rover("centroid_weighted", 3).aligner.order == "centroid"
    assert ties.make_rover("best_first", 3).weights is None
    assert ties.make_rover("worst_first", 3).aligner.order == "given"


def test_vote_counts():
    # Reference "w y a": one tie slot of 3 candidates, one slot "x" against "y" (2 candidates, no tie).
    n, errors, slots, tied = ties.vote("best_first", SOURCES, "w y a")
    assert (n, errors, slots, tied) == (3, 0, 2, 1)
    n, errors, slots, tied = ties.vote("worst_first", SOURCES, "w y a")
    assert (n, errors, slots, tied) == (3, 1, 2, 1)  # worst first: c wins the tie
    n, errors, slots, tied = ties.vote("centroid", SOURCES, "w y a")
    assert (n, errors, slots, tied) == (3, 1, 2, 1)  # b wins the tie
    n, errors, slots, tied = ties.vote("centroid_weighted", SOURCES, "w y a")
    assert (n, errors, slots, tied) == (3, 0, 2, 0)  # the weights break the tie in the score


def test_the_comparisons_are_against_best_first():
    assert ties.COMPARISONS == {"worst_first": "best_first", "centroid": "best_first", "centroid_weighted": "best_first"}
    assert (ties.B, ties.ALPHA, ties.SEED, ties.FIXED_K, ties.EPSILON) == (10000, 0.025, 0, (3, 5), 1e-6)


def test_the_json_design():
    assert (DATA["B"], DATA["alpha"], DATA["seed"]) == (10000, 0.025, 0)
    assert list(DATA["sets"]) == sorted(report_ties.NAMES)
    public = json.loads((ROOT / "docs" / "data" / "public.json").read_text())
    for s, v in DATA["sets"].items():
        k = public["sets"][s]["classes"]["ROVER"]["k"]
        assert v["k_rover"] == k
        assert sorted(map(int, v["by_k"])) == sorted({3, 5, k})
        for c in v["by_k"].values():
            assert set(c) == set(ties.VARIANTS)
            for var, x in c.items():
                assert x["wer"] == pytest.approx(100 * x["errors"] / v["test_words"])
                assert (var in ties.COMPARISONS) == ("against_best_first" in x)


def test_tables_are_in_the_page():
    for text in report_ties.tables(report_ties.load()).values():
        assert text in PAGE


def test_the_difference_marks_an_interval_without_zero():
    assert report_ties.difference({"delta": 0.5, "delta_low": 0.1, "delta_high": 0.9}) == "**+0.50 [+0.10, +0.90]**"
    assert report_ties.difference({"delta": -0.5, "delta_low": -0.9, "delta_high": -0.1}) == "**-0.50 [-0.90, -0.10]**"
    assert report_ties.difference({"delta": 0.5, "delta_low": -0.1, "delta_high": 0.9}) == "+0.50 [-0.10, +0.90]"


def rows():
    return [c for v in DATA["sets"].values() for c in v["by_k"].values()]


def test_the_numbers_in_the_text_come_from_the_json():
    share = [100 * c["best_first"]["ties"] / c["best_first"]["slots"] for c in rows()]
    assert f"are {min(share):.1f} % to {max(share):.1f} % of the slots" in SECTION
    k3 = [100 * v["by_k"]["3"]["best_first"]["ties"] / v["by_k"]["3"]["best_first"]["slots"] for v in DATA["sets"].values()]
    assert f"With 3 sources, the share is {min(k3):.1f} % to {max(k3):.1f} %" in SECTION
    assert sum(v["by_k"]["3"]["centroid_weighted"]["ties"] for v in DATA["sets"].values()) == 0
    assert "with 3 sources none remain" in SECTION
    assert f"at most {max(c['centroid_weighted']['ties'] for c in rows())} tied slots" in SECTION
    for var, text in (("worst_first", "Worst first is worse than best first in {} rows and better in {} row"),
                      ("centroid", "`centroid` is worse than best first in {} rows and better in {} row")):
        worse = sum(c[var]["against_best_first"]["delta_low"] > 0 for c in rows())
        better = sum(c[var]["against_best_first"]["delta_high"] < 0 for c in rows())
        assert text.format(worse, better) in SECTION
    assert not any(c["centroid_weighted"]["against_best_first"]["delta_low"] > 0
                   or c["centroid_weighted"]["against_best_first"]["delta_high"] < 0 for c in rows())
    assert "no interval excludes 0" in SECTION
    groups = {s: v["test_groups"] for s, v in DATA["sets"].items()}
    assert f"MLS and mTEDx have {groups['mls']} and {groups['mtedx']} groups in the test part" in SECTION


def test_the_section_cites_no_number_that_is_not_checked():
    # tests/test_results.py checks the alt text of the figures
    prose = re.sub(r"\|.*\||!\[.*\]", "", SECTION)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"`[^`]*`", "", prose)))
    assert numbers == {"2.1", "11.1", "3", "8.2", "57", "1", "4", "5", "9", "95", "0", "2"}


def study_data():
    """Groups g1 and g2 with two utterances each. The sources are SOURCES in rank order."""
    uids = ["u1", "u2", "u3", "u4"]
    refs = {"u1": "w y a", "u2": "w y a", "u3": "w y b", "u4": "w y b"}
    hyps = {f"s{i}": {u: SOURCES[i] for u in uids} for i in range(3)} | {"s3": {u: "z z z" for u in uids}}
    return {"refs": refs, "hyps": hyps, "group": {"u1": "g1", "u2": "g1", "u3": "g2", "u4": "g2"}, "test": uids,
            "test_groups": ["g1", "g2"], "rank": ["s0", "s1", "s2", "s3"]}


def test_study_by_hand():
    out = ties.study(study_data(), [3], 1)
    assert (out["test_words"], out["test_utterances"], out["test_groups"]) == (12, 4, 2)
    cell = out["by_k"]["3"]
    # Each utterance has 2 slots with 2 or more candidates. Best first and `centroid` with weights output
    # "w y a" (errors 0, 0, 1, 1), worst first "w y c" (1 each), `centroid` "w y b" (1, 1, 0, 0).
    expected = {"best_first": (2, 4), "worst_first": (4, 4), "centroid": (2, 4), "centroid_weighted": (2, 0)}
    for variant, (errors, tied) in expected.items():
        assert cell[variant]["errors"] == errors
        assert cell[variant]["wer"] == pytest.approx(100 * errors / 12)
        assert (cell[variant]["slots"], cell[variant]["ties"]) == (8, tied)
    # Group sums (words, errors): best first [(6, 0), (6, 2)], worst first [(6, 2), (6, 2)],
    # centroid [(6, 2), (6, 0)], weighted like best first.
    assert cell["worst_first"]["against_best_first"]["delta"] == pytest.approx(100 * 2 / 12)
    assert cell["centroid"]["against_best_first"]["delta"] == pytest.approx(0.0)
    assert cell["centroid_weighted"]["against_best_first"]["delta"] == pytest.approx(0.0)
    assert "against_best_first" not in cell["best_first"]


def test_prepare_splits_by_hash_and_ranks_on_the_development_part(tmp_path):
    import hashlib

    uids = ["u1", "u2", "u3", "u4"]
    names = sorted(uids, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    dev, test = names[:2], names[2:]
    refs, work, out = tmp_path / "refs", tmp_path / "work", tmp_path / "out"
    (out / "fleurs").mkdir(parents=True)
    work.mkdir()
    texts = {"ok": "uno due", "bad": "uno tre"}
    refs.mkdir()
    (refs / "fleurs.tsv").write_text("".join(f"{u}\ta\tb\tc\t{texts['ok']}\n" for u in uids))
    for system in ties.SYSTEMS:
        wrong = {"canary-1b-v2": dev, "whisper-large-v3-turbo": test}.get(system, [])
        (out / "fleurs" / f"{system}.hyp").write_text(
            "".join(f"{u}\ta\tb\t{texts['bad' if u in wrong else 'ok']}\n" for u in uids))
    (work / "clean-fleurs-text2spoken-T.json").write_text(
        json.dumps({texts["ok"]: [texts["ok"], False], texts["bad"]: [texts["bad"], False]}))
    data = ties.prepare(refs, out, work, "fleurs", 1, "T")
    assert data["test"] == sorted(test)
    assert data["test_groups"] == sorted(test, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    expected_rank = sorted(s for s in ties.SYSTEMS if s != "canary-1b-v2") + ["canary-1b-v2"]
    assert data["rank"] == expected_rank
    assert data["group"] == {u: u for u in uids}
    assert data["refs"]["u1"] == "uno due"
    assert data["hyps"]["canary-1b-v2"][dev[0]] == "uno tre"


def test_the_values_of_k():
    assert ties.ks_for(13) == [3, 5, 13]
    assert ties.ks_for(3) == [3, 5]
    assert ties.ks_for(5) == [3, 5]
    assert ties.ks_for(9) == [3, 5, 9]


def test_rank_weights_give_equal_counts_to_the_smaller_sum_of_positions_not_to_the_best_source():
    # a has positions 0 and 4 (weight sum 2 - 4e-6), b has positions 1 and 2 (2 - 3e-6): b wins
    weights = [1 - 1e-6 * i for i in range(5)]
    sources = ["a", "b", "b", "c", "a"]
    assert ROVER().combine(sources).text == "a"  # a tie, to the earliest supporter
    for order in ("given", "centroid"):
        result = ROVER(order=order, weights=weights).combine(sources)
        assert result.text == "b"
        assert "tie" not in result.decisions[0].flags
